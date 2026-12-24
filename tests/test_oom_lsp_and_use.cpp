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

// ============================================================================
// 7. Idiomatic Token/Structure-Aware `.oom` Pretty Printer (`textDocument/formatting`)
// ============================================================================

namespace {

std::string format_via_lsp(llmoo::oom::OomLspSession& session,
                           const std::string&         uri,
                           const std::string&         src) {
    std::vector<std::string> notifs;
    (void)session.handle_message(json({
        {"jsonrpc", "2.0"},
        {"method",  "textDocument/didOpen"},
        {"params",  {{"textDocument", {{"uri", uri}, {"languageId", "oom"}, {"version", 1}, {"text", src}}}}},
    }).dump(), notifs);

    auto fmt_opt = session.handle_message(json({
        {"jsonrpc", "2.0"},
        {"id",      100},
        {"method",  "textDocument/formatting"},
        {"params",  {{"textDocument", {{"uri", uri}}}, {"options", {{"tabSize", 4}, {"insertSpaces", true}}}}},
    }).dump(), notifs);
    if (!fmt_opt.has_value()) return src;
    json resp = json::parse(*fmt_opt);
    const auto& edits = resp["result"];
    if (!edits.is_array() || edits.empty()) return src;
    return edits[0]["newText"].get<std::string>();
}

} // namespace

TEST(OomLspAndUseTest, FormatterIndentsMultiLineCallsAlignsColumnsPreservesCommentsAndIsIdempotent) {
    const std::string messy =
        "\n\n"
        "// Top-level file comment\n"
        "@arch(\"messy_mlp\")\n"
        "fn arch(cfg:Config)->Arch{\n"
        "let in_dim=cfg.int(\"in_dim\",784);\n"
        "  let hidden1=cfg.int(\"hidden1\",128);\n"
        "let out_dim=cfg.int(\"out_dim\",10);\n"
        "\n\n\n"
        "  weight w1(\"fc1.weight\"):f32[in_dim,hidden1] init(he_normal);\n"
        "weight b1(\"fc1.bias\"):f32[hidden1] init(zeros);\n"
        "weight w2(\"fc2.weight\"):f32[hidden1,out_dim] init(xavier_uniform); // output proj\n"
        "weight b2(\"fc2.bias\"):f32[out_dim] init(zeros);\n"
        "}\n"
        "/*\n"
        " * Forward pass comment\n"
        " */\n"
        "fn forward(a:Arch,x:f32[B,a.in_dim])->f32[B,a.out_dim]{\n"
        "  // Inline pipeline with aligned >>\n"
        "let h1=x>>linear(a.w1,a.b1)\n"
        ">>relu();\n"
        "let h2=h1\n"
        ">>linear(a.w2,a.b2);\n"
        "return h2;\n"
        "}\n"
        "fn train(a:Arch,cfg:Config)->TrainSpec{\n"
        "let data=dataset(\n"
        "format = \"idx\",\n"
        "images=\"data/mnist/train-images-idx3-ubyte\",\n"
        "labels=\"data/mnist/train-labels-idx1-ubyte\",\n"
        "normalize=255.0,\n"
        "num_classes=10\n"
        ");\n"
        "let opt=optimizer(\n"
        "type=\"adamw\",\n"
        "lr=0.002,\n"
        "weight_decay=0.0001\n"
        ");\n"
        "let ckpt=checkpoint(\n"
        "path=\"messy_mlp.gguf\",\n"
        "format=\"gguf\",\n"
        "save_best=true\n"
        ");\n"
        "return train_spec(\n"
        "data=data,\n"
        "optimizer=opt,\n"
        "checkpoint=ckpt,\n"
        "loss=\"cross_entropy\",\n"
        "epochs=8,\n"
        "batch_size=64,\n"
        "metrics=[\n"
        "\"loss\",\n"
        "\"accuracy\"\n"
        "]\n"
        ");\n"
        "}\n\n\n";

    llmoo::oom::OomLspSession session;
    const std::string uri = "vfs:///messy_mlp.oom";
    const std::string formatted = format_via_lsp(session, uri, messy);

    const std::string expected =
        "// Top-level file comment\n"
        "@arch(\"messy_mlp\")\n"
        "\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let in_dim  = cfg.int(\"in_dim\", 784);\n"
        "    let hidden1 = cfg.int(\"hidden1\", 128);\n"
        "    let out_dim = cfg.int(\"out_dim\", 10);\n"
        "\n"
        "    weight w1(\"fc1.weight\"): f32[in_dim, hidden1]  init(he_normal);\n"
        "    weight b1(\"fc1.bias\"):   f32[hidden1]          init(zeros);\n"
        "    weight w2(\"fc2.weight\"): f32[hidden1, out_dim] init(xavier_uniform); // output proj\n"
        "    weight b2(\"fc2.bias\"):   f32[out_dim]          init(zeros);\n"
        "}\n"
        "\n"
        "/*\n"
        " * Forward pass comment\n"
        " */\n"
        "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
        "    // Inline pipeline with aligned >>\n"
        "    let h1 = x >> linear(a.w1, a.b1)\n"
        "               >> relu();\n"
        "    let h2 = h1\n"
        "        >> linear(a.w2, a.b2);\n"
        "    return h2;\n"
        "}\n"
        "\n"
        "fn train(a: Arch, cfg: Config) -> TrainSpec {\n"
        "    let data = dataset(\n"
        "        format=\"idx\",\n"
        "        images=\"data/mnist/train-images-idx3-ubyte\",\n"
        "        labels=\"data/mnist/train-labels-idx1-ubyte\",\n"
        "        normalize=255.0,\n"
        "        num_classes=10\n"
        "    );\n"
        "    let opt = optimizer(\n"
        "        type=\"adamw\",\n"
        "        lr=0.002,\n"
        "        weight_decay=0.0001\n"
        "    );\n"
        "    let ckpt = checkpoint(\n"
        "        path=\"messy_mlp.gguf\",\n"
        "        format=\"gguf\",\n"
        "        save_best=true\n"
        "    );\n"
        "    return train_spec(\n"
        "        data=data,\n"
        "        optimizer=opt,\n"
        "        checkpoint=ckpt,\n"
        "        loss=\"cross_entropy\",\n"
        "        epochs=8,\n"
        "        batch_size=64,\n"
        "        metrics=[\n"
        "            \"loss\",\n"
        "            \"accuracy\"\n"
        "        ]\n"
        "    );\n"
        "}\n";

    EXPECT_EQ(formatted, expected);

    // Verify formatted output parses & typechecks with 0 errors and 0 warnings
    auto analysis = session.analyze_document(uri, formatted);
    EXPECT_TRUE(analysis.ok) << analysis.formatted_diagnostics;
    EXPECT_TRUE(analysis.diagnostics.empty()) << analysis.formatted_diagnostics;

    // Verify exact idempotency: formatting again returns empty edits (no changes)
    std::vector<std::string> notifs;
    auto fmt2_opt = session.handle_message(json({
        {"jsonrpc", "2.0"},
        {"id",      101},
        {"method",  "textDocument/formatting"},
        {"params",  {{"textDocument", {{"uri", uri}}}, {"options", {{"tabSize", 4}, {"insertSpaces", true}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(fmt2_opt.has_value());
    EXPECT_TRUE(json::parse(*fmt2_opt)["result"].empty())
        << "Formatting was not idempotent:\n" << json::parse(*fmt2_opt).dump(2);
}

TEST(OomLspAndUseTest, AllEighteenArchOomFilesFormatIdempotentlyWithZeroErrorsAndZeroWarnings) {
    const fs::path arch_root = fs::path(source_root()) / "arch";
    ASSERT_TRUE(fs::is_directory(arch_root));

    std::vector<fs::path> oom_files;
    for (const auto& ent : fs::recursive_directory_iterator(arch_root)) {
        if (ent.is_regular_file() && ent.path().extension() == ".oom") {
            oom_files.push_back(ent.path());
        }
    }
    std::sort(oom_files.begin(), oom_files.end());
    ASSERT_EQ(oom_files.size(), 18u);

    llmoo::oom::OomLspSession session;
    for (const auto& f : oom_files) {
        const std::string orig = read_text_file(f);
        const std::string uri  = "file://" + f.string();

        const std::string pass1 = format_via_lsp(session, uri, orig);
        ASSERT_FALSE(pass1.empty()) << "Empty formatted output on " << f;
        EXPECT_EQ(pass1.back(), '\n') << "Missing trailing newline on " << f;

        // Pass 2 must be strictly identical (idempotency)
        const std::string pass2 = format_via_lsp(session, uri, pass1);
        EXPECT_EQ(pass2, pass1) << "Non-idempotent formatting on " << f;

        // Formatted document must still parse & typecheck with 0 errors and 0 warnings
        auto res = session.analyze_document(uri, pass1);
        EXPECT_TRUE(res.ok) << "Formatted file failed typecheck: " << f << "\n" << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty())
            << "Formatted file produced warnings/errors: " << f << "\n" << res.formatted_diagnostics;
    }

    // Partially edited / malformed buffer must never crash or drop tokens/comments
    const std::string partial =
        "fn arch(cfg: Config) -> Arch {\n"
        "    // still typing\n"
        "    let x = cfg.int(\"d\", \n";
    const std::string partial_fmt = format_via_lsp(session, "vfs:///partial.oom", partial);
    EXPECT_NE(partial_fmt.find("// still typing"), std::string::npos);
    EXPECT_NE(partial_fmt.find("cfg.int(\"d\","), std::string::npos);
    EXPECT_EQ(format_via_lsp(session, "vfs:///partial.oom", partial_fmt), partial_fmt);

    // Edge cases: cache generic `<f16>`, scientific notation `1e-5`, unary `-1.0`,
    // ternary `?:`, long `>>` header (> col 36 fallback to +4), multi-line `if` cond, `default_oom_skeleton`
    const std::string edge_src =
        "@arch(\"edge_demo\")\n"
        "import \"blocks/swiglu_ffn.oom\" as ffn mapping {\"ffn_norm.weight\":\"blk.0.ffn_norm.weight\"}\n"
        "fn arch(cfg:Config)->Arch{\n"
        "let d=cfg.int(\"d\",64);\n"
        "cache k_cache:Append<f16>[0,d];\n"
        "cache v_cache:Append<f16>[0,d];\n"
        "weight w(\"w.weight\"):f32[d,d] optional frozen;\n"
        "weight n(\"n.weight\"):f32[d] init(ones);\n"
        "}\n"
        "fn forward(a:Arch,x:f32[B,L,a.d])->f32[B,L,a.d]{\n"
        "let mut h=x>>rmsnorm(a.n,eps=1e-5)>>scale(-1.0);\n"
        "if (a.d>0\n"
        "&& !exists(a.w)){\n"
        "let y=a.d>0?h:x;\n"
        "h=y;\n"
        "}\n"
        "let very_long_hidden_state_tensor=h>>linear(a.w)\n"
        ">>relu();\n"
        "return very_long_hidden_state_tensor;\n"
        "}\n";

    const std::string edge_fmt = format_via_lsp(session, "vfs:///edge_demo.oom", edge_src);
    EXPECT_NE(edge_fmt.find("cache k_cache: Append<f16>[0, d];"), std::string::npos) << edge_fmt;
    EXPECT_NE(edge_fmt.find("rmsnorm(a.n, eps=1e-5) >> scale(-1.0);"), std::string::npos) << edge_fmt;
    EXPECT_NE(edge_fmt.find("    if (a.d > 0\n        && !exists(a.w)) {\n        let y = a.d > 0 ? h : x;\n"), std::string::npos) << edge_fmt;
    // Header `>>` is past col 36 -> continuation `>> relu();` indents cleanly by +4 (8 spaces)
    EXPECT_NE(edge_fmt.find("    let very_long_hidden_state_tensor = h >> linear(a.w)\n        >> relu();"), std::string::npos) << edge_fmt;
    EXPECT_EQ(format_via_lsp(session, "vfs:///edge_demo.oom", edge_fmt), edge_fmt);

    // `default_oom_skeleton` formats idempotently with 0 errors and 0 warnings
    const std::string skel = llmoo::oom::default_oom_skeleton("fmt_skel");
    const std::string skel_fmt = format_via_lsp(session, "vfs:///fmt_skel.oom", skel);
    EXPECT_EQ(format_via_lsp(session, "vfs:///fmt_skel.oom", skel_fmt), skel_fmt);
    auto skel_res = session.analyze_document("vfs:///fmt_skel.oom", skel_fmt);
    EXPECT_TRUE(skel_res.ok) << skel_res.formatted_diagnostics;
    EXPECT_TRUE(skel_res.diagnostics.empty()) << skel_res.formatted_diagnostics;
}

// ============================================================================
// 8. Completion Snippet Audit (`linear(${1:w})`, `init(${1:he_normal})`, `@use`, etc.)
// ============================================================================

TEST(OomLspAndUseTest, CompletionSnippetsPlaceCursorInsideParenthesesForRequiredArgs) {
    llmoo::oom::OomLspSession session;
    std::vector<std::string> notifs;

    const std::string doc =
        "@\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let d = cfg.\n"
        "    weight w(\"w.weight\"): f32[8, 8] ;\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 8] {\n"
        "    let h = x >> lin\n"
        "    return x;\n"
        "}\n";

    (void)session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///snip.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", doc}}}}},
    }).dump(), notifs);

    // 8a. Pipeline completion on `>> lin` (line 6, col 20)
    auto pipe_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 201}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///snip.oom"}}}, {"position", {{"line", 6}, {"character", 20}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(pipe_opt.has_value());
    json pipe_items = json::parse(*pipe_opt)["result"];
    assert_no_bad_completion_kinds(pipe_items);

    std::unordered_map<std::string, json> pipe_map;
    for (const auto& it : pipe_items) {
        pipe_map[it["label"].get<std::string>()] = it;
    }

    const std::vector<std::pair<std::string, std::string>> expected_pipe_snippets = {
        {"linear",          "linear(${1:w})"},
        {"rmsnorm",         "rmsnorm(${1:w})"},
        {"layernorm",       "layernorm(${1:w}, ${2:b})"},
        {"embedding",       "embedding(${1:a.token_embd})"},
        {"gqa_attention",   "gqa_attention(${1:k}, ${2:v})"},
        {"bidir_attention", "bidir_attention(${1:k}, ${2:v})"},
        {"cross_attention", "cross_attention(${1:k}, ${2:v})"},
        {"swiglu",          "swiglu(${1:gate})"},
        {"geglu",           "geglu(${1:gate})"},
        {"add",             "add(${1:x})"},
        {"mul",             "mul(${1:other})"},
        {"scale",           "scale(${1:1.0})"},
        {"logit_softcap",   "logit_softcap(${1:30.0})"},
        {"slice",           "slice(${1:0}, ${2:dim})"},
        {"split",           "split(${1:3})"},
        {"conv1d",          "conv1d(${1:w}, ${2:b}, stride=${3:1}, padding=${4:1})"},
        {"transpose",       "transpose(${1:1}, ${2:2})"},
        {"cache_append",    "cache_append(${1:a.k_cache})"},
        {"cache_ring",      "cache_ring(${1:a.k_swa_cache})"},
        {"cache_set",       "cache_set(${1:a.ssm_state})"},
    };
    for (const auto& [op, snip] : expected_pipe_snippets) {
        ASSERT_TRUE(pipe_map.count(op)) << "Missing pipeline op: " << op;
        EXPECT_EQ(pipe_map[op]["insertText"], snip) << "Wrong snippet for " << op;
        EXPECT_EQ(pipe_map[op]["insertTextFormat"].get<int>(), 2) << "Wrong insertTextFormat for " << op;
    }

    const std::vector<std::string> zero_arg_pipe_ops = {
        "relu", "gelu", "silu", "sigmoid", "rope_neox",
        "slice_qkv", "spatial_merge", "mean_pool", "l2_norm"
    };
    for (const auto& op : zero_arg_pipe_ops) {
        ASSERT_TRUE(pipe_map.count(op)) << "Missing zero-arg pipeline op: " << op;
        EXPECT_EQ(pipe_map[op]["insertText"], op + "()") << "Zero-arg op should keep op(): " << op;
    }

    // 8b. General completion checks: scalar builtins, train constructors, `init`, `@use`, `uninit()`
    auto gen_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 202}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///snip.oom"}}}, {"position", {{"line", 7}, {"character", 4}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(gen_opt.has_value());
    json gen_items = json::parse(*gen_opt)["result"];
    assert_no_bad_completion_kinds(gen_items);

    std::unordered_map<std::string, json> gen_map;
    for (const auto& it : gen_items) {
        gen_map[it["label"].get<std::string>()] = it;
    }

    const std::vector<std::pair<std::string, std::string>> expected_gen_snippets = {
        {"exists",     "exists(${1:w})"},
        {"dim",        "dim(${1:w}, ${2:0})"},
        {"sqrt",       "sqrt(${1:x})"},
        {"max",        "max(${1:a}, ${2:b})"},
        {"min",        "min(${1:a}, ${2:b})"},
        {"init",       "init(${1:he_normal})"},
        {"@use",       "@use(\"${1:models/}\")"},
        {"uninit",     "uninit()"},
    };
    for (const auto& [name, snip] : expected_gen_snippets) {
        ASSERT_TRUE(gen_map.count(name)) << "Missing general completion item: " << name;
        EXPECT_EQ(gen_map[name]["insertText"], snip) << "Wrong snippet for " << name;
        EXPECT_EQ(gen_map[name]["insertTextFormat"].get<int>(), 2) << "Wrong insertTextFormat for " << name;
    }
    for (const std::string& train_op : {"dataset", "optimizer", "checkpoint", "train_spec"}) {
        ASSERT_TRUE(gen_map.count(train_op)) << "Missing train builtin: " << train_op;
        const std::string snip = gen_map[train_op]["insertText"].get<std::string>();
        EXPECT_NE(snip.find("${1:"), std::string::npos) << "Missing ${1:...} placeholder in " << train_op << ": " << snip;
        EXPECT_EQ(gen_map[train_op]["insertTextFormat"].get<int>(), 2);
    }

    // 8c. `@` attribute completion (line 0, col 1)
    auto at_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 203}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///snip.oom"}}}, {"position", {{"line", 0}, {"character", 1}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(at_opt.has_value());
    json at_items = json::parse(*at_opt)["result"];
    bool found_at_use = false;
    for (const auto& it : at_items) {
        if (it["label"] == "use") {
            found_at_use = true;
            EXPECT_EQ(it["insertText"], "use(\"${1:models/}\")");
            EXPECT_EQ(it["insertTextFormat"].get<int>(), 2);
        }
    }
    EXPECT_TRUE(found_at_use) << at_items.dump(2);

    // 8d. `cfg.` method completion (line 2, col 16)
    auto cfg_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 204}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///snip.oom"}}}, {"position", {{"line", 2}, {"character", 16}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(cfg_opt.has_value());
    json cfg_items = json::parse(*cfg_opt)["result"];
    bool found_cfg_int_snip = false;
    for (const auto& it : cfg_items) {
        if (it["label"] == "int") {
            found_cfg_int_snip = true;
            EXPECT_EQ(it["insertText"], "int(\"${1:key}\", ${2:0})");
            EXPECT_EQ(it["insertTextFormat"].get<int>(), 2);
        }
    }
    EXPECT_TRUE(found_cfg_int_snip) << cfg_items.dump(2);
}

// ============================================================================
// 9. Leading-Rank Ellipsis `..`, Scalar Inheritance, Loop Mapping/Cache & W002
// ============================================================================

TEST(OomLspAndUseTest, LeadingEllipsisPolymorphismAndParentScalarInheritance) {
    // Ensure build-time embedded `arch/**/*.oom` virtual registry is initialized (even when CWD != source_root)
    (void)llmoo::ArchRegistry::instance();

    // 9a. 2D graph inheriting parent `let n_embd = 64; let n_ff = 128;` into unified `arch/blocks/swiglu_ffn.oom`
    const std::string doc_2d = R"oom(
@arch("inherit_2d")

import "arch/blocks/swiglu_ffn.oom" as ffn

fn arch(cfg: Config) -> Arch {
    let n_embd = 64;
    let n_ff   = 128;

    weight w_in("in.weight"):   f32[16, n_embd] init(he_normal);
    weight w_out("out.weight"): f32[n_embd, 4]  init(xavier_uniform);
}

fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 4] {
    let h1 = x >> linear(a.w_in);
    let h2 = h1 >> ffn();
    return h2 >> linear(a.w_out);
}
)oom";

    {
        llmoo::oom::OomLspSession session;
        auto res = session.analyze_document("vfs:///inherit_2d.oom", doc_2d);
        EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

        // Verify inferred inlay hint on `h2` is concrete 2D `f32[B, 64]` (captured `[B]` from `..`)
        bool found_h2_2d = false;
        for (const auto& ih : res.inlay_hints) {
            if (ih.label == ": f32[B, 64]") found_h2_2d = true;
        }
        EXPECT_TRUE(found_h2_2d);

        // Verify compiler ParamSpecs agree 100% with inherited dims (64, 128) & swiglu_ffn init defaults!
        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(doc_2d, {}, specs, &err)) << err;
        std::unordered_map<std::string, llmoo::ParamSpec> spec_map;
        for (const auto& sp : specs) spec_map[sp.name] = sp;

        ASSERT_TRUE(spec_map.count("ffn_norm.weight"));
        ASSERT_TRUE(spec_map.count("ffn_gate.weight"));
        ASSERT_TRUE(spec_map.count("ffn_up.weight"));
        ASSERT_TRUE(spec_map.count("ffn_down.weight"));
        EXPECT_EQ(spec_map["ffn_norm.weight"].shape, (std::vector<int64_t>{64}));
        EXPECT_EQ(spec_map["ffn_norm.weight"].init,  llmoo::InitType::Ones);
        EXPECT_EQ(spec_map["ffn_gate.weight"].shape, (std::vector<int64_t>{64, 128}));
        EXPECT_EQ(spec_map["ffn_gate.weight"].init,  llmoo::InitType::HeNormal);
        EXPECT_EQ(spec_map["ffn_up.weight"].shape,   (std::vector<int64_t>{64, 128}));
        EXPECT_EQ(spec_map["ffn_up.weight"].init,    llmoo::InitType::HeNormal);
        EXPECT_EQ(spec_map["ffn_down.weight"].shape, (std::vector<int64_t>{128, 64}));
        EXPECT_EQ(spec_map["ffn_down.weight"].init,  llmoo::InitType::XavierUniform);
    }

    // 9b. 3D graph inheriting `let n_embd = 32; let n_ff = 64;` AND call-site override `n_embd=48, n_ff=96`
    const std::string doc_3d = R"oom(
@arch("inherit_3d")

import "arch/blocks/swiglu_ffn.oom" as ffn

fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;

    weight w_up("up.weight"): f32[32, 48] init(he_normal);
}

fn forward(a: Arch, x: f32[B, L, 32]) -> f32[B, L, 48] {
    let h1 = x >> ffn();
    let h2 = h1 >> linear(a.w_up) >> ffn(prefix="stage2.", n_embd=48, n_ff=96);
    return h2;
}
)oom";

    {
        llmoo::oom::OomLspSession session;
        auto res = session.analyze_document("vfs:///inherit_3d.oom", doc_3d);
        EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

        bool found_h1_3d = false, found_h2_3d = false;
        for (const auto& ih : res.inlay_hints) {
            if (ih.label == ": f32[B, L, 32]") found_h1_3d = true;
            if (ih.label == ": f32[B, L, 48]") found_h2_3d = true;
        }
        EXPECT_TRUE(found_h1_3d);
        EXPECT_TRUE(found_h2_3d);

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(doc_3d, {}, specs, &err)) << err;
        std::unordered_map<std::string, llmoo::ParamSpec> spec_map;
        for (const auto& sp : specs) spec_map[sp.name] = sp;
        ASSERT_TRUE(spec_map.count("ffn_gate.weight"));
        ASSERT_TRUE(spec_map.count("stage2.ffn_gate.weight"));
        EXPECT_EQ(spec_map["ffn_gate.weight"].shape,        (std::vector<int64_t>{32, 64}));
        EXPECT_EQ(spec_map["stage2.ffn_gate.weight"].shape, (std::vector<int64_t>{48, 96}));
    }

    // 9b2. 1D `[64]` and 4D `[B, H, L, 64]` also bind cleanly through `f32[.., a.n_embd]`,
    //      and Priority 3 (`ModelConfig` `cfg`) applies when parent does NOT declare `n_embd`.
    {
        const std::string doc_1d_4d = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn
fn arch(cfg: Config) -> Arch {
    let n_embd = 64;
    let n_ff   = 128;
}
fn forward(a: Arch, x: f32[B, H, L, 64]) -> f32[B, H, L, 64] {
    let y = x >> ffn();
    return y;
}
)oom";
        llmoo::oom::OomLspSession session;
        auto res4 = session.analyze_document("vfs:///rank4.oom", doc_1d_4d);
        EXPECT_TRUE(res4.ok) << res4.formatted_diagnostics;
        EXPECT_TRUE(res4.diagnostics.empty()) << res4.formatted_diagnostics;
        bool found_4d = false;
        for (const auto& ih : res4.inlay_hints) {
            if (ih.label == ": f32[B, H, L, 64]") found_4d = true;
        }
        EXPECT_TRUE(found_4d);

        const std::string doc_1d = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn
fn arch(cfg: Config) -> Arch {
    let n_embd = 64;
    let n_ff   = 128;
}
fn forward(a: Arch, x: f32[64]) -> f32[64] {
    let y = x >> ffn();
    return y;
}
)oom";
        auto res1 = session.analyze_document("vfs:///rank1.oom", doc_1d);
        EXPECT_TRUE(res1.ok) << res1.formatted_diagnostics;
        EXPECT_TRUE(res1.diagnostics.empty()) << res1.formatted_diagnostics;
        bool found_1d = false;
        for (const auto& ih : res1.inlay_hints) {
            if (ih.label == ": f32[64]") found_1d = true;
        }
        EXPECT_TRUE(found_1d);

        // Priority 3: parent omits `n_embd`/`n_ff`, runtime `ModelConfig` supplies them
        const std::string doc_cfg_p3 = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn
fn arch(cfg: Config) -> Arch {}
fn forward(a: Arch, x: f32[B, 40]) -> f32[B, 40] {
    return x >> ffn();
}
)oom";
        llmoo::ModelConfig mcfg;
        mcfg.set("n_embd", 40);
        mcfg.set("n_ff", 80);
        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(doc_cfg_p3, mcfg, specs, &err)) << err;
        std::unordered_map<std::string, llmoo::ParamSpec> smap;
        for (const auto& s : specs) smap[s.name] = s;
        ASSERT_TRUE(smap.count("ffn_gate.weight"));
        EXPECT_EQ(smap["ffn_gate.weight"].shape, (std::vector<int64_t>{40, 80}));
    }

    // 9c. Reject mismatched trailing dim against `f32[.., a.n_embd]`
    const std::string bad_trailing = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn
fn arch(cfg: Config) -> Arch {
    let n_embd = 64;
    let n_ff   = 128;
}
fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    return x >> ffn();
}
)oom";
    {
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(bad_trailing, mod, pdiags));
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_FALSE(tc.ok);
        bool saw_e032 = false;
        for (const auto& d : tc.diagnostics) {
            if (d.code == "E032") saw_e032 = true;
        }
        EXPECT_TRUE(saw_e032) << llmoo::oom::format_oom_diagnostics_human(bad_trailing, tc.diagnostics);
    }

    // 9d. Reject non-leading `..` and `..` in weight shape
    {
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        EXPECT_FALSE(llmoo::oom::parse_oom(
            "fn arch(cfg: Config) -> Arch {}\n"
            "fn forward(a: Arch, x: f32[B, .., 64]) -> f32[B, 64] { return x; }\n",
            mod, pdiags));
        ASSERT_FALSE(pdiags.empty());
        EXPECT_EQ(pdiags[0].code, "E014");

        pdiags.clear();
        ASSERT_TRUE(llmoo::oom::parse_oom(
            "fn arch(cfg: Config) -> Arch { weight w(\"w\"): f32[.., 64]; }\n"
            "fn forward(a: Arch, x: f32[B, 64]) -> f32[B, 64] { return x; }\n",
            mod, pdiags));
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_FALSE(tc.ok);
        bool saw_e014 = false;
        for (const auto& d : tc.diagnostics) {
            if (d.code == "E014") saw_e014 = true;
        }
        EXPECT_TRUE(saw_e014);
    }

    // 9e. Formatter preserves `f32[.., a.n_embd]` cleanly and idempotently
    {
        llmoo::oom::OomLspSession session;
        const std::string messy_ell =
            "fn arch(cfg:Config)->Arch{\n"
            "let n_embd=cfg.int(\"n_embd\",64);\n"
            "weight n(\"n.weight\"):f32[n_embd] init(ones);\n"
            "}\n"
            "fn forward(a:Arch,x:f32[..,a.n_embd])->f32[..,a.n_embd]{\n"
            "return x>>rmsnorm(a.n);\n"
            "}\n";
        const std::string fmt1 = format_via_lsp(session, "vfs:///ell_fmt.oom", messy_ell);
        EXPECT_NE(fmt1.find("fn forward(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd]"), std::string::npos) << fmt1;
        EXPECT_EQ(format_via_lsp(session, "vfs:///ell_fmt.oom", fmt1), fmt1);
    }
}

TEST(OomLspAndUseTest, LoopImportAllEnclosingVarsPrefixCompositionCacheScopingAndW002) {
    // Ensure build-time embedded `arch/**/*.oom` virtual registry is initialized
    (void)llmoo::ArchRegistry::instance();

    // 10a. `for b in 0..2` with `{b}` placeholder in mapping -> distinct `res.0.*` and `res.1.*`, 0 warnings
    {
        const std::string loop_b_src = R"oom(
@arch("loop_b_demo")

import "arch/blocks/swiglu_ffn.oom" as ffn mapping {
    "ffn_norm.weight": "res.{b}.norm.weight",
    "ffn_gate.weight": "res.{b}.gate.weight",
    "ffn_up.weight":   "res.{b}.up.weight",
    "ffn_down.weight": "res.{b}.down.weight"
}

fn arch(cfg: Config) -> Arch {
    let n_embd = 64;
    let n_ff   = 128;
    let n_blk  = 2;
}

fn forward(a: Arch, x: f32[B, 64]) -> f32[B, 64] {
    let mut h = x;
    for b in 0..a.n_blk {
        h = h >> ffn();
    }
    return h;
}
)oom";
        llmoo::oom::OomLspSession session;
        auto tc = session.analyze_document("vfs:///loop_b.oom", loop_b_src);
        EXPECT_TRUE(tc.ok) << tc.formatted_diagnostics;
        EXPECT_TRUE(tc.diagnostics.empty()) << tc.formatted_diagnostics;

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(loop_b_src, {}, specs, &err)) << err;
        std::set<std::string> names;
        for (const auto& sp : specs) names.insert(sp.name);
        EXPECT_TRUE(names.count("res.0.norm.weight"));
        EXPECT_TRUE(names.count("res.0.gate.weight"));
        EXPECT_TRUE(names.count("res.0.up.weight"));
        EXPECT_TRUE(names.count("res.0.down.weight"));
        EXPECT_TRUE(names.count("res.1.norm.weight"));
        EXPECT_TRUE(names.count("res.1.gate.weight"));
        EXPECT_TRUE(names.count("res.1.up.weight"));
        EXPECT_TRUE(names.count("res.1.down.weight"));
        EXPECT_EQ(names.size(), 8u);
    }

    // 10b. Nested loops `for s in 0..2 { for b in 0..2 { ... } }` expand BOTH `{s}` and `{b}`!
    {
        const std::string nested_src = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn mapping {
    "ffn_norm.weight": "s{s}.b{b}.norm.weight",
    "ffn_gate.weight": "s{s}.b{b}.gate.weight",
    "ffn_up.weight":   "s{s}.b{b}.up.weight",
    "ffn_down.weight": "s{s}.b{b}.down.weight"
}
fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;
}
fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    let mut h = x;
    for s in 0..2 {
        for b in 0..2 {
            h = h >> ffn();
        }
    }
    return h;
}
)oom";
        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(nested_src, {}, specs, &err)) << err;
        std::set<std::string> names;
        for (const auto& sp : specs) names.insert(sp.name);
        EXPECT_TRUE(names.count("s0.b0.gate.weight"));
        EXPECT_TRUE(names.count("s0.b1.gate.weight"));
        EXPECT_TRUE(names.count("s1.b0.gate.weight"));
        EXPECT_TRUE(names.count("s1.b1.gate.weight"));
    }

    // 10c. `for l in 0..2 { x = x >> ffn(l); }` WITH relative `mapping` composes `blk.0.mlp.gate.weight` & `blk.1.mlp.gate.weight`!
    {
        const std::string compose_src = R"oom(
@arch("compose_prefix_map")

import "arch/blocks/swiglu_ffn.oom" as ffn mapping {
    "ffn_gate.weight": "mlp.gate.weight",
    "ffn_up.weight":   "{prefix}mlp.up.weight"
}

fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;
}

fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    let mut h = x;
    for l in 0..2 {
        h = h >> ffn(l);
    }
    return h;
}
)oom";
        llmoo::oom::OomLspSession session;
        auto tc = session.analyze_document("vfs:///compose.oom", compose_src);
        EXPECT_TRUE(tc.ok) << tc.formatted_diagnostics;
        EXPECT_TRUE(tc.diagnostics.empty()) << tc.formatted_diagnostics;

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(compose_src, {}, specs, &err)) << err;
        std::set<std::string> names;
        for (const auto& sp : specs) names.insert(sp.name);
        EXPECT_TRUE(names.count("blk.0.mlp.gate.weight"));
        EXPECT_TRUE(names.count("blk.1.mlp.gate.weight"));
        EXPECT_TRUE(names.count("blk.0.mlp.up.weight"));
        EXPECT_TRUE(names.count("blk.1.mlp.up.weight"));
        EXPECT_TRUE(names.count("blk.0.ffn_norm.weight"));
        EXPECT_TRUE(names.count("blk.1.ffn_norm.weight"));
        EXPECT_TRUE(names.count("blk.0.ffn_down.weight"));
        EXPECT_TRUE(names.count("blk.1.ffn_down.weight"));
        EXPECT_FALSE(names.count("mlp.gate.weight")) << "Relative mapping collapsed without call_prefix!";

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(compose_src, {}, {}, ir, &err)) << err;
        bool saw_b0_gate = false, saw_b1_gate = false;
        for (const auto& op : ir.ops) {
            if (op.weight == "blk.0.mlp.gate.weight") saw_b0_gate = true;
            if (op.weight == "blk.1.mlp.gate.weight") saw_b1_gate = true;
        }
        EXPECT_TRUE(saw_b0_gate);
        EXPECT_TRUE(saw_b1_gate);

        // Verify `{b}` in `call_prefix` string (`>> ffn("res.{b}.")`) AND no double-prefix when mapping already expands `{l}`
        const std::string prefix_interp_src = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn mapping {
    "ffn_gate.weight": "explicit.{l}.gate.weight"
}
fn arch(cfg: Config) -> Arch {
    let n_embd = 16;
    let n_ff   = 32;
}
fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 16] {
    let mut h = x;
    for b in 0..2 {
        h = h >> ffn("res.{b}.");
    }
    return h;
}
)oom";
        std::vector<llmoo::ParamSpec> pspecs;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(prefix_interp_src, {}, pspecs, &err)) << err;
        std::set<std::string> pnames;
        for (const auto& sp : pspecs) pnames.insert(sp.name);
        EXPECT_TRUE(pnames.count("res.0.ffn_norm.weight"));
        EXPECT_TRUE(pnames.count("res.1.ffn_norm.weight"));
        EXPECT_TRUE(pnames.count("explicit.0.gate.weight"));
        EXPECT_TRUE(pnames.count("explicit.1.gate.weight"));
        EXPECT_FALSE(pnames.count("res.0.explicit.0.gate.weight")) << "Should not double-prefix mapping with explicit {l}";

        // End-to-end Model::init_empty + forward_batch on 2D looped `arch/blocks/swiglu_ffn.oom`!
        llmoo::ArchRegistry::instance().register_oom_arch("compose_prefix_map", compose_src);
        llmoo::ModelConfig e2e_cfg;
        e2e_cfg.arch = "compose_prefix_map";
        e2e_cfg.set("in_dim", 32);
        llmoo::Model e2e_model;
        ASSERT_TRUE(e2e_model.init_empty(e2e_cfg, /*seed=*/17));
        std::vector<float> e2e_in(32, 0.25f), e2e_out;
        ASSERT_TRUE(e2e_model.forward_batch(e2e_in, 1, e2e_out));
        ASSERT_EQ(e2e_out.size(), 32u);
        for (float v : e2e_out) EXPECT_TRUE(std::isfinite(v));
    }

    // 10d. `for b in 0..2 { x = x >> ffn(); }` with NO prefix and NO `{b}`/`{l}` emits `W002` warning!
    {
        const std::string shared_warn_src = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn

fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;
}

fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    let mut h = x;
    for b in 0..2 {
        h = h >> ffn();
    }
    return h;
}
)oom";
        llmoo::oom::OomLspSession session;
        auto tc = session.analyze_document("vfs:///shared_warn.oom", shared_warn_src);
        EXPECT_TRUE(tc.ok) << tc.formatted_diagnostics; // Warning, not error
        bool saw_w002 = false;
        for (const auto& d : tc.diagnostics) {
            if (d.code == "W002" && d.severity == llmoo::oom::Diagnostic::Severity::Warning) {
                saw_w002 = true;
            }
        }
        EXPECT_TRUE(saw_w002) << tc.formatted_diagnostics;
    }

    // 10e. Imported `cache` inside a loop gets distinct per-layer cache keys (both `>> attn(l)` and `{b}` mapping)
    {
        const std::string cache_block = R"oom(
fn arch(cfg: Config) -> Arch {
    let n_embd   = cfg.int("n_embd", 32);
    let head_dim = cfg.int("head_dim", 16);
    weight wq("wq.weight"): f32[n_embd, n_embd];
    weight wk("wk.weight"): f32[n_embd, n_embd];
    weight wv("wv.weight"): f32[n_embd, n_embd];
    weight wo("wo.weight"): f32[n_embd, n_embd];
    cache k_cache: Append<f16>[0, n_embd];
    cache v_cache: Append<f16>[0, n_embd];
}
fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, a.n_embd] {
    let q = x >> linear(a.wq);
    let k = x >> linear(a.wk) >> cache_append(a.k_cache);
    let v = x >> linear(a.wv) >> cache_append(a.v_cache);
    return q >> gqa_attention(k, v, n_head=2, n_head_kv=2, head_dim=a.head_dim) >> linear(a.wo) >> add(x);
}
)oom";
        llmoo::oom::register_virtual_oom_file("test_cached_attn.oom", cache_block);

        // Variant 1: `attn(l)` prefix scoping
        const std::string parent_pfx = R"oom(
import "test_cached_attn.oom" as attn
fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let head_dim = 16;
    weight emb("emb.weight"): f32[n_embd, 16];
    weight head("head.weight"): f32[n_embd, 16];
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, 16] {
    let mut x = tokens >> embedding(a.emb);
    for l in 0..2 {
        x = x >> attn(l);
    }
    return x >> linear(a.head);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_ctx", 32);
        llmoo::ModelIR ir1;
        std::string err;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(parent_pfx, cfg, {}, ir1, &err)) << err;
        std::set<std::string> cache_names1;
        for (const auto& c : ir1.cached_vars) cache_names1.insert(c.name);
        EXPECT_TRUE(cache_names1.count("blk.0.attn.k_cache"));
        EXPECT_TRUE(cache_names1.count("blk.1.attn.k_cache"));
        EXPECT_TRUE(cache_names1.count("blk.0.attn.v_cache"));
        EXPECT_TRUE(cache_names1.count("blk.1.attn.v_cache"));
        EXPECT_EQ(cache_names1.size(), 4u);

        // Variant 2: explicit `{b}` mapping on caches
        const std::string parent_map = R"oom(
import "test_cached_attn.oom" as attn mapping {
    "wq.weight": "l{b}.wq.weight",
    "wk.weight": "l{b}.wk.weight",
    "wv.weight": "l{b}.wv.weight",
    "wo.weight": "l{b}.wo.weight",
    "k_cache":   "l{b}.k_cache",
    "v_cache":   "l{b}.v_cache"
}
fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let head_dim = 16;
    weight emb("emb.weight"): f32[n_embd, 16];
    weight head("head.weight"): f32[n_embd, 16];
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, 16] {
    let mut x = tokens >> embedding(a.emb);
    for b in 0..2 {
        x = x >> attn();
    }
    return x >> linear(a.head);
}
)oom";
        llmoo::ModelIR ir2;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(parent_map, cfg, {}, ir2, &err)) << err;
        std::set<std::string> cache_names2;
        for (const auto& c : ir2.cached_vars) cache_names2.insert(c.name);
        EXPECT_TRUE(cache_names2.count("l0.k_cache"));
        EXPECT_TRUE(cache_names2.count("l1.k_cache"));
        EXPECT_TRUE(cache_names2.count("l0.v_cache"));
        EXPECT_TRUE(cache_names2.count("l1.v_cache"));
        EXPECT_EQ(cache_names2.size(), 4u);

        llmoo::oom::unregister_virtual_oom_file("test_cached_attn.oom");
    }
}

// ============================================================================
// 10. Enhanced `OomLspSession` `textDocument/definition` Across Native & VFS URIs
// ============================================================================

TEST(OomLspAndUseTest, EnhancedGoToDefinitionForImportCallsArchMembersAndLocalVars) {
    const fs::path swiglu_disk = fs::path(source_root()) / "arch" / "blocks" / "swiglu_ffn.oom";
    const std::string swiglu_src = read_text_file(swiglu_disk);

    // Find the exact 0-indexed line of `fn forward` in `arch/blocks/swiglu_ffn.oom`
    int expected_fwd_line = -1;
    {
        std::istringstream iss(swiglu_src);
        std::string ln;
        int idx = 0;
        while (std::getline(iss, ln)) {
            if (ln.find("fn forward(") != std::string::npos) {
                expected_fwd_line = idx;
                break;
            }
            ++idx;
        }
    }
    ASSERT_GT(expected_fwd_line, 0);

    const std::string doc =
        "import \"arch/blocks/swiglu_ffn.oom\" as ffn\n"   // line 0
        "fn arch(cfg: Config) -> Arch {\n"                 // line 1
        "    let n_embd = 64;\n"                           // line 2
        "    let n_ff   = 128;\n"                          // line 3
        "    weight w_in(\"in.weight\"): f32[16, n_embd];\n" // line 4
        "}\n"                                              // line 5
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 64] {\n" // line 6
        "    let mut h = x >> linear(a.w_in);\n"           // line 7
        "    for l in 0..2 {\n"                            // line 8
        "        h = h >> ffn(l);\n"                       // line 9
        "    }\n"                                          // line 10
        "    return h;\n"                                  // line 11
        "}\n";                                             // line 12

    auto check_doc_uri = [&](const std::string& doc_uri, const std::string& expected_import_uri) {
        llmoo::oom::OomLspSession session;
        session.set_virtual_file("arch/blocks/swiglu_ffn.oom", swiglu_src);

        std::vector<std::string> notifs;
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", doc_uri}, {"languageId", "oom"}, {"version", 1}, {"text", doc}}}}},
        }).dump(), notifs);

        auto req_def = [&](int id, int line, int col) -> json {
            auto resp_opt = session.handle_message(json({
                {"jsonrpc", "2.0"}, {"id", id}, {"method", "textDocument/definition"},
                {"params", {{"textDocument", {{"uri", doc_uri}}}, {"position", {{"line", line}, {"character", col}}}}},
            }).dump(), notifs);
            EXPECT_TRUE(resp_opt.has_value());
            return resp_opt.has_value() ? json::parse(*resp_opt)["result"] : json();
        };

        // 1) Cursor on import path string `"arch/blocks/swiglu_ffn.oom"` (line 0, col 12) -> line 0 col 0
        json d_path = req_def(1, 0, 12);
        ASSERT_FALSE(d_path.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_path["uri"], expected_import_uri);
        EXPECT_EQ(d_path["range"]["start"]["line"], 0);
        EXPECT_EQ(d_path["range"]["start"]["character"], 0);

        // 2) Cursor on `>> ffn(l)` call site (line 9, col 19) -> DIRECTLY to `fn forward` inside swiglu_ffn.oom!
        json d_call = req_def(2, 9, 19);
        ASSERT_FALSE(d_call.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_call["uri"], expected_import_uri);
        EXPECT_EQ(d_call["range"]["start"]["line"], expected_fwd_line);

        // 3) Cursor on `a.w_in` (line 7, col 33) -> `weight w_in` at line 4 in `fn arch`
        json d_w = req_def(3, 7, 33);
        ASSERT_FALSE(d_w.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_w["uri"], doc_uri);
        EXPECT_EQ(d_w["range"]["start"]["line"], 4);

        // 4) Cursor on `a` in `a.w_in` (line 7, col 29) -> `a: Arch` param at line 6
        json d_a = req_def(4, 7, 29);
        ASSERT_FALSE(d_a.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_a["uri"], doc_uri);
        EXPECT_EQ(d_a["range"]["start"]["line"], 6);

        // 5) Cursor on `l` in `ffn(l)` (line 9, col 22) -> `for l in 0..2` at line 8
        json d_l = req_def(5, 9, 22);
        ASSERT_FALSE(d_l.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_l["uri"], doc_uri);
        EXPECT_EQ(d_l["range"]["start"]["line"], 8);

        // 6) Cursor on `h` in `return h;` (line 11, col 11) -> `let mut h` at line 7
        json d_h = req_def(6, 11, 11);
        ASSERT_FALSE(d_h.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_h["uri"], doc_uri);
        EXPECT_EQ(d_h["range"]["start"]["line"], 7);

        // 7) Cursor on `Arch` type annotation in `fn forward(a: Arch, ...)` (line 6, col 15) -> `fn arch` at line 1
        json d_arch = req_def(7, 6, 15);
        ASSERT_FALSE(d_arch.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_arch["uri"], doc_uri);
        EXPECT_EQ(d_arch["range"]["start"]["line"], 1);
    };

    // Test all URI conventions: file:///workspace/..., file:///..., vfs:///..., and bare /...
    check_doc_uri("file:///workspace/level_04.oom", "file:///workspace/arch/blocks/swiglu_ffn.oom");
    check_doc_uri("file:///level_04.oom",           "file:///arch/blocks/swiglu_ffn.oom");
    check_doc_uri("vfs:///level_04.oom",            "vfs:///arch/blocks/swiglu_ffn.oom");
    check_doc_uri("/level_04.oom",                  "/arch/blocks/swiglu_ffn.oom");

    // Also test native disk file `arch/qwen3.oom` jumping from `>> swiglu_ffn(b)` directly to `arch/blocks/swiglu_ffn.oom` fn forward!
    {
        const fs::path qwen3_disk = fs::path(source_root()) / "arch" / "qwen3.oom";
        const std::string qwen3_src = read_text_file(qwen3_disk);
        const std::string qwen3_uri = "file://" + qwen3_disk.string();

        llmoo::oom::OomLspSession session;
        std::vector<std::string> notifs;
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", qwen3_uri}, {"languageId", "oom"}, {"version", 1}, {"text", qwen3_src}}}}},
        }).dump(), notifs);

        // Find line & col of `swiglu_ffn(b)` in `arch/qwen3.oom`
        int call_line = -1, call_col = -1;
        {
            std::istringstream iss(qwen3_src);
            std::string ln;
            int idx = 0;
            while (std::getline(iss, ln)) {
                auto pos = ln.find("swiglu_ffn(b)");
                if (pos != std::string::npos) {
                    call_line = idx;
                    call_col  = static_cast<int>(pos) + 2;
                    break;
                }
                ++idx;
            }
        }
        ASSERT_GE(call_line, 0);

        auto resp_opt = session.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 99}, {"method", "textDocument/definition"},
            {"params", {{"textDocument", {{"uri", qwen3_uri}}}, {"position", {{"line", call_line}, {"character", call_col}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(resp_opt.has_value());
        json res = json::parse(*resp_opt)["result"];
        ASSERT_FALSE(res.is_null());
        EXPECT_NE(res["uri"].get<std::string>().find("arch/blocks/swiglu_ffn.oom"), std::string::npos) << res.dump();
        EXPECT_EQ(res["range"]["start"]["line"], expected_fwd_line);
    }

    // Also test go-to-definition inside `arch/blocks/swiglu_ffn.oom` itself (`a.ffn_gate` & `a.n_embd` inside `f32[.., a.n_embd]`)
    {
        const std::string swiglu_uri = "file://" + swiglu_disk.string();
        llmoo::oom::OomLspSession session;
        std::vector<std::string> notifs;
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", swiglu_uri}, {"languageId", "oom"}, {"version", 1}, {"text", swiglu_src}}}}},
        }).dump(), notifs);

        int gate_def_line = -1, gate_use_line = -1, gate_use_col = -1;
        int embd_def_line = -1, embd_use_line = -1, embd_use_col = -1;
        {
            std::istringstream iss(swiglu_src);
            std::string ln;
            int idx = 0;
            while (std::getline(iss, ln)) {
                if (ln.find("let n_embd") != std::string::npos) embd_def_line = idx;
                if (ln.find("weight ffn_gate") != std::string::npos) gate_def_line = idx;
                if (auto p = ln.find("a.n_embd"); p != std::string::npos && embd_use_line < 0) {
                    embd_use_line = idx;
                    embd_use_col  = static_cast<int>(p) + 4;
                }
                if (auto p = ln.find("a.ffn_gate"); p != std::string::npos && gate_use_line < 0) {
                    gate_use_line = idx;
                    gate_use_col  = static_cast<int>(p) + 4;
                }
                ++idx;
            }
        }
        ASSERT_GE(gate_def_line, 0);
        ASSERT_GE(gate_use_line, 0);
        ASSERT_GE(embd_def_line, 0);
        ASSERT_GE(embd_use_line, 0);

        auto r_gate = session.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 101}, {"method", "textDocument/definition"},
            {"params", {{"textDocument", {{"uri", swiglu_uri}}}, {"position", {{"line", gate_use_line}, {"character", gate_use_col}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(r_gate.has_value());
        EXPECT_EQ(json::parse(*r_gate)["result"]["range"]["start"]["line"], gate_def_line);

        auto r_embd = session.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 102}, {"method", "textDocument/definition"},
            {"params", {{"textDocument", {{"uri", swiglu_uri}}}, {"position", {{"line", embd_use_line}, {"character", embd_use_col}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(r_embd.has_value());
        EXPECT_EQ(json::parse(*r_embd)["result"]["range"]["start"]["line"], embd_def_line);
    }
}
