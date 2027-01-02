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
// 1. ALL 25 `arch/**/*.oom` Files -> 0 Errors AND 0 Warnings in OomLspSession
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
    ASSERT_GE(oom_files.size(), 29u) << "Expected at least 29 arch/**/*.oom files (21 top-level + >=8 blocks)";

    llmoo::oom::OomLspSession session;
    size_t top_level_count = 0;
    for (const auto& f : oom_files) {
        const std::string src = read_text_file(f);
        const std::string uri = "file://" + f.string();

        if (f.parent_path() == arch_root) {
            ++top_level_count;
            EXPECT_EQ(src.rfind("#!/usr/bin/env llmoo\n\n", 0), 0u)
                << "Missing line-1 shebang on top-level arch file: " << f;
            auto perms = fs::status(f).permissions();
            EXPECT_NE((perms & fs::perms::owner_exec), fs::perms::none)
                << "Expected executable bit (+x) on top-level arch file: " << f;
            EXPECT_NE(src.find("@use(\""), std::string::npos) << "Missing @use(...) on top-level arch file: " << f;
            EXPECT_NE(src.find("// The following code is generated from @use; please do not modify."), std::string::npos)
                << "Missing mandatory @use comment on: " << f;
        }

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
    EXPECT_EQ(top_level_count, 21u);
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

    // Test valid @use(...) positions: (a) directly above fn arch, (b) standalone top-level before fn forward
    // Note: `@use(...)` is NEVER deleted; `@use(...)` inside `fn arch { ... }` is rejected with E055!
    const std::vector<std::string> variants = {
        // (a) Directly above empty fn arch
        "@use(\"web/assets/llama2c/stories260K.bin\")\nfn arch(cfg: Config) -> Arch {}\n\n" + fwd_tail,
        // (b) Standalone top-level @use without fn arch stub
        "@use(\"web/assets/llama2c/stories260K.bin\")\n\n" + fwd_tail,
    };

    for (size_t i = 0; i < variants.size(); ++i) {
        std::string rewritten, err;
        bool changed = false;
        ASSERT_TRUE(llmoo::oom::expand_oom_use_directives(
            variants[i], rewritten, &changed, &err, source_root()))
            << "Variant " << i << " failed: " << err;
        EXPECT_TRUE(changed);
        EXPECT_NE(rewritten.find("@use(\"web/assets/llama2c/stories260K.bin\")\nfn arch("), std::string::npos)
            << "Variant " << i << " must preserve @use directly above fn arch:\n" << rewritten;
        EXPECT_NE(rewritten.find("// The following code is generated from @use; please do not modify."), std::string::npos);
        EXPECT_NE(rewritten.find("@arch(\"llama2c\")"), std::string::npos) << rewritten;
        EXPECT_NE(rewritten.find("layer blk[n_layer](\"blk.{l}.\")"), std::string::npos) << rewritten;
        EXPECT_NE(rewritten.find("fallback(token_embd)"), std::string::npos) << rewritten;

        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(rewritten, mod, pdiags)) << "Variant " << i << " parse failed:\n" << rewritten;
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_TRUE(tc.ok) << "Variant " << i << " typecheck failed:\n"
                           << llmoo::oom::format_oom_diagnostics_human(rewritten, tc.diagnostics);
        EXPECT_TRUE(tc.diagnostics.empty());
    }

    // (c) @use inside fn arch body MUST be rejected with E055!
    {
        const std::string inside_arch =
            "fn arch(cfg: Config) -> Arch {\n    @use(\"web/assets/llama2c/stories260K.bin\");\n}\n\n" + fwd_tail;
        std::string rewritten, err;
        bool changed = false;
        EXPECT_FALSE(llmoo::oom::expand_oom_use_directives(inside_arch, rewritten, &changed, &err, source_root()));
        EXPECT_NE(err.find("E055"), std::string::npos) << err;
    }

    // 2b. compile_oom_file_to_ir synthesizes fn arch on disk while PRESERVING @use(...) directly above fn arch!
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
    EXPECT_NE(rewritten_on_disk.find("@use(\""), std::string::npos) << rewritten_on_disk;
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
            "@use(\"" + qwen_gguf + "\")\n"
            "fn arch(cfg: Config) -> Arch {}\n"
            "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_embd] {\n"
            "    return tokens >> embedding(a.token_embd) >> rmsnorm(a.output_norm);\n"
            "}\n";
        std::string qrewritten;
        bool qchanged = false;
        ASSERT_TRUE(llmoo::oom::expand_oom_use_directives(qsrc, qrewritten, &qchanged, &qerr)) << qerr;
        EXPECT_TRUE(qchanged);
        EXPECT_NE(qrewritten.find("@use(\""), std::string::npos);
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
        EXPECT_NE(rewritten.find("@use(\"models/" + hint + "\")\nfn arch("), std::string::npos) << rewritten;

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

    // CodeAction synthesizes fn arch while preserving @use(...)!
    auto ca_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 11}, {"method", "textDocument/codeAction"},
        {"params", {{"textDocument", {{"uri", "vfs:///demo.oom"}}},
                    {"range", {{"start", {{"line", 0}, {"character", 0}}}, {"end", {{"line", 0}, {"character", 10}}}}},
                    {"context", {{"diagnostics", json::array()}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(ca_opt.has_value());
    json ca_resp = json::parse(*ca_opt)["result"];
    ASSERT_EQ(ca_resp.size(), 1u);
    EXPECT_NE(ca_resp[0]["title"].get<std::string>().find("@use"), std::string::npos) << ca_resp[0].dump();
    const std::string ca_new_text = ca_resp[0]["edit"]["changes"]["vfs:///demo.oom"][0]["newText"].get<std::string>();
    EXPECT_NE(ca_new_text.find("@use(\"models/demo_enc.llmoo\")\nfn arch("), std::string::npos) << ca_new_text;
    EXPECT_NE(ca_new_text.find("encoder_blocks"), std::string::npos);

    // Custom JSON-RPC `oom/expandUse` (legacy alias forwarding to `oom/syncUse`, preserving @use!)
    auto exp_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 12}, {"method", "oom/expandUse"},
        {"params", {{"textDocument", {{"uri", "vfs:///demo.oom"}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(exp_opt.has_value());
    json exp_resp = json::parse(*exp_opt)["result"];
    EXPECT_TRUE(exp_resp["ok"].get<bool>());
    EXPECT_TRUE(exp_resp["changed"].get<bool>());
    EXPECT_NE(exp_resp["newText"].get<std::string>().find("@use(\"models/demo_enc.llmoo\")\nfn arch("), std::string::npos);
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
    ASSERT_GE(oom_files.size(), 25u);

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
        "import \"blocks/swiglu_ffn.oom\" as ffn\n"
        "fn arch(cfg:Config)->Arch{\n"
        "let d=cfg.int(\"d\",64);\n"
        "block my_ffn:ffn mapping {\"ffn_norm.weight\":\"blk.0.ffn_norm.weight\"};\n"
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
    EXPECT_NE(edge_fmt.find("    block my_ffn: ffn mapping {\"ffn_norm.weight\": \"blk.0.ffn_norm.weight\"};"), std::string::npos) << edge_fmt;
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
        {"pad",             "pad(${1:1}, ${2:1}, mode=\"${3:replicate}\")"},
        {"gather",          "gather(${1:idx}, axis=${2:-2})"},
        {"permute",         "permute([${1:0, 2, 1}])"},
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
        "slice_qkv", "mean_pool", "l2_norm"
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

    block ffn;
    weight w_in("in.weight"):   f32[16, n_embd] init(he_normal);
    weight w_out("out.weight"): f32[n_embd, 4]  init(xavier_uniform);
}

fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 4] {
    let h1 = x >> linear(a.w_in);
    let h2 = h1 >> a.ffn();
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

    block ffn;
    weight w_up("up.weight"): f32[32, 48] init(he_normal);
}

fn forward(a: Arch, x: f32[B, L, 32]) -> f32[B, L, 48] {
    let h1 = x >> a.ffn();
    let h2 = h1 >> linear(a.w_up) >> a.ffn(prefix="stage2.", n_embd=48, n_ff=96);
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
    block ffn;
}
fn forward(a: Arch, x: f32[B, H, L, 64]) -> f32[B, H, L, 64] {
    let y = x >> a.ffn();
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
    block ffn;
}
fn forward(a: Arch, x: f32[64]) -> f32[64] {
    let y = x >> a.ffn();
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
fn arch(cfg: Config) -> Arch {
    block ffn;
}
fn forward(a: Arch, x: f32[B, 40]) -> f32[B, 40] {
    return x >> a.ffn();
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
    block ffn;
}
fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    return x >> a.ffn();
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

    // 10a. `for b in 0..2` with `{b}` placeholder in `block ... mapping` -> distinct `res.0.*` and `res.1.*`, 0 warnings
    {
        const std::string loop_b_src = R"oom(
@arch("loop_b_demo")

import "arch/blocks/swiglu_ffn.oom" as swiglu_ffn

fn arch(cfg: Config) -> Arch {
    let n_embd = 64;
    let n_ff   = 128;
    let n_blk  = 2;

    block ffn: swiglu_ffn mapping {
        "ffn_norm.weight": "res.{b}.norm.weight",
        "ffn_gate.weight": "res.{b}.gate.weight",
        "ffn_up.weight":   "res.{b}.up.weight",
        "ffn_down.weight": "res.{b}.down.weight"
    };
}

fn forward(a: Arch, x: f32[B, 64]) -> f32[B, 64] {
    let mut h = x;
    for b in 0..a.n_blk {
        h = h >> a.ffn();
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
import "arch/blocks/swiglu_ffn.oom" as swiglu_ffn
fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;
    block ffn: swiglu_ffn mapping {
        "ffn_norm.weight": "s{s}.b{b}.norm.weight",
        "ffn_gate.weight": "s{s}.b{b}.gate.weight",
        "ffn_up.weight":   "s{s}.b{b}.up.weight",
        "ffn_down.weight": "s{s}.b{b}.down.weight"
    };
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

    // 10c. `for l in 0..2 { x = x >> a.ffn(l); }` WITH relative `mapping` composes `blk.0.mlp.gate.weight` & `blk.1.mlp.gate.weight`!
    {
        const std::string compose_src = R"oom(
@arch("compose_prefix_map")

import "arch/blocks/swiglu_ffn.oom" as swiglu_ffn

fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;
    block ffn: swiglu_ffn mapping {
        "ffn_gate.weight": "mlp.gate.weight",
        "ffn_up.weight":   "{prefix}mlp.up.weight"
    };
}

fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    let mut h = x;
    for l in 0..2 {
        h = h >> a.ffn(l);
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

        // Verify `{b}` in `call_prefix` string (`>> a.ffn("res.{b}.")`) AND no double-prefix when mapping already expands `{l}`
        const std::string prefix_interp_src = R"oom(
import "arch/blocks/swiglu_ffn.oom" as swiglu_ffn
fn arch(cfg: Config) -> Arch {
    let n_embd = 16;
    let n_ff   = 32;
    block ffn: swiglu_ffn mapping {
        "ffn_gate.weight": "explicit.{l}.gate.weight"
    };
}
fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 16] {
    let mut h = x;
    for b in 0..2 {
        h = h >> a.ffn("res.{b}.");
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

    // 10d. `for b in 0..2 { x = x >> a.ffn(); }` with NO prefix and NO `{b}`/`{l}` emits `W002` warning!
    {
        const std::string shared_warn_src = R"oom(
import "arch/blocks/swiglu_ffn.oom" as ffn

fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let n_ff   = 64;
    block ffn;
}

fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 32] {
    let mut h = x;
    for b in 0..2 {
        h = h >> a.ffn();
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

    // 10e. Imported `cache` inside a loop gets distinct per-layer cache keys (both `>> a.attn(l)` and `{b}` mapping)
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

        // Variant 1: `a.attn(l)` prefix scoping
        const std::string parent_pfx = R"oom(
import "test_cached_attn.oom" as attn
fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let head_dim = 16;
    block attn;
    weight emb("emb.weight"): f32[n_embd, 16];
    weight head("head.weight"): f32[n_embd, 16];
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, 16] {
    let mut x = tokens >> embedding(a.emb);
    for l in 0..2 {
        x = x >> a.attn(l);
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

        // Variant 2: explicit `{b}` mapping on caches in `block`
        const std::string parent_map = R"oom(
import "test_cached_attn.oom" as cached_attn
fn arch(cfg: Config) -> Arch {
    let n_embd = 32;
    let head_dim = 16;
    block attn: cached_attn mapping {
        "wq.weight": "l{b}.wq.weight",
        "wk.weight": "l{b}.wk.weight",
        "wv.weight": "l{b}.wv.weight",
        "wo.weight": "l{b}.wo.weight",
        "k_cache":   "l{b}.k_cache",
        "v_cache":   "l{b}.v_cache"
    };
    weight emb("emb.weight"): f32[n_embd, 16];
    weight head("head.weight"): f32[n_embd, 16];
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, 16] {
    let mut x = tokens >> embedding(a.emb);
    for b in 0..2 {
        x = x >> a.attn();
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
        "import \"arch/blocks/swiglu_ffn.oom\" as swiglu_ffn\n" // line 0
        "fn arch(cfg: Config) -> Arch {\n"                       // line 1
        "    let n_embd = 64;\n"                                 // line 2
        "    let n_ff   = 128;\n"                                // line 3
        "    block ffn: swiglu_ffn;\n"                           // line 4
        "    weight w_in(\"in.weight\"): f32[16, n_embd];\n"     // line 5
        "}\n"                                                    // line 6
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 64] {\n"   // line 7
        "    let mut h = x >> linear(a.w_in);\n"                 // line 8
        "    for l in 0..2 {\n"                                  // line 9
        "        h = h >> a.ffn(l);\n"                           // line 10
        "    }\n"                                                // line 11
        "    return h;\n"                                        // line 12
        "}\n";                                                   // line 13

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

        // 2a) Cursor on `<alias>` in `block ffn: swiglu_ffn;` (line 4, col 18) -> DIRECTLY to `fn forward` inside swiglu_ffn.oom!
        json d_alias = req_def(2, 4, 18);
        ASSERT_FALSE(d_alias.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_alias["uri"], expected_import_uri);
        EXPECT_EQ(d_alias["range"]["start"]["line"], expected_fwd_line);

        // 2b) Cursor on `a.ffn(l)` call site (line 10, col 21) -> `block ffn` at line 4 in `fn arch`!
        json d_call = req_def(20, 10, 21);
        ASSERT_FALSE(d_call.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_call["uri"], doc_uri);
        EXPECT_EQ(d_call["range"]["start"]["line"], 4);

        // 3) Cursor on `a.w_in` (line 8, col 33) -> `weight w_in` at line 5 in `fn arch`
        json d_w = req_def(3, 8, 33);
        ASSERT_FALSE(d_w.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_w["uri"], doc_uri);
        EXPECT_EQ(d_w["range"]["start"]["line"], 5);

        // 4) Cursor on `a` in `a.w_in` (line 8, col 29) -> `a: Arch` param at line 7
        json d_a = req_def(4, 8, 29);
        ASSERT_FALSE(d_a.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_a["uri"], doc_uri);
        EXPECT_EQ(d_a["range"]["start"]["line"], 7);

        // 5) Cursor on `l` in `a.ffn(l)` (line 10, col 24) -> `for l in 0..2` at line 9
        json d_l = req_def(5, 10, 24);
        ASSERT_FALSE(d_l.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_l["uri"], doc_uri);
        EXPECT_EQ(d_l["range"]["start"]["line"], 9);

        // 6) Cursor on `h` in `return h;` (line 12, col 11) -> `let mut h` at line 8
        json d_h = req_def(6, 12, 11);
        ASSERT_FALSE(d_h.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_h["uri"], doc_uri);
        EXPECT_EQ(d_h["range"]["start"]["line"], 8);

        // 7) Cursor on `Arch` type annotation in `fn forward(a: Arch, ...)` (line 7, col 15) -> `fn arch` at line 1
        json d_arch = req_def(7, 7, 15);
        ASSERT_FALSE(d_arch.is_null()) << "URI: " << doc_uri;
        EXPECT_EQ(d_arch["uri"], doc_uri);
        EXPECT_EQ(d_arch["range"]["start"]["line"], 1);
    };

    // Test all URI conventions: file:///workspace/..., file:///..., vfs:///..., and bare /...
    check_doc_uri("file:///workspace/level_04.oom", "file:///workspace/arch/blocks/swiglu_ffn.oom");
    check_doc_uri("file:///level_04.oom",           "file:///arch/blocks/swiglu_ffn.oom");
    check_doc_uri("vfs:///level_04.oom",            "vfs:///arch/blocks/swiglu_ffn.oom");
    check_doc_uri("/level_04.oom",                  "/arch/blocks/swiglu_ffn.oom");

    // Also test native disk file `arch/qwen3.oom`:
    //   1) `b.swiglu_ffn()` jumps to `block swiglu_ffn;` inside `fn arch`
    //   2) `block swiglu_ffn;` jumps directly to `arch/blocks/swiglu_ffn.oom` `fn forward`!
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

        int block_line = -1, block_col = -1;
        int call_line = -1, call_col = -1;
        {
            std::istringstream iss(qwen3_src);
            std::string ln;
            int idx = 0;
            while (std::getline(iss, ln)) {
                if (auto pos = ln.find("block swiglu_ffn;"); pos != std::string::npos) {
                    block_line = idx;
                    block_col  = static_cast<int>(pos) + 8;
                }
                if (auto pos = ln.find("b.swiglu_ffn()"); pos != std::string::npos) {
                    call_line = idx;
                    call_col  = static_cast<int>(pos) + 4;
                }
                ++idx;
            }
        }
        ASSERT_GE(block_line, 0);
        ASSERT_GE(call_line, 0);

        auto resp_call = session.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 98}, {"method", "textDocument/definition"},
            {"params", {{"textDocument", {{"uri", qwen3_uri}}}, {"position", {{"line", call_line}, {"character", call_col}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(resp_call.has_value());
        json res_call = json::parse(*resp_call)["result"];
        ASSERT_FALSE(res_call.is_null());
        EXPECT_EQ(res_call["uri"].get<std::string>(), qwen3_uri) << res_call.dump();
        EXPECT_EQ(res_call["range"]["start"]["line"], block_line);

        auto resp_block = session.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 99}, {"method", "textDocument/definition"},
            {"params", {{"textDocument", {{"uri", qwen3_uri}}}, {"position", {{"line", block_line}, {"character", block_col}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(resp_block.has_value());
        json res = json::parse(*resp_block)["result"];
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

// ============================================================================
// 11. Persistent @use Semantics: E055 Placement, Missing-Target Ignore, E057,
//     E056 Conflict + Unified Diff, --apply-use, LSP oom/syncUse & CodeAction
// ============================================================================

TEST(OomLspAndUseTest, PersistentUsePlacementE055MissingTargetIgnoreAndConflictE056ApplyUse) {
    using namespace llmoo::oom;

    // Build a tiny synthetic model in-memory for VFS / disk tests
    llmoo::ModelConfig mcfg;
    mcfg.arch = "tiny_mlp";
    mcfg.set("in_dim", 16);
    mcfg.set("out_dim", 8);
    std::vector<llmoo::io::ExportTensorF32> mtensors = {
        {"fc1.weight", {16, 8}, std::vector<float>(16 * 8, 0.1f)},
        {"fc1.bias",   {8},     std::vector<float>(8, 0.0f)},
    };
    std::vector<uint8_t> mbytes;
    std::string io_err;
    ASSERT_TRUE(llmoo::io::save_model_memory(
        llmoo::io::ModelFileFormat::Safetensors, mcfg, {}, mtensors, mbytes, &io_err)) << io_err;

    auto vfs_reader = [&](const std::string& path, llmoo::io::ParsedModel& out, std::string* perr) -> bool {
        if (path == "models/tiny_mlp.safetensors") {
            return llmoo::io::inspect_model_metadata_memory(mbytes.data(), mbytes.size(), out, perr, path);
        }
        return false;
    };

    // 11a. E055 invalid placement checks
    const std::vector<std::string> bad_placements = {
        // Inside fn arch
        "fn arch(cfg: Config) -> Arch {\n    @use(\"models/tiny_mlp.safetensors\");\n}\n"
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 8] { return x; }\n",
        // After fn arch
        "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 16); }\n"
        "@use(\"models/tiny_mlp.safetensors\")\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x; }\n",
        // import between @use and fn arch
        "@use(\"models/tiny_mlp.safetensors\")\n"
        "import \"arch/blocks/swiglu_ffn.oom\"\n"
        "fn arch(cfg: Config) -> Arch {}\n"
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 8] { return x; }\n",
        // @arch between @use and fn arch
        "@use(\"models/tiny_mlp.safetensors\")\n"
        "@arch(\"tiny_mlp\")\n"
        "fn arch(cfg: Config) -> Arch {}\n"
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 8] { return x; }\n",
        // After fn forward (when fn arch absent)
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 16] { return x; }\n"
        "@use(\"models/tiny_mlp.safetensors\")\n",
    };
    for (size_t i = 0; i < bad_placements.size(); ++i) {
        OomUseSyncResult sr = sync_oom_use_directive(bad_placements[i], false, "", vfs_reader);
        EXPECT_EQ(sr.status, OomUseSyncStatus::InvalidPlacement) << "Case " << i;
        EXPECT_FALSE(sr.ok) << "Case " << i;
        EXPECT_NE(sr.error_message.find("E055"), std::string::npos) << "Case " << i << ": " << sr.error_message;
    }

    // 11b. Missing target with existing fn arch -> ignored cleanly (MissingTarget, ok=true, 0 LSP diags, compiles!)
    const std::string missing_with_arch =
        "@arch(\"tiny_mlp\")\n\n"
        "@use(\"models/does_not_exist.safetensors\")\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let in_dim  = cfg.int(\"in_dim\", 16);\n"
        "    let out_dim = cfg.int(\"out_dim\", 8);\n"
        "    weight fc1(\"fc1.weight\"):    f32[in_dim, out_dim];\n"
        "    weight fc1_bias(\"fc1.bias\"): f32[out_dim];\n"
        "}\n\n"
        "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
        "    return x >> linear(a.fc1, a.fc1_bias);\n"
        "}\n";
    {
        auto sr = sync_oom_use_directive(missing_with_arch, false, "", vfs_reader);
        EXPECT_EQ(sr.status, OomUseSyncStatus::MissingTarget);
        EXPECT_TRUE(sr.ok);
        EXPECT_FALSE(sr.changed);

        llmoo::ModelIR ir;
        std::string cerr;
        OomCompileOptions copts;
        copts.header_reader = vfs_reader;
        ASSERT_TRUE(compile_oom_to_ir_ex(missing_with_arch, mcfg, {}, ir, copts, &cerr)) << cerr;
        EXPECT_FALSE(ir.ops.empty());

        OomLspSession sess;
        auto res = sess.analyze_document("vfs:///missing_ok.oom", missing_with_arch);
        EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;
    }

    // 11c. Missing target AND missing fn arch -> E057 error!
    const std::string missing_no_arch =
        "@use(\"models/does_not_exist.safetensors\")\n\n"
        "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
        "    return x >> linear(a.fc1, a.fc1_bias);\n"
        "}\n";
    {
        llmoo::ModelIR ir;
        std::string cerr;
        OomCompileOptions copts;
        copts.header_reader = vfs_reader;
        EXPECT_FALSE(compile_oom_to_ir_ex(missing_no_arch, mcfg, {}, ir, copts, &cerr));
        EXPECT_NE(cerr.find("E057"), std::string::npos) << cerr;

        OomLspSession sess;
        auto res = sess.analyze_document("vfs:///missing_err.oom", missing_no_arch);
        EXPECT_FALSE(res.ok);
        bool has_e057 = false;
        for (const auto& d : res.diagnostics) {
            if (d.code == "E057") has_e057 = true;
        }
        EXPECT_TRUE(has_e057) << res.formatted_diagnostics;
    }

    // 11d. Corrupted existing file -> InspectError (E020)
    {
        OomLspSession sess;
        sess.set_virtual_binary_file("models/corrupt.gguf", {'B', 'A', 'D', '!', 0, 1, 2, 3});
        const std::string corrupt_src =
            "@use(\"models/corrupt.gguf\")\n"
            "fn arch(cfg: Config) -> Arch {\n"
            "    let d = cfg.int(\"d\", 16);\n"
            "    weight w(\"w.weight\"): f32[d, d];\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> linear(a.w); }\n";
        auto res = sess.analyze_document("vfs:///corrupt.oom", corrupt_src);
        EXPECT_FALSE(res.ok);
        bool has_e020 = false;
        for (const auto& d : res.diagnostics) {
            if (d.code == "E020") has_e020 = true;
        }
        EXPECT_TRUE(has_e020) << res.formatted_diagnostics;
    }

    // 11e. Conflict (E056) with unified diff + `--apply-use` resolution + disk write-back keeping `@use`!
    const fs::path tmp_dir = fs::temp_directory_path() / "llmoo_use_conflict_test";
    fs::create_directories(tmp_dir);
    const fs::path tmp_model = tmp_dir / "tiny_mlp.safetensors";
    const fs::path tmp_oom   = tmp_dir / "tiny_mlp.oom";
    {
        std::ofstream mofs(tmp_model, std::ios::binary);
        mofs.write(reinterpret_cast<const char*>(mbytes.data()), static_cast<std::streamsize>(mbytes.size()));
    }
    const std::string conflicting_src =
        "@arch(\"tiny_mlp\")\n\n"
        "@use(\"" + tmp_model.string() + "\")\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let in_dim  = cfg.int(\"in_dim\", 32);\n" // stale! model has 16
        "    let out_dim = cfg.int(\"out_dim\", 8);\n"
        "    weight fc1(\"fc1.weight\"):    f32[in_dim, out_dim];\n"
        "    weight fc1_bias(\"fc1.bias\"): f32[out_dim];\n"
        "}\n\n"
        "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
        "    return x >> linear(a.fc1, a.fc1_bias);\n"
        "}\n";
    {
        std::ofstream oofs(tmp_oom);
        oofs << conflicting_src;
    }

    // Without apply_use -> E056 Conflict
    {
        auto sr = sync_oom_use_directive(conflicting_src, /*apply_conflict=*/false, tmp_dir.string());
        EXPECT_EQ(sr.status, OomUseSyncStatus::Conflict);
        EXPECT_FALSE(sr.ok);
        EXPECT_FALSE(sr.changed);
        EXPECT_NE(sr.unified_diff.find("--- current fn arch"), std::string::npos) << sr.unified_diff;
        EXPECT_NE(sr.unified_diff.find("+++ @use("), std::string::npos) << sr.unified_diff;
        EXPECT_NE(sr.unified_diff.find("-"), std::string::npos) << sr.unified_diff;
        EXPECT_NE(sr.unified_diff.find("+"), std::string::npos) << sr.unified_diff;
        EXPECT_NE(sr.error_message.find("E056"), std::string::npos) << sr.error_message;
        EXPECT_NE(sr.error_message.find("--apply-use"), std::string::npos) << sr.error_message;

        llmoo::ModelIR ir;
        std::string cerr;
        EXPECT_FALSE(compile_oom_file_to_ir_ex(tmp_oom.string(), mcfg, {}, ir, /*apply_use=*/false, &cerr));
        EXPECT_NE(cerr.find("E056"), std::string::npos) << cerr;
        EXPECT_NE(cerr.find("--apply-use"), std::string::npos) << cerr;
    }

    // LSP live conflict diagnostic + CodeAction + `oom/syncUse` (conflict -> applied -> in_sync)
    {
        OomLspSession sess;
        sess.set_virtual_binary_file("models/tiny_mlp.safetensors", mbytes);
        const std::string vfs_conflict =
            "@arch(\"tiny_mlp\")\n\n"
            "@use(\"models/tiny_mlp.safetensors\")\n"
            "fn arch(cfg: Config) -> Arch {\n"
            "    let in_dim  = cfg.int(\"in_dim\", 32);\n"
            "    let out_dim = cfg.int(\"out_dim\", 8);\n"
            "    weight fc1(\"fc1.weight\"):    f32[in_dim, out_dim];\n"
            "    weight fc1_bias(\"fc1.bias\"): f32[out_dim];\n"
            "}\n\n"
            "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
            "    return x >> linear(a.fc1, a.fc1_bias);\n"
            "}\n";

        std::vector<std::string> notifs;
        (void)sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", "vfs:///conflict.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", vfs_conflict}}}}}
        }).dump(), notifs);
        ASSERT_EQ(notifs.size(), 1u);
        json diag_notif = json::parse(notifs[0]);
        bool saw_e056 = false;
        for (const auto& d : diag_notif["params"]["diagnostics"]) {
            if (d.contains("code") && d["code"] == "E056") saw_e056 = true;
        }
        EXPECT_TRUE(saw_e056) << diag_notif.dump(2);

        // CodeAction offers "Apply latest @use(...) to fn arch (keep @use)"
        auto ca_opt = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 201}, {"method", "textDocument/codeAction"},
            {"params", {{"textDocument", {{"uri", "vfs:///conflict.oom"}}},
                        {"range", {{"start", {{"line", 2}, {"character", 0}}}, {"end", {{"line", 3}, {"character", 10}}}}},
                        {"context", {{"diagnostics", json::array()}}}}}
        }).dump(), notifs);
        ASSERT_TRUE(ca_opt.has_value());
        json ca_list = json::parse(*ca_opt)["result"];
        ASSERT_EQ(ca_list.size(), 1u);
        EXPECT_NE(ca_list[0]["title"].get<std::string>().find("Apply latest @use"), std::string::npos) << ca_list.dump();
        const std::string ca_text = ca_list[0]["edit"]["changes"]["vfs:///conflict.oom"][0]["newText"].get<std::string>();
        EXPECT_NE(ca_text.find("@use(\"models/tiny_mlp.safetensors\")\nfn arch("), std::string::npos) << ca_text;

        // `oom/syncUse` without applyConflict -> status == "conflict" with unifiedDiff
        auto s1_opt = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 202}, {"method", "oom/syncUse"},
            {"params", {{"textDocument", {{"uri", "vfs:///conflict.oom"}}}, {"applyConflict", false}}}
        }).dump(), notifs);
        ASSERT_TRUE(s1_opt.has_value());
        json s1 = json::parse(*s1_opt)["result"];
        EXPECT_FALSE(s1["ok"].get<bool>());
        EXPECT_EQ(s1["status"], "conflict");
        EXPECT_FALSE(s1["unifiedDiff"].get<std::string>().empty());

        // `oom/syncUse` with applyConflict=true -> status == "applied" keeping @use!
        auto s2_opt = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 203}, {"method", "oom/syncUse"},
            {"params", {{"textDocument", {{"uri", "vfs:///conflict.oom"}}}, {"applyConflict", true}}}
        }).dump(), notifs);
        ASSERT_TRUE(s2_opt.has_value());
        json s2 = json::parse(*s2_opt)["result"];
        EXPECT_TRUE(s2["ok"].get<bool>());
        EXPECT_EQ(s2["status"], "applied");
        EXPECT_TRUE(s2["changed"].get<bool>());
        const std::string applied_txt = s2["newText"].get<std::string>();
        EXPECT_NE(applied_txt.find("@use(\"models/tiny_mlp.safetensors\")\nfn arch("), std::string::npos);

        // Passing applied_txt back into `oom/syncUse` -> status == "in_sync"!
        auto s3_opt = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 204}, {"method", "oom/syncUse"},
            {"params", {{"textDocument", {{"uri", "vfs:///conflict.oom"}}}, {"text", applied_txt}, {"applyConflict", false}}}
        }).dump(), notifs);
        ASSERT_TRUE(s3_opt.has_value());
        json s3 = json::parse(*s3_opt)["result"];
        EXPECT_TRUE(s3["ok"].get<bool>());
        EXPECT_EQ(s3["status"], "in_sync");
        EXPECT_FALSE(s3["changed"].get<bool>());
    }

    // With apply_use=true -> resolves conflict, rewrites file on disk preserving `@use`, and compiles!
    {
        llmoo::ModelIR ir;
        std::string cerr;
        ASSERT_TRUE(compile_oom_file_to_ir_ex(tmp_oom.string(), mcfg, {}, ir, /*apply_use=*/true, &cerr)) << cerr;
        EXPECT_FALSE(ir.ops.empty());
        const std::string updated = read_text_file(tmp_oom);
        EXPECT_NE(updated.find("@use(\"" + tmp_model.string() + "\")\nfn arch("), std::string::npos) << updated;
        EXPECT_NE(updated.find("cfg.int(\"in_dim\", 16)"), std::string::npos) << updated;

        // Second compile without apply_use now succeeds cleanly (`InSync`)!
        llmoo::ModelIR ir2;
        ASSERT_TRUE(compile_oom_file_to_ir_ex(tmp_oom.string(), mcfg, {}, ir2, /*apply_use=*/false, &cerr)) << cerr;
    }
    fs::remove_all(tmp_dir);
}

// ============================================================================
// 12. Real Bundled Checkpoints: Delete fn arch + Regenerate from @use ->
//     Exact Match, 0 fn forward Errors, & Multimodal End-to-End Execution
// ============================================================================

TEST(OomLspAndUseTest, RealBundledCheckpointsRegenerateArchCleanlyAndMultimodalExecutes) {
    using namespace llmoo::oom;

    struct RealArchCase {
        const char* oom_rel;
        const char* ckpt_rel;
    };
    const RealArchCase cases[] = {
        {"arch/llama2c.oom",   "web/assets/llama2c/stories260K.bin"},
        {"arch/whisper.oom",   "web/assets/levels/tiny_whisper.safetensors"},
        {"arch/codec_tts.oom", "web/assets/levels/tiny_codec_tts.safetensors"},
        {"arch/image_gen.oom", "web/assets/levels/tiny_dit_art.safetensors"},
    };

    for (const auto& c : cases) {
        const fs::path oom_path  = fs::path(source_root()) / c.oom_rel;
        const fs::path ckpt_path = fs::path(source_root()) / c.ckpt_rel;
        ASSERT_TRUE(fs::is_regular_file(oom_path)) << oom_path;
        ASSERT_TRUE(fs::is_regular_file(ckpt_path)) << ckpt_path;

        const std::string orig = read_text_file(oom_path);

        // 1) Original file must be strictly `InSync` against the real bundled checkpoint
        auto orig_sync = sync_oom_use_directive(orig, false, oom_path.parent_path().string());
        EXPECT_EQ(orig_sync.status, OomUseSyncStatus::InSync)
            << c.oom_rel << " out of sync:\n" << orig_sync.unified_diff << "\n" << orig_sync.error_message;

        // 2) Delete `fn arch { ... }` completely, keep `@use(...)` and `fn forward`, and regenerate!
        const size_t a_pos = orig.find("fn arch");
        const size_t f_pos = orig.find("fn forward");
        ASSERT_NE(a_pos, std::string::npos);
        ASSERT_NE(f_pos, std::string::npos);
        const std::string stripped = orig.substr(0, a_pos) + "\n" + orig.substr(f_pos);

        auto regen = sync_oom_use_directive(stripped, false, oom_path.parent_path().string());
        ASSERT_EQ(regen.status, OomUseSyncStatus::Inserted) << c.oom_rel << ": " << regen.error_message;
        EXPECT_TRUE(regen.ok);
        EXPECT_TRUE(regen.changed);
        EXPECT_NE(regen.new_source.find("@use(\""), std::string::npos);
        EXPECT_NE(regen.new_source.find("// The following code is generated from @use; please do not modify."), std::string::npos);

        // Regenerated file must have 0 errors and 0 warnings in OomLspSession
        OomLspSession sess;
        auto res = sess.analyze_document("file://" + oom_path.string(), regen.new_source);
        EXPECT_TRUE(res.ok) << c.oom_rel << " regen failed:\n" << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << c.oom_rel << " regen diags:\n" << res.formatted_diagnostics;

        // And regenerated file must now be strictly `InSync` AND compile cleanly to ModelIR!
        auto verify_sync = sync_oom_use_directive(regen.new_source, false, oom_path.parent_path().string());
        EXPECT_EQ(verify_sync.status, OomUseSyncStatus::InSync) << c.oom_rel;

        llmoo::io::ParsedModel meta;
        std::string ierr;
        ASSERT_TRUE(llmoo::io::inspect_model_metadata_file(ckpt_path.string(), meta, &ierr)) << ierr;
        llmoo::ModelIR ir;
        std::string cerr;
        OomCompileOptions copts;
        copts.base_dir = oom_path.parent_path().string();
        ASSERT_TRUE(compile_oom_to_ir_ex(regen.new_source, meta.cfg, meta.weight_shapes, ir, copts, &cerr))
            << c.oom_rel << " compile failed: " << cerr;
        EXPECT_FALSE(ir.ops.empty());
    }

    // End-to-end multimodal execution on converted @use arch/*.oom files (whisper, embedding, codec_tts, image_gen)
    {
        llmoo::ModelConfig wcfg;
        wcfg.arch = "whisper";
        wcfg.set("n_mels", 16); wcfg.set("n_embd", 32); wcfg.set("n_ff", 64);
        wcfg.set("n_layer", 1); wcfg.set("n_head", 4); wcfg.set("head_dim", 8); wcfg.set("n_vocab", 24);
        llmoo::Model wm;
        ASSERT_TRUE(wm.init_empty(wcfg, 101));
        std::vector<float> mel(8 * 16, 0.2f), wout;
        ASSERT_TRUE(wm.forward_batch(mel, 8, wout));
        ASSERT_FALSE(wout.empty());
        for (float v : wout) ASSERT_TRUE(std::isfinite(v));
    }
    {
        llmoo::ModelConfig ecfg;
        ecfg.arch = "embedding";
        ecfg.set("n_embd", 32); ecfg.set("n_ff", 64); ecfg.set("n_layer", 1);
        ecfg.set("n_head", 4); ecfg.set("head_dim", 8); ecfg.set("n_vocab", 64); ecfg.set("n_ctx", 32);
        llmoo::Model em;
        ASSERT_TRUE(em.init_empty(ecfg, 102));
        std::vector<float> emb;
        ASSERT_TRUE(em.forward_tokens({3, 7, 11, 15}, 0, emb));
        ASSERT_EQ(emb.size(), 32u);
        double n2 = 0.0;
        for (float v : emb) n2 += static_cast<double>(v) * v;
        EXPECT_NEAR(std::sqrt(n2), 1.0, 1e-3);
    }
    {
        llmoo::ModelConfig ccfg;
        ccfg.arch = "codec_tts";
        ccfg.set("n_embd", 32); ccfg.set("n_ff", 64); ccfg.set("n_layer", 1);
        ccfg.set("n_head", 4); ccfg.set("head_dim", 8); ccfg.set("n_mels", 16);
        ccfg.set("n_vocab", 64); ccfg.set("n_ctx", 32);
        llmoo::Model cm;
        ASSERT_TRUE(cm.init_empty(ccfg, 103));
        std::vector<float> mout;
        ASSERT_TRUE(cm.forward_tokens({1, 2, 3, 4}, 0, mout));
        ASSERT_FALSE(mout.empty());
        for (float v : mout) ASSERT_TRUE(std::isfinite(v));
    }
    {
        llmoo::ModelConfig dcfg;
        dcfg.arch = "image_gen";
        dcfg.set("input_dim", 16); dcfg.set("n_embd", 32); dcfg.set("n_ff", 64);
        dcfg.set("n_layer", 1); dcfg.set("n_head", 4); dcfg.set("head_dim", 8); dcfg.set("patch_dim", 48);
        llmoo::Model dm;
        ASSERT_TRUE(dm.init_empty(dcfg, 104));
        std::vector<float> patches(16 * 16, 0.1f), rgb;
        ASSERT_TRUE(dm.forward_batch(patches, 16, rgb));
        ASSERT_EQ(rgb.size(), 16u * 48u);
        for (float v : rgb) {
            ASSERT_TRUE(std::isfinite(v));
            EXPECT_GE(v, 0.0f);
            EXPECT_LE(v, 1.0f);
        }
    }
}

// ============================================================================
// 13. Infix Tensor Math, 27 New Mainstream Ops, and 7 Custom `arch/blocks/*.oom`
// ============================================================================

TEST(OomLspAndUseTest, InfixTensorMathNewMainstreamOpsAndCustomBlocks) {
    using namespace llmoo::oom;

    // 13a. All 7 new custom blocks exist and typecheck with 0 errors and 0 warnings
    const char* new_blocks[] = {
        "arch/blocks/rmsnorm_block.oom",
        "arch/blocks/layernorm_block.oom",
        "arch/blocks/swiglu_act.oom",
        "arch/blocks/dyt_norm.oom",
        "arch/blocks/adaln_zero.oom",
        "arch/blocks/sdpa_attention.oom",
        "arch/blocks/convnext_block.oom",
    };
    for (const char* rel : new_blocks) {
        const fs::path p = fs::path(source_root()) / rel;
        ASSERT_TRUE(fs::is_regular_file(p)) << "Missing custom block: " << p;
        const std::string src = read_text_file(p);
        OomLspSession sess;
        auto res = sess.analyze_document("file://" + p.string(), src);
        EXPECT_TRUE(res.ok) << rel << " failed:\n" << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << rel << " warnings:\n" << res.formatted_diagnostics;
    }

    // 13b. Infix tensor arithmetic (+, -, *, /, unary -) with broadcasts + all 27 new mainstream ops
    const std::string ops_showcase = R"oom(
@arch("ops_showcase")

fn arch(cfg: Config) -> Arch {
    let d  = cfg.int("d", 64);
    let d2 = cfg.int("d2", 128);
    weight w1("w1.weight"): f32[d, d];
    weight b1("b1.bias"):   f32[d];
    weight gn_w("gn.weight"): f32[d];
    weight gn_b("gn.bias"):   f32[d];
    weight c2_w("c2.weight"): f32[d, 3, 3, d];
    weight c2_b("c2.bias"):   f32[d];
}

fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, _, a.d] {
    let mean = x >> reduce_mean(axis=-1, keepdim=true);
    let sumv = x >> reduce_sum(axis=-1, keepdim=true);
    let maxv = x >> reduce_max(axis=-1, keepdim=true);
    let var  = ((x - mean) >> sqr() >> reduce_mean(axis=-1, keepdim=true) + 1e-5) >> rsqrt();
    let norm = ((x - mean) * var) * a.b1 + 0.5;
    let elem = ((-norm) >> tanh() >> exp() >> log() >> sqrt() >> abs() >> neg() >> cos() >> sin()
                        >> clamp(-4.0, 4.0) >> softplus() >> add_scalar(1.0)) / 2.0;
    let pair = elem >> sub(x) >> div(sumv + 1.0) >> maximum(maxv) >> minimum(x);
    let scores = (pair >> matmul(x, transpose_b=true) * 0.125) >> softmax(axis=-1);
    let attn = scores >> matmul(x);
    let gated = attn >> where_cond(attn, pair);
    let dbl = gated >> concat(x, axis=-1) >> reshape(a.d2) >> slice(0, a.d);
    let rep = dbl >> repeat(2, axis=-1) >> slice(0, a.d);
    let vis = rep >> rope_2d(n_head=4, head_dim=16)
                  >> conv2d(a.c2_w, a.c2_b, stride=1, padding=1, kernel_h=3, kernel_w=3)
                  >> groupnorm(a.gn_w, a.gn_b, groups=4)
                  >> avg_pool2d(kernel=2, stride=2)
                  >> max_pool2d(kernel=2, stride=2)
                  >> upsample2d(scale=2);
    return vis >> linear(a.w1, a.b1);
}
)oom";
    {
        OomLspSession sess;
        auto res = sess.analyze_document("vfs:///ops_showcase.oom", ops_showcase);
        EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

        // Verify pipeline `>> ` completion includes the new mainstream ops
        const std::string comp_doc =
            "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 16); }\n"
            "fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {\n"
            "    return x >> \n"
            "}\n";
        std::vector<std::string> notifs;
        (void)sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", "vfs:///comp_ops.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", comp_doc}}}}}
        }).dump(), notifs);
        auto copt = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 301}, {"method", "textDocument/completion"},
            {"params", {{"textDocument", {{"uri", "vfs:///comp_ops.oom"}}}, {"position", {{"line", 2}, {"character", 16}}}}}
        }).dump(), notifs);
        ASSERT_TRUE(copt.has_value());
        json items = json::parse(*copt)["result"];
        std::set<std::string> labels;
        for (const auto& it : items) labels.insert(it["label"].get<std::string>());
        for (const char* op_name : {"tanh", "rsqrt", "sqr", "reduce_mean", "softmax", "matmul", "conv2d", "groupnorm", "where_cond", "rope_2d"}) {
            EXPECT_TRUE(labels.count(op_name) > 0) << "Missing pipeline completion for op: " << op_name;
        }
    }

    // 13c. Incompatible infix tensor broadcast emits E032
    const std::string bad_bcast =
        "fn arch(cfg: Config) -> Arch { let d1 = cfg.int(\"d1\", 16); let d2 = cfg.int(\"d2\", 32); weight w(\"w.weight\"): f32[d1, d2]; }\n"
        "fn forward(a: Arch, x: f32[B, L, a.d1]) -> f32[B, L, a.d1] {\n"
        "    let y = x >> linear(a.w);\n"
        "    return x + y;\n"
        "}\n";
    {
        OomLspSession sess;
        auto res = sess.analyze_document("vfs:///bad_bcast.oom", bad_bcast);
        EXPECT_FALSE(res.ok);
        bool has_e032 = false;
        for (const auto& d : res.diagnostics) {
            if (d.code == "E032") has_e032 = true;
        }
        EXPECT_TRUE(has_e032) << res.formatted_diagnostics;
    }
}

// ============================================================================
// 14. Hash `#` Comments, `#!llmoo` / `#!/usr/bin/env llmoo` Shebang,
//     Idempotent Formatting & `@use` Sync Preserving Line-1 Shebang
// ============================================================================

TEST(OomLspAndUseTest, HashCommentsAndShebangLexParseFormatAndUseSyncPreserveLineZero) {
    using namespace llmoo::oom;

    // 14a. `#!llmoo` and `#!/usr/bin/env llmoo` + `#` inline & standalone comments + `#` inside strings
    const std::string messy_hash =
        "\n\n"
        "#!/usr/bin/env llmoo\n"
        "# Top-level hash comment\n"
        "@arch(\"hash_demo\")\n"
        "fn arch(cfg:Config)->Arch{\n"
        "  # hash comment inside arch\n"
        "  let d=cfg.int(\"d\",16); # inline hash comment\n"
        "  weight w(\"layer#0.weight\"):f32[d,d]; # '#' inside string stays literal!\n"
        "}\n"
        "fn forward(a:Arch,x:f32[B,a.d])->f32[B,a.d]{\n"
        "  # forward pass\n"
        "  return x>>linear(a.w); # output\n"
        "}\n";

    OomModule mod;
    std::vector<Diagnostic> pdiags;
    ASSERT_TRUE(parse_oom(messy_hash, mod, pdiags)) << format_oom_diagnostics_human(messy_hash, pdiags);
    EXPECT_TRUE(pdiags.empty());

    OomLspSession sess;
    const std::string formatted = format_via_lsp(sess, "vfs:///hash_demo.oom", messy_hash);

    // Line 0 col 0 MUST be `#!/usr/bin/env llmoo` with zero blank lines above it, followed by 1 blank line!
    EXPECT_EQ(formatted.rfind("#!/usr/bin/env llmoo\n\n", 0), 0u) << formatted;
    EXPECT_NE(formatted.find("# Top-level hash comment\n"), std::string::npos) << formatted;
    EXPECT_NE(formatted.find("    # hash comment inside arch\n"), std::string::npos) << formatted;
    EXPECT_NE(formatted.find("weight w(\"layer#0.weight\"): f32[d, d]; # '#' inside string stays literal!"),
              std::string::npos) << formatted;

    // Strict idempotency
    EXPECT_EQ(format_via_lsp(sess, "vfs:///hash_demo.oom", formatted), formatted);

    // Zero errors and zero warnings
    auto res = sess.analyze_document("vfs:///hash_demo.oom", formatted);
    EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
    EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

    // Verify `#!llmoo` short shebang also parses & formats cleanly at line 0 col 0
    const std::string short_shebang =
        "#!llmoo\n"
        "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 8); weight w(\"w\"): f32[d, d]; }\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> linear(a.w); }\n";
    const std::string short_fmt = format_via_lsp(sess, "vfs:///short_sb.oom", short_shebang);
    EXPECT_EQ(short_fmt.rfind("#!llmoo\n\n", 0), 0u) << short_fmt;
    EXPECT_EQ(format_via_lsp(sess, "vfs:///short_sb.oom", short_fmt), short_fmt);

    // 14b. `@use` sync MUST preserve line-1 `#!` shebang at byte 0 even when synthesizing `@arch(...)`!
    const fs::path stories_path = fs::path(source_root()) / "web" / "assets" / "llama2c" / "stories260K.bin";
    ASSERT_TRUE(fs::is_regular_file(stories_path));
    const std::string shebang_use_src =
        "#!/usr/bin/env llmoo\n\n"
        "@use(\"web/assets/llama2c/stories260K.bin\")\n\n"
        "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {\n"
        "    return tokens >> embedding(a.token_embd) >> rmsnorm(a.output_norm) >> linear(a.output);\n"
        "}\n";
    auto sr = sync_oom_use_directive(shebang_use_src, /*apply_conflict=*/true, source_root());
    ASSERT_EQ(sr.status, OomUseSyncStatus::Inserted) << sr.error_message;
    EXPECT_EQ(sr.new_source.rfind("#!/usr/bin/env llmoo\n\n@arch(\"llama2c\")\n\n@use(", 0), 0u) << sr.new_source;
    const std::string synced_fmt = format_via_lsp(sess, "vfs:///sb_use.oom", sr.new_source);
    EXPECT_EQ(synced_fmt.rfind("#!/usr/bin/env llmoo\n\n@arch(\"llama2c\")", 0), 0u) << synced_fmt;
    EXPECT_EQ(format_via_lsp(sess, "vfs:///sb_use.oom", synced_fmt), synced_fmt);
}

// ============================================================================
// 15. `$LLMOO_ARCH` Import Resolution & `resolve_oom_script_use_model_path`
// ============================================================================

namespace {

struct ScopedEnvVar {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(std::string n, const std::string& val) : name(std::move(n)) {
        if (const char* old = std::getenv(name.c_str())) {
            had_prev = true;
            prev_val = old;
        }
#ifdef _WIN32
        _putenv_s(name.c_str(), val.c_str());
#else
        setenv(name.c_str(), val.c_str(), 1);
#endif
    }
    ~ScopedEnvVar() {
#ifdef _WIN32
        if (had_prev) _putenv_s(name.c_str(), prev_val.c_str());
        else _putenv_s(name.c_str(), "");
#else
        if (had_prev) setenv(name.c_str(), prev_val.c_str(), 1);
        else unsetenv(name.c_str());
#endif
    }
};

} // namespace

TEST(OomLspAndUseTest, LlmooArchEnvImportResolutionAndResolveScriptUseModelPath) {
    using namespace llmoo::oom;

    // Create an external temp directory completely outside the repository!
    const fs::path ext_root   = fs::temp_directory_path() / "llmoo_ext_arch_env_test";
    const fs::path ext_arch   = ext_root / "custom_arch_dir";
    const fs::path ext_blocks = ext_arch / "blocks";
    const fs::path ext_other  = ext_root / "secondary_arch";
    const fs::path user_dir   = ext_root / "user_project";
    fs::remove_all(ext_root);
    fs::create_directories(ext_blocks);
    fs::create_directories(ext_other);
    fs::create_directories(user_dir);

    const fs::path ext_swiglu = ext_blocks / "ext_swiglu_ffn.oom";
    {
        std::ofstream ofs(ext_swiglu);
        ofs << "fn arch(cfg: Config) -> Arch {\n"
            << "    let n_embd = cfg.int(\"n_embd\", 32);\n"
            << "    let n_ff   = cfg.int(\"n_ff\", 64);\n"
            << "    weight ffn_norm(\"ffn_norm.weight\"): f32[n_embd] init(ones);\n"
            << "    weight ffn_gate(\"ffn_gate.weight\"): f32[n_embd, n_ff] init(he_normal);\n"
            << "    weight ffn_up(\"ffn_up.weight\"):     f32[n_embd, n_ff] init(he_normal);\n"
            << "    weight ffn_down(\"ffn_down.weight\"): f32[n_ff, n_embd] init(xavier_uniform);\n"
            << "}\n"
            << "fn forward(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {\n"
            << "    let h = x >> rmsnorm(a.ffn_norm);\n"
            << "    return (h >> linear(a.ffn_up)) >> swiglu(h >> linear(a.ffn_gate)) >> linear(a.ffn_down) >> add(x);\n"
            << "}\n";
    }

    // Set colon-separated $LLMOO_ARCH pointing to external dirs
    {
        ScopedEnvVar env_arch("LLMOO_ARCH", ext_other.string() + ":" + ext_arch.string());

        auto dirs = get_llmoo_arch_dirs();
        ASSERT_EQ(dirs.size(), 2u);
        EXPECT_EQ(dirs[0], ext_other.lexically_normal().string());
        EXPECT_EQ(dirs[1], ext_arch.lexically_normal().string());

        // Test BOTH `import "blocks/ext_swiglu_ffn.oom"` AND `import "arch/blocks/ext_swiglu_ffn.oom"`!
        for (const std::string& imp_path : {"blocks/ext_swiglu_ffn.oom", "arch/blocks/ext_swiglu_ffn.oom"}) {
            const std::string script =
                "#!/usr/bin/env llmoo\n\n"
                "@arch(\"ext_env_test\")\n\n"
                "import \"" + imp_path + "\" as ext_ffn\n\n"
                "fn arch(cfg: Config) -> Arch {\n"
                "    let n_embd = cfg.int(\"n_embd\", 32);\n"
                "    let n_ff   = cfg.int(\"n_ff\", 64);\n"
                "    block ext_ffn;\n"
                "}\n\n"
                "fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, a.n_embd] {\n"
                "    return x >> a.ext_ffn();\n"
                "}\n";

            // 1) Compiler resolves & compiles cleanly from user_dir
            llmoo::ModelIR ir;
            std::string cerr;
            ASSERT_TRUE(compile_oom_to_ir(script, {}, {}, ir, &cerr, user_dir.string()))
                << "Import failed for '" << imp_path << "': " << cerr;
            EXPECT_FALSE(ir.ops.empty());

            // 2) LSP analyzes with 0 diagnostics & textDocument/definition jumps to ext_swiglu_ffn.oom!
            OomLspSession sess;
            const std::string doc_uri = "file://" + (user_dir / "main.oom").string();
            std::vector<std::string> notifs;
            (void)sess.handle_message(json({
                {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
                {"params", {{"textDocument", {{"uri", doc_uri}, {"languageId", "oom"}, {"version", 1}, {"text", script}}}}},
            }).dump(), notifs);
            ASSERT_EQ(notifs.size(), 1u);
            EXPECT_TRUE(json::parse(notifs[0])["params"]["diagnostics"].empty()) << notifs[0];

            // Line 4 is `import "..." as ext_ffn`, col 10 is inside the string literal
            auto def_opt = sess.handle_message(json({
                {"jsonrpc", "2.0"}, {"id", 501}, {"method", "textDocument/definition"},
                {"params", {{"textDocument", {{"uri", doc_uri}}}, {"position", {{"line", 4}, {"character", 10}}}}},
            }).dump(), notifs);
            ASSERT_TRUE(def_opt.has_value());
            json def_res = json::parse(*def_opt)["result"];
            ASSERT_FALSE(def_res.is_null()) << "No definition for " << imp_path;
            EXPECT_NE(def_res["uri"].get<std::string>().find("ext_swiglu_ffn.oom"), std::string::npos) << def_res.dump();
        }

        // 3) LSP `import "blocks/` path completion discovers `ext_swiglu_ffn.oom` from `$LLMOO_ARCH`!
        OomLspSession comp_sess;
        const std::string comp_uri = "file://" + (user_dir / "draft.oom").string();
        const std::string comp_doc = "import \"blocks/\n";
        std::vector<std::string> notifs;
        (void)comp_sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", comp_uri}, {"languageId", "oom"}, {"version", 1}, {"text", comp_doc}}}}},
        }).dump(), notifs);
        auto comp_opt = comp_sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 502}, {"method", "textDocument/completion"},
            {"params", {{"textDocument", {{"uri", comp_uri}}}, {"position", {{"line", 0}, {"character", 15}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(comp_opt.has_value());
        json items = json::parse(*comp_opt)["result"];
        bool found_ext = false;
        for (const auto& it : items) {
            if (it["label"] == "ext_swiglu_ffn.oom") found_ext = true;
        }
        EXPECT_TRUE(found_ext) << items.dump(2);
    }

    // 4) `resolve_oom_script_use_model_path(...)` on `arch/llama2c.oom` resolves to `stories260K.bin`!
    const fs::path llama2c_oom = fs::path(source_root()) / "arch" / "llama2c.oom";
    ASSERT_TRUE(fs::is_regular_file(llama2c_oom));
    const std::string resolved_stories = resolve_oom_script_use_model_path(llama2c_oom.string());
    EXPECT_FALSE(resolved_stories.empty());
    EXPECT_NE(resolved_stories.find("stories260K.bin"), std::string::npos) << resolved_stories;
    EXPECT_TRUE(fs::is_regular_file(resolved_stories)) << resolved_stories;

    // 5) `resolve_oom_script_use_model_path(...)` also searches `$LLMOO_MODELS`
    const fs::path ext_models = ext_root / "models_pool";
    fs::create_directories(ext_models / "demo");
    const fs::path dummy_model = ext_models / "demo" / "demo_q8.gguf";
    {
        std::ofstream ofs(dummy_model, std::ios::binary);
        ofs << "GGUF";
    }
    {
        ScopedEnvVar env_models("LLMOO_MODELS", ext_models.string());
        const std::string use_src = "@use(\"models/demo/demo_q8.gguf\")\nfn arch(cfg: Config) -> Arch {}\n";
        const std::string found = resolve_oom_script_use_model_path((user_dir / "test.oom").string(), use_src);
        EXPECT_FALSE(found.empty());
        EXPECT_NE(found.find("demo_q8.gguf"), std::string::npos) << found;
    }

    fs::remove_all(ext_root);
}

// ============================================================================
// 16. Phase 3A: Custom MoE Sub-Functions, `topk`, `dispatch_experts`,
//     `@optimize(<sub_fn>)` (`MoeSchedule`), `E058`/`E059`, & LSP Support
// ============================================================================

TEST(OomLspAndUseTest, Phase3AMoeSubFunctionsTopKDispatchExpertsOptimizeAndDiagnostics) {
    using namespace llmoo::oom;

    // 16a. Valid custom MoE helper (`Layer<blk>` AND `Layer` shorthand, `x >> custom_moe(a, b)` AND `x >> custom_moe(b)`),
    //      `topk`, `dispatch_experts` (both prefix and 3-weight forms), and `@optimize(custom_moe)`!
    const std::string valid_moe_src = R"oom(#!/usr/bin/env llmoo

@arch("custom_moe_demo")

fn arch(cfg: Config) -> Arch {
    let n_embd         = cfg.int("n_embd", 64);
    let n_ff           = cfg.int("n_ff", 128);
    let n_layer        = cfg.int("n_layer", 2);
    let n_experts      = cfg.int("n_experts", 8);
    let n_experts_used = cfg.int("n_experts_used", 2);

    weight token_embd("token_embd.weight"):   f32[n_embd, 256];
    weight output_norm("output_norm.weight"): f32[n_embd];

    layer blk[n_layer]("blk.{l}.") {
        weight ffn_norm("ffn_norm.weight"):     f32[n_embd];
        weight router("mlp.gate.weight"):       f32[n_embd, n_experts];
        weight exp_gate("mlp.gate_w.weight"):   f32[n_experts, n_embd, n_ff];
        weight exp_up("mlp.up_w.weight"):       f32[n_experts, n_embd, n_ff];
        weight exp_down("mlp.down_w.weight"):   f32[n_experts, n_ff, n_embd];
        prefix mlp("mlp");
    }
}

fn custom_moe(a: Arch, b: Layer<blk>, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {
    let h = x >> rmsnorm(b.ffn_norm);
    let scores = h >> linear(b.router) >> softmax(axis=-1);
    let (probs, idx) = scores >> topk(k=a.n_experts_used, normalize=true, scale=1.0);
    return h >> dispatch_experts(idx, probs, b.exp_gate, b.exp_up, b.exp_down, act="swiglu") >> add(x);
}

fn prefix_moe(a: Arch, b: Layer, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {
    let scores = x >> linear(b.router) >> sigmoid();
    let (probs, idx) = scores >> topk(k=2, normalize=true, scale=1.0);
    return x >> dispatch_experts(idx, probs, b.mlp, act="swiglu");
}

@optimize(custom_moe)
fn opt_moe(s: MoeSchedule) {
    s.strategy("dropless_grouped_gemm");
    s.tile_align(block_m=64);
    s.fuse_router_topk(true);
    s.fuse_gate_up_act(true);
    s.combine_epilogue("weighted_reduce");
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_embd] {
    let mut x = tokens >> embedding(a.token_embd);
    for l in 0..a.n_layer {
        let b = a.blk[l];
        x = x >> custom_moe(a, b);
        x = x >> prefix_moe(b);
    }
    return x >> rmsnorm(a.output_norm);
}
)oom";

    OomLspSession sess;
    const std::string uri = "vfs:///custom_moe.oom";
    auto res = sess.analyze_document(uri, valid_moe_src);
    EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
    EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

    // Formatting preserves `Layer<blk>`, `@optimize(custom_moe)` pinned directly above `fn opt_moe`, and is idempotent!
    const std::string fmt1 = format_via_lsp(sess, uri, valid_moe_src);
    EXPECT_NE(fmt1.find("fn custom_moe(a: Arch, b: Layer<blk>, x: f32[.., a.n_embd]) -> f32[.., a.n_embd]"),
              std::string::npos) << fmt1;
    EXPECT_NE(fmt1.find("@optimize(custom_moe)\nfn opt_moe(s: MoeSchedule)"), std::string::npos) << fmt1;
    EXPECT_EQ(format_via_lsp(sess, uri, fmt1), fmt1);

    // Go-to-definition from `@optimize(custom_moe)` jumps directly to `fn custom_moe`!
    int opt_line = -1, opt_col = -1, moe_def_line = -1;
    {
        std::istringstream iss(valid_moe_src);
        std::string ln;
        int idx = 0;
        while (std::getline(iss, ln)) {
            if (ln.find("fn custom_moe(") != std::string::npos) moe_def_line = idx;
            if (auto p = ln.find("@optimize(custom_moe)"); p != std::string::npos) {
                opt_line = idx;
                opt_col  = static_cast<int>(p) + 12;
            }
            ++idx;
        }
    }
    ASSERT_GE(moe_def_line, 0);
    ASSERT_GE(opt_line, 0);

    std::vector<std::string> notifs;
    (void)sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", uri}, {"languageId", "oom"}, {"version", 1}, {"text", valid_moe_src}}}}},
    }).dump(), notifs);
    auto def_opt = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 601}, {"method", "textDocument/definition"},
        {"params", {{"textDocument", {{"uri", uri}}}, {"position", {{"line", opt_line}, {"character", opt_col}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(def_opt.has_value());
    json def_j = json::parse(*def_opt)["result"];
    ASSERT_FALSE(def_j.is_null());
    EXPECT_EQ(def_j["range"]["start"]["line"], moe_def_line);

    // LSP `s.` completion inside `fn opt_moe(s: MoeSchedule)` lists all 5 MoeSchedule methods!
    const std::string moe_comp_doc =
        "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 16); }\n"
        "fn my_moe(a: Arch, x: f32[.., a.d]) -> f32[.., a.d] { return x; }\n"
        "@optimize(my_moe)\n"
        "fn opt_moe(s: MoeSchedule) {\n"
        "    s.\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> my_moe(a); }\n";
    (void)sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///moe_comp.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", moe_comp_doc}}}}},
    }).dump(), notifs);
    auto mc_opt = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 602}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///moe_comp.oom"}}}, {"position", {{"line", 4}, {"character", 6}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(mc_opt.has_value());
    json mc_items = json::parse(*mc_opt)["result"];
    assert_no_bad_completion_kinds(mc_items);
    std::set<std::string> moe_methods;
    for (const auto& it : mc_items) moe_methods.insert(it["label"].get<std::string>());
    for (const char* m : {"strategy", "tile_align", "fuse_router_topk", "fuse_gate_up_act", "combine_epilogue"}) {
        EXPECT_TRUE(moe_methods.count(m) > 0) << "Missing MoeSchedule method completion: " << m << "\nResponse: " << *mc_opt;
    }

    // 16b. Helper sub-function zero-cost IR inlining works standalone right now (even without LLMOO_HAS_OPTIMIZE_OPS)!
    const std::string inline_helper_src = R"oom(
@arch("inline_helper_test")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
    layer blk[2]("blk.{l}.") {
        weight norm("norm.weight"): f32[d];
        weight w("w.weight"):       f32[d, d];
    }
}
fn block_step(a: Arch, b: Layer<blk>, x: f32[.., a.d]) -> f32[.., a.d] {
    return x >> rmsnorm(b.norm) >> linear(b.w) >> add(x);
}
fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {
    let mut h = x;
    for l in 0..2 {
        let b = a.blk[l];
        h = h >> block_step(b);
    }
    return h;
}
)oom";
    {
        llmoo::ModelIR ir;
        std::string cerr;
        ASSERT_TRUE(compile_oom_to_ir(inline_helper_src, {}, {}, ir, &cerr)) << cerr;
        bool saw_blk0 = false, saw_blk1 = false;
        for (const auto& op : ir.ops) {
            if (op.weight == "blk.0.w.weight" && op.layer_idx == 0) saw_blk0 = true;
            if (op.weight == "blk.1.w.weight" && op.layer_idx == 1) saw_blk1 = true;
        }
        EXPECT_TRUE(saw_blk0);
        EXPECT_TRUE(saw_blk1);
    }

    // 16c. E058: unknown target function in `@optimize(nonexistent_fn)`
    {
        const std::string bad_e058 =
            "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 16); }\n"
            "@optimize(nonexistent_moe)\n"
            "fn opt_bad(s: MoeSchedule) {\n"
            "    s.tile_align(block_m=64);\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x; }\n";
        auto r = sess.analyze_document("vfs:///bad_e058.oom", bad_e058);
        EXPECT_FALSE(r.ok);
        bool has_e058 = false;
        for (const auto& d : r.diagnostics) {
            if (d.code == "E058") has_e058 = true;
        }
        EXPECT_TRUE(has_e058) << r.formatted_diagnostics;
    }

    // 16d. E059: invalid MoeSchedule method / invalid strategy / negative block_m
    {
        const std::string bad_e059 =
            "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 16); }\n"
            "fn my_moe(a: Arch, x: f32[.., a.d]) -> f32[.., a.d] { return x; }\n"
            "@optimize(my_moe)\n"
            "fn opt_bad(s: MoeSchedule) {\n"
            "    s.strategy(\"invalid_strategy\");\n"
            "    s.tile_align(block_m=-8);\n"
            "    s.unknown_knob(true);\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> my_moe(a); }\n";
        auto r = sess.analyze_document("vfs:///bad_e059.oom", bad_e059);
        EXPECT_FALSE(r.ok);
        int e059_count = 0;
        for (const auto& d : r.diagnostics) {
            if (d.code == "E059") ++e059_count;
        }
        EXPECT_GE(e059_count, 3) << r.formatted_diagnostics;
    }
}

// ============================================================================
// 17. Phase 3B: `@optimize(forward)` (`ServingSchedule`) & Static Cache-Algebra `E060`
// ============================================================================

TEST(OomLspAndUseTest, Phase3BServingScheduleStaticCacheAlgebraE060AndLspSupport) {
    using namespace llmoo::oom;

    // 17a. Valid hybrid ServingSchedule (Append -> page_cache, Ring -> page_ring_cache, Set & Ring -> slot_state_cache)
    const std::string valid_serving_src = R"oom(#!/usr/bin/env llmoo

@arch("hybrid_paged_demo")

fn arch(cfg: Config) -> Arch {
    let n_embd         = cfg.int("n_embd", 32);
    let n_head         = cfg.int("n_head", 4);
    let n_head_kv      = cfg.int("n_head_kv", 2);
    let head_dim       = cfg.int("head_dim", 8);
    let kv_dim         = n_head_kv * head_dim;
    let sliding_window = cfg.int("sliding_window", 128);

    weight token_embd("token_embd.weight"): f32[n_embd, 64];
    weight wq("wq.weight"):                 f32[n_embd, n_embd];
    weight wk("wk.weight"):                 f32[n_embd, kv_dim];
    weight wv("wv.weight"):                 f32[n_embd, kv_dim];
    weight wo("wo.weight"):                 f32[n_embd, n_embd];

    cache k_cache:     Append<f16>[0, kv_dim];
    cache v_cache:     Append<f16>[0, kv_dim];
    cache k_swa_cache: Ring<f16>[sliding_window, kv_dim];
    cache v_swa_cache: Ring<f16>[sliding_window, kv_dim];
    cache ssm_conv:    Ring<f16>[3, n_embd];
    cache ssm_state:   Set<f32>[1, n_embd];
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_embd] {
    let x = tokens >> embedding(a.token_embd);
    let q = x >> linear(a.wq);
    let k = x >> linear(a.wk) >> cache_append(a.k_cache);
    let v = x >> linear(a.wv) >> cache_append(a.v_cache);
    return q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim) >> linear(a.wo);
}

@optimize(forward)
fn opt_serving(s: ServingSchedule, a: Arch) {
    s.ragged_batch(flatten=true, max_total_tokens=8192, explicit_pos_ids=true);
    s.page_cache(a.k_cache, a.v_cache, page_size=16);
    s.page_ring_cache(a.k_swa_cache, a.v_swa_cache, page_size=16, window=a.sliding_window);
    s.slot_state_cache(a.ssm_conv, a.ssm_state, max_concurrent_seqs=256);
    s.attention_kernel(prefill="ragged_flash_varlen", decode="paged_split_kv", radix_prefix_cache=true);
}
)oom";

    OomLspSession sess;
    const std::string uri = "vfs:///hybrid_paged.oom";
    auto res = sess.analyze_document(uri, valid_serving_src);
    EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
    EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

    // Compiles cleanly to ModelIR standalone!
    {
        llmoo::ModelIR ir;
        std::string cerr;
        ASSERT_TRUE(compile_oom_to_ir(valid_serving_src, {}, {}, ir, &cerr)) << cerr;
        EXPECT_FALSE(ir.ops.empty());
    }

    // Formats cleanly and idempotently
    const std::string fmt1 = format_via_lsp(sess, uri, valid_serving_src);
    EXPECT_NE(fmt1.find("@optimize(forward)\nfn opt_serving(s: ServingSchedule, a: Arch)"), std::string::npos) << fmt1;
    EXPECT_EQ(format_via_lsp(sess, uri, fmt1), fmt1);

    // LSP `s.` completion for ServingSchedule returns all 5 serving methods!
    const std::string srv_comp_doc =
        "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 16); cache k: Append<f16>[0, d]; }\n"
        "fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] { return x; }\n"
        "@optimize(forward)\n"
        "fn opt_srv(s: ServingSchedule, a: Arch) {\n"
        "    s.\n"
        "}\n";
    std::vector<std::string> notifs;
    (void)sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///srv_comp.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", srv_comp_doc}}}}},
    }).dump(), notifs);
    auto sc_opt = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 701}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///srv_comp.oom"}}}, {"position", {{"line", 4}, {"character", 6}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(sc_opt.has_value());
    json sc_items = json::parse(*sc_opt)["result"];
    assert_no_bad_completion_kinds(sc_items);
    std::set<std::string> srv_methods;
    for (const auto& it : sc_items) srv_methods.insert(it["label"].get<std::string>());
    for (const char* m : {"ragged_batch", "page_cache", "page_ring_cache", "slot_state_cache", "attention_kernel"}) {
        EXPECT_TRUE(srv_methods.count(m) > 0) << "Missing ServingSchedule method completion: " << m << "\nResponse: " << *sc_opt;
    }

    // 17b. CRITICAL: E060 rejects `s.page_cache(a.ssm_state)` on a `Set` cache with actionable hint!
    {
        const std::string bad_set_page = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 32);
    cache ssm_state: Set<f32>[1, d];
}
fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {
    return x;
}
@optimize(forward)
fn opt_bad_page(s: ServingSchedule, a: Arch) {
    s.page_cache(a.ssm_state, page_size=16);
}
)oom";
        auto r = sess.analyze_document("vfs:///bad_set_page.oom", bad_set_page);
        EXPECT_FALSE(r.ok);
        bool has_e060_with_hint = false;
        for (const auto& d : r.diagnostics) {
            if (d.code == "E060" && d.hint.find("slot_state_cache") != std::string::npos) {
                has_e060_with_hint = true;
            }
        }
        EXPECT_TRUE(has_e060_with_hint) << r.formatted_diagnostics;
    }

    // 17c. E060 also rejects `s.page_cache(a.k_swa_cache)` (Ring in page_cache) AND `s.page_ring_cache(a.k_cache)` (Append in page_ring_cache)!
    {
        const std::string bad_ring_and_append = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 32);
    cache k_cache:     Append<f16>[0, d];
    cache k_swa_cache: Ring<f16>[64, d];
}
fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {
    return x;
}
@optimize(forward)
fn opt_bad_mix(s: ServingSchedule, a: Arch) {
    s.page_cache(a.k_swa_cache, page_size=16);
    s.page_ring_cache(a.k_cache, page_size=16, window=64);
    s.slot_state_cache(a.k_cache, max_concurrent_seqs=128);
}
)oom";
        auto r = sess.analyze_document("vfs:///bad_mix.oom", bad_ring_and_append);
        EXPECT_FALSE(r.ok);
        int e060_count = 0;
        for (const auto& d : r.diagnostics) {
            if (d.code == "E060") ++e060_count;
        }
        EXPECT_EQ(e060_count, 3) << r.formatted_diagnostics;
    }
}

// ============================================================================
// 18. Arch Parameter & Weight Relational Color Highlights (`oom/archHighlights`)
// ============================================================================

TEST(OomLspAndUseTest, ArchParameterAndWeightRelationalColorHighlights) {
    using namespace llmoo::oom;

    // 18a. MLP: verify distinct Golden-Angle colors, crisp member ranges (no `a.`),
    //      tensor-name triggerRanges, and exact relatedIds for w1, in_dim, hidden1, w2, out_dim!
    const std::string mlp_src =
        "@arch(\"rel_mlp\")\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let in_dim  = cfg.int(\"in_dim\", 784);\n"
        "    let hidden1 = cfg.int(\"hidden1\", 128);\n"
        "    let out_dim = cfg.int(\"out_dim\", 10);\n"
        "    weight w1(\"fc1.weight\"): f32[in_dim, hidden1] init(he_normal);\n"
        "    weight w2(\"fc2.weight\"): f32[hidden1, out_dim] init(xavier_uniform);\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
        "    let h = x >> linear(a.w1) >> relu();\n"
        "    return h >> linear(a.w2);\n"
        "}\n";

    OomLspSession sess;
    const std::string uri = "vfs:///rel_mlp.oom";
    auto res = sess.analyze_document(uri, mlp_src);
    ASSERT_TRUE(res.ok) << res.formatted_diagnostics;
    ASSERT_EQ(res.arch_highlights.size(), 5u);

    std::unordered_map<std::string, ArchHighlightSymbol> by_id;
    std::set<std::string> dark_bgs, bright_bgs;
    for (const auto& s : res.arch_highlights) {
        by_id[s.id] = s;
        EXPECT_EQ(s.dark_bg.size(), 7u);
        EXPECT_EQ(s.dark_bg[0], '#');
        EXPECT_EQ(s.bright_bg.size(), 7u);
        EXPECT_EQ(s.bright_bg[0], '#');
        EXPECT_EQ(s.bright_border.size(), 7u);
        EXPECT_EQ(s.bright_fg, "#ffffff");
        dark_bgs.insert(s.dark_bg);
        bright_bgs.insert(s.bright_bg);
    }
    EXPECT_EQ(dark_bgs.size(), 5u);
    EXPECT_EQ(bright_bgs.size(), 5u);

    auto rel_set = [&](const std::string& id) {
        EXPECT_TRUE(by_id.count(id) > 0) << "Missing symbol: " << id;
        const auto& v = by_id.at(id).related_ids;
        return std::set<std::string>(v.begin(), v.end());
    };

    EXPECT_EQ(rel_set("w1"),      (std::set<std::string>{"w1", "in_dim", "hidden1"}));
    EXPECT_EQ(rel_set("in_dim"),  (std::set<std::string>{"in_dim", "w1", "hidden1"}));
    EXPECT_EQ(rel_set("hidden1"), (std::set<std::string>{"hidden1", "w1", "in_dim", "w2", "out_dim"}));
    EXPECT_EQ(rel_set("w2"),      (std::set<std::string>{"w2", "hidden1", "out_dim"}));
    EXPECT_EQ(rel_set("out_dim"), (std::set<std::string>{"out_dim", "w2", "hidden1"}));

    // Verify member access `a.w1` is trimmed strictly to `w1` (length 2, NOT `a.w1` length 4)
    auto lines_of = [](const std::string& s) {
        std::vector<std::string> out;
        std::istringstream iss(s);
        std::string ln;
        while (std::getline(iss, ln)) out.push_back(ln);
        return out;
    };
    const auto mlp_lines = lines_of(mlp_src);
    auto slice_span = [&](const SourceSpan& sp) -> std::string {
        if (sp.line != sp.end_line || sp.line < 0 || static_cast<size_t>(sp.line) >= mlp_lines.size()) return "";
        const auto& ln = mlp_lines[static_cast<size_t>(sp.line)];
        if (sp.col < 0 || sp.end_col > static_cast<int>(ln.size()) || sp.end_col <= sp.col) return "";
        return ln.substr(static_cast<size_t>(sp.col), static_cast<size_t>(sp.end_col - sp.col));
    };

    ASSERT_EQ(by_id["w1"].ranges.size(), 2u); // `weight w1` + `a.w1`
    for (const auto& sp : by_id["w1"].ranges) {
        EXPECT_EQ(slice_span(sp), "w1");
    }
    // `w1` triggerRanges must ALSO include `"fc1.weight"`!
    bool w1_has_tensor_str_trigger = false;
    for (const auto& sp : by_id["w1"].trigger_ranges) {
        if (slice_span(sp) == "\"fc1.weight\"") w1_has_tensor_str_trigger = true;
    }
    EXPECT_TRUE(w1_has_tensor_str_trigger);

    ASSERT_EQ(by_id["in_dim"].ranges.size(), 3u); // `let in_dim` + `f32[in_dim, ...]` + `a.in_dim`
    for (const auto& sp : by_id["in_dim"].ranges) {
        EXPECT_EQ(slice_span(sp), "in_dim");
    }
    ASSERT_EQ(by_id["hidden1"].ranges.size(), 3u); // `let hidden1` + `w1` + `w2`
    for (const auto& sp : by_id["hidden1"].ranges) {
        EXPECT_EQ(slice_span(sp), "hidden1");
    }

    // Verify `oom/archHighlights` JSON-RPC endpoint returns the exact same schema & deterministic colors
    std::vector<std::string> notifs;
    auto rpc_opt = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 801}, {"method", "oom/archHighlights"},
        {"params", {{"textDocument", {{"uri", uri}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(rpc_opt.has_value());
    json rpc_res = json::parse(*rpc_opt)["result"];
    ASSERT_TRUE(rpc_res.contains("symbols") && rpc_res["symbols"].is_array());
    ASSERT_EQ(rpc_res["symbols"].size(), 5u);
    json rpc_hidden1;
    for (const auto& item : rpc_res["symbols"]) {
        if (item["id"] == "hidden1") rpc_hidden1 = item;
    }
    ASSERT_FALSE(rpc_hidden1.is_null());
    EXPECT_EQ(rpc_hidden1["kind"], "param");
    EXPECT_EQ(rpc_hidden1["darkBg"], by_id["hidden1"].dark_bg);
    EXPECT_EQ(rpc_hidden1["brightBg"], by_id["hidden1"].bright_bg);
    EXPECT_EQ(rpc_hidden1["brightBorder"], by_id["hidden1"].bright_border);
    EXPECT_EQ(rpc_hidden1["brightFg"], "#ffffff");
    std::set<std::string> rpc_h1_rel;
    for (const auto& r : rpc_hidden1["relatedIds"]) rpc_h1_rel.insert(r.get<std::string>());
    EXPECT_EQ(rpc_h1_rel, (std::set<std::string>{"hidden1", "w1", "in_dim", "w2", "out_dim"}));
    EXPECT_EQ(rpc_hidden1["ranges"].size(), 3u);

    // 18b. Transitive derived dim `q_dim = n_head * head_dim`, `kv_dim = n_head_kv * head_dim`,
    //      fallback(token_embd), cache + @optimize(forward) `s.page_cache(a.k_cache)`, layer `blk[n_layer]`,
    //      and unprefixed dim ident in tensor type annotation!
    const std::string qwen_mini_src = R"oom(@arch("rel_qwen")
fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 64);
    let n_layer   = cfg.int("n_layer", 2);
    let n_head    = cfg.int("n_head", 4);
    let n_head_kv = cfg.int("n_head_kv", 2);
    let head_dim  = cfg.int("head_dim", 16);
    let q_dim     = n_head * head_dim;
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 128);

    weight token_embd("token_embd.weight"): f32[n_embd, n_vocab];
    weight output("output.weight"):         f32[n_embd, n_vocab] fallback(token_embd);
    cache k_cache: Append<f16>[0, kv_dim];
    cache v_cache: Append<f16>[0, kv_dim];

    layer blk[n_layer]("blk.{l}.") {
        weight attn_q("attn_q.weight"): f32[n_embd, q_dim];
        weight attn_k("attn_k.weight"): f32[n_embd, kv_dim];
        weight attn_v("attn_v.weight"): f32[n_embd, kv_dim];
        weight attn_o("attn_o.weight"): f32[q_dim, n_embd];
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x: f32[B, L, n_embd] = tokens >> embedding(a.token_embd);
    for l in 0..a.n_layer {
        let b = a.blk[l];
        let q = x >> linear(b.attn_q);
        let k = x >> linear(b.attn_k) >> cache_append(a.k_cache);
        let v = x >> linear(b.attn_v) >> cache_append(a.v_cache);
        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_o)
              >> add(x);
    }
    return x >> linear(a.output);
}

@optimize(forward)
fn opt_srv(s: ServingSchedule, a: Arch) {
    s.page_cache(a.k_cache, a.v_cache, page_size=16);
}
)oom";

    auto qrpc_opt = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 802}, {"method", "oom/archHighlights"},
        {"params", {{"textDocument", {{"uri", "vfs:///rel_qwen.oom"}}}, {"text", qwen_mini_src}}},
    }).dump(), notifs);
    ASSERT_TRUE(qrpc_opt.has_value());
    json qsyms = json::parse(*qrpc_opt)["result"]["symbols"];
    ASSERT_EQ(qsyms.size(), 17u); // 8 params + 2 top weights + 2 caches + 1 layer + 4 layer weights

    std::unordered_map<std::string, json> qmap;
    std::set<std::string> qdarks, qbrights;
    for (const auto& s : qsyms) {
        qmap[s["id"].get<std::string>()] = s;
        qdarks.insert(s["darkBg"].get<std::string>());
        qbrights.insert(s["brightBg"].get<std::string>());
    }
    EXPECT_EQ(qdarks.size(), 17u);
    EXPECT_EQ(qbrights.size(), 17u);

    auto qrel = [&](const std::string& id) {
        EXPECT_TRUE(qmap.count(id) > 0) << "Missing symbol: " << id;
        std::set<std::string> out;
        for (const auto& r : qmap.at(id)["relatedIds"]) out.insert(r.get<std::string>());
        return out;
    };

    // Weight `blk.attn_q: f32[n_embd, q_dim]` pulls transitive `let` ancestors `{n_head, head_dim}`!
    EXPECT_EQ(qrel("blk.attn_q"), (std::set<std::string>{"blk.attn_q", "n_embd", "q_dim", "n_head", "head_dim"}));
    // `output` with `fallback(token_embd)` pulls `{output, n_embd, n_vocab, token_embd}`!
    EXPECT_EQ(qrel("output"),     (std::set<std::string>{"output", "n_embd", "n_vocab", "token_embd"}));
    // `k_cache: Append<f16>[0, kv_dim]` pulls `{k_cache, kv_dim, n_head_kv, head_dim}`!
    EXPECT_EQ(qrel("k_cache"),    (std::set<std::string>{"k_cache", "kv_dim", "n_head_kv", "head_dim"}));
    // `blk[n_layer]` pulls `{blk, n_layer}` and `n_layer` pulls `{n_layer, blk}`!
    EXPECT_EQ(qrel("blk"),        (std::set<std::string>{"blk", "n_layer"}));
    EXPECT_EQ(qrel("n_layer"),    (std::set<std::string>{"n_layer", "blk"}));
    // `n_head` -> descendant `q_dim` -> weights `blk.attn_q` & `blk.attn_o` -> their dims `{n_embd, head_dim}`!
    EXPECT_EQ(qrel("n_head"),     (std::set<std::string>{"n_head", "q_dim", "blk.attn_q", "blk.attn_o", "n_embd", "head_dim"}));
    // `q_dim` -> ancestors `{n_head, head_dim}` -> includes `blk.attn_q`, `blk.attn_o` AND `n_head`, `head_dim`, `n_embd`!
    EXPECT_TRUE(qrel("q_dim").count("n_head") > 0);
    EXPECT_TRUE(qrel("q_dim").count("head_dim") > 0);
    EXPECT_TRUE(qrel("q_dim").count("blk.attn_q") > 0);
    EXPECT_TRUE(qrel("q_dim").count("blk.attn_o") > 0);
    EXPECT_TRUE(qrel("q_dim").count("n_embd") > 0);

    // `k_cache` has 3 ranges: decl + `cache_append(a.k_cache)` + `s.page_cache(a.k_cache, ...)`!
    EXPECT_EQ(qmap["k_cache"]["ranges"].size(), 3u);
    // `n_layer` has 3 ranges: decl + `layer blk[n_layer]` + `for l in 0..a.n_layer`!
    EXPECT_EQ(qmap["n_layer"]["ranges"].size(), 3u);
    // `n_embd` includes the unprefixed `let mut x: f32[B, L, n_embd]` occurrence in `fn forward`!
    const auto qlines = lines_of(qwen_mini_src);
    int unprefixed_line = -1;
    for (size_t i = 0; i < qlines.size(); ++i) {
        if (qlines[i].find("let mut x: f32[B, L, n_embd]") != std::string::npos) {
            unprefixed_line = static_cast<int>(i);
            break;
        }
    }
    ASSERT_GE(unprefixed_line, 0);
    bool found_unprefixed_n_embd = false;
    for (const auto& r : qmap["n_embd"]["ranges"]) {
        if (r["start"]["line"].get<int>() == unprefixed_line) found_unprefixed_n_embd = true;
    }
    EXPECT_TRUE(found_unprefixed_n_embd);
}

// ============================================================================
// 19. `fn arch` `block` Syntax: @use Synthesis Folding & Semantic Sync,
//     `oom/archHighlights` on `block`, Completion, Formatter & Hover
// ============================================================================

TEST(OomLspAndUseTest, ArchBlockUseSyncHighlightsCompletionAndFormatting) {
    using namespace llmoo::oom;
    (void)llmoo::ArchRegistry::instance();

    // 19a. `@use` synthesis folds matching `ffn_*` layer weights into `block swiglu_ffn;`
    //      and round-trips with `in_sync == true`! Named/mapped `block` also avoids false E056!
    {
        llmoo::ModelConfig qcfg;
        qcfg.arch = "qwen3";
        qcfg.set("n_embd", 64);
        qcfg.set("n_layer", 2);
        qcfg.set("n_head", 4);
        qcfg.set("n_head_kv", 2);
        qcfg.set("head_dim", 16);
        qcfg.set("n_ff", 128);
        qcfg.set("n_vocab", 32);

        std::vector<llmoo::io::ExportTensorF32> qtensors = {
            {"token_embd.weight",  {64, 32}, std::vector<float>(64 * 32, 0.01f)},
            {"output_norm.weight", {64},     std::vector<float>(64, 1.0f)},
            {"output.weight",      {64, 32}, std::vector<float>(64 * 32, 0.01f)},
        };
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            qtensors.push_back({p + "attn_norm.weight",   {64},      std::vector<float>(64, 1.0f)});
            qtensors.push_back({p + "attn_q.weight",      {64, 64},  std::vector<float>(64 * 64, 0.01f)});
            qtensors.push_back({p + "attn_k.weight",      {64, 32},  std::vector<float>(64 * 32, 0.01f)});
            qtensors.push_back({p + "attn_v.weight",      {64, 32},  std::vector<float>(64 * 32, 0.01f)});
            qtensors.push_back({p + "attn_output.weight", {64, 64},  std::vector<float>(64 * 64, 0.01f)});
            qtensors.push_back({p + "ffn_norm.weight",    {64},      std::vector<float>(64, 1.0f)});
            qtensors.push_back({p + "ffn_gate.weight",    {64, 128}, std::vector<float>(64 * 128, 0.01f)});
            qtensors.push_back({p + "ffn_up.weight",      {64, 128}, std::vector<float>(64 * 128, 0.01f)});
            qtensors.push_back({p + "ffn_down.weight",    {128, 64}, std::vector<float>(128 * 64, 0.01f)});
        }
        std::vector<uint8_t> qbytes;
        std::string io_err;
        ASSERT_TRUE(llmoo::io::save_model_memory(
            llmoo::io::ModelFileFormat::Safetensors, qcfg, {}, qtensors, qbytes, &io_err)) << io_err;

        auto reader = [&](const std::string& path, llmoo::io::ParsedModel& out, std::string* perr) -> bool {
            if (path == "models/mini_qwen3.safetensors") {
                return llmoo::io::inspect_model_metadata_memory(qbytes.data(), qbytes.size(), out, perr, path);
            }
            return false;
        };

        // 1) Missing `fn arch` with `import "blocks/swiglu_ffn.oom"` -> synthesizes `block swiglu_ffn;`!
        const std::string draft_src =
            "@arch(\"qwen3\")\n\n"
            "import \"blocks/swiglu_ffn.oom\"\n\n"
            "@use(\"models/mini_qwen3.safetensors\")\n"
            "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {\n"
            "    let mut x = tokens >> embedding(a.token_embd);\n"
            "    for l in 0..a.n_layer {\n"
            "        let b = a.blk[l];\n"
            "        x = x >> b.swiglu_ffn();\n"
            "    }\n"
            "    return x >> rmsnorm(a.output_norm) >> linear(a.output);\n"
            "}\n";

        auto ins = sync_oom_use_directive(draft_src, false, "", reader);
        ASSERT_EQ(ins.status, OomUseSyncStatus::Inserted) << ins.error_message;
        EXPECT_NE(ins.synthesized_arch.find("block swiglu_ffn;"), std::string::npos) << ins.synthesized_arch;
        EXPECT_EQ(ins.synthesized_arch.find("weight ffn_gate"), std::string::npos) << ins.synthesized_arch;

        // 2) Round-trip the synthesized source -> `InSync`!
        auto rt = sync_oom_use_directive(ins.new_source, false, "", reader);
        EXPECT_EQ(rt.status, OomUseSyncStatus::InSync) << rt.unified_diff;
        EXPECT_TRUE(rt.ok);

        // 3) Named block `block my_ffn: swiglu_ffn;` + mapped `block attn_norm: rmsnorm_block mapping { "norm.weight": "attn_norm.weight" };`
        //    must STILL compare `InSync` (no false E056)!
        std::string custom_block_src = ins.new_source;
        const std::string imp_anchor = "import \"blocks/swiglu_ffn.oom\"\n";
        auto imp_pos = custom_block_src.find(imp_anchor);
        ASSERT_NE(imp_pos, std::string::npos);
        custom_block_src.insert(imp_pos + imp_anchor.size(), "import \"blocks/rmsnorm_block.oom\" as rmsnorm_block\n");
        auto w_an = custom_block_src.find("weight attn_norm(\"attn_norm.weight\"):");
        ASSERT_NE(w_an, std::string::npos);
        auto w_an_end = custom_block_src.find('\n', w_an);
        custom_block_src.replace(w_an, w_an_end - w_an,
                                 "block attn_norm: rmsnorm_block mapping { \"norm.weight\": \"attn_norm.weight\" };");
        auto b_sw = custom_block_src.find("block swiglu_ffn;");
        ASSERT_NE(b_sw, std::string::npos);
        custom_block_src.replace(b_sw, std::string("block swiglu_ffn;").size(), "block my_ffn: swiglu_ffn;");

        auto sem_sync = sync_oom_use_directive(custom_block_src, false, "", reader);
        EXPECT_EQ(sem_sync.status, OomUseSyncStatus::InSync) << sem_sync.unified_diff;

        // 4) Real conflict (wrong mapped key) MUST still trigger `Conflict` (E056)!
        std::string bad_map_src = custom_block_src;
        auto mpos = bad_map_src.find("\"attn_norm.weight\"");
        ASSERT_NE(mpos, std::string::npos);
        bad_map_src.replace(mpos, std::string("\"attn_norm.weight\"").size(), "\"wrong_norm.weight\"");
        auto bad_sync = sync_oom_use_directive(bad_map_src, false, "", reader);
        EXPECT_EQ(bad_sync.status, OomUseSyncStatus::Conflict);
        EXPECT_NE(bad_sync.error_message.find("E056"), std::string::npos);
    }

    // 19b. `oom/archHighlights` on `block` declarations and forward uses (`b.swiglu_ffn`, `a.ffn`, `ffn`, `swiglu_ffn(b)`)
    {
        const std::string hl_src = R"oom(@arch("hl_blocks")
import "blocks/swiglu_ffn.oom"

fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 64);
    let n_ff    = cfg.int("n_ff", 128);
    let n_layer = cfg.int("n_layer", 2);

    block ffn: swiglu_ffn mapping {
        "ffn_norm.weight": "res.{l}.norm.weight",
        "ffn_gate.weight": "res.{l}.gate.weight",
        "ffn_up.weight":   "res.{l}.up.weight",
        "ffn_down.weight": "res.{l}.down.weight"
    };

    layer blk[n_layer]("blk.{l}.") {
        block swiglu_ffn;
    }
}

fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, a.n_embd] {
    let mut h = x;
    for l in 0..a.n_layer {
        let b = a.blk[l];
        h = h >> b.swiglu_ffn();
        h = h >> swiglu_ffn(b);
        h = h >> a.ffn();
        h = h >> ffn();
    }
    return h;
}
)oom";
        OomLspSession sess;
        std::vector<std::string> notifs;
        auto rpc = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 901}, {"method", "oom/archHighlights"},
            {"params", {{"textDocument", {{"uri", "vfs:///hl_blocks.oom"}}}, {"text", hl_src}}},
        }).dump(), notifs);
        ASSERT_TRUE(rpc.has_value());
        json syms = json::parse(*rpc)["result"]["symbols"];
        std::unordered_map<std::string, json> smap;
        for (const auto& s : syms) smap[s["id"].get<std::string>()] = s;

        ASSERT_TRUE(smap.count("ffn") > 0) << syms.dump(2);
        ASSERT_TRUE(smap.count("blk.swiglu_ffn") > 0) << syms.dump(2);
        EXPECT_EQ(smap["ffn"]["kind"], "block");
        EXPECT_EQ(smap["blk.swiglu_ffn"]["kind"], "block");

        // `ffn` ranges: decl + `a.ffn()` + `ffn()` = 3 ranges
        EXPECT_EQ(smap["ffn"]["ranges"].size(), 3u) << smap["ffn"].dump(2);
        // `blk.swiglu_ffn` ranges: decl + `b.swiglu_ffn()` + `swiglu_ffn(b)` = 3 ranges
        EXPECT_EQ(smap["blk.swiglu_ffn"]["ranges"].size(), 3u) << smap["blk.swiglu_ffn"].dump(2);

        auto rel_of = [&](const std::string& id) {
            std::set<std::string> out;
            for (const auto& r : smap.at(id)["relatedIds"]) out.insert(r.get<std::string>());
            return out;
        };
        EXPECT_EQ(rel_of("ffn"),            (std::set<std::string>{"ffn", "n_embd", "n_ff"}));
        EXPECT_EQ(rel_of("blk.swiglu_ffn"), (std::set<std::string>{"blk.swiglu_ffn", "n_embd", "n_ff", "n_layer"}));
        EXPECT_TRUE(rel_of("n_ff").count("ffn") > 0);
        EXPECT_TRUE(rel_of("n_ff").count("blk.swiglu_ffn") > 0);
        EXPECT_TRUE(rel_of("n_embd").count("ffn") > 0);
        EXPECT_TRUE(rel_of("n_embd").count("blk.swiglu_ffn") > 0);
        EXPECT_TRUE(rel_of("n_layer").count("blk.swiglu_ffn") > 0);
    }

    // 19c. Completion (`block` keyword, imported aliases after `block ` / `block ffn: `, source keys in `mapping { "`)
    //      & multi-line formatter idempotency & hover expanded mapped keys
    {
        OomLspSession sess;
        std::vector<std::string> notifs;
        const std::string comp_doc =
            "import \"blocks/swiglu_ffn.oom\"\n"
            "import \"blocks/rmsnorm_block.oom\" as rms_blk\n"
            "fn arch(cfg: Config) -> Arch {\n"
            "    let n_embd = cfg.int(\"n_embd\", 64);\n"
            "    let n_ff   = cfg.int(\"n_ff\", 128);\n"
            "    block \n"
            "    block ffn: \n"
            "    block ffn2: swiglu_ffn mapping { \"\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] { return x; }\n";
        (void)sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", "vfs:///blk_comp.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", comp_doc}}}}},
        }).dump(), notifs);

        auto req_comp = [&](int id, int line, int col) -> std::set<std::string> {
            auto r = sess.handle_message(json({
                {"jsonrpc", "2.0"}, {"id", id}, {"method", "textDocument/completion"},
                {"params", {{"textDocument", {{"uri", "vfs:///blk_comp.oom"}}}, {"position", {{"line", line}, {"character", col}}}}},
            }).dump(), notifs);
            std::set<std::string> labels;
            if (r.has_value()) {
                json parsed = json::parse(*r);
                for (const auto& item : parsed["result"]) {
                    labels.insert(item["label"].get<std::string>());
                }
                if (labels.empty()) {
                    ADD_FAILURE() << "Empty completion for id=" << id << " line=" << line << " col=" << col
                                  << " resp=" << *r;
                }
            } else {
                ADD_FAILURE() << "Null completion response for id=" << id;
            }
            return labels;
        };

        // `block ` (line 5, col 10) -> suggests imported aliases `swiglu_ffn`, `rms_blk`
        auto c_after_block = req_comp(910, 5, 10);
        EXPECT_TRUE(c_after_block.count("swiglu_ffn") > 0);
        EXPECT_TRUE(c_after_block.count("rms_blk") > 0);

        // `block ffn: ` (line 6, col 15) -> suggests imported aliases (NOT generic f32/Config!)
        auto c_after_colon = req_comp(911, 6, 15);
        EXPECT_TRUE(c_after_colon.count("swiglu_ffn") > 0);
        EXPECT_TRUE(c_after_colon.count("rms_blk") > 0);
        EXPECT_EQ(c_after_colon.count("f32"), 0u);

        // `block ffn2: swiglu_ffn mapping { "` (line 7, col 38) -> suggests all 4 source weight keys!
        auto c_map_keys = req_comp(912, 7, 38);
        EXPECT_TRUE(c_map_keys.count("ffn_norm.weight") > 0);
        EXPECT_TRUE(c_map_keys.count("ffn_gate.weight") > 0);
        EXPECT_TRUE(c_map_keys.count("ffn_up.weight") > 0);
        EXPECT_TRUE(c_map_keys.count("ffn_down.weight") > 0);

        // General completion inside `fn arch` (line 3, col 4) includes `block` keyword
        auto c_kw = req_comp(913, 3, 4);
        EXPECT_TRUE(c_kw.count("block") > 0);

        // Multi-line `block ... mapping { ... };` formats neatly and idempotently
        const std::string messy_blk =
            "import \"blocks/swiglu_ffn.oom\"\n"
            "fn arch(cfg:Config)->Arch{\n"
            "let n_embd=64;\n"
            "let n_ff=128;\n"
            "block ffn:swiglu_ffn mapping{\n"
            "\"ffn_norm.weight\":\"res.{b}.norm.weight\",\n"
            "\"ffn_up.weight\":\"res.{b}.up.weight\"\n"
            "};\n"
            "}\n"
            "fn forward(a:Arch,x:f32[B,64])->f32[B,64]{return x>>a.ffn();}\n";
        const std::string fmt1 = format_via_lsp(sess, "vfs:///blk_fmt.oom", messy_blk);
        EXPECT_NE(fmt1.find("    block ffn: swiglu_ffn mapping {\n        \"ffn_norm.weight\": \"res.{b}.norm.weight\",\n        \"ffn_up.weight\":   \"res.{b}.up.weight\"\n    };"),
                  std::string::npos) << fmt1;
        EXPECT_EQ(format_via_lsp(sess, "vfs:///blk_fmt.oom", fmt1), fmt1);
    }
}

// ============================================================================
// 20. `@use(forward)` Bidirectional Solver, Preservation, E056, & LSP
// ============================================================================

TEST(OomLspAndUseTest, UseForwardMlpTrainTransformerAndLspCompletions) {
    using namespace llmoo::oom;

    // 20a. MLP + fn train: absent fn arch -> Inserted -> InSync -> preserve custom defaults/keys/init -> E056 -> --apply-use
    {
        const std::string mlp_src = R"oom(@arch("fwd_mlp")

@use(forward)
fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    let h = x >> linear(a.w1, a.b1) >> relu();
    return h >> linear(a.w2, a.b2);
}

fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(format="csv", path="train.csv", num_classes=a.out_dim);
    let opt  = optimizer(type="adamw", lr=0.001);
    let ckpt = checkpoint(path="mlp.gguf", format="gguf");
    return train_spec(data=data, optimizer=opt, checkpoint=ckpt, loss="cross_entropy", epochs=3, batch_size=32);
}
)oom";

        OomUseSyncResult sr = sync_oom_use_directive(mlp_src, /*apply_conflict=*/false);
        ASSERT_EQ(sr.status, OomUseSyncStatus::Inserted) << sr.error_message;
        EXPECT_TRUE(sr.ok);
        EXPECT_TRUE(sr.changed);
        EXPECT_EQ(sr.use_path, "forward");
        EXPECT_NE(sr.new_source.find("@use(forward)\nfn arch(cfg: Config) -> Arch {"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("// The following code is generated from @use(forward); please do not modify."), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("let hidden1"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("f32[in_dim, hidden1]"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("f32[hidden1, out_dim]"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("init(he_normal)"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("init(zeros)"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("init(xavier_uniform)"), std::string::npos) << sr.new_source;

        // Re-sync is InSync & LSP reports 0 errors / 0 warnings
        OomUseSyncResult sr2 = sync_oom_use_directive(sr.new_source, false);
        EXPECT_EQ(sr2.status, OomUseSyncStatus::InSync) << sr2.unified_diff;
        OomLspSession sess;
        auto analyzed = sess.analyze_document("vfs:///fwd_mlp.oom", sr.new_source);
        EXPECT_TRUE(analyzed.ok) << analyzed.formatted_diagnostics;
        EXPECT_TRUE(analyzed.diagnostics.empty()) << analyzed.formatted_diagnostics;

        // Customize default literal, tensor key, and init(...) -> MUST stay InSync (NO E056)!
        std::string customized = sr.new_source;
        auto rep = [&](const std::string& from, const std::string& to) {
            size_t p = customized.find(from);
            ASSERT_NE(p, std::string::npos) << "Missing: " << from << "\n" << customized;
            customized.replace(p, from.size(), to);
        };
        rep("cfg.int(\"hidden1\", 128)", "cfg.int(\"hidden1\", 256)");
        rep("\"w1.weight\"", "\"fc1.weight\"");
        rep("init(xavier_uniform)", "init(xavier_normal)");
        OomUseSyncResult sr_custom = sync_oom_use_directive(customized, false);
        EXPECT_EQ(sr_custom.status, OomUseSyncStatus::InSync) << sr_custom.unified_diff;

        // Structurally change fn forward (add 3rd linear layer) -> E056 Conflict with diff!
        std::string drifted = customized;
        size_t ret_pos = drifted.find("return h >> linear(a.w2, a.b2);");
        ASSERT_NE(ret_pos, std::string::npos);
        drifted.replace(ret_pos, std::string("return h >> linear(a.w2, a.b2);").size(),
                        "let h2 = h >> linear(a.w2, a.b2) >> relu();\n    return h2 >> linear(a.w3, a.b3);");
        OomUseSyncResult sr_conflict = sync_oom_use_directive(drifted, false);
        ASSERT_EQ(sr_conflict.status, OomUseSyncStatus::Conflict);
        EXPECT_FALSE(sr_conflict.ok);
        EXPECT_NE(sr_conflict.unified_diff.find("+++ @use(forward) fn arch"), std::string::npos) << sr_conflict.unified_diff;
        EXPECT_NE(sr_conflict.error_message.find("E056"), std::string::npos) << sr_conflict.error_message;

        // Apply conflict (--apply-use): updates fn arch, preserves @use(forward) AND preserves custom defaults/keys!
        OomUseSyncResult sr_applied = sync_oom_use_directive(drifted, /*apply_conflict=*/true);
        ASSERT_EQ(sr_applied.status, OomUseSyncStatus::Applied);
        EXPECT_TRUE(sr_applied.ok);
        EXPECT_TRUE(sr_applied.changed);
        EXPECT_NE(sr_applied.new_source.find("@use(forward)\nfn arch("), std::string::npos) << sr_applied.new_source;
        EXPECT_NE(sr_applied.new_source.find("cfg.int(\"hidden1\", 256)"), std::string::npos) << sr_applied.new_source;
        EXPECT_NE(sr_applied.new_source.find("\"fc1.weight\""), std::string::npos) << sr_applied.new_source;
        EXPECT_NE(sr_applied.new_source.find("let hidden2"), std::string::npos) << sr_applied.new_source;
        EXPECT_NE(sr_applied.new_source.find("weight w3"), std::string::npos) << sr_applied.new_source;
        auto applied_check = sess.analyze_document("vfs:///fwd_mlp_applied.oom", sr_applied.new_source);
        EXPECT_TRUE(applied_check.ok) << applied_check.formatted_diagnostics;
        EXPECT_TRUE(applied_check.diagnostics.empty()) << applied_check.formatted_diagnostics;
    }

    // 20b. Transformer + GQA + RoPE + KV caches (Append/Ring/Set) + exists() optional + imported block swiglu_ffn + E055
    {
        const std::string tf_src = R"oom(@arch("fwd_tf")

import "blocks/swiglu_ffn.oom"

@use(forward)
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);

    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm, eps=a.rms_eps);

        let q_proj = h >> linear(b.attn_q);
        let k_proj = h >> linear(b.attn_k);
        let v_proj = h >> linear(b.attn_v);

        let q_n = exists(b.attn_q_norm) ? (q_proj >> rmsnorm(b.attn_q_norm, head_dim=a.head_dim)) : q_proj;
        let k_n = exists(b.attn_k_norm) ? (k_proj >> rmsnorm(b.attn_k_norm, head_dim=a.head_dim)) : k_proj;

        let is_full = a.layer_types[l] == "full_attention";
        let q = q_n >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, rope_base=a.rope_base);
        let k = is_full
            ? (k_n >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, rope_base=a.rope_base) >> cache_append(a.k_cache))
            : (k_n >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, rope_base=a.rope_base) >> cache_ring(a.k_swa, a.sliding_window));
        let v = is_full
            ? (v_proj >> cache_append(a.v_cache))
            : (v_proj >> cache_ring(a.v_swa, a.sliding_window));

        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_output)
              >> add(x);

        let _st = x >> cache_set(a.s_state);
        x = x >> b.swiglu_ffn();
    }

    let hn = x >> rmsnorm(a.output_norm, eps=a.rms_eps);
    return a.tie_word_embeddings ? (hn >> linear(a.token_embd)) : (hn >> linear(a.output));
}
)oom";

        OomUseSyncResult sr = sync_oom_use_directive(tf_src, false, (fs::path(source_root()) / "arch").string());
        ASSERT_EQ(sr.status, OomUseSyncStatus::Inserted) << sr.error_message;
        EXPECT_NE(sr.new_source.find("cfg.int(\"head_dim\", n_embd / max(1, n_head))"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("let q_dim"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("let kv_dim"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("cfg.str_list(\"layer_types\")"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("cfg.bool(\"tie_word_embeddings\""), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("cfg.float(\"rms_eps\""), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("cfg.float(\"rope_base\""), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("attn_q_norm(\"attn_q_norm.weight\"):"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("f32[head_dim] optional;"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("Append<f16>[0, kv_dim];"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("Ring<f16>[sliding_window, kv_dim];"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("Set<f32>[1, n_embd];"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("layer blk[n_layer](\"blk.{l}.\")"), std::string::npos) << sr.new_source;
        EXPECT_NE(sr.new_source.find("block swiglu_ffn;"), std::string::npos) << sr.new_source;

        OomLspSession sess;
        auto res = sess.analyze_document("file://" + (fs::path(source_root()) / "arch" / "fwd_tf_test.oom").string(), sr.new_source);
        EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
        EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

        // E055 placement rule preserved for @use(forward) inside fn arch
        const std::string bad_place = "fn arch(cfg: Config) -> Arch { @use(forward); }\nfn forward(a: Arch, x: f32[B, 4]) -> f32[B, 4] { return x; }\n";
        auto bad_sr = sync_oom_use_directive(bad_place, false);
        EXPECT_EQ(bad_sr.status, OomUseSyncStatus::InvalidPlacement);
        EXPECT_NE(bad_sr.error_message.find("E055"), std::string::npos);
    }

    // 20c. LSP `@use(` completion -> `forward`, hover on `@use(forward)`, and `oom/syncUse`
    {
        OomLspSession sess;
        std::vector<std::string> notifs;
        const std::string comp_src = "@use(\nfn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n    return x >> linear(a.w1);\n}\n";
        (void)sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", "vfs:///use_fwd_comp.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", comp_src}}}}},
        }).dump(), notifs);
        auto comp = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 920}, {"method", "textDocument/completion"},
            {"params", {{"textDocument", {{"uri", "vfs:///use_fwd_comp.oom"}}}, {"position", {{"line", 0}, {"character", 5}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(comp.has_value());
        json citems = json::parse(*comp)["result"];
        assert_no_bad_completion_kinds(citems);
        bool saw_forward = false;
        for (const auto& it : citems) {
            if (it["label"] == "forward") {
                saw_forward = true;
                EXPECT_EQ(it["documentation"], "Reverse-infer fn arch declarations from fn forward");
            }
        }
        EXPECT_TRUE(saw_forward) << citems.dump(2);

        const std::string live_src =
            "@use(forward)\n"
            "fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {\n"
            "    return x >> linear(a.w1);\n"
            "}\n";
        (void)sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
            {"params", {{"textDocument", {{"uri", "vfs:///use_fwd_live.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", live_src}}}}},
        }).dump(), notifs);
        auto hov = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 921}, {"method", "textDocument/hover"},
            {"params", {{"textDocument", {{"uri", "vfs:///use_fwd_live.oom"}}}, {"position", {{"line", 0}, {"character", 6}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(hov.has_value());
        std::string hval = json::parse(*hov)["result"]["contents"]["value"].get<std::string>();
        EXPECT_NE(hval.find("@use(forward)"), std::string::npos) << hval;

        auto sync_rpc = sess.handle_message(json({
            {"jsonrpc", "2.0"}, {"id", 922}, {"method", "oom/syncUse"},
            {"params", {{"textDocument", {{"uri", "vfs:///use_fwd_live.oom"}}}, {"text", live_src}}},
        }).dump(), notifs);
        ASSERT_TRUE(sync_rpc.has_value());
        json sres = json::parse(*sync_rpc)["result"];
        EXPECT_EQ(sres["status"], "inserted");
        EXPECT_EQ(sres["usePath"], "forward");
        EXPECT_TRUE(sres["changed"].get<bool>());
    }
}

// ============================================================================
// 21. ComputeSchedule LSP Completion, Hover, SignatureHelp & Formatting
// ============================================================================

TEST(OomLspAndUseTest, ComputeScheduleLspCompletionHoverSignatureAndFormat) {
    using namespace llmoo::oom;
    OomLspSession sess;
    std::vector<std::string> notifs;

    const std::string doc =
        "fn arch(cfg: Config) -> Arch {\n"
        "    let d = cfg.int(\"d\", 16);\n"
        "    weight w(\"w.weight\"): f32[d, d];\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {\n"
        "    return x >> linear(a.w);\n"
        "}\n"
        "@optimize(forward)\n"
        "fn tune_local(s: ComputeSchedule, a: Arch) {\n"
        "    s.kv_precision(\"f16\");\n"
        "    s.prefill_last_token_only(true);\n"
        "    s.fuse_projections(true);\n"
        "    s.fuse_epilogues(true);\n"
        "    s.flash_attention(true, block_k=64);\n"
        "}\n";

    auto res = sess.analyze_document("vfs:///cmp_sched.oom", doc);
    EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
    EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

    // Formatting is idempotent and keeps `@optimize(forward)` directly above `fn tune_local`
    const std::string fmt1 = format_via_lsp(sess, "vfs:///cmp_sched.oom", doc);
    EXPECT_NE(fmt1.find("@optimize(forward)\nfn tune_local(s: ComputeSchedule, a: Arch)"), std::string::npos) << fmt1;
    EXPECT_EQ(format_via_lsp(sess, "vfs:///cmp_sched.oom", fmt1), fmt1);

    // `s.` completion inside ComputeSchedule function returns all 5 methods
    const std::string comp_doc = doc + "\n@optimize(forward)\nfn tune2(s: ComputeSchedule) {\n    s.\n}\n";
    (void)sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///cmp_comp.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", comp_doc}}}}},
    }).dump(), notifs);
    auto comp = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 930}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///cmp_comp.oom"}}}, {"position", {{"line", 18}, {"character", 6}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(comp.has_value());
    json citems = json::parse(*comp)["result"];
    assert_no_bad_completion_kinds(citems);
    std::set<std::string> labels;
    for (const auto& it : citems) labels.insert(it["label"].get<std::string>());
    EXPECT_TRUE(labels.count("kv_precision") > 0);
    EXPECT_TRUE(labels.count("prefill_last_token_only") > 0);
    EXPECT_TRUE(labels.count("fuse_projections") > 0);
    EXPECT_TRUE(labels.count("fuse_epilogues") > 0);
    EXPECT_TRUE(labels.count("flash_attention") > 0);

    // SignatureHelp on `s.flash_attention(true, ` (re-open original `doc` so line numbers are exact)
    (void)sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///cmp_sig.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", doc}}}}},
    }).dump(), notifs);
    auto sig = sess.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 931}, {"method", "textDocument/signatureHelp"},
        {"params", {{"textDocument", {{"uri", "vfs:///cmp_sig.oom"}}}, {"position", {{"line", 13}, {"character", 28}}}}},
    }).dump(), notifs);
    ASSERT_TRUE(sig.has_value());
    json sjson = json::parse(*sig)["result"];
    ASSERT_FALSE(sjson.is_null());
    EXPECT_NE(sjson["signatures"][0]["label"].get<std::string>().find("flash_attention"), std::string::npos);
    EXPECT_EQ(sjson["activeParameter"].get<int>(), 1);

    // Invalid kv_precision triggers E059
    const std::string bad_prec =
        "fn arch(cfg: Config) -> Arch { let d = cfg.int(\"d\", 8); weight w(\"w.weight\"): f32[d, d]; }\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> linear(a.w); }\n"
        "@optimize(forward)\nfn bad(s: ComputeSchedule) { s.kv_precision(\"int4\"); }\n";
    auto bad_res = sess.analyze_document("vfs:///cmp_bad.oom", bad_prec);
    EXPECT_FALSE(bad_res.ok);
    EXPECT_NE(bad_res.formatted_diagnostics.find("E059"), std::string::npos) << bad_res.formatted_diagnostics;
}

// ============================================================================
// 22. All-19+ Models Real Variant `@use` -> `--apply-use` -> `CompiledIR` Audit
// ============================================================================

TEST(OomLspAndUseTest, AllImplementedModelsUseVariantAuditSuite) {
    using namespace llmoo::oom;
    const fs::path arch_root = fs::path(source_root()) / "arch";

    auto add_tensor = [](llmoo::io::ParsedModel& m, const std::string& name,
                         std::vector<int64_t> dims, llmoo::DType dt = llmoo::DType::F32) {
        llmoo::io::RawTensorData t;
        t.name  = name;
        t.dims  = dims;
        t.dtype = dt;
        m.tensors.push_back(std::move(t));
        m.weight_shapes[name] = {dims, dt, 0};
    };

    auto verify_variant = [&](const std::string& label,
                              const std::string& oom_file,
                              const llmoo::io::ParsedModel& meta) {
        const fs::path p = arch_root / oom_file;
        ASSERT_TRUE(fs::is_regular_file(p)) << label << " missing " << p;
        const std::string orig = read_text_file(p);

        ModelHeaderReadFn reader = [&](const std::string&, llmoo::io::ParsedModel& out, std::string*) {
            out = meta;
            return true;
        };

        OomUseSyncResult sync = sync_oom_use_directive(orig, /*apply_conflict=*/true, arch_root.string(), reader);
        ASSERT_TRUE(sync.ok) << "[" << label << "] sync failed: " << sync.error_message;
        const std::string eff_src = sync.changed ? sync.new_source : orig;

        // 1. Typecheck & LSP check -> 0 errors!
        OomLspSession sess;
        sess.set_model_header_reader(reader);
        auto lsp_res = sess.analyze_document("file://" + p.string(), eff_src);
        EXPECT_TRUE(lsp_res.ok) << "[" << label << "] LSP errors after --apply-use:\n"
                                << lsp_res.formatted_diagnostics << "\n--- synthesized ---\n" << eff_src;

        // 2. Compile to ModelIR -> CompiledIR -> 0 errors!
        llmoo::ModelIR ir;
        std::string err;
        OomCompileOptions copts;
        copts.apply_use     = true;
        copts.base_dir      = arch_root.string();
        copts.header_reader = reader;
        ASSERT_TRUE(compile_oom_to_ir_ex(eff_src, meta.cfg, meta.weight_shapes, ir, copts, &err))
            << "[" << label << "] compile_oom_to_ir_ex failed: " << err << "\n--- src ---\n" << eff_src;

        llmoo::CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(ir, meta.cfg, meta.weight_shapes, compiled, &err))
            << "[" << label << "] compile_ir failed: " << err;
        EXPECT_FALSE(compiled.ir.ops.empty()) << label;
    };

    // 1. gemma-3-1b-it-Q4_K_M.gguf (1152d/26L, rope_base=1e6, NO global_rope_base / NO swa_rope_base!)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "gemma3";
        m.cfg.set("n_embd", 1152); m.cfg.set("n_layer", 26); m.cfg.set("n_head", 4);
        m.cfg.set("n_head_kv", 1); m.cfg.set("head_dim", 256); m.cfg.set("n_ff", 6912);
        m.cfg.set("n_vocab", 262144); m.cfg.set("sliding_window", 512);
        m.cfg.set("rope_base", 1000000.0f); m.cfg.set("n_ctx", 512);
        add_tensor(m, "token_embd.weight", {1152, 262144}, llmoo::DType::Q4_K);
        add_tensor(m, "output_norm.weight", {1152});
        for (int l = 0; l < 26; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {1152});
            add_tensor(m, p + "attn_q.weight", {1152, 1024}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_k.weight", {1152, 256},  llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_v.weight", {1152, 256},  llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_q_norm.weight", {256});
            add_tensor(m, p + "attn_k_norm.weight", {256});
            add_tensor(m, p + "attn_output.weight", {1024, 1152}, llmoo::DType::Q4_K);
            add_tensor(m, p + "post_attention_norm.weight", {1152});
            add_tensor(m, p + "ffn_norm.weight", {1152});
            add_tensor(m, p + "ffn_gate.weight", {1152, 6912}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_up.weight",   {1152, 6912}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_down.weight", {6912, 1152}, llmoo::DType::Q4_K);
            add_tensor(m, p + "post_ffw_norm.weight", {1152});
        }
        verify_variant("gemma-3-1b-it-Q4_K_M", "gemma3.oom", m);
    }

    // 2. Llama-3.2-1B (NO rope_freqs, NO attn_q_norm, NO attn_k_norm, tied output)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "llama";
        m.cfg.set("n_embd", 2048); m.cfg.set("n_layer", 4); m.cfg.set("n_head", 32);
        m.cfg.set("n_head_kv", 8); m.cfg.set("head_dim", 64); m.cfg.set("n_ff", 8192);
        m.cfg.set("n_vocab", 128256); m.cfg.set("n_ctx", 512);
        add_tensor(m, "token_embd.weight", {2048, 128256}, llmoo::DType::Q4_K);
        add_tensor(m, "output_norm.weight", {2048});
        for (int l = 0; l < 4; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {2048});
            add_tensor(m, p + "attn_q.weight", {2048, 2048}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_k.weight", {2048, 512},  llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_v.weight", {2048, 512},  llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_output.weight", {2048, 2048}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_norm.weight", {2048});
            add_tensor(m, p + "ffn_gate.weight", {2048, 8192}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_up.weight",   {2048, 8192}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_down.weight", {8192, 2048}, llmoo::DType::Q4_K);
        }
        verify_variant("Llama-3.2-1B", "llama.oom", m);
    }

    // 3. Gemma-3-4B synced against gemma4.oom (NO PLE, NO softcap, NO rope_freqs, NO layer_output_scale)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "gemma4";
        m.cfg.set("n_embd", 2560); m.cfg.set("n_layer", 5); m.cfg.set("n_head", 8);
        m.cfg.set("n_head_kv", 4); m.cfg.set("head_dim", 256); m.cfg.set("n_ff", 10240);
        m.cfg.set("n_vocab", 262208); m.cfg.set("sliding_window", 512);
        m.cfg.set("rope_base", 1000000.0f); m.cfg.set("n_ctx", 512);
        add_tensor(m, "token_embd.weight", {2560, 262208}, llmoo::DType::Q4_K);
        add_tensor(m, "output_norm.weight", {2560});
        for (int l = 0; l < 5; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {2560});
            add_tensor(m, p + "attn_q.weight", {2560, 2048}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_k.weight", {2560, 1024}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_v.weight", {2560, 1024}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_q_norm.weight", {256});
            add_tensor(m, p + "attn_k_norm.weight", {256});
            add_tensor(m, p + "attn_output.weight", {2048, 2560}, llmoo::DType::Q4_K);
            add_tensor(m, p + "post_attention_norm.weight", {2560});
            add_tensor(m, p + "ffn_norm.weight", {2560});
            add_tensor(m, p + "ffn_gate.weight", {2560, 10240}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_up.weight",   {2560, 10240}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_down.weight", {10240, 2560}, llmoo::DType::Q4_K);
            add_tensor(m, p + "post_ffw_norm.weight", {2560});
        }
        verify_variant("Gemma-3-4B-on-gemma4", "gemma4.oom", m);
    }

    // 4. DeepSeek-V2-Lite (NO q_lora_rank in cfg, NO attn_q_a / attn_q_a_norm / attn_q_b, HAS attn_q)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "deepseek2";
        m.cfg.set("n_embd", 2048); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 16);
        m.cfg.set("attention.kv_lora_rank", 512); m.cfg.set("attention.key_length_mla", 128);
        m.cfg.set("rope.dimension_count", 64); m.cfg.set("n_ff", 4096);
        m.cfg.set("n_vocab", 102400); m.cfg.set("n_ctx", 256);
        add_tensor(m, "token_embd.weight", {2048, 102400});
        add_tensor(m, "output_norm.weight", {2048});
        add_tensor(m, "output.weight", {2048, 102400});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {2048});
            add_tensor(m, p + "attn_q.weight", {2048, 3072});
            add_tensor(m, p + "attn_kv_a_mqa.weight", {2048, 576});
            add_tensor(m, p + "attn_kv_a_norm.weight", {512});
            add_tensor(m, p + "attn_k_b.weight", {512, 3072});
            add_tensor(m, p + "attn_v_b.weight", {512, 3072});
            add_tensor(m, p + "attn_output.weight", {3072, 2048});
            add_tensor(m, p + "ffn_norm.weight", {2048});
            add_tensor(m, p + "ffn_gate.weight", {2048, 4096});
            add_tensor(m, p + "ffn_up.weight",   {2048, 4096});
            add_tensor(m, p + "ffn_down.weight", {4096, 2048});
        }
        verify_variant("DeepSeek-V2-Lite", "deepseek_mla.oom", m);
    }

    // 5. Qwen2 without QKV biases (qwen2.oom)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "qwen2";
        m.cfg.set("n_embd", 896); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 14);
        m.cfg.set("n_head_kv", 2); m.cfg.set("head_dim", 64); m.cfg.set("n_ff", 4864);
        m.cfg.set("n_vocab", 151936); m.cfg.set("n_ctx", 256);
        add_tensor(m, "token_embd.weight", {896, 151936});
        add_tensor(m, "output_norm.weight", {896});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {896});
            add_tensor(m, p + "attn_q.weight", {896, 896});
            add_tensor(m, p + "attn_k.weight", {896, 128});
            add_tensor(m, p + "attn_v.weight", {896, 128});
            add_tensor(m, p + "attn_output.weight", {896, 896});
            add_tensor(m, p + "ffn_norm.weight", {896});
            add_tensor(m, p + "ffn_gate.weight", {896, 4864});
            add_tensor(m, p + "ffn_up.weight",   {896, 4864});
            add_tensor(m, p + "ffn_down.weight", {4864, 896});
        }
        verify_variant("Qwen2-NoQkvBias", "qwen2.oom", m);
    }

    // 6. Qwen3-0.6B (with `block swiglu_ffn;` folding)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "qwen3";
        m.cfg.set("n_embd", 1024); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 16);
        m.cfg.set("n_head_kv", 8); m.cfg.set("head_dim", 128); m.cfg.set("n_ff", 3072);
        m.cfg.set("n_vocab", 151936); m.cfg.set("n_ctx", 256);
        add_tensor(m, "token_embd.weight", {1024, 151936});
        add_tensor(m, "output_norm.weight", {1024});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {1024});
            add_tensor(m, p + "attn_q.weight", {1024, 2048});
            add_tensor(m, p + "attn_k.weight", {1024, 1024});
            add_tensor(m, p + "attn_v.weight", {1024, 1024});
            add_tensor(m, p + "attn_q_norm.weight", {128});
            add_tensor(m, p + "attn_k_norm.weight", {128});
            add_tensor(m, p + "attn_output.weight", {2048, 1024});
            add_tensor(m, p + "ffn_norm.weight", {1024});
            add_tensor(m, p + "ffn_gate.weight", {1024, 3072});
            add_tensor(m, p + "ffn_up.weight",   {1024, 3072});
            add_tensor(m, p + "ffn_down.weight", {3072, 1024});
        }
        verify_variant("Qwen3-0.6B", "qwen3.oom", m);
    }

    // 7. Whisper-Base (normalized HF Safetensors variant with some omitted biases)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "whisper";
        m.cfg.set("n_embd", 512); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 8);
        m.cfg.set("head_dim", 64); m.cfg.set("n_ff", 2048); m.cfg.set("n_vocab", 51865);
        m.cfg.set("n_mels", 80);
        add_tensor(m, "encoder.conv1.weight", {80, 3, 512}, llmoo::DType::F16);
        add_tensor(m, "encoder.conv2.weight", {512, 3, 512}, llmoo::DType::F16);
        add_tensor(m, "encoder.ln_post.weight", {512}, llmoo::DType::F16);
        add_tensor(m, "decoder.ln.weight", {512}, llmoo::DType::F16);
        add_tensor(m, "decoder.proj_out.weight", {512, 51865}, llmoo::DType::F16);
        for (int l = 0; l < 2; ++l) {
            const std::string ep = "encoder.blocks." + std::to_string(l) + ".";
            add_tensor(m, ep + "attn_ln.weight", {512}, llmoo::DType::F16);
            add_tensor(m, ep + "attn.qkv.weight", {512, 1536}, llmoo::DType::F16);
            add_tensor(m, ep + "attn.out.weight", {512, 512}, llmoo::DType::F16);
            add_tensor(m, ep + "mlp_ln.weight", {512}, llmoo::DType::F16);
            add_tensor(m, ep + "mlp.0.weight", {512, 2048}, llmoo::DType::F16);
            add_tensor(m, ep + "mlp.2.weight", {2048, 512}, llmoo::DType::F16);

            const std::string dp = "decoder.blocks." + std::to_string(l) + ".";
            add_tensor(m, dp + "cross_attn_ln.weight", {512}, llmoo::DType::F16);
            add_tensor(m, dp + "cross_attn.q.weight", {512, 512}, llmoo::DType::F16);
            add_tensor(m, dp + "cross_attn.k.weight", {512, 512}, llmoo::DType::F16);
            add_tensor(m, dp + "cross_attn.v.weight", {512, 512}, llmoo::DType::F16);
            add_tensor(m, dp + "cross_attn.out.weight", {512, 512}, llmoo::DType::F16);
            add_tensor(m, dp + "mlp_ln.weight", {512}, llmoo::DType::F16);
            add_tensor(m, dp + "mlp.0.weight", {512, 2048}, llmoo::DType::F16);
            add_tensor(m, dp + "mlp.2.weight", {2048, 512}, llmoo::DType::F16);
        }
        verify_variant("Whisper-Base-NoBias", "whisper.oom", m);
    }

    // 8a. OuteTTS-0.2-500M (Qwen2-based with QKV bias, no rope_freqs)
    // 8b. Llama-OuteTTS-1.0-1B (Llama-based with rope_freqs, no QKV bias)
    for (bool is_llama_tts : {false, true}) {
        llmoo::io::ParsedModel m;
        m.cfg.arch = is_llama_tts ? "llama" : "qwen2";
        m.cfg.set("n_embd", is_llama_tts ? 2048 : 896);
        m.cfg.set("n_layer", 2);
        m.cfg.set("n_head", is_llama_tts ? 32 : 14);
        m.cfg.set("n_head_kv", is_llama_tts ? 8 : 2);
        m.cfg.set("head_dim", 64);
        m.cfg.set("n_ff", is_llama_tts ? 8192 : 4864);
        m.cfg.set("n_vocab", 156032);
        m.cfg.set("n_ctx", 256);
        const int d  = is_llama_tts ? 2048 : 896;
        const int kv = is_llama_tts ? 512 : 128;
        const int ff = is_llama_tts ? 8192 : 4864;
        add_tensor(m, "token_embd.weight", {d, 156032}, llmoo::DType::Q4_K);
        add_tensor(m, "output_norm.weight", {d});
        if (is_llama_tts) add_tensor(m, "rope_freqs.weight", {32});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {d});
            add_tensor(m, p + "attn_q.weight", {d, d}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_k.weight", {d, kv}, llmoo::DType::Q4_K);
            add_tensor(m, p + "attn_v.weight", {d, kv}, llmoo::DType::Q4_K);
            if (!is_llama_tts) {
                add_tensor(m, p + "attn_q.bias", {d});
                add_tensor(m, p + "attn_k.bias", {kv});
                add_tensor(m, p + "attn_v.bias", {kv});
            }
            add_tensor(m, p + "attn_output.weight", {d, d}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_norm.weight", {d});
            add_tensor(m, p + "ffn_gate.weight", {d, ff}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_up.weight",   {d, ff}, llmoo::DType::Q4_K);
            add_tensor(m, p + "ffn_down.weight", {ff, d}, llmoo::DType::Q4_K);
        }
        verify_variant(is_llama_tts ? "Llama-OuteTTS-1.0-1B" : "OuteTTS-0.2-500M", "outetts.oom", m);
    }

    // 9. DiT / Sana-600M (image_gen.oom with NO bias tensors!)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "image_gen";
        m.cfg.set("n_embd", 256); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 4);
        m.cfg.set("head_dim", 64); m.cfg.set("n_ff", 512);
        m.cfg.set("input_dim", 32); m.cfg.set("patch_dim", 48);
        add_tensor(m, "patch_embed.weight", {32, 256}, llmoo::DType::F16);
        add_tensor(m, "final_ln.weight",    {256},     llmoo::DType::F16);
        add_tensor(m, "unpatch.weight",     {256, 48}, llmoo::DType::F16);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "dit.blk." + std::to_string(l) + ".";
            add_tensor(m, p + "ln1.weight",      {256},      llmoo::DType::F16);
            add_tensor(m, p + "attn.qkv.weight", {256, 768}, llmoo::DType::F16);
            add_tensor(m, p + "attn.out.weight", {256, 256}, llmoo::DType::F16);
            add_tensor(m, p + "ln2.weight",      {256},      llmoo::DType::F16);
            add_tensor(m, p + "mlp.fc1.weight",  {256, 512}, llmoo::DType::F16);
            add_tensor(m, p + "mlp.fc2.weight",  {512, 256}, llmoo::DType::F16);
        }
        verify_variant("DiT-Sana-NoBias", "image_gen.oom", m);
    }

    // 10. Hunyuan (without optional QK layernorms) & Qwen-Vision (without optional biases)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "hunyuan";
        m.cfg.set("n_embd", 128); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 4);
        m.cfg.set("n_head_kv", 2); m.cfg.set("head_dim", 32); m.cfg.set("n_ff", 256);
        m.cfg.set("n_vocab", 256); m.cfg.set("n_ctx", 64);
        add_tensor(m, "model.embed_tokens.weight", {128, 256}, llmoo::DType::BF16);
        add_tensor(m, "model.norm.weight",         {128},      llmoo::DType::BF16);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            add_tensor(m, p + "input_layernorm.weight",          {128},      llmoo::DType::BF16);
            add_tensor(m, p + "self_attn.q_proj.weight",         {128, 128}, llmoo::DType::BF16);
            add_tensor(m, p + "self_attn.k_proj.weight",         {128, 64},  llmoo::DType::BF16);
            add_tensor(m, p + "self_attn.v_proj.weight",         {128, 64},  llmoo::DType::BF16);
            add_tensor(m, p + "self_attn.o_proj.weight",         {128, 128}, llmoo::DType::BF16);
            add_tensor(m, p + "post_attention_layernorm.weight", {128},      llmoo::DType::BF16);
            add_tensor(m, p + "mlp.gate_proj.weight",            {128, 256}, llmoo::DType::BF16);
            add_tensor(m, p + "mlp.up_proj.weight",              {128, 256}, llmoo::DType::BF16);
            add_tensor(m, p + "mlp.down_proj.weight",            {256, 128}, llmoo::DType::BF16);
        }
        verify_variant("Hunyuan-NoQkNorm", "hunyuan.oom", m);
    }
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "qwen_vision";
        m.cfg.set("n_embd", 64); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 4);
        m.cfg.set("head_dim", 16); m.cfg.set("n_ff", 128); m.cfg.set("n_vocab", 128);
        add_tensor(m, "v.patch_embd.weight", {64, 64});
        add_tensor(m, "v.post_ln.weight",    {64});
        add_tensor(m, "mm.0.weight",         {256, 256});
        add_tensor(m, "mm.2.weight",         {256, 128});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            add_tensor(m, p + "ln1.weight",      {64});
            add_tensor(m, p + "attn_qkv.weight", {64, 192});
            add_tensor(m, p + "attn_out.weight", {64, 64});
            add_tensor(m, p + "ln2.weight",      {64});
            add_tensor(m, p + "ffn_up.weight",   {64, 128});
            add_tensor(m, p + "ffn_down.weight", {128, 64});
        }
        verify_variant("QwenVision-NoBias", "qwen_vision.oom", m);
    }

    // 11. Muse-Glimmer (missing optional post_norm_eps/softcap/logit_scale/sliding_window in cfg!)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "muse_glimmer";
        m.cfg.set("n_embd", 64); m.cfg.set("n_layer", 4); m.cfg.set("n_head", 4);
        m.cfg.set("n_head_kv", 2); m.cfg.set("head_dim", 16); m.cfg.set("n_ff", 128);
        m.cfg.set("n_vocab", 128); m.cfg.set("n_ctx", 64);
        add_tensor(m, "token_embd.weight", {64, 128});
        add_tensor(m, "output_norm.weight", {64});
        for (int l = 0; l < 4; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {64});
            add_tensor(m, p + "attn_q.weight", {64, 64});
            add_tensor(m, p + "attn_k.weight", {64, 32});
            add_tensor(m, p + "attn_v.weight", {64, 32});
            add_tensor(m, p + "attn_gate.weight", {64, 64});
            add_tensor(m, p + "attn_q_norm.weight", {16});
            add_tensor(m, p + "attn_k_norm.weight", {16});
            add_tensor(m, p + "attn_output.weight", {64, 64});
            add_tensor(m, p + "post_attention_norm.weight", {64});
            add_tensor(m, p + "ffn_norm.weight", {64});
            add_tensor(m, p + "ffn_gate.weight", {64, 128});
            add_tensor(m, p + "ffn_up.weight", {64, 128});
            add_tensor(m, p + "ffn_down.weight", {128, 64});
            add_tensor(m, p + "post_ffw_norm.weight", {64});
        }
        verify_variant("MuseGlimmer-MinimalCfg", "muse_glimmer.oom", m);
    }

    // 12. Qwen3.5 (missing partial_rotary_factor / attn_output_gate / norm_add_one in cfg!)
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "qwen3_5";
        m.cfg.set("n_embd", 64); m.cfg.set("n_layer", 4); m.cfg.set("n_head", 4);
        m.cfg.set("n_head_kv", 2); m.cfg.set("head_dim", 16); m.cfg.set("n_ff", 128);
        m.cfg.set("n_vocab", 128); m.cfg.set("n_ctx", 64);
        m.cfg.set("linear_num_key_heads", 2); m.cfg.set("linear_key_head_dim", 16);
        m.cfg.set("linear_num_value_heads", 2); m.cfg.set("linear_value_head_dim", 16);
        add_tensor(m, "language_model.model.embed_tokens.weight", {64, 128}, llmoo::DType::BF16);
        add_tensor(m, "language_model.model.norm.weight", {64}, llmoo::DType::BF16);
        for (int l = 0; l < 4; ++l) {
            const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
            add_tensor(m, p + "input_layernorm.weight", {64}, llmoo::DType::BF16);
            add_tensor(m, p + "post_attention_layernorm.weight", {64}, llmoo::DType::BF16);
            add_tensor(m, p + "mlp.gate_proj.weight", {64, 128}, llmoo::DType::BF16);
            add_tensor(m, p + "mlp.up_proj.weight", {64, 128}, llmoo::DType::BF16);
            add_tensor(m, p + "mlp.down_proj.weight", {128, 64}, llmoo::DType::BF16);
            if ((l + 1) % 4 == 0) {
                add_tensor(m, p + "self_attn.q_proj.weight", {64, 64}, llmoo::DType::BF16);
                add_tensor(m, p + "self_attn.k_proj.weight", {64, 32}, llmoo::DType::BF16);
                add_tensor(m, p + "self_attn.v_proj.weight", {64, 32}, llmoo::DType::BF16);
                add_tensor(m, p + "self_attn.o_proj.weight", {64, 64}, llmoo::DType::BF16);
            } else {
                add_tensor(m, p + "linear_attn.in_proj_qkv.weight", {64, 96}, llmoo::DType::BF16);
            }
        }
        verify_variant("Qwen3_5-MinimalCfg", "qwen3_5.oom", m);
    }

    // 13. Embedding (qwen2/bert embedding checkpoint) & Qwen3-MoE
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "embedding";
        m.cfg.set("n_embd", 64); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 4);
        m.cfg.set("head_dim", 16); m.cfg.set("n_ff", 128); m.cfg.set("n_vocab", 128);
        add_tensor(m, "token_embd.weight", {64, 128});
        add_tensor(m, "output_norm.weight", {64});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {64});
            add_tensor(m, p + "attn_qkv.weight", {64, 192});
            add_tensor(m, p + "attn_output.weight", {64, 64});
            add_tensor(m, p + "ffn_norm.weight", {64});
            add_tensor(m, p + "ffn_gate.weight", {64, 128});
            add_tensor(m, p + "ffn_up.weight", {64, 128});
            add_tensor(m, p + "ffn_down.weight", {128, 64});
        }
        verify_variant("Embedding-Variant", "embedding.oom", m);
    }
    {
        llmoo::io::ParsedModel m;
        m.cfg.arch = "qwen3_moe";
        m.cfg.set("n_embd", 64); m.cfg.set("n_layer", 2); m.cfg.set("n_head", 4);
        m.cfg.set("n_head_kv", 2); m.cfg.set("head_dim", 16); m.cfg.set("n_ff", 48);
        m.cfg.set("n_experts", 4); m.cfg.set("n_experts_used", 2); m.cfg.set("n_vocab", 128);
        m.cfg.set("n_ctx", 64);
        add_tensor(m, "token_embd.weight", {64, 128});
        add_tensor(m, "output_norm.weight", {64});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_tensor(m, p + "attn_norm.weight", {64});
            add_tensor(m, p + "attn_q.weight", {64, 64});
            add_tensor(m, p + "attn_k.weight", {64, 32});
            add_tensor(m, p + "attn_v.weight", {64, 32});
            add_tensor(m, p + "attn_output.weight", {64, 64});
            add_tensor(m, p + "ffn_norm.weight", {64});
            add_tensor(m, p + "ffn_gate_inp.weight", {64, 4});
            add_tensor(m, p + "ffn_gate_exps.weight", {4, 64, 48});
            add_tensor(m, p + "ffn_up_exps.weight", {4, 64, 48});
            add_tensor(m, p + "ffn_down_exps.weight", {4, 48, 64});
        }
        verify_variant("Qwen3Moe-NoQkNorm", "qwen3_moe.oom", m);
    }
}

TEST(OomLspAndUseTest, ConfigLlmEndFlagFormatterCompletionHoverAndUseSyncPreservation) {
    // 1. Formatter cleans up @config(llm_end_flag, ...) in the module header & is 100% idempotent
    {
        const std::string messy =
            "#!/usr/bin/env llmoo\n"
            "@arch(\"my_chat_llm\")\n"
            "@config ( llm_end_flag , \"<end_of_turn>\" , \"<eos>\" )\n"
            "@config(llm_end_flag,\"###\")\n"
            "@use(\"models/my_chat_llm.gguf\")\n"
            "fn arch(cfg: Config) -> Arch {\n"
            "    let n_embd = cfg.int(\"n_embd\", 64);\n"
            "    let n_vocab = cfg.int(\"n_vocab\", 128);\n"
            "    weight token_embd(\"token_embd.weight\"): f32[n_embd, n_vocab];\n"
            "    weight output(\"output.weight\"): f32[n_embd, n_vocab];\n"
            "}\n"
            "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {\n"
            "    return tokens >> embedding(a.token_embd) >> linear(a.output);\n"
            "}\n";

        llmoo::oom::OomLspSession session;
        std::vector<std::string> notifs;
        const std::string uri = "file:///tmp/config_fmt_test.oom";
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"method",  "textDocument/didOpen"},
            {"params",  {{"textDocument", {{"uri", uri}, {"languageId", "oom"}, {"version", 1}, {"text", messy}}}}},
        }).dump(), notifs);

        auto fmt_resp1 = session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"id",      1},
            {"method",  "textDocument/formatting"},
            {"params",  {{"textDocument", {{"uri", uri}}}, {"options", {{"tabSize", 4}, {"insertSpaces", true}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(fmt_resp1.has_value());
        json r1 = json::parse(*fmt_resp1);
        ASSERT_TRUE(r1["result"].is_array() && !r1["result"].empty()) << r1.dump();
        const std::string formatted = r1["result"][0]["newText"].get<std::string>();

        EXPECT_NE(formatted.find(
                      "#!/usr/bin/env llmoo\n\n"
                      "@arch(\"my_chat_llm\")\n"
                      "@config(llm_end_flag, \"<end_of_turn>\", \"<eos>\")\n"
                      "@config(llm_end_flag, \"###\")\n\n"
                      "@use(\"models/my_chat_llm.gguf\")\n"
                      "fn arch(cfg: Config) -> Arch {"),
                  std::string::npos)
            << "Unexpected formatted output:\n" << formatted;

        // Re-open formatted doc and confirm exact idempotency (0 edits)
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"method",  "textDocument/didChange"},
            {"params",  {{"textDocument", {{"uri", uri}, {"version", 2}}},
                         {"contentChanges", json::array({{{"text", formatted}}})}}},
        }).dump(), notifs);
        auto fmt_resp2 = session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"id",      2},
            {"method",  "textDocument/formatting"},
            {"params",  {{"textDocument", {{"uri", uri}}}, {"options", {{"tabSize", 4}, {"insertSpaces", true}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(fmt_resp2.has_value());
        json r2 = json::parse(*fmt_resp2);
        EXPECT_TRUE(r2["result"].is_array() && r2["result"].empty()) << r2.dump();

        // Hover on @config(llm_end_flag, "<end_of_turn>", "<eos>") (line 3)
        auto hover_resp = session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"id",      3},
            {"method",  "textDocument/hover"},
            {"params",  {{"textDocument", {{"uri", uri}}}, {"position", {{"line", 3}, {"character", 10}}}}},
        }).dump(), notifs);
        ASSERT_TRUE(hover_resp.has_value());
        json hr = json::parse(*hover_resp);
        ASSERT_TRUE(hr["result"].is_object()) << hr.dump();
        const std::string md = hr["result"]["contents"]["value"].get<std::string>();
        EXPECT_NE(md.find("llm_end_flag"), std::string::npos) << md;
        EXPECT_NE(md.find("eos_ids"), std::string::npos) << md;
        EXPECT_NE(md.find("stop_sequences"), std::string::npos) << md;
        EXPECT_NE(md.find("<end_of_turn>"), std::string::npos) << md;
        EXPECT_NE(md.find("###"), std::string::npos) << md;
    }

    // 2. LSP autocomplete after `@`, inside `@config(`, and at general top level
    {
        llmoo::oom::OomLspSession session;
        std::vector<std::string> notifs;
        const std::string uri = "file:///tmp/config_comp_test.oom";
        const std::string comp_src =
            "@arch(\"c\")\n"
            "@\n"
            "@config(\n"
            "\n"
            "fn arch(cfg: Config) -> Arch {}\n"
            "fn forward(a: Arch, x: f32[B, 4]) -> f32[B, 4] { return x; }\n";
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"method",  "textDocument/didOpen"},
            {"params",  {{"textDocument", {{"uri", uri}, {"languageId", "oom"}, {"version", 1}, {"text", comp_src}}}}},
        }).dump(), notifs);

        auto req_comp = [&](int id, int line, int ch) -> json {
            auto resp = session.handle_message(json({
                {"jsonrpc", "2.0"},
                {"id",      id},
                {"method",  "textDocument/completion"},
                {"params",  {{"textDocument", {{"uri", uri}}}, {"position", {{"line", line}, {"character", ch}}}}},
            }).dump(), notifs);
            EXPECT_TRUE(resp.has_value());
            return json::parse(*resp)["result"];
        };

        auto has_label = [](const json& items, const std::string& lbl) {
            for (const auto& it : items) {
                if (it.value("label", "") == lbl) return true;
            }
            return false;
        };

        json after_at = req_comp(10, 1, 1);
        assert_no_bad_completion_kinds(after_at);
        EXPECT_TRUE(has_label(after_at, "config")) << after_at.dump();

        json inside_cfg = req_comp(11, 2, 8);
        assert_no_bad_completion_kinds(inside_cfg);
        EXPECT_TRUE(has_label(inside_cfg, "llm_end_flag")) << inside_cfg.dump();

        json top_general = req_comp(12, 3, 0);
        assert_no_bad_completion_kinds(top_general);
        EXPECT_TRUE(has_label(top_general, "@config")) << top_general.dump();
    }

    // 3. `sync_oom_use_directive` preserves `@config(...)` completely untouched across Inserted, InSync, Conflict, Applied
    {
        const std::string cfg_line = "@config(llm_end_flag, \"<end_of_turn>\", \"<eos>\", \"###\")";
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

        // 3a. Inserted (missing fn arch & missing @arch) preserves @config untouched
        const std::string src_no_arch =
            cfg_line + "\n\n"
            "@use(\"web/assets/llama2c/stories260K.bin\")\n\n" + fwd_tail;
        auto ins = llmoo::oom::sync_oom_use_directive(src_no_arch, /*apply_conflict=*/false, source_root());
        ASSERT_TRUE(ins.ok) << ins.error_message;
        EXPECT_EQ(ins.status, llmoo::oom::OomUseSyncStatus::Inserted);
        EXPECT_NE(ins.new_source.find(cfg_line + "\n"), std::string::npos) << ins.new_source;
        EXPECT_NE(ins.new_source.find("@arch(\"llama2c\")"), std::string::npos) << ins.new_source;

        // 3b. InSync on newly synthesized source
        auto synced = llmoo::oom::sync_oom_use_directive(ins.new_source, /*apply_conflict=*/false, source_root());
        ASSERT_TRUE(synced.ok) << synced.error_message;
        EXPECT_EQ(synced.status, llmoo::oom::OomUseSyncStatus::InSync);
        EXPECT_EQ(synced.new_source, ins.new_source);

        // 3c. Conflict -> Applied (--apply-use) preserves @config untouched
        const std::string stale_src =
            "@arch(\"llama2c\")\n" + cfg_line + "\n\n"
            "@use(\"web/assets/llama2c/stories260K.bin\")\n"
            "fn arch(cfg: Config) -> Arch {\n"
            "    let n_embd = cfg.int(\"n_embd\", 32);\n"
            "    weight w(\"dummy.weight\"): f32[n_embd, n_embd];\n"
            "}\n\n" + fwd_tail;
        auto conf = llmoo::oom::sync_oom_use_directive(stale_src, /*apply_conflict=*/false, source_root());
        EXPECT_FALSE(conf.ok);
        EXPECT_EQ(conf.status, llmoo::oom::OomUseSyncStatus::Conflict);

        auto applied = llmoo::oom::sync_oom_use_directive(stale_src, /*apply_conflict=*/true, source_root());
        ASSERT_TRUE(applied.ok) << applied.error_message;
        EXPECT_EQ(applied.status, llmoo::oom::OomUseSyncStatus::Applied);
        EXPECT_NE(applied.new_source.find("@arch(\"llama2c\")\n" + cfg_line + "\n\n@use(\"web/assets/llama2c/stories260K.bin\")\nfn arch("),
                  std::string::npos)
            << applied.new_source;

        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(applied.new_source, mod, pdiags))
            << llmoo::oom::format_oom_diagnostics_human(applied.new_source, pdiags);
        EXPECT_EQ(mod.llm_end_flags, (std::vector<std::string>{"<end_of_turn>", "<eos>", "###"}));
        auto tc = llmoo::oom::typecheck_oom(mod, source_root());
        EXPECT_TRUE(tc.ok) << llmoo::oom::format_oom_diagnostics_human(applied.new_source, tc.diagnostics);
        EXPECT_TRUE(tc.diagnostics.empty());
    }
}
