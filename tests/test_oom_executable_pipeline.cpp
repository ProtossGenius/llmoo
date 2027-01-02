#include <gtest/gtest.h>

#include "llmoo/io/model_io.hpp"
#include "llmoo/media/codec_registry.hpp"
#include "llmoo/model/oom_pipeline_runner.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct ScopedTempDir {
    fs::path dir;
    explicit ScopedTempDir(const std::string& tag) {
        dir = fs::temp_directory_path() / ("llmoo_exec_oom_test_" + tag);
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void write_file_str(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open());
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    ASSERT_TRUE(ofs.good());
}

bool has_diag_code(const std::vector<llmoo::oom::Diagnostic>& diags, const std::string& code) {
    for (const auto& d : diags) {
        if (d.code == code) return true;
    }
    return false;
}

} // namespace

TEST(OomExecutablePipelineTest, NormalVsExecutableStrictSeparationDiagnostics) {
    // 1. Normal .oom attempting to use `importcpp` / `weights` / `module` MUST fail with E063
    const std::string bad_normal = R"(
@arch("bad_normal")
importcpp "tokenizer" as tok;

fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 4);
    weight w("w") : f32[d, d];
}

fn forward(a: Arch, x: f32[B, d]) -> f32[B, d] {
    return x >> linear(a.w);
}
)";
    llmoo::oom::OomModule mod1;
    std::vector<llmoo::oom::Diagnostic> diags1;
    ASSERT_TRUE(llmoo::oom::parse_oom(bad_normal, mod1, diags1));
    EXPECT_FALSE(mod1.is_executable());
    auto tc1 = llmoo::oom::typecheck_oom(mod1);
    EXPECT_FALSE(tc1.ok);
    EXPECT_TRUE(has_diag_code(tc1.diagnostics, "E063"));

    // 2. Executable .oom attempting to declare `fn arch` / `fn forward` MUST fail with E064
    const std::string bad_exec = R"(
@pipeline("bad_exec")

fn arch(cfg: Config) -> Arch {
    weight w("w") : f32[4, 4];
}

fn main(req: Request) -> Response {
    return response(text="nope");
}
)";
    llmoo::oom::OomModule mod2;
    std::vector<llmoo::oom::Diagnostic> diags2;
    ASSERT_TRUE(llmoo::oom::parse_oom(bad_exec, mod2, diags2));
    EXPECT_TRUE(mod2.is_executable());
    auto tc2 = llmoo::oom::typecheck_oom(mod2);
    EXPECT_FALSE(tc2.ok);
    EXPECT_TRUE(has_diag_code(tc2.diagnostics, "E064"));
}

TEST(OomExecutablePipelineTest, LspImportCppAndPipelineCompletions) {
    ScopedTempDir tmp("lsp");
    const std::string sub_src = R"(
@arch("tiny_sub")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 4);
    weight w("w") : f32[d, d];
}
fn forward(a: Arch, x: f32[B, d]) -> f32[B, d] {
    return x >> linear(a.w);
}
)";
    write_file_str(tmp.dir / "tiny_sub.oom", sub_src);

    const std::string pipe_src = R"(@pipeline("demo_pipe")
import "tiny_sub.oom" as tiny;
importcpp "tokenizer" as tok;
weights ckpt("model.gguf");
module net = tiny(weights=ckpt);
fn main(req: Request) -> Response {
    let y = zeros([1, 4]) >> net();
    return response(text="ok");
}
)";
    llmoo::oom::OomLspSession lsp;
    const std::string uri = "file://" + (tmp.dir / "pipe.oom").string();
    auto analysis = lsp.analyze_document(uri, pipe_src);
    EXPECT_TRUE(analysis.ok);
    EXPECT_TRUE(analysis.diagnostics.empty());

    std::vector<std::string> notifs;
    auto send_req = [&](const nlohmann::json& j) -> nlohmann::json {
        auto resp = lsp.handle_message(j.dump(), notifs);
        return resp.has_value() ? nlohmann::json::parse(*resp) : nlohmann::json();
    };

    // Hover on `importcpp` line (line 2, col 12)
    auto hov = send_req({
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "textDocument/hover"},
        {"params", {{"textDocument", {{"uri", uri}}}, {"position", {{"line", 2}, {"character", 12}}}}}
    });
    ASSERT_TRUE(hov.contains("result") && !hov["result"].is_null());
    EXPECT_NE(hov["result"]["contents"]["value"].get<std::string>().find("tokenizer"), std::string::npos);

    // Completions inside `fn main` include pipeline module `net` and codec `tok`
    auto comp = send_req({
        {"jsonrpc", "2.0"}, {"id", 2}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", uri}}}, {"position", {{"line", 6}, {"character", 30}}}}}
    });
    ASSERT_TRUE(comp.contains("result") && comp["result"].is_array());
    bool found_net = false, found_tok = false;
    for (const auto& item : comp["result"]) {
        const std::string lbl = item.value("label", "");
        if (lbl == "net") found_net = true;
        if (lbl == "tok") found_tok = true;
    }
    EXPECT_TRUE(found_net);
    EXPECT_TRUE(found_tok);

    // Completions right after `importcpp "` include built-in generic codecs
    const std::string editing_src = "importcpp \"\"\n@pipeline(\"p\")\nfn main(req: Request) -> Response { return response(text=\"\"); }\n";
    (void)lsp.analyze_document(uri, editing_src);
    auto cpp_comp = send_req({
        {"jsonrpc", "2.0"}, {"id", 3}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", uri}}}, {"position", {{"line", 0}, {"character", 11}}}}}
    });
    ASSERT_TRUE(cpp_comp.contains("result") && cpp_comp["result"].is_array());
    bool found_video_muxer = false, found_image_codec = false;
    for (const auto& item : cpp_comp["result"]) {
        const std::string lbl = item.value("label", "");
        if (lbl == "video_muxer") found_video_muxer = true;
        if (lbl == "image_codec") found_image_codec = true;
    }
    EXPECT_TRUE(found_video_muxer);
    EXPECT_TRUE(found_image_codec);
}

TEST(OomExecutablePipelineTest, MultiFileSharedWeightsAndOnDemandUnload) {
    ScopedTempDir tmp("multifile");

    // Create 2 normal sub-.oom files:
    //   enc.oom: y = x @ w_enc  (2x2 -> [1, 2])
    //   head.oom: z = y @ w_head (2x2 -> [1, 2])
    //   post.oom: out = z @ w_post (2x2 -> [1, 2])
    write_file_str(tmp.dir / "enc.oom", R"(
@arch("tiny_enc")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 2);
    weight w_enc("w_enc") : f32[d, d];
}
fn forward(a: Arch, x: f32[B, d]) -> f32[B, d] {
    return x >> linear(a.w_enc);
}
)");
    write_file_str(tmp.dir / "head.oom", R"(
@arch("tiny_head")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 2);
    weight w_head("w_head") : f32[d, d];
}
fn forward(a: Arch, x: f32[B, d]) -> f32[B, d] {
    return x >> linear(a.w_head);
}
)");
    write_file_str(tmp.dir / "post.oom", R"(
@arch("tiny_post")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 2);
    weight w_post("w_post") : f32[d, d];
}
fn forward(a: Arch, x: f32[B, d]) -> f32[B, d] {
    return x >> linear(a.w_post);
}
)");

    // Save ckpt_a.gguf holding BOTH w_enc and w_head (shared backend test)
    // llmoo linear weight shape: [in_features=2, out_features=2], row-major [out, in] in GGUF:
    //   w_enc  = [[2, 0], [0, 3]]
    //   w_head = [[1, 1], [0, 1]]  -> out0 = 1*y0 + 1*y1, out1 = 0*y0 + 1*y1
    llmoo::ModelConfig cfg;
    cfg.arch = "tiny_enc";
    cfg.set("arch", "tiny_enc");
    cfg.set("n_embd", 2);
    llmoo::VocabData vocab;
    std::string err;
    ASSERT_TRUE(llmoo::io::save_model_file(
        (tmp.dir / "ckpt_a.gguf").string(),
        llmoo::io::ModelFileFormat::GGUF,
        cfg,
        vocab,
        {
            {"w_enc",  {2, 2}, {2.0f, 0.0f, 0.0f, 3.0f}},
            {"w_head", {2, 2}, {1.0f, 1.0f, 0.0f, 1.0f}},
        },
        &err)) << err;

    // Save ckpt_b.gguf holding w_post = [[10, 0], [0, -1]] (on_demand + unload test)
    llmoo::ModelConfig cfg_b;
    cfg_b.arch = "tiny_post";
    cfg_b.set("arch", "tiny_post");
    cfg_b.set("n_embd", 2);
    ASSERT_TRUE(llmoo::io::save_model_file(
        (tmp.dir / "ckpt_b.gguf").string(),
        llmoo::io::ModelFileFormat::GGUF,
        cfg_b,
        vocab,
        {
            {"w_post", {2, 2}, {10.0f, 0.0f, 0.0f, -1.0f}},
        },
        &err)) << err;

    // Executable pipeline model.oom
    write_file_str(tmp.dir / "model.oom", R"(
@pipeline("multi_ckpt_test")
@service("custom", endpoint="/v1/test")
@bundle(match=["ckpt_a.gguf"])

import "enc.oom" as enc_mod;
import "head.oom" as head_mod;
import "post.oom" as post_mod;

weights shared_w("ckpt_a*.gguf", residency="resident");
weights lazy_w("ckpt_b*.gguf", residency="on_demand");

module enc  = enc_mod(weights=shared_w, n_embd=2);
module head = head_mod(weights=shared_w, n_embd=2);
module post = post_mod(weights=lazy_w, n_embd=2);

fn main(req: Request, state: State) -> Response {
    let x = tensor([1.0, 2.0], shape=[1, 2]);
    let h = x >> enc() >> head();
    let y = h >> post();
    unload(lazy_w);
    let step = state.int("step", 0) + 1;
    return response(
        text="done",
        out=y,
        state={"step": step, "last": y}
    );
}
)");

    // Verify generic bundle discovery picks up `<tmp>/model.oom`
    llmoo::PipelineEntry matched;
    std::string disk_oom;
    ASSERT_TRUE(llmoo::OomPipelineRunner::match_bundle_pipeline(tmp.dir.string(), matched, &disk_oom));
    EXPECT_EQ(fs::path(disk_oom).filename().string(), "model.oom");
    EXPECT_EQ(matched.service_kind, "custom");

    // Init runner on CPU backend (fast, deterministic)
    llmoo::OomPipelineRunner runner;
    ASSERT_TRUE(runner.init_from_file(disk_oom, tmp.dir.string(), "cpu", {}, &err)) << err;
    EXPECT_TRUE(runner.is_weight_loaded("shared_w"));
    EXPECT_FALSE(runner.is_weight_loaded("lazy_w"));

    // Run pipeline:
    //   x = [1, 2]
    //   enc:  [2*1, 3*2] = [2, 6]
    //   head: [1*2 + 1*6, 0*2 + 1*6] = [8, 6]
    //   post: [10*8, -1*6] = [80, -6]
    llmoo::PipelineRequest req;
    llmoo::PipelineResponse resp;
    ASSERT_TRUE(runner.run(req, resp, &err)) << err;
    EXPECT_EQ(resp.text, "done");
    EXPECT_FALSE(runner.is_weight_loaded("lazy_w")); // unloaded inside fn main!
    EXPECT_TRUE(runner.is_weight_loaded("shared_w"));

    ASSERT_TRUE(resp.extra_fields.count("out") > 0);
    const auto& out_t = resp.extra_fields["out"].tensor_val;
    ASSERT_EQ(out_t.f32.size(), 2u);
    EXPECT_NEAR(out_t.f32[0], 80.0f, 1e-4f);
    EXPECT_NEAR(out_t.f32[1], -6.0f, 1e-4f);

    ASSERT_TRUE(resp.outgoing_state.count("step") > 0);
    EXPECT_EQ(resp.outgoing_state["step"].as_int(), 1);
}

TEST(OomExecutablePipelineTest, BuiltinImportCppCodecsRoundTrip) {
    ScopedTempDir tmp("codecs");

    // Create a minimal HF tokenizer.json for `importcpp "tokenizer";`
    write_file_str(tmp.dir / "tokenizer.json", R"({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<bos>": 0,
      "h": 1,
      "e": 2,
      "l": 3,
      "o": 4,
      "he": 5,
      "ll": 6,
      "hello": 7
    },
    "merges": [
      "h e",
      "l l"
    ]
  },
  "added_tokens": [
    {"id": 0, "content": "<bos>", "special": true}
  ]
})");

    const std::string pipe_src = R"(
@pipeline("codec_test")
importcpp "tokenizer" as tok;
importcpp "image_codec" as img;
importcpp "audio_codec" as aud;

weights tok_dir("tokenizer.json");

fn main(req: Request) -> Response {
    // 1. Tokenizer encode -> decode
    let ids = "hello" >> tok(weights=tok_dir, mode="encode", add_bos=true, bos_id=0);
    let decoded_txt = ids >> tok(weights=tok_dir, mode="decode");

    // 2. Image encode -> decode (4x4 RGB)
    let rgb = full([1, 4, 4, 3], 0.5);
    let png = rgb >> img(mode="encode");
    let rgb_rt = png >> img(mode="decode");

    // 3. Audio WAV encode -> decode (1600 samples mono 16kHz)
    let t = arange(0, 1600) * (2.0 * 3.14159265 * 440.0 / 16000.0);
    let pcm = sin(t) * 0.5;
    let wav = pcm >> aud(mode="encode_wav", sample_rate=16000);
    let pcm_rt = wav >> aud(mode="decode_wav", sample_rate=16000);

    return response(
        text=decoded_txt,
        image_png=png,
        audio_wav=wav,
        rgb_rt=rgb_rt,
        pcm_rt=pcm_rt,
        ids=ids
    );
}
)";
    llmoo::OomPipelineRunner runner;
    std::string err;
    ASSERT_TRUE(runner.init_from_source(pipe_src, tmp.dir.string(), tmp.dir.string(), "cpu", {}, &err)) << err;

    llmoo::PipelineRequest req;
    llmoo::PipelineResponse resp;
    ASSERT_TRUE(runner.run(req, resp, &err)) << err;

    // Verify tokenizer round-trip
    EXPECT_NE(resp.text.find("hello"), std::string::npos);
    ASSERT_TRUE(resp.extra_fields.count("ids") > 0);
    EXPECT_GE(resp.extra_fields["ids"].tensor_val.i32.size(), 2u);
    EXPECT_EQ(resp.extra_fields["ids"].tensor_val.i32[0], 0); // BOS

    // Verify PNG magic and decoded RGB values (~0.5)
    ASSERT_GE(resp.image_png.size(), 8u);
    EXPECT_EQ(resp.image_png[0], 0x89);
    EXPECT_EQ(resp.image_png[1], 'P');
    EXPECT_EQ(resp.image_png[2], 'N');
    EXPECT_EQ(resp.image_png[3], 'G');
    const auto& rgb_rt = resp.extra_fields["rgb_rt"].tensor_val;
    ASSERT_EQ(rgb_rt.dims, (std::vector<int64_t>{4, 4, 3}));
    EXPECT_NEAR(rgb_rt.f32[0], 128.0f / 255.0f, 0.01f);

    // Verify WAV magic and decoded PCM length & accuracy
    ASSERT_GE(resp.audio_wav.size(), 44u);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(resp.audio_wav.data()), 4), "RIFF");
    const auto& pcm_rt = resp.extra_fields["pcm_rt"].tensor_val;
    ASSERT_EQ(pcm_rt.f32.size(), 1600u);
    EXPECT_NEAR(pcm_rt.f32[10], std::sin(10.0f * 2.0f * 3.14159265f * 440.0f / 16000.0f) * 0.5f, 1e-3f);
}

TEST(OomExecutablePipelineTest, ImportCppDynamicDylibAndJitCppSource) {
    ScopedTempDir tmp("cpp_jit");

    // 1. Write a standalone C++ source codec file implementing llmoo_codec_plugin_v1
    const std::string custom_cpp = R"(
#include "llmoo/media/codec_plugin_abi.hpp"
#include <cstring>
#include <vector>

namespace {
struct ScaleHandle { int dummy = 0; };
llmoo_codec_handle_t* sc_create(const char*, size_t, const llmoo_codec_host_api_v1*) {
    return reinterpret_cast<llmoo_codec_handle_t*>(new ScaleHandle());
}
void sc_destroy(llmoo_codec_handle_t* h) {
    delete reinterpret_cast<ScaleHandle*>(h);
}
int32_t sc_process(llmoo_codec_handle_t*,
                   const llmoo_c_tensor_view_t* inputs,
                   size_t                       n_inputs,
                   const char*,
                   size_t,
                   const llmoo_codec_host_api_v1*,
                   llmoo_codec_tensor_sink_fn   out_sink,
                   void*                        out_ctx,
                   llmoo_c_bytes_sink_fn,
                   void*) {
    if (!inputs || n_inputs == 0 || !inputs[0].data || !out_sink) return 0;
    const size_t n = inputs[0].byte_size / sizeof(float);
    const auto* src = reinterpret_cast<const float*>(inputs[0].data);
    std::vector<float> dst(n);
    for (size_t i = 0; i < n; ++i) dst[i] = src[i] * 3.5f + 1.0f;
    return out_sink(out_ctx, "scaled", inputs[0].dims, inputs[0].n_dims, 0,
                    dst.data(), dst.size() * sizeof(float));
}
} // namespace

extern "C" const llmoo_codec_plugin_v1* llmoo_codec_plugin_entry(void) {
    static const llmoo_codec_plugin_v1 kPlugin = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_plugin_v1),
        "jit_affine_scaler",
        "JIT Affine Scaler Test Codec",
        LLMOO_CODEC_ROLE_BOTH,
        LLMOO_CODEC_MODALITY_TEXT_COND,
        "*",
        100,
        &sc_create,
        &sc_destroy,
        nullptr,
        &sc_process,
    };
    return &kPlugin;
}
)";
    write_file_str(tmp.dir / "affine_codec.cpp", custom_cpp);

    // 2. Import BOTH the JIT-compiled `.cpp` codec AND the prebuilt `.dylib`/`.so` test codec
    const std::string dylib_path = LLMOO_CODEC_CUSTOM_TEST_PATH;
    const std::string pipe_src =
        "@pipeline(\"cpp_codec_pipeline\")\n"
        "importcpp \"./affine_codec.cpp\" as affine;\n"
        "importcpp \"" + dylib_path + "\" as custom_dso;\n"
        "fn main(req: Request) -> Response {\n"
        "    let x = tensor([2.0, -4.0, 6.0], shape=[1, 3]);\n"
        "    let y = x >> affine();\n"
        "    return response(text=\"jit_ok\", y=y);\n"
        "}\n";

    llmoo::OomPipelineRunner runner;
    std::string err;
    ASSERT_TRUE(runner.init_from_source(pipe_src, tmp.dir.string(), tmp.dir.string(), "cpu", {}, &err)) << err;

    llmoo::PipelineRequest req;
    llmoo::PipelineResponse resp;
    ASSERT_TRUE(runner.run(req, resp, &err)) << err;
    EXPECT_EQ(resp.text, "jit_ok");
    ASSERT_TRUE(resp.extra_fields.count("y") > 0);
    const auto& y = resp.extra_fields["y"].tensor_val;
    ASSERT_EQ(y.f32.size(), 3u);
    EXPECT_NEAR(y.f32[0],  2.0f * 3.5f + 1.0f, 1e-5f);
    EXPECT_NEAR(y.f32[1], -4.0f * 3.5f + 1.0f, 1e-5f);
    EXPECT_NEAR(y.f32[2],  6.0f * 3.5f + 1.0f, 1e-5f);
}
