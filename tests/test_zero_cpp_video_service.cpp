#include <gtest/gtest.h>

#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/model/oom_pipeline_runner.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/oom/typechecker.hpp"
#include "llmoo/server/model_pool.hpp"
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct ScopedTempDir {
    fs::path dir;
    explicit ScopedTempDir(const std::string& tag) {
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / ("llmoo_zero_cpp_vid_" + tag + "_" + std::to_string(now_ns));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

struct ScopedCwd {
    fs::path orig;
    explicit ScopedCwd(const fs::path& target) {
        orig = fs::current_path();
        fs::current_path(target);
    }
    ~ScopedCwd() {
        std::error_code ec;
        fs::current_path(orig, ec);
    }
};

void write_text_file(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Cannot write " << p;
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    ASSERT_TRUE(ofs.good());
}

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct RawStTensor {
    std::string          name;
    std::vector<int64_t> shape; // PyTorch order
    std::vector<float>   data;
};

void write_raw_safetensors(const fs::path&                 path,
                           const std::vector<RawStTensor>& tensors,
                           const json&                     metadata = json::object()) {
    fs::create_directories(path.parent_path());
    json hdr = json::object();
    if (!metadata.empty()) hdr["__metadata__"] = metadata;

    uint64_t offset = 0;
    for (const auto& t : tensors) {
        const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        hdr[t.name] = {
            {"dtype", "F32"},
            {"shape", t.shape},
            {"data_offsets", json::array({offset, offset + nbytes})},
        };
        offset += nbytes;
    }
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Cannot write safetensors " << path;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        if (!t.data.empty()) {
            ofs.write(reinterpret_cast<const char*>(t.data.data()),
                      static_cast<std::streamsize>(t.data.size() * sizeof(float)));
        }
    }
    ASSERT_TRUE(ofs.good());
}

std::string source_root() {
#ifdef LLMOO_SOURCE_DIR
    return std::string(LLMOO_SOURCE_DIR);
#else
    return ".";
#endif
}

} // namespace

// ============================================================================
// 1. Brand-new multi-file video model served end-to-end with ZERO C++ changes
// ============================================================================
TEST(ZeroCppVideoServiceTest, BrandNewMultiFileVideoModelServedWithZeroCppChanges) {
    ScopedTempDir tmp("aurora");
    const fs::path bundle = tmp.dir / "custom_aurora_video";
    fs::create_directories(bundle / "text_encoders");
    fs::create_directories(bundle / "diffusion_models");
    fs::create_directories(bundle / "vae");

    // 1. Sub-module .oom files (completely unknown to C++!)
    write_text_file(bundle / "text_enc.oom", R"oom(
@arch("aurora_te")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 8);
    let n_vocab = cfg.int("n_vocab", 32);
    weight emb("aurora_te.emb.weight"): f32[d, n_vocab];
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.d] {
    return tokens >> embedding(a.emb);
}
)oom");

    write_text_file(bundle / "denoiser.oom", R"oom(
@arch("aurora_den")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 8);
    weight w("aurora_den.proj.weight"): f32[d, d];
    weight b("aurora_den.proj.bias"):   f32[d];
}
fn forward(a: Arch, x: f32[.., a.d], cond: f32[.., a.d]) -> f32[.., a.d] {
    return (x >> linear(a.w, a.b)) + cond;
}
)oom");

    write_text_file(bundle / "vae_dec.oom", R"oom(
@arch("aurora_vae")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 8);
    weight dec_w("aurora_vae.dec.weight"): f32[d, 3];
    weight dec_b("aurora_vae.dec.bias"):   f32[3];
}
fn forward(a: Arch, z: f32[.., a.d]) -> f32[.., 3] {
    return (z >> linear(a.dec_w, a.dec_b)) >> sigmoid();
}
)oom");

    // 2. Tiny Safetensors weights + minimal HF tokenizer.json
    write_text_file(bundle / "text_encoders" / "tokenizer.json", R"json({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<bos>": 0,
      "a": 1, "u": 2, "r": 3, "o": 4, "s": 5, "n": 6, "w": 7, "v": 8, "e": 9, " ": 10,
      "aurora": 11, "sunrise": 12, "wave": 13, "alt": 14
    },
    "merges": []
  },
  "added_tokens": [{"id": 0, "content": "<bos>", "special": true}]
})json");

    std::vector<float> emb_data(32 * 8, 0.0f);
    for (int v = 0; v < 32; ++v) {
        for (int c = 0; c < 8; ++c) {
            emb_data[static_cast<size_t>(v) * 8 + c] = 0.05f * static_cast<float>((v + c) % 7 + 1);
        }
    }
    write_raw_safetensors(bundle / "text_encoders" / "aurora_te.safetensors", {
        {"aurora_te.emb.weight", {32, 8}, emb_data},
    });

    std::vector<float> den_w(8 * 8, 0.0f);
    for (int i = 0; i < 8; ++i) den_w[static_cast<size_t>(i) * 8 + i] = 0.5f;
    write_raw_safetensors(bundle / "diffusion_models" / "aurora_dit.safetensors", {
        {"aurora_den.proj.weight", {8, 8}, den_w},
        {"aurora_den.proj.bias",   {8},    std::vector<float>(8, 0.1f)},
    });

    std::vector<float> vae_w(3 * 8, 0.0f);
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < 8; ++k) vae_w[static_cast<size_t>(c) * 8 + k] = (k % 3 == c) ? 0.4f : -0.1f;
    }
    write_raw_safetensors(bundle / "vae" / "aurora_vae.safetensors", {
        {"aurora_vae.dec.weight", {3, 8}, vae_w},
        {"aurora_vae.dec.bias",   {3},    {0.0f, 0.1f, -0.1f}},
    });

    // 3. Executable pipeline `model.oom` (brand-new name "custom-aurora-v1" never mentioned in C++!)
    write_text_file(bundle / "model.oom", R"oom(
@pipeline("custom-aurora-v1")
@service("video", endpoint="/v1/videos/generations", width=64, height=64, frames=5, fps=12)
@bundle(match=["diffusion_models/*aurora*.safetensors"])

import "text_enc.oom" as te_mod;
import "denoiser.oom" as den_mod;
import "vae_dec.oom" as vae_mod;

importcpp "tokenizer" as tok;
importcpp "image_codec" as img_codec;
importcpp "video_muxer" as muxer;

weights te_w("text_encoders/*.safetensors", residency="resident");
weights dit_w("diffusion_models/*.safetensors", residency="resident");
weights vae_w("vae/*.safetensors", residency="on_demand");

module text_encoder = te_mod(weights=te_w, slice_last_token=false, n_embd=8, n_vocab=32);
module denoiser     = den_mod(weights=dit_w, n_embd=8);
module vae_dec      = vae_mod(weights=vae_w, n_embd=8);

fn main(req: Request, state: State) -> Response {
    let t0 = time_ms();
    let prompt = req.str("prompt", "aurora");
    let w = max(16, req.int("width", 64));
    let h = max(16, req.int("height", 64));
    let f = max(2, req.int("frames", 5));
    let fps = float(max(1, req.int("fps", 12)));
    let seed = req.int("seed", 42);
    let reuse_req = req.bool("reuse_last_frame", true);

    let ids = tok(prompt, weights=te_w, add_bos=true, bos_id=0, max_len=32);
    let txt_emb = text_encoder(ids);
    let cond_vec = reduce_mean(txt_emb, axis=0, keepdim=true);

    let hw = h * w;
    let mut lat = randn([f, hw, 8], seed=seed) * 0.25;
    let can_reuse = reuse_req && state.has("tail_latent") &&
                    (state.int("width", 0) == w) && (state.int("height", 0) == h);
    if can_reuse {
        let prev_tail = reshape(state.tensor("tail_latent"), [1, hw, 8]);
        lat = scatter_slice(lat, prev_tail, 0, axis=0);
    }

    let cond_grid = repeat(cond_vec, f * hw, axis=0);
    let mut x = reshape(lat, [f * hw, 8]);
    for step in 0..2 {
        x = denoiser(x, cond_grid);
    }
    let lat_out = reshape(x, [f, hw, 8]);
    let tail_latent = slice(lat_out, f - 1, 1, axis=0);

    let rgb = reshape(vae_dec(x), [f, h, w, 3]);
    unload(vae_w);

    let tail_png = img_codec(rgb, frame_idx=-1);
    let video_mp4 = muxer(rgb, fps=fps);
    let total_sec = (time_ms() - t0) / 1000.0;

    return response(
        video_mp4=video_mp4,
        tail_png=tail_png,
        width=w,
        height=h,
        frames=f,
        fps=fps,
        reused_prev_tail=can_reuse,
        timings={"total_sec": total_sec},
        state={"tail_latent": tail_latent, "width": w, "height": h}
    );
}
)oom");

    // 4. Load the bundle directory directly via generic ServerModelPool::load_model!
    llmoo::ServerModelPool pool(900, /*start_sweeper=*/false);
    llmoo::ModelLoadRequest lreq;
    lreq.model_path        = bundle.string();
    lreq.preferred_backend = "cpu";
    std::string loaded_id;
    bool reused = false;
    std::string err;
    ASSERT_TRUE(pool.load_model(lreq, loaded_id, reused, &err)) << err;
    EXPECT_EQ(loaded_id, "custom-aurora-v1");
    EXPECT_FALSE(reused);

    // 5. Start live httplib::Server on 127.0.0.1 ephemeral port 0 (NEVER bind port 8788!)
    httplib::Server svr;
    llmoo::ServerPortalOptions portal_opts;
    portal_opts.media_temp_dir = (tmp.dir / "media").string();
    llmoo::register_server_pool_routes(svr, pool, nullptr, &portal_opts);

    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread server_thread([&svr]() { svr.listen_after_bind(); });
    struct ServerStopGuard {
        httplib::Server& s;
        std::thread&     t;
        ~ServerStopGuard() {
            s.stop();
            if (t.joinable()) t.join();
        }
    } stop_guard{svr, server_thread};

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(60, 0);

    // (a) GET /api/v1/video/state
    {
        auto r = cli.Get("/api/v1/video/state");
        ASSERT_TRUE(r && r->status == 200);
        auto j = json::parse(r->body);
        EXPECT_TRUE(j["ok"].get<bool>());
        EXPECT_TRUE(j["ready"].get<bool>());
        EXPECT_EQ(j["engine"].get<std::string>(), "custom-aurora-v1");
        EXPECT_EQ(j["model"].get<std::string>(), "custom-aurora-v1");
        EXPECT_FALSE(j["has_tail_frame"].get<bool>());
        EXPECT_EQ(j["defaults"]["width"].get<int>(), 64);
        EXPECT_EQ(j["defaults"]["height"].get<int>(), 64);
        EXPECT_EQ(j["defaults"]["frames"].get<int>(), 5);
        EXPECT_EQ(j["defaults"]["fps"].get<int>(), 12);
    }

    // (b) GET /v1/models lists custom-aurora-v1
    {
        auto r = cli.Get("/v1/models");
        ASSERT_TRUE(r && r->status == 200);
        auto j = json::parse(r->body);
        bool found = false;
        for (const auto& m : j["data"]) {
            if (m["id"].get<std::string>() == "custom-aurora-v1") found = true;
        }
        EXPECT_TRUE(found);
    }

    // (c) POST /v1/videos/generations Clip #1 (fresh generation)
    std::string clip1_tail_id;
    {
        json body = {{"prompt", "aurora sunrise"}, {"seed", 11}};
        auto r = cli.Post("/v1/videos/generations", body.dump(), "application/json");
        ASSERT_TRUE(r) << "HTTP request failed";
        ASSERT_EQ(r->status, 200) << r->body;
        auto j = json::parse(r->body);
        EXPECT_EQ(j["model"].get<std::string>(), "custom-aurora-v1");
        EXPECT_EQ(j["engine"].get<std::string>(), "custom-aurora-v1");
        EXPECT_FALSE(j["reused_prev_tail"].get<bool>());
        EXPECT_TRUE(j["has_tail_frame"].get<bool>());
        clip1_tail_id = j["tail_id"].get<std::string>();
        ASSERT_FALSE(clip1_tail_id.empty());
        EXPECT_EQ(j["active_tail_id"].get<std::string>(), clip1_tail_id);
        ASSERT_EQ(j["data"].size(), 1u);
        EXPECT_EQ(j["data"][0]["width"].get<int>(), 64);
        EXPECT_EQ(j["data"][0]["height"].get<int>(), 64);
        EXPECT_EQ(j["data"][0]["frames"].get<int>(), 5);
        EXPECT_EQ(j["data"][0]["fps"].get<int>(), 12);

        // Verify playable MP4 (ftyp box) via /api/v1/media/<id>
        const std::string vid_url = j["data"][0]["url"].get<std::string>();
        ASSERT_FALSE(vid_url.empty());
        auto mr = cli.Get(vid_url.c_str());
        ASSERT_TRUE(mr && mr->status == 200);
        ASSERT_GT(mr->body.size(), 64u);
        EXPECT_NE(mr->body.find("ftyp"), std::string::npos);

        // Verify tail PNG (\x89PNG) via tail_frame_url
        const std::string png_url = j["tail_frame_url"].get<std::string>();
        ASSERT_FALSE(png_url.empty());
        auto pr = cli.Get(png_url.c_str());
        ASSERT_TRUE(pr && pr->status == 200);
        ASSERT_GE(pr->body.size(), 8u);
        EXPECT_EQ(static_cast<uint8_t>(pr->body[0]), 0x89);
        EXPECT_EQ(pr->body[1], 'P');
        EXPECT_EQ(pr->body[2], 'N');
        EXPECT_EQ(pr->body[3], 'G');
    }

    // (d) POST /v1/videos/generations Clip #2 (default tail continuation from Clip #1)
    std::string clip2_tail_id;
    {
        json body = {{"prompt", "aurora wave"}, {"seed", 22}};
        auto r = cli.Post("/v1/videos/generations", body.dump(), "application/json");
        ASSERT_TRUE(r && r->status == 200) << (r ? r->body : "");
        auto j = json::parse(r->body);
        EXPECT_TRUE(j["reused_prev_tail"].get<bool>());
        EXPECT_EQ(j["parent_tail_id"].get<std::string>(), clip1_tail_id);
        clip2_tail_id = j["tail_id"].get<std::string>();
        ASSERT_FALSE(clip2_tail_id.empty());
        EXPECT_NE(clip2_tail_id, clip1_tail_id);
        EXPECT_EQ(j["active_tail_id"].get<std::string>(), clip2_tail_id);
    }

    // (e) Branching regeneration from Clip #1 with set_as_latest_tail=false
    {
        json body = {
            {"prompt", "aurora alt"},
            {"from_tail_id", clip1_tail_id},
            {"set_as_latest_tail", false},
            {"seed", 33},
        };
        auto r = cli.Post("/v1/videos/generations", body.dump(), "application/json");
        ASSERT_TRUE(r && r->status == 200) << (r ? r->body : "");
        auto j = json::parse(r->body);
        EXPECT_TRUE(j["reused_prev_tail"].get<bool>());
        EXPECT_EQ(j["parent_tail_id"].get<std::string>(), clip1_tail_id);
        EXPECT_EQ(j["active_tail_id"].get<std::string>(), clip2_tail_id);
    }

    // (f) HTTP 409 Conflict on unknown from_tail_id
    {
        json body = {{"prompt", "aurora bad"}, {"from_tail_id", "tstate_does_not_exist"}};
        auto r = cli.Post("/v1/videos/generations", body.dump(), "application/json");
        ASSERT_TRUE(r);
        EXPECT_EQ(r->status, 409);
    }

    // (g) POST /api/v1/video/set_active_tail (valid & 404)
    {
        auto r_ok = cli.Post("/api/v1/video/set_active_tail",
                             json({{"tail_id", clip1_tail_id}}).dump(), "application/json");
        ASSERT_TRUE(r_ok && r_ok->status == 200);
        auto j = json::parse(r_ok->body);
        EXPECT_EQ(j["active_tail_id"].get<std::string>(), clip1_tail_id);

        auto r_404 = cli.Post("/api/v1/video/set_active_tail",
                              json({{"tail_id", "missing_id"}}).dump(), "application/json");
        ASSERT_TRUE(r_404);
        EXPECT_EQ(r_404->status, 404);
    }

    // (h) POST /api/v1/video/reset_tail (clear_all=true)
    {
        auto r = cli.Post("/api/v1/video/reset_tail",
                          json({{"clear_all", true}}).dump(), "application/json");
        ASSERT_TRUE(r && r->status == 200);
        auto j = json::parse(r->body);
        EXPECT_FALSE(j["has_tail_frame"].get<bool>());
        EXPECT_EQ(j["snapshot_count"].get<int>(), 0);
    }
}

// ============================================================================
// 2. Built-in LTX-2.5 & MiniMax-H3 executable pipelines typecheck & bundle match
// ============================================================================
TEST(ZeroCppVideoServiceTest, BuiltinLtx25AndMiniMaxH3ExecutablePipelinesTypecheckAndMatchBundles) {
    const fs::path arch_pipe_dir = fs::path(source_root()) / "arch" / "pipelines";
    const std::vector<std::string> files = {"ltx2_5.oom", "minimax_h3.oom"};

    // (a) Disk parse, typecheck (0 errors, 0 warnings), and OomLspSession diagnostics (0 diagnostics)
    llmoo::oom::OomLspSession lsp;
    for (const auto& fn : files) {
        const fs::path p = arch_pipe_dir / fn;
        ASSERT_TRUE(fs::is_regular_file(p)) << "Missing pipeline file: " << p;
        const std::string src = read_text_file(p);
        ASSERT_FALSE(src.empty());

        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(src, mod, pdiags))
            << llmoo::oom::format_oom_diagnostics_human(src, pdiags, fn);
        EXPECT_TRUE(mod.is_executable());

        auto tc = llmoo::oom::typecheck_oom(mod, arch_pipe_dir.string());
        EXPECT_TRUE(tc.ok) << llmoo::oom::format_oom_diagnostics_human(src, tc.diagnostics, fn);
        EXPECT_TRUE(tc.diagnostics.empty()) << llmoo::oom::format_oom_diagnostics_human(src, tc.diagnostics, fn);

        auto analysis = lsp.analyze_document("file://" + p.string(), src);
        EXPECT_TRUE(analysis.ok);
        EXPECT_TRUE(analysis.diagnostics.empty())
            << llmoo::oom::format_oom_diagnostics_human(src, analysis.diagnostics, fn);
    }

    // (b) Embedded ArchRegistry pipelines resolve relative `../` imports even from an unrelated /tmp CWD!
    ScopedTempDir tmp("cwd_check");
    {
        ScopedCwd cwd_guard(tmp.dir);
        for (const char* pname : {"ltx-2.5", "minimax-h3"}) {
            const auto* entry = llmoo::ArchRegistry::instance().find_pipeline(pname);
            ASSERT_NE(entry, nullptr) << "Missing embedded pipeline: " << pname;
            EXPECT_EQ(entry->service_kind, "video");
            EXPECT_EQ(entry->endpoint, "/v1/videos/generations");
            EXPECT_EQ(entry->base_dir, "pipelines");

            llmoo::oom::OomModule mod;
            std::vector<llmoo::oom::Diagnostic> pdiags;
            ASSERT_TRUE(llmoo::oom::parse_oom(entry->source, mod, pdiags));
            auto tc = llmoo::oom::typecheck_oom(mod, entry->base_dir);
            EXPECT_TRUE(tc.ok) << llmoo::oom::format_oom_diagnostics_human(entry->source, tc.diagnostics, pname);
            EXPECT_TRUE(tc.diagnostics.empty())
                << llmoo::oom::format_oom_diagnostics_human(entry->source, tc.diagnostics, pname);
        }
    }

    // (c) Generic resolve_bundle_for_path on mock LTX-2.5 & MiniMax-H3 directories AND checkpoint paths
    const fs::path mock_ltx = tmp.dir / "mock_ltx25";
    const fs::path mock_h3  = tmp.dir / "mock_h3";
    write_text_file(mock_ltx / "diffusion_models" / "ltx-2.5-19b-dev.safetensors", "stub");
    write_text_file(mock_h3  / "diffusion_models" / "minimax_h3_33b.safetensors", "stub");

    {
        std::string bdir, odisk;
        llmoo::PipelineEntry pe;
        ASSERT_TRUE(llmoo::OomPipelineRunner::resolve_bundle_for_path(mock_ltx.string(), bdir, pe, &odisk));
        ASSERT_FALSE(pe.names.empty());
        EXPECT_EQ(pe.names.front(), "ltx-2.5");
        EXPECT_EQ(fs::weakly_canonical(bdir), fs::weakly_canonical(mock_ltx));

        ASSERT_TRUE(llmoo::OomPipelineRunner::resolve_bundle_for_path(
            (mock_ltx / "diffusion_models" / "ltx-2.5-19b-dev.safetensors").string(), bdir, pe, &odisk));
        EXPECT_EQ(pe.names.front(), "ltx-2.5");
        EXPECT_EQ(fs::weakly_canonical(bdir), fs::weakly_canonical(mock_ltx));
    }
    {
        std::string bdir, odisk;
        llmoo::PipelineEntry pe;
        ASSERT_TRUE(llmoo::OomPipelineRunner::resolve_bundle_for_path(mock_h3.string(), bdir, pe, &odisk));
        ASSERT_FALSE(pe.names.empty());
        EXPECT_EQ(pe.names.front(), "minimax-h3");
        EXPECT_EQ(fs::weakly_canonical(bdir), fs::weakly_canonical(mock_h3));

        ASSERT_TRUE(llmoo::OomPipelineRunner::resolve_bundle_for_path(
            (mock_h3 / "diffusion_models" / "minimax_h3_33b.safetensors").string(), bdir, pe, &odisk));
        EXPECT_EQ(pe.names.front(), "minimax-h3");
        EXPECT_EQ(fs::weakly_canonical(bdir), fs::weakly_canonical(mock_h3));
    }

    // (d) If real models/ltx-2.5 or models/minimax-h3 bundles exist on disk, verify generic discovery matches them too
    for (const auto& [rel_dir, expected_name] : std::vector<std::pair<std::string, std::string>>{
             {"models/ltx-2.5", "ltx-2.5"}, {"models/minimax-h3", "minimax-h3"}}) {
        const fs::path real_dir = fs::path(source_root()) / rel_dir;
        if (fs::is_directory(real_dir)) {
            std::string bdir, odisk;
            llmoo::PipelineEntry pe;
            if (llmoo::OomPipelineRunner::resolve_bundle_for_path(real_dir.string(), bdir, pe, &odisk)) {
                ASSERT_FALSE(pe.names.empty());
                EXPECT_EQ(pe.names.front(), expected_name);
            }
        }
    }
}

// ============================================================================
// 3. `.oom`-schema-driven WeightLoadHints auto-layouts Safetensors with zero model hardcoding
// ============================================================================
TEST(ZeroCppVideoServiceTest, OomSchemaWeightLoadHintsAutoLayoutsSafetensorsWithoutModelHardcoding) {
    ScopedTempDir tmp("hints");

    const std::string custom_oom = R"oom(
@arch("brand_new_custom_3d_audio_net")
fn arch(cfg: Config) -> Arch {
    weight c3_w("my_conv3d.weight"):       f32[3, 3, 3, 3, 4];
    weight c1_w("my_conv1d.weight"):       f32[2, 5, 6];
    weight dc1_w("my_deconv1d.weight"):    f32[2, 4, 4];
    weight dw_flt("my_shared_dw.weight"):  f32[12, 1, 1];
    weight patch_w("my_patch_lin.weight"): f32[8, 8];
    weight mod_tbl("my_mod_table"):        f32[24];
}
fn forward(a: Arch, x: f32[.., 3]) -> f32[.., 4] {
    let h0 = x >> conv3d(a.c3_w, padding=1);
    let h1 = h0 >> slice(0, 2) >> conv1d(a.c1_w, stride=1, padding=2);
    let h2 = h1 >> slice(0, 4) >> conv_transpose1d(a.dc1_w, stride=2, padding=1);
    let h3 = h2 >> conv1d(a.dw_flt, stride=1, padding=0, groups=2);
    let h4 = h3 >> repeat(4) >> linear(a.patch_w);
    let mt = weight_tensor(a.mod_tbl, reshape_dim=4);
    return (h4 >> slice(0, 4)) + (mt >> slice_rows(tensor([0.0, 1.0])));
}
)oom";

    llmoo::io::WeightLoadHints hints;
    ASSERT_TRUE(llmoo::oom::extract_weight_load_hints_from_source(custom_oom, "", hints));
    EXPECT_FALSE(hints.empty());

    // Prepare distinct deterministic PyTorch-layout tensors
    std::vector<float> c3(4 * 3 * 3 * 3 * 3);
    for (size_t i = 0; i < c3.size(); ++i) c3[i] = static_cast<float>(i + 1);
    std::vector<float> c1(6 * 2 * 5);
    for (size_t i = 0; i < c1.size(); ++i) c1[i] = static_cast<float>(i + 10);
    std::vector<float> dc1(4 * 2 * 4);
    for (size_t i = 0; i < dc1.size(); ++i) dc1[i] = static_cast<float>(i + 20);
    std::vector<float> dw(12);
    for (size_t i = 0; i < dw.size(); ++i) dw[i] = static_cast<float>(i + 100);
    std::vector<float> patch(8 * 2 * 2 * 2);
    for (size_t i = 0; i < patch.size(); ++i) patch[i] = static_cast<float>(i + 200);
    std::vector<float> mod_t(6 * 4);
    for (size_t i = 0; i < mod_t.size(); ++i) mod_t[i] = static_cast<float>(i + 300);

    const fs::path st_path = tmp.dir / "brand_new_custom.safetensors";
    write_raw_safetensors(st_path, {
        {"my_conv3d.weight",    {4, 3, 3, 3, 3}, c3},    // PyTorch [Cout=4, Cin=3, Kt=3, Kh=3, Kw=3]
        {"my_conv1d.weight",    {6, 2, 5},       c1},    // PyTorch [Cout=6, Cin=2, K=5]
        {"my_deconv1d.weight",  {4, 2, 4},       dc1},   // PyTorch [Cin=4, Cout=2, K=4]
        {"my_shared_dw.weight", {1, 1, 12},      dw},    // Shared depthwise filter [1, 1, 12] -> Plain [12, 1, 1]
        {"my_patch_lin.weight", {8, 2, 2, 2},    patch}, // PyTorch 4D patchify [Out=8, 2, 2, 2] -> [8, 8]
        {"my_mod_table",        {6, 4},          mod_t}, // PyTorch 2D table [6, 4] -> Rank1Flatten [24]
    });

    llmoo::io::ParsedModel parsed;
    std::string err;
    ASSERT_TRUE(llmoo::io::load_model_file(st_path.string(), 0, parsed, &err, "", &hints)) << err;

    auto find_t = [&](const std::string& name) -> const llmoo::io::RawTensorData* {
        for (const auto& t : parsed.tensors) {
            if (t.name == name) return &t;
        }
        return nullptr;
    };

    // 1. Conv3d: llmoo shape [Cin=3, Kw=3, Kh=3, Kt=3, Cout=4], row-major [Cout=4, Kt*Kh*Kw=27, Cin=3]
    const auto* t_c3 = find_t("my_conv3d.weight");
    ASSERT_NE(t_c3, nullptr);
    EXPECT_EQ(t_c3->dims, (std::vector<int64_t>{3, 3, 3, 3, 4}));
    {
        std::vector<float> vals;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(*t_c3, vals, &err));
        // Element (co=2, tap=5, ci=1) came from PyTorch [co=2, ci=1, tap=5]
        const float expected = c3[((2 * 3 + 1) * 27) + 5];
        EXPECT_FLOAT_EQ(vals[(2 * 27 + 5) * 3 + 1], expected);
    }

    // 2. Conv1d: llmoo shape [Cin=2, K=5, Cout=6], row-major [Cout=6, K=5, Cin=2]
    const auto* t_c1 = find_t("my_conv1d.weight");
    ASSERT_NE(t_c1, nullptr);
    EXPECT_EQ(t_c1->dims, (std::vector<int64_t>{2, 5, 6}));
    {
        std::vector<float> vals;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(*t_c1, vals, &err));
        // Element (co=3, k=4, ci=1) came from PyTorch [co=3, ci=1, k=4]
        const float expected = c1[(3 * 2 + 1) * 5 + 4];
        EXPECT_FLOAT_EQ(vals[(3 * 5 + 4) * 2 + 1], expected);
    }

    // 3. ConvTranspose1d: llmoo shape [Cin=4, K=4, Cout=2], row-major [Cout=2, K=4, Cin=4]
    const auto* t_dc1 = find_t("my_deconv1d.weight");
    ASSERT_NE(t_dc1, nullptr);
    EXPECT_EQ(t_dc1->dims, (std::vector<int64_t>{4, 4, 2}));
    {
        std::vector<float> vals;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(*t_dc1, vals, &err));
        // Element (co=1, k=2, ci=3) came from PyTorch [ci=3, co=1, k=2]
        const float expected = dc1[(3 * 2 + 1) * 4 + 2];
        EXPECT_FLOAT_EQ(vals[(1 * 4 + 2) * 4 + 3], expected);
    }

    // 4. Shared depthwise filter [1, 1, 12] -> Plain [12, 1, 1] (values preserved in-order)
    const auto* t_dw = find_t("my_shared_dw.weight");
    ASSERT_NE(t_dw, nullptr);
    EXPECT_EQ(t_dw->dims, (std::vector<int64_t>{12, 1, 1}));
    {
        std::vector<float> vals;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(*t_dw, vals, &err));
        ASSERT_EQ(vals.size(), 12u);
        for (size_t i = 0; i < 12u; ++i) EXPECT_FLOAT_EQ(vals[i], dw[i]);
    }

    // 5. 4D patchify linear [Out=8, 2, 2, 2] -> flattened 2D [In=8, Out=8]
    const auto* t_patch = find_t("my_patch_lin.weight");
    ASSERT_NE(t_patch, nullptr);
    EXPECT_EQ(t_patch->dims, (std::vector<int64_t>{8, 8}));
    {
        std::vector<float> vals;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(*t_patch, vals, &err));
        ASSERT_EQ(vals.size(), 64u);
        EXPECT_FLOAT_EQ(vals[17], patch[17]);
    }

    // 6. 2D modulation table [6, 4] -> Rank1Flatten [24]
    const auto* t_mod = find_t("my_mod_table");
    ASSERT_NE(t_mod, nullptr);
    EXPECT_EQ(t_mod->dims, (std::vector<int64_t>{24}));
    {
        std::vector<float> vals;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(*t_mod, vals, &err));
        ASSERT_EQ(vals.size(), 24u);
        for (size_t i = 0; i < 24u; ++i) EXPECT_FLOAT_EQ(vals[i], mod_t[i]);
    }
}
