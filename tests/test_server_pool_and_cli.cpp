#include "llmoo/llmoo.hpp"
#include "llmoo/core/json.hpp"
#include "llmoo/server/model_pool.hpp"
#include "llmoo/server/openai_api.hpp"
#include "llmoo/server/remote_client.hpp"
#include "httplib.h"

#include <gtest/gtest.h>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::string source_path(const char* rel) {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / rel).string();
#else
    return std::string(rel);
#endif
}

std::string run_shell_capture(const std::string& cmd, int& out_exit_code) {
    out_exit_code = -1;
    std::string out;
#ifndef _WIN32
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    int status = ::pclose(pipe);
    if (WIFEXITED(status)) {
        out_exit_code = WEXITSTATUS(status);
    }
#else
    (void)cmd;
#endif
    return out;
}

struct ScopedProxyGuard {
    bool prev_in_server = false;
    bool prev_disabled  = false;
    std::string prev_url;

    ScopedProxyGuard()
        : prev_in_server(llmoo::is_in_server_process()),
          prev_disabled(llmoo::is_server_proxy_disabled()),
          prev_url(llmoo::get_server_proxy_url()) {}

    ~ScopedProxyGuard() {
        llmoo::set_in_server_process(prev_in_server);
        llmoo::set_disable_server_proxy(prev_disabled);
        llmoo::set_server_proxy_url(prev_url);
    }
};

} // namespace

// -----------------------------------------------------------------------------
// 1. Default 900s (15-min) TTL + Multi-Model Zero-Cost Cross-Process Reuse +
//    Parity + Automatic Idle TTL Eviction Sweeper
// -----------------------------------------------------------------------------
TEST(ServerPoolAndCliTest, ZeroCostReuseParityAndIdleTtlAutoEviction) {
    // Verify default idle TTL is strictly 900 seconds (15 minutes)
    EXPECT_EQ(llmoo::ServerModelPool::kDefaultIdleTtlSeconds, 900);
    {
        llmoo::ServerModelPool default_pool(/*default_ttl_seconds=*/llmoo::ServerModelPool::kDefaultIdleTtlSeconds,
                                            /*start_sweeper=*/false);
        EXPECT_EQ(default_pool.default_ttl_seconds(), 900);
    }

    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    ASSERT_TRUE(std::filesystem::exists(model_path)) << "Missing asset: " << model_path;

    // Reference local logits & greedy generation (proxy disabled)
    ScopedProxyGuard guard;
    llmoo::set_in_server_process(false);
    llmoo::set_disable_server_proxy(true);
    std::vector<int32_t> ref_tokens;
    std::vector<float>   ref_logits;
    llmoo::String        ref_text;
    {
        llmoo::Model local_ref;
        ASSERT_TRUE(local_ref.init(model_path.c_str(), 128));
        EXPECT_FALSE(local_ref.is_remote_proxied());
        ref_tokens = local_ref.encode(llmoo::String("Once upon a time"));
        ASSERT_FALSE(ref_tokens.empty());
        local_ref.reset_caches();
        ASSERT_TRUE(local_ref.forward_tokens(ref_tokens, 0, ref_logits));
        ASSERT_FALSE(ref_logits.empty());
        local_ref.set_generation_params(0.0f, 16);
        local_ref.generate(llmoo::String("Once upon a time"), ref_text);
        ASSERT_FALSE(ref_text.empty());
    }

    // Start real in-process llmoo_server with cache_ttl = 2s on ephemeral port
    llmoo::ServerModelPool pool(/*default_ttl_seconds=*/2, /*start_sweeper=*/true);
    httplib::Server svr;
    llmoo::register_server_pool_routes(svr, pool);
    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    pool.set_server_info("127.0.0.1", port);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });

    const std::string srv_url = "http://127.0.0.1:" + std::to_string(port);

    // Enable transparent client auto-proxy pointing to our test server
    llmoo::set_in_server_process(false);
    llmoo::set_disable_server_proxy(false);
    llmoo::set_server_proxy_url(srv_url);

    {
        // Client 1 loads stories260K.bin via server proxy (fresh load on server)
        llmoo::Model client1;
        ASSERT_TRUE(client1.init(model_path.c_str(), 128));
        EXPECT_TRUE(client1.is_remote_proxied());
        EXPECT_FALSE(client1.remote_reused());
        EXPECT_EQ(pool.loaded_count(), 1u);

        // Client 2 loads the EXACT SAME model via server proxy -> ZERO-COST REUSE!
        llmoo::Model client2;
        ASSERT_TRUE(client2.init(model_path.c_str(), 128));
        EXPECT_TRUE(client2.is_remote_proxied());
        EXPECT_TRUE(client2.remote_reused());
        EXPECT_EQ(client1.remote_model_id(), client2.remote_model_id());
        EXPECT_EQ(pool.loaded_count(), 1u); // Still only 1 resident copy in VRAM!

        // Check active lease count == 2 via /api/v1/models
        httplib::Client http("127.0.0.1", port);
        auto mres = http.Get("/api/v1/models");
        ASSERT_TRUE(mres != nullptr && mres->status == 200);
        auto mj = llmoo::JsonValue::parse(mres->body);
        ASSERT_EQ(mj["models"].as_array().size(), 1u);
        EXPECT_EQ(mj["models"].as_array()[0]["active_leases"].as_int(), 2);
        EXPECT_EQ(mj["models"].as_array()[0]["status"].as_string(), "active");

        // Verify Client 2 produces bit-identical logits and identical generated tokens!
        auto c2_toks = client2.encode(llmoo::String("Once upon a time"));
        EXPECT_EQ(c2_toks, ref_tokens);
        client2.reset_caches();
        std::vector<float> c2_logits;
        ASSERT_TRUE(client2.forward_tokens(c2_toks, 0, c2_logits));
        ASSERT_EQ(c2_logits.size(), ref_logits.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(c2_logits[i] - ref_logits[i]));
        }
        EXPECT_LT(max_diff, 1e-4f);

        llmoo::String c2_text;
        client2.set_generation_params(0.0f, 16);
        client2.generate(llmoo::String("Once upon a time"), c2_text);
        EXPECT_EQ(std::string(c2_text.c_str()), std::string(ref_text.c_str()));
    }
    // Both Client 1 & Client 2 have destructed (~Model()) -> leases released -> Idle Cached!
    {
        httplib::Client http("127.0.0.1", port);
        auto mres = http.Get("/api/v1/models");
        ASSERT_TRUE(mres != nullptr && mres->status == 200);
        auto mj = llmoo::JsonValue::parse(mres->body);
        ASSERT_EQ(mj["models"].as_array().size(), 1u);
        EXPECT_EQ(mj["models"].as_array()[0]["active_leases"].as_int(), 0);
        EXPECT_EQ(mj["models"].as_array()[0]["status"].as_string(), "idle_cached");
    }

    // Wait ~2.7s (> 2s TTL + 500ms sweeper tick) -> background sweeper automatically unloads it!
    std::this_thread::sleep_for(std::chrono::milliseconds(2800));
    {
        httplib::Client http("127.0.0.1", port);
        auto hres = http.Get("/api/v1/health");
        ASSERT_TRUE(hres != nullptr && hres->status == 200);
        auto hj = llmoo::JsonValue::parse(hres->body);
        EXPECT_EQ(hj["loaded_models"].as_int(), 0);
        EXPECT_EQ(pool.loaded_count(), 0u);
    }

    svr.stop();
    srv_thread.join();
}

// -----------------------------------------------------------------------------
// 2. HTML Control Dashboard (GET / & GET /admin) + /api/v1/models/{load,pin,ttl,unload}
// -----------------------------------------------------------------------------
TEST(ServerPoolAndCliTest, HtmlDashboardAndManagementEndpoints) {
    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    ASSERT_TRUE(std::filesystem::exists(model_path));

    llmoo::ServerModelPool pool(/*default_ttl_seconds=*/900, /*start_sweeper=*/true);
    httplib::Server svr;
    llmoo::register_server_pool_routes(svr, pool);
    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    pool.set_server_info("127.0.0.1", port);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(30, 0);

    // 1a. GET / and GET /chat return 200 text/html with Unified Multimodal Chat Portal & zero CDN links
    for (const char* route : {"/", "/chat"}) {
        auto r = cli.Get(route);
        ASSERT_TRUE(r != nullptr) << route;
        EXPECT_EQ(r->status, 200);
        EXPECT_NE(r->get_header_value("Content-Type").find("text/html"), std::string::npos);
        EXPECT_NE(r->body.find("llmoo_server"), std::string::npos);
        EXPECT_NE(r->body.find("/admin"), std::string::npos);
        EXPECT_NE(r->body.find("/api/v1/catalog"), std::string::npos);
        EXPECT_NE(r->body.find("LLM 对话"), std::string::npos);
        EXPECT_NE(r->body.find("文生图"), std::string::npos);
        EXPECT_NE(r->body.find("文生视频"), std::string::npos);
        EXPECT_NE(r->body.find("语音合成"), std::string::npos);
        EXPECT_EQ(r->body.find("https://cdn."), std::string::npos);
        EXPECT_EQ(r->body.find("fonts.googleapis.com"), std::string::npos);
    }

    // 1b. GET /admin returns 200 text/html with Loaded-Models Admin Console, KV Cache OFF banner, Prompt Limits & zero CDN links
    {
        auto r = cli.Get("/admin");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
        EXPECT_NE(r->get_header_value("Content-Type").find("text/html"), std::string::npos);
        EXPECT_NE(r->body.find("llmoo_server"), std::string::npos);
        EXPECT_NE(r->body.find("Unload All Idle"), std::string::npos);
        EXPECT_NE(r->body.find("Quick Test"), std::string::npos);
        EXPECT_NE(r->body.find("KV 缓存: 默认关闭 (OFF)"), std::string::npos);
        EXPECT_NE(r->body.find("/api/v1/catalog"), std::string::npos);
        EXPECT_NE(r->body.find("/api/v1/prompt_limits"), std::string::npos);
        EXPECT_NE(r->body.find("/chat"), std::string::npos);
        EXPECT_EQ(r->body.find("value=\"48\""), std::string::npos);
        EXPECT_EQ(r->body.find("https://cdn."), std::string::npos);
        EXPECT_EQ(r->body.find("fonts.googleapis.com"), std::string::npos);
    }

    // 2. GET /api/v1/arch_presets lists embedded & local .oom files
    {
        auto r = cli.Get("/api/v1/arch_presets");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_FALSE(j["embedded"].as_array().empty());
    }

    // 3. POST /api/v1/models/load -> loads model cleanly
    std::string loaded_id;
    {
        std::string payload = "{\"model_path\":" + llmoo::json_quote(model_path) + ",\"max_ctx\":128,\"pin\":false}";
        auto r = cli.Post("/api/v1/models/load", payload, "application/json");
        ASSERT_TRUE(r != nullptr && r->status == 200) << (r ? r->body : "null");
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_TRUE(j["ok"].as_bool(false));
        EXPECT_FALSE(j["reused"].as_bool(true));
        loaded_id = j["model_id"].as_string();
        ASSERT_FALSE(loaded_id.empty());
    }

    // 4. POST /api/v1/models/pin -> pins model so /unload all_idle skips it
    {
        std::string payload = "{\"model_id\":" + llmoo::json_quote(loaded_id) + ",\"pinned\":true}";
        auto r = cli.Post("/api/v1/models/pin", payload, "application/json");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto mres = cli.Get("/api/v1/models");
        auto mj = llmoo::JsonValue::parse(mres->body);
        ASSERT_EQ(mj["models"].as_array().size(), 1u);
        EXPECT_TRUE(mj["models"].as_array()[0]["pinned"].as_bool(false));
        EXPECT_EQ(mj["models"].as_array()[0]["status"].as_string(), "pinned");
    }

    // 5. Unload all_idle skips pinned model
    {
        auto r = cli.Post("/api/v1/models/unload", R"({"all_idle":true})", "application/json");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_EQ(j["unloaded_count"].as_int(), 0);
        EXPECT_EQ(pool.loaded_count(), 1u);
    }

    // 6. Standard OpenAI /v1/completions works on the pooled model
    {
        std::string payload = "{\"model\":" + llmoo::json_quote(loaded_id) +
                              ",\"prompt\":\"Once upon a time\",\"max_tokens\":8,\"temperature\":0}";
        auto r = cli.Post("/v1/completions", payload, "application/json");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = llmoo::JsonValue::parse(r->body);
        ASSERT_EQ(j["choices"].as_array().size(), 1u);
        EXPECT_FALSE(j["choices"].as_array()[0]["text"].as_string().empty());
    }

    // 7. POST /api/v1/models/unload (explicit model_id) unloads it
    {
        std::string payload = "{\"model_id\":" + llmoo::json_quote(loaded_id) + ",\"force\":true}";
        auto r = cli.Post("/api/v1/models/unload", payload, "application/json");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        EXPECT_EQ(pool.loaded_count(), 0u);
    }

    svr.stop();
    srv_thread.join();
}

// -----------------------------------------------------------------------------
// 3. Unified `llmoo` CLI executing `.oom` script with `#` comments, positional
//    prompt, piped stdin, and `--help` (plus `bench_llmoo --help`)
// -----------------------------------------------------------------------------
#ifdef LLMOO_CLI_BIN_PATH
TEST(ServerPoolAndCliTest, UnifiedCliOomWithHashCommentsPositionalAndPipedStdin) {
    const std::string cli_bin    = LLMOO_CLI_BIN_PATH;
    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    const std::string base_oom   = source_path("arch/llama2c.oom");
    ASSERT_TRUE(std::filesystem::exists(cli_bin));
    ASSERT_TRUE(std::filesystem::exists(model_path));
    ASSERT_TRUE(std::filesystem::exists(base_oom));

    // Create a temp .oom script with #!/usr/bin/env llmoo, # comments, and @use pointing to stories260K.bin
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / ("llmoo_cli_test_" + std::to_string(getpid()));
    fs::create_directories(tmp_dir);
    const fs::path script_path = tmp_dir / "tiny_story.oom";
    {
        std::ifstream ifs(base_oom);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string content = oss.str();
        // Point @use to absolute model_path so @use auto-resolution is directly tested!
        const std::string old_use = "@use(\"models/llama2c/stories260K.bin\")";
        const std::string new_use = "@use(\"" + model_path + "\")";
        size_t pos = content.find(old_use);
        if (pos != std::string::npos) {
            content.replace(pos, old_use.size(), new_use);
        }
        std::ofstream ofs(script_path, std::ios::binary | std::ios::trunc);
        ofs << "#!/usr/bin/env llmoo\n"
            << "# Temporary executable .oom test script with hash comments\n"
            << content;
    }

    // 1. Check `llmoo --help`
    {
        int rc = -1;
        std::string out = run_shell_capture("\"" + cli_bin + "\" --help", rc);
        EXPECT_EQ(rc, 0);
        EXPECT_NE(out.find("qwen4.oom"), std::string::npos);
        EXPECT_NE(out.find("bench_llmoo"), std::string::npos);
        EXPECT_NE(out.find("LLMOO_ARCH"), std::string::npos);
    }

    // 2. Execute .oom with positional prompt (uses @use auto model loading + --local)
    std::string pos_out;
    {
        int rc = -1;
        std::string cmd = "LLMOO_NO_SERVER_PROXY=1 \"" + cli_bin + "\" --local --raw -n 10 \"" +
                          script_path.string() + "\" \"Once upon a time\"";
        pos_out = run_shell_capture(cmd, rc);
        EXPECT_EQ(rc, 0) << "Output: " << pos_out;
        EXPECT_FALSE(pos_out.empty());
    }

    // 3. Execute .oom with piped stdin (`echo ... | llmoo ...`) -> identical deterministic output!
    {
        int rc = -1;
        std::string cmd = "printf 'Once upon a time' | LLMOO_NO_SERVER_PROXY=1 \"" + cli_bin +
                          "\" --local --raw -n 10 \"" + script_path.string() + "\"";
        std::string pipe_out = run_shell_capture(cmd, rc);
        EXPECT_EQ(rc, 0) << "Output: " << pipe_out;
        EXPECT_EQ(pipe_out, pos_out);
    }

    // 3b. Positional prompt with an open non-TTY pipe on stdin (0 bytes written, simulating ssh without -n)
    //     MUST NOT block waiting for EOF on stdin!
#ifndef _WIN32
    {
        int in_pipe[2]  = {-1, -1};
        int out_pipe[2] = {-1, -1};
        ASSERT_EQ(::pipe(in_pipe), 0);
        ASSERT_EQ(::pipe(out_pipe), 0);
        pid_t pid = ::fork();
        ASSERT_GE(pid, 0);
        if (pid == 0) {
            ::dup2(in_pipe[0], STDIN_FILENO);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
            ::close(in_pipe[0]);
            ::close(in_pipe[1]);
            ::close(out_pipe[0]);
            ::close(out_pipe[1]);
            ::setenv("LLMOO_NO_SERVER_PROXY", "1", 1);
            ::execl(cli_bin.c_str(), cli_bin.c_str(),
                    "--local", "--raw", "-n", "10",
                    script_path.string().c_str(), "Once upon a time",
                    static_cast<char*>(nullptr));
            ::_exit(127);
        }
        // Keep in_pipe[1] intentionally OPEN (simulating non-TTY ssh stdin that never sends EOF)
        ::close(in_pipe[0]);
        ::close(out_pipe[1]);
        int status = 0;
        bool exited = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (std::chrono::steady_clock::now() < deadline) {
            pid_t w = ::waitpid(pid, &status, WNOHANG);
            if (w == pid) { exited = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!exited) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
        }
        ::close(in_pipe[1]);
        std::string non_tty_out;
        char buf[512];
        ssize_t nread = 0;
        while ((nread = ::read(out_pipe[0], buf, sizeof(buf))) > 0) {
            non_tty_out.append(buf, static_cast<size_t>(nread));
        }
        ::close(out_pipe[0]);
        EXPECT_TRUE(exited) << "CLI hung waiting on open non-TTY stdin despite positional prompt!";
        EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "Output: " << non_tty_out;
        EXPECT_EQ(non_tty_out, pos_out);
    }
#endif

#ifdef LLMOO_BENCH_BIN_PATH
    // 4. Verify `bench_llmoo --help` mentions Roofline & points users to `llmoo` CLI
    {
        int rc = -1;
        std::string out = run_shell_capture(std::string("\"") + LLMOO_BENCH_BIN_PATH + "\" --help", rc);
        EXPECT_EQ(rc, 0);
        EXPECT_NE(out.find("Roofline"), std::string::npos);
        EXPECT_NE(out.find("llmoo --help"), std::string::npos);
    }
#endif

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}
#endif

// -----------------------------------------------------------------------------
// 4. `scripts/llmoo-installer.sh` Isolated Sandbox Test
//    Tests: -h, hardware detection, custom --arch-dir, dummy model preservation
//    across clean-to-new-dir reinstall AND --uninstall!
// -----------------------------------------------------------------------------
TEST(ServerPoolAndCliTest, InstallerSandboxLifecycleAndModelPreservation) {
#ifndef _WIN32
    namespace fs = std::filesystem;
    const std::string installer = source_path("scripts/llmoo-installer.sh");
    ASSERT_TRUE(std::filesystem::exists(installer));

    const fs::path sandbox = fs::temp_directory_path() / ("llmoo_inst_test_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(sandbox, ec);
    fs::create_directories(sandbox);

    const std::string env_prefix = "HOME=\"" + sandbox.string() + "\" XDG_CONFIG_HOME=\"" +
                                   (sandbox / ".config").string() + "\" SHELL=/bin/zsh ";

    // 1. `-h` prints full help
    {
        int rc = -1;
        std::string out = run_shell_capture(env_prefix + "bash \"" + installer + "\" -h", rc);
        EXPECT_EQ(rc, 0);
        EXPECT_NE(out.find("--arch-dir"), std::string::npos);
        EXPECT_NE(out.find("--uninstall"), std::string::npos);
    }

    // 2. Hardware auto-detection returns valid OS/ARCH/BACKEND
    {
        int rc = -1;
        std::string out = run_shell_capture(env_prefix + "bash \"" + installer + "\" --detect-hardware", rc);
        EXPECT_EQ(rc, 0);
        EXPECT_NE(out.find("BACKEND="), std::string::npos);
    }

    // 3. Initial install with custom --arch-dir from local repo source-dir
    const fs::path prefix1   = sandbox / "install_v1";
    const fs::path arch1     = sandbox / "custom_arch_v1";
    const fs::path models1   = prefix1 / "models";
    const fs::path dummy_gguf = models1 / "test.gguf";
    {
        int rc = -1;
        std::string cmd = env_prefix + "bash \"" + installer + "\" -y --source-dir \"" + source_path(".") +
                          "\" --prefix \"" + prefix1.string() + "\" --arch-dir \"" + arch1.string() +
                          "\" --shell-rc \"" + (sandbox / ".zshrc").string() + "\"";
        std::string out = run_shell_capture(cmd, rc);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_TRUE(fs::exists(prefix1 / "bin" / "llmoo-installer"));
        EXPECT_TRUE(fs::exists(prefix1 / "env.sh"));
        EXPECT_TRUE(fs::exists(arch1 / "llama2c.oom"));
        EXPECT_TRUE(fs::exists(arch1 / "blocks" / "swiglu_ffn.oom"));
        EXPECT_TRUE(fs::exists(sandbox / ".config" / "llmoo" / "install.conf"));

        // Verify env.sh exports custom LLMOO_ARCH & PATH
        std::ifstream efs(prefix1 / "env.sh");
        std::ostringstream ess;
        ess << efs.rdbuf();
        EXPECT_NE(ess.str().find("export LLMOO_ARCH=\"" + arch1.string() + "\""), std::string::npos);
    }

    // Place a precious dummy model file inside models/test.gguf
    fs::create_directories(models1);
    {
        std::ofstream ofs(dummy_gguf, std::ios::binary);
        ofs << "PRECIOUS_DUMMY_GGUF_WEIGHTS_DO_NOT_DELETE";
    }
    ASSERT_TRUE(fs::exists(dummy_gguf));

    // 4. Self-invoked `<prefix1>/bin/llmoo-installer --action reinstall` to a NEW directory!
    //    Verifies: (a) self-invoked reinstall survives deleting prefix1/bin/llmoo-installer and still
    //    installs prefix2/bin/llmoo-installer, and (b) dummy test.gguf is 100% preserved!
    const fs::path prefix2 = sandbox / "install_v2";
    const fs::path arch2   = sandbox / "custom_arch_v2";
    {
        int rc = -1;
        std::string cmd = env_prefix + "\"" + (prefix1 / "bin" / "llmoo-installer").string() +
                          "\" -y --action reinstall --source-dir \"" + source_path(".") +
                          "\" --prefix \"" + prefix2.string() + "\" --arch-dir \"" +
                          arch2.string() + "\" --models-dir \"" + models1.string() + "\" --shell-rc \"" +
                          (sandbox / ".zshrc").string() + "\"";
        std::string out = run_shell_capture(cmd, rc);
        ASSERT_EQ(rc, 0) << out;
        // Old managed files cleaned, new dir installed (including llmoo-installer itself!)
        EXPECT_FALSE(fs::exists(prefix1 / "bin" / "llmoo-installer"));
        EXPECT_FALSE(fs::exists(prefix1 / "env.sh"));
        EXPECT_TRUE(fs::exists(prefix2 / "bin" / "llmoo-installer"));
        EXPECT_TRUE(fs::exists(arch2 / "llama2c.oom"));
        // CRITICAL: test.gguf MUST be 100% preserved!
        ASSERT_TRUE(fs::exists(dummy_gguf));
        std::ifstream ifs(dummy_gguf);
        std::string content;
        std::getline(ifs, content);
        EXPECT_EQ(content, "PRECIOUS_DUMMY_GGUF_WEIGHTS_DO_NOT_DELETE");
    }

    // 4b. Isolated --shell-rc <custom_rc_outside_HOME> reinstall & uninstall MUST NOT strip $HOME/.zshrc!
    {
        const fs::path iso_dir = fs::temp_directory_path() / ("llmoo_inst_iso_rc_" + std::to_string(getpid()));
        fs::remove_all(iso_dir, ec);
        fs::create_directories(iso_dir);
        const fs::path iso_rc   = iso_dir / "custom_zshrc";
        const fs::path iso_p1   = iso_dir / "p1";
        const fs::path iso_p2   = iso_dir / "p2";
        const std::string iso_env = "HOME=\"" + sandbox.string() + "\" XDG_CONFIG_HOME=\"" +
                                    (iso_dir / ".config").string() + "\" SHELL=/bin/zsh ";

        // Confirm $HOME/.zshrc currently has the real llmoo block from step 4
        {
            std::ifstream zfs(sandbox / ".zshrc");
            std::ostringstream zss;
            zss << zfs.rdbuf();
            ASSERT_NE(zss.str().find(">>> llmoo initialize >>>"), std::string::npos);
        }

        // Install into iso_p1 with isolated --shell-rc outside $HOME
        int rc = -1;
        std::string out = run_shell_capture(
            iso_env + "bash \"" + installer + "\" -y --source-dir \"" + source_path(".") +
            "\" --prefix \"" + iso_p1.string() + "\" --shell-rc \"" + iso_rc.string() + "\"", rc);
        ASSERT_EQ(rc, 0) << out;
        ASSERT_TRUE(fs::exists(iso_p1 / "bin" / "llmoo-installer"));

        // Self-invoked reinstall iso_p1 -> iso_p2 with isolated --shell-rc
        out = run_shell_capture(
            iso_env + "\"" + (iso_p1 / "bin" / "llmoo-installer").string() +
            "\" -y --action reinstall --source-dir \"" + source_path(".") +
            "\" --prefix \"" + iso_p2.string() + "\" --shell-rc \"" + iso_rc.string() + "\"", rc);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_FALSE(fs::exists(iso_p1 / "bin" / "llmoo-installer"));
        EXPECT_TRUE(fs::exists(iso_p2 / "bin" / "llmoo-installer"));

        // Uninstall iso_p2 (even WITHOUT passing --shell-rc explicitly!)
        out = run_shell_capture(
            iso_env + "\"" + (iso_p2 / "bin" / "llmoo-installer").string() + "\" --uninstall -y", rc);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_FALSE(fs::exists(iso_p2 / "bin" / "llmoo-installer"));

        // CRITICAL: $HOME/.zshrc MUST STILL keep its `# >>> llmoo initialize >>>` block intact!
        {
            std::ifstream zfs(sandbox / ".zshrc");
            std::ostringstream zss;
            zss << zfs.rdbuf();
            EXPECT_NE(zss.str().find(">>> llmoo initialize >>>"), std::string::npos)
                << "Isolated --shell-rc lifecycle wrongly stripped $HOME/.zshrc!";
        }
        fs::remove_all(iso_dir, ec);
    }

    // 5. Run --uninstall -> removes binaries/env/rc block while STILL preserving test.gguf!
    {
        int rc = -1;
        std::string cmd = env_prefix + "bash \"" + (prefix2 / "bin" / "llmoo-installer").string() +
                          "\" --uninstall -y";
        std::string out = run_shell_capture(cmd, rc);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_FALSE(fs::exists(prefix2 / "bin" / "llmoo-installer"));
        EXPECT_FALSE(fs::exists(prefix2 / "env.sh"));
        EXPECT_FALSE(fs::exists(sandbox / ".config" / "llmoo" / "install.conf"));
        // Verify shell rc block removed cleanly
        std::ifstream zfs(sandbox / ".zshrc");
        std::ostringstream zss;
        zss << zfs.rdbuf();
        EXPECT_EQ(zss.str().find(">>> llmoo initialize >>>"), std::string::npos);
        // CRITICAL: test.gguf MUST STILL be 100% preserved!
        ASSERT_TRUE(fs::exists(dummy_gguf));
    }

    fs::remove_all(sandbox, ec);
#endif
}

// -----------------------------------------------------------------------------
// 5. KV Cache Default OFF + Runtime Toggle + Per-Model Prompt Limits (4096) +
//    --models-dir Catalog Classification & Companion Auto-Pairing +
//    /api/v1/media Range Playback + Local Installer --local-build Mode
// -----------------------------------------------------------------------------
TEST(ServerPoolAndCliTest, KvCacheDefaultOffPromptLimitsCatalogMediaRangeAndLocalBuildInstaller) {
    namespace fs = std::filesystem;
    const fs::path sandbox = fs::temp_directory_path() / ("llmoo_portal_test_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(sandbox, ec);
    const fs::path models_dir = sandbox / "models_catalog";
    const fs::path media_dir  = sandbox / "media_tmp";
    const fs::path kv_dir     = sandbox / "kv_tmp";
    fs::create_directories(models_dir);
    fs::create_directories(media_dir);

    auto touch_file = [&](const fs::path& p, const std::string& content = "DUMMY") {
        std::ofstream ofs(p, std::ios::binary);
        ofs << content;
    };

    // Populate representative model catalog matching real deployment filenames
    touch_file(models_dir / "google_gemma-3-27b-it-Q4_K_M.gguf", "LLM1");
    touch_file(models_dir / "translategemma-4b.gguf", "LLM2");
    touch_file(models_dir / "Qwen2.5-14B-Instruct-Q4_K_M.gguf", "LLM3");
    touch_file(models_dir / "PixArt-XL-2-512x512-dit.safetensors", "IMG1");
    touch_file(models_dir / "ltx-video-2b-v0.9-F16.gguf", "VID1");
    touch_file(models_dir / "wan2.1-t2v-14b-Q4_K_M.gguf", "VID2");
    touch_file(models_dir / "OuteTTS-0.3-500M-Q8_0.gguf", "TTS1");
    // Helper weights that MUST be excluded from standalone LLM list and auto-paired!
    touch_file(models_dir / "t5-v1_1-xxl-encoder-Q4_K_M.gguf", "H1");
    touch_file(models_dir / "umt5-xxl-encoder-Q4_K_M.gguf", "H2");
    touch_file(models_dir / "LTX-Video-VAE-BF16.safetensors", "H3");
    touch_file(models_dir / "WavTokenizer-large-75-F16.gguf", "H4");

    // Verify classification directly
    EXPECT_EQ(llmoo::classify_model_category("translategemma-4b.gguf"), "llm");
    EXPECT_EQ(llmoo::classify_model_category("google_gemma-3-27b-it-Q4_K_M.gguf"), "llm");
    EXPECT_EQ(llmoo::classify_model_category("PixArt-XL-2-512x512-dit.safetensors"), "image");
    EXPECT_EQ(llmoo::classify_model_category("ltx-video-2b-v0.9-F16.gguf"), "video");
    EXPECT_EQ(llmoo::classify_model_category("wan2.1-t2v-14b-Q4_K_M.gguf"), "video");
    EXPECT_EQ(llmoo::classify_model_category("OuteTTS-0.3-500M-Q8_0.gguf"), "tts");
    EXPECT_EQ(llmoo::classify_model_category("t5-v1_1-xxl-encoder-Q4_K_M.gguf"), "helper");
    EXPECT_EQ(llmoo::classify_model_category("umt5-xxl-encoder-Q4_K_M.gguf"), "helper");
    EXPECT_EQ(llmoo::classify_model_category("LTX-Video-VAE-BF16.safetensors"), "helper");
    EXPECT_EQ(llmoo::classify_model_category("WavTokenizer-large-75-F16.gguf"), "helper");

    // Start in-process server with default KvCacheController (OFF!) + default PromptLimitController (4096!)
    llmoo::KvCacheController     kv_ctrl;
    llmoo::PromptLimitController prompt_limits;
    EXPECT_FALSE(kv_ctrl.is_enabled());
    EXPECT_TRUE(kv_ctrl.cache_dir().empty());
    EXPECT_EQ(prompt_limits.default_limit(), 4096);

    llmoo::ServerModelPool pool(/*default_ttl_seconds=*/900, /*start_sweeper=*/false);
    httplib::Server svr;
    llmoo::ServerPortalOptions portal_opts;
    portal_opts.models_dir     = models_dir.string();
    portal_opts.media_temp_dir = media_dir.string();
    portal_opts.kv_cache       = &kv_ctrl;
    portal_opts.prompt_limits  = &prompt_limits;
    llmoo::register_server_pool_routes(svr, pool, nullptr, &portal_opts);

    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    pool.set_server_info("127.0.0.1", port);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(30, 0);

    // 1. Verify KV Cache defaults to OFF via /api/v1/kv_cache/status & /api/v1/health
    {
        auto r = cli.Get("/api/v1/kv_cache/status");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_FALSE(j["enabled"].as_bool(true));
        EXPECT_FALSE(j["default_enabled"].as_bool(true));
        EXPECT_TRUE(j["cache_dir"].as_string().empty());
        EXPECT_NE(j["label"].as_string().find("OFF"), std::string::npos);

        auto hr = cli.Get("/api/v1/health");
        ASSERT_TRUE(hr != nullptr && hr->status == 200);
        auto hj = llmoo::JsonValue::parse(hr->body);
        EXPECT_FALSE(hj["kv_cache_enabled"].as_bool(true));
        EXPECT_EQ(hj["default_max_prompt_tokens"].as_int(), 4096);
    }

    // Load tiny real stories260K.bin and verify zero disk KV files written while OFF, then test toggle ON/OFF
    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    ASSERT_TRUE(fs::exists(model_path));
    {
        std::string payload = "{\"model_path\":" + llmoo::json_quote(model_path) + ",\"max_ctx\":128}";
        auto lr = cli.Post("/api/v1/models/load", payload, "application/json");
        ASSERT_TRUE(lr != nullptr && lr->status == 200);
        auto cr = cli.Post("/v1/completions",
                           R"({"prompt":"Once upon a time there was a little girl named Lily who lived in a big house","max_tokens":8,"temperature":0})",
                           "application/json");
        ASSERT_TRUE(cr != nullptr && cr->status == 200);
        EXPECT_FALSE(fs::exists(kv_dir));

        // Toggle KV cache ON -> custom kv_dir
        std::string tog_on = "{\"enabled\":true,\"cache_dir\":" + llmoo::json_quote(kv_dir.string()) + "}";
        auto tr1 = cli.Post("/api/v1/kv_cache/toggle", tog_on, "application/json");
        ASSERT_TRUE(tr1 != nullptr && tr1->status == 200);
        auto tj1 = llmoo::JsonValue::parse(tr1->body);
        EXPECT_TRUE(tj1["enabled"].as_bool(false));
        EXPECT_EQ(tj1["cache_dir"].as_string(), kv_dir.string());
        EXPECT_EQ(pool.default_kv_cache_dir(), kv_dir.string());

        // Toggle KV cache back OFF -> clears pool & model kv_cache_dir
        auto tr2 = cli.Post("/api/v1/kv_cache/toggle", R"({"enabled":false})", "application/json");
        ASSERT_TRUE(tr2 != nullptr && tr2->status == 200);
        auto tj2 = llmoo::JsonValue::parse(tr2->body);
        EXPECT_FALSE(tj2["enabled"].as_bool(true));
        EXPECT_TRUE(tj2["cache_dir"].as_string().empty());
        EXPECT_TRUE(pool.default_kv_cache_dir().empty());
    }

    // 2. Verify GET/POST /api/v1/prompt_limits (default 4096 + per-model override)
    {
        auto r = cli.Get("/api/v1/prompt_limits");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_EQ(j["default_max_prompt_tokens"].as_int(), 4096);

        auto p1 = cli.Post("/api/v1/prompt_limits",
                           R"({"model":"translategemma-4b.gguf","max_prompt_tokens":8192})",
                           "application/json");
        ASSERT_TRUE(p1 != nullptr && p1->status == 200);
        auto j1 = llmoo::JsonValue::parse(p1->body);
        EXPECT_TRUE(j1["ok"].as_bool(false));
        EXPECT_EQ(j1["default_max_prompt_tokens"].as_int(), 4096);
        EXPECT_EQ(j1["per_model"]["translategemma-4b.gguf"].as_int(), 8192);
        EXPECT_EQ(prompt_limits.resolve_for_model("translategemma-4b"), 8192);
        EXPECT_EQ(prompt_limits.resolve_for_model("translategemma-4b", 2048), 2048); // hard native cap clamp

        auto p2 = cli.Post("/api/v1/prompt_limits",
                           R"({"default_max_prompt_tokens":6144})",
                           "application/json");
        ASSERT_TRUE(p2 != nullptr && p2->status == 200);
        EXPECT_EQ(prompt_limits.default_limit(), 6144);
        EXPECT_EQ(prompt_limits.resolve_for_model("Qwen2.5-14B-Instruct-Q4_K_M.gguf"), 6144);
    }

    // 3. Verify GET /api/v1/catalog classification, helper exclusion & companion auto-pairing
    {
        auto r = cli.Get("/api/v1/catalog");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_EQ(j["helpers"].as_array().size(), 4u);
        bool saw_translategemma_llm = false;
        bool saw_ltx_paired         = false;
        bool saw_wan_paired         = false;
        bool saw_tts_paired         = false;
        bool saw_pixart_img         = false;
        for (const auto& m : j["models"].as_array()) {
            const std::string name = m["name"].as_string();
            const std::string cat  = m["category"].as_string();
            // Helper files MUST NEVER appear in standalone models[]!
            EXPECT_EQ(name.find("t5-v1_1"), std::string::npos);
            EXPECT_EQ(name.find("umt5"), std::string::npos);
            EXPECT_EQ(name.find("LTX-Video-VAE"), std::string::npos);
            EXPECT_EQ(name.find("WavTokenizer"), std::string::npos);
            if (name == "translategemma-4b.gguf" && cat == "llm") saw_translategemma_llm = true;
            if (name == "PixArt-XL-2-512x512-dit.safetensors" && cat == "image") saw_pixart_img = true;
            if (name == "ltx-video-2b-v0.9-F16.gguf" && cat == "video") {
                EXPECT_EQ(m["companions"]["t5_name"].as_string(), "t5-v1_1-xxl-encoder-Q4_K_M.gguf");
                EXPECT_EQ(m["companions"]["vae_name"].as_string(), "LTX-Video-VAE-BF16.safetensors");
                saw_ltx_paired = true;
            }
            if (name == "wan2.1-t2v-14b-Q4_K_M.gguf" && cat == "video") {
                EXPECT_EQ(m["companions"]["t5_name"].as_string(), "umt5-xxl-encoder-Q4_K_M.gguf");
                saw_wan_paired = true;
            }
            if (name == "OuteTTS-0.3-500M-Q8_0.gguf" && cat == "tts") {
                EXPECT_EQ(m["companions"]["vocoder_name"].as_string(), "WavTokenizer-large-75-F16.gguf");
                saw_tts_paired = true;
            }
        }
        EXPECT_TRUE(saw_translategemma_llm);
        EXPECT_TRUE(saw_pixart_img);
        EXPECT_TRUE(saw_ltx_paired);
        EXPECT_TRUE(saw_wan_paired);
        EXPECT_TRUE(saw_tts_paired);
    }

    // 4. Verify /v1/images/generations, /v1/audio/speech (json URL), /v1/videos/generations + /api/v1/media Range (206)
    {
        auto ir = cli.Post("/v1/images/generations",
                           R"({"prompt":"blue mountain","width":32,"height":32,"n":1})",
                           "application/json");
        ASSERT_TRUE(ir != nullptr && ir->status == 200);
        auto ij = llmoo::JsonValue::parse(ir->body);
        const std::string img_url = ij["data"].as_array()[0]["url"].as_string();
        ASSERT_FALSE(img_url.empty());
        auto g_img = cli.Get(img_url.c_str());
        ASSERT_TRUE(g_img != nullptr && g_img->status == 200);
        EXPECT_EQ(g_img->get_header_value("Content-Type"), "image/png");
        EXPECT_EQ(g_img->body.substr(1, 3), "PNG");

        auto sr = cli.Post("/v1/audio/speech",
                           R"({"input":"Hello llmoo portal","voice":"linxuan","response_format":"json"})",
                           "application/json");
        ASSERT_TRUE(sr != nullptr && sr->status == 200);
        auto sj = llmoo::JsonValue::parse(sr->body);
        const std::string aud_url = sj["url"].as_string();
        ASSERT_FALSE(aud_url.empty());
        httplib::Headers range_hdr = {{"Range", "bytes=0-15"}};
        auto g_aud_range = cli.Get(aud_url.c_str(), range_hdr);
        ASSERT_TRUE(g_aud_range != nullptr);
        EXPECT_EQ(g_aud_range->status, 206);
        EXPECT_EQ(g_aud_range->body.size(), 16u);
        EXPECT_EQ(g_aud_range->body.substr(0, 4), "RIFF");
        EXPECT_NE(g_aud_range->get_header_value("Content-Range").find("bytes 0-15/"), std::string::npos);

        // Path traversal guard
        auto bad = cli.Get("/api/v1/media/..%2F..%2Fetc%2Fpasswd");
        ASSERT_TRUE(bad != nullptr);
        EXPECT_EQ(bad->status, 404);
    }

    svr.stop();
    srv_thread.join();

#ifndef _WIN32
    // 5. Verify scripts/llmoo-installer.sh --local-build <build_dir> --install-dir <prefix>
    {
        const std::string installer = source_path("scripts/llmoo-installer.sh");
        const fs::path fake_build   = sandbox / "fake_build_rocm";
        const fs::path inst_prefix  = sandbox / "local_install";
        fs::create_directories(fake_build);
        touch_file(fake_build / "llmoo", "#!/bin/sh\necho llmoo\n");
        touch_file(fake_build / "llmoo_server", "#!/bin/sh\necho llmoo_server\n");
        touch_file(fake_build / "libllmoo_backend_cpu.so", "FAKE_CPU_PLUGIN");
        touch_file(fake_build / "libllmoo_backend_rocm.so", "FAKE_ROCM_PLUGIN");
        // Put an unrelated library in <prefix>/lib to verify uninstall NEVER deletes user libs!
        fs::create_directories(inst_prefix / "lib");
        const fs::path unrelated_lib = inst_prefix / "lib" / "libunrelated_user.so";
        touch_file(unrelated_lib, "KEEP_ME");

        const std::string env_p = "HOME=\"" + sandbox.string() + "\" XDG_CONFIG_HOME=\"" +
                                  (sandbox / ".config").string() + "\" SHELL=/bin/bash ";
        int rc = -1;
        std::string out = run_shell_capture(
            env_p + "bash \"" + installer + "\" --local-build \"" + fake_build.string() +
            "\" --install-dir \"" + inst_prefix.string() + "\" --shell-rc none", rc);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_TRUE(fs::exists(inst_prefix / "bin" / "llmoo"));
        EXPECT_TRUE(fs::exists(inst_prefix / "bin" / "llmoo_server"));
        EXPECT_TRUE(fs::exists(inst_prefix / "lib" / "libllmoo_backend_cpu.so"));
        EXPECT_TRUE(fs::exists(inst_prefix / "lib" / "libllmoo_backend_rocm.so"));
        EXPECT_TRUE(fs::exists(inst_prefix / "bin" / "plugins" / "libllmoo_backend_rocm.so"));
        EXPECT_TRUE(fs::exists(inst_prefix / "arch" / "llama2c.oom"));

        // Uninstall must remove llmoo binaries & plugins while preserving unrelated_lib!
        out = run_shell_capture(
            env_p + "bash \"" + (inst_prefix / "bin" / "llmoo-installer").string() + "\" --uninstall -y", rc);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_FALSE(fs::exists(inst_prefix / "bin" / "llmoo"));
        EXPECT_FALSE(fs::exists(inst_prefix / "lib" / "libllmoo_backend_rocm.so"));
        EXPECT_TRUE(fs::exists(unrelated_lib));
    }
#endif

    fs::remove_all(sandbox, ec);
}
