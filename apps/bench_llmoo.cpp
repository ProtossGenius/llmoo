#include "llmoo/llmoo.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool apply_oom_use_on_disk(const std::string& oom_path, const char* model_path) {
    namespace fs = std::filesystem;
    std::string target = oom_path;
    if (target.empty() && model_path && model_path[0] != '\0') {
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            fs::path local = fs::path(model_path) / "model.oom";
            if (fs::exists(local, ec)) target = local.string();
        }
    }
    if (target.empty()) return true;
    std::ifstream ifs(target);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[bench_llmoo] --apply-use: failed to open %s\n", target.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string base_dir = fs::path(target).parent_path().string();
    auto sync = llmoo::oom::sync_oom_use_directive(oss.str(), /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        std::fprintf(stderr, "[bench_llmoo] --apply-use failed on %s: %s\n", target.c_str(), sync.error_message.c_str());
        return false;
    }
    if (sync.changed) {
        std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(sync.new_source.data(), static_cast<std::streamsize>(sync.new_source.size()))) {
            std::fprintf(stderr, "[bench_llmoo] --apply-use: failed writing %s\n", target.c_str());
            return false;
        }
        std::printf("[bench_llmoo] Applied latest @use(\"%s\") to %s\n", sync.use_path.c_str(), target.c_str());
    }
    return true;
}

void print_bench_help(const char* prog) {
    std::printf(
        "bench_llmoo — Roofline Physical-Wall Prefill & Decode Throughput Benchmark Tool\n"
        "\n"
        "NOTE: bench_llmoo is the dedicated Roofline throughput benchmark tool.\n"
        "      For general inference, executable .oom scripts, server pool management, and\n"
        "      training, use the main 'llmoo' CLI (run 'llmoo --help').\n"
        "\n"
        "USAGE:\n"
        "  %s [options] <model_path> [n_prompt=128] [n_gen=64] [runs=3]\n"
        "\n"
        "OPTIONS:\n"
        "  --oom <script.oom>    Override built-in architecture with external .oom script\n"
        "  --apply-use           Resolve @use E056 conflict by syncing latest model header\n"
        "  --mtp                 Enable MTP speculative decoding (Qwen4 MLX)\n"
        "  --drafts <K>          MTP draft token count (0=auto[1..3], 1..8=fixed)\n"
        "  --continue            Decode continuously after realistic Prefill context\n"
        "                        (evaluates realistic MTP acceptance rate & decode speed)\n"
        "  -h, --help            Show this help message\n"
        "\n"
        "POSITIONAL ARGUMENTS:\n"
        "  <model_path>          GGUF file, Safetensors directory, Llama2C .bin, or .llmoo\n"
        "  [n_prompt]            Prompt length in tokens for Prefill benchmark (default: 128)\n"
        "  [n_gen]               Generated tokens per run for Decode benchmark (default: 64)\n"
        "  [runs]                Number of timed iterations to average (default: 3)\n"
        "\n"
        "OUTPUT METRICS:\n"
        "  Reports BACKEND, PHYS_WALL_BW_GBPS, ACTIVE_BYTES_PER_TOK, THEO_PREFILL_ROOFLINE_TPS,\n"
        "  THEO_DECODE_WALL_TPS, PREFILL_TPS/PREFILL_WALL_PCT, and DECODE_TPS/DECODE_WALL_PCT.\n"
        "\n"
        "EXAMPLES:\n"
        "  %s web/assets/llama2c/stories260K.bin 64 32 3\n"
        "  %s --mtp --continue ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3\n",
        prog, prog, prog);
}

} // namespace

int main(int argc, char* argv[]) {
    llmoo::set_disable_server_proxy(true); // Always benchmark local backend directly

    bool use_mtp      = false;
    bool apply_use    = false;
    bool cont_decode  = false; // 在真实自然语言 Prefill 之后连续解码（评估真实 MTP 接受率与速度）
    int  n_drafts     = 0;     // 0 = 自适应 [1..3]，>=1 = 固定草案步数
    std::string oom_path;
    std::vector<const char*> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_bench_help(argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--mtp") == 0) {
            use_mtp = true;
        } else if (std::strcmp(argv[i], "--apply-use") == 0) {
            apply_use = true;
        } else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) {
            n_drafts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--continue") == 0) {
            cont_decode = true;
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else {
            pos.push_back(argv[i]);
        }
    }
    if (pos.empty()) {
        print_bench_help(argv[0]);
        return 1;
    }

    const char* model_path = pos[0];
    const int   n_prompt   = (pos.size() >= 2) ? std::atoi(pos[1]) : 128;
    const int   n_gen      = (pos.size() >= 3) ? std::atoi(pos[2]) : 64;
    const int   runs       = (pos.size() >= 4) ? std::atoi(pos[3]) : 3;

    if (apply_use && !apply_oom_use_on_disk(oom_path, model_path)) {
        return 1;
    }

    const int max_ctx = n_prompt + n_gen + 64;

    llmoo::Model model;
    if (use_mtp) model.set_mtp_enabled(true, n_drafts);
    auto t_load0 = std::chrono::steady_clock::now();
    const bool init_ok = oom_path.empty()
                             ? model.init(model_path, max_ctx)
                             : model.init_from_oom(model_path, oom_path.c_str(), max_ctx);
    auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    if (!init_ok) {
        std::fprintf(stderr, "[bench_llmoo] Failed to init model: %s\n", model_path);
        return 1;
    }

    bool uses_float_inputs = false;
    for (const auto& op : model.compiled_ir().ir.ops) {
        if (op.in0 == "inputs" || op.in1 == "inputs" || op.in2 == "inputs") {
            uses_float_inputs = true;
            break;
        }
    }

    double total_prefill_ms = 0.0;
    double total_decode_ms  = 0.0;

    if (uses_float_inputs) {
        int in_dim = model.config().get_any_or<int>({"input_dim", "in_dim", "n_mels", "n_embd"}, 16);
        if (auto it = model.compiled_ir().slot_feature_dims.find("inputs");
            it != model.compiled_ir().slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        std::vector<float> batch_in(static_cast<size_t>(n_prompt) * static_cast<size_t>(in_dim), 0.1f);
        std::vector<float> single_in(static_cast<size_t>(in_dim), 0.1f);
        std::vector<float> out_buf;

        // Warmup
        if (!model.forward_batch(batch_in, n_prompt, out_buf) ||
            !model.forward_batch(single_in, 1, out_buf)) {
            std::fprintf(stderr, "[bench_llmoo] Float-input warmup failed\n");
            return 1;
        }

        for (int r = 0; r < runs; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            model.forward_batch(batch_in, n_prompt, out_buf);
            auto t1 = std::chrono::steady_clock::now();
            total_prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            auto t2 = std::chrono::steady_clock::now();
            for (int s = 0; s < n_gen; ++s) {
                model.forward_batch(single_in, 1, out_buf);
            }
            auto t3 = std::chrono::steady_clock::now();
            total_decode_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
    } else {
        const char* realistic_prompt =
            "Write a detailed, well-structured technical explanation of how modern Apple Silicon unified memory "
            "architecture accelerates sparse Mixture-of-Experts (MoE) large language model inference, covering "
            "memory bandwidth bottlenecks, quantized matrix-vector multiplication, speculative Multi-Token Prediction, "
            "and Metal GPU command buffer pipelining. Begin with an architectural overview:\n\n"
            "1. Unified Memory and Bandwidth Constraints:\n"
            "Modern large language models with tens of billions of parameters are fundamentally memory-bandwidth bound "
            "during autoregressive decoding because each generated token must stream all active weights from DRAM into "
            "the compute units. On Apple Silicon, CPU and GPU share a single high-bandwidth LPDDR5X memory pool, "
            "eliminating PCIe copy overhead and enabling zero-copy handoff between host-side N-gram lookups and GPU "
            "kernels. Let us analyze each subsystem in detail:\n\n";

        std::vector<int32_t> seed = model.encode(llmoo::String(
            cont_decode ? realistic_prompt : "The quick brown fox jumps over the lazy dog. "));
        if (seed.empty()) seed.push_back(1);
        std::vector<int32_t> prompt_ids(static_cast<size_t>(n_prompt));
        for (int i = 0; i < n_prompt; ++i) {
            prompt_ids[static_cast<size_t>(i)] = seed[static_cast<size_t>(i) % seed.size()];
        }

        int32_t next_id = 0;
        std::vector<int32_t> gen_tokens;

        // 完整预热：同时预热 Prefill（n_prompt）与 Decode 流水线（含 MTP 草案与验证路径）
        model.reset_caches();
        if (!model.forward_tokens_greedy(prompt_ids, 0, next_id)) {
            std::fprintf(stderr, "[bench_llmoo] Prefill warmup failed\n");
            return 1;
        }
        if (!model.decode_greedy_steps(next_id, n_prompt, 8, false, gen_tokens)) {
            std::fprintf(stderr, "[bench_llmoo] Decode warmup failed\n");
            return 1;
        }

        model.reset_mtp_stats();

        for (int r = 0; r < runs; ++r) {
            model.reset_caches();

            // 1. Prefill 计时
            auto t0 = std::chrono::steady_clock::now();
            model.forward_tokens_greedy(prompt_ids, 0, next_id);
            auto t1 = std::chrono::steady_clock::now();
            total_prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            // 2. Decode 计时
            if (cont_decode) {
                // 在真实 Prefill 上下文后连续解码 n_gen 步（避免 reset_caches 后单 token 人工循环失真）
                auto t2 = std::chrono::steady_clock::now();
                model.decode_greedy_steps(next_id, n_prompt, n_gen, false, gen_tokens);
                auto t3 = std::chrono::steady_clock::now();
                total_decode_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
            } else {
                // 与 llama-bench -n N 对齐：从 n_past = 0 连续生成 n_gen 步
                model.reset_caches();
                auto t2 = std::chrono::steady_clock::now();
                model.decode_greedy_steps(prompt_ids[0], 0, n_gen, false, gen_tokens);
                auto t3 = std::chrono::steady_clock::now();
                total_decode_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
            }
        }
    }

    double avg_prefill_ms = total_prefill_ms / runs;
    double avg_decode_ms  = total_decode_ms / runs;
    double prefill_tps    = (n_prompt * 1000.0) / avg_prefill_ms;
    double decode_tps     = (n_gen * 1000.0) / avg_decode_ms;

    const auto hw = model.hardware_spec();
    const int decode_ctx_est = cont_decode ? (n_prompt + n_gen / 2) : (n_gen / 2);
    const auto rf = model.compute_roofline(n_prompt, std::max(1, decode_ctx_est));
    const double prefill_wall_pct = (rf.prefill_roofline_tps > 0.0) ? (100.0 * prefill_tps / rf.prefill_roofline_tps) : 0.0;
    const double decode_wall_pct  = (rf.decode_bw_wall_tps > 0.0)   ? (100.0 * decode_tps / rf.decode_bw_wall_tps) : 0.0;

    std::printf("BACKEND=%s\n", model.backend_name());
    std::printf("MTP=%s\n", model.has_mtp() ? "ON" : "OFF");
    std::printf("CACHE_BYTES=%zu\n", model.compiled_ir().total_cache_bytes);
    std::printf("LOAD_MS=%.2f (excluded from PREFILL/DECODE timers)\n", load_ms);
    std::printf("PHYS_WALL_BW_GBPS=%.1f PEAK_BW_GBPS=%.1f COMPUTE_TFLOPS=%.1f\n",
                hw.sustained_bw_gbps, hw.peak_bw_gbps, hw.peak_compute_tflops);
    std::printf("ACTIVE_BYTES_PER_TOK=%zu (%.2f MB) KV_READ_BYTES=%zu STATE_RW_BYTES=%zu\n",
                rf.active_weight_bytes_per_tok,
                static_cast<double>(rf.active_weight_bytes_per_tok) / (1024.0 * 1024.0),
                rf.kv_read_bytes_per_tok, rf.state_rw_bytes_per_tok);
    std::printf("THEO_PREFILL_ROOFLINE_TPS=%.2f THEO_DECODE_WALL_TPS=%.2f\n",
                rf.prefill_roofline_tps, rf.decode_bw_wall_tps);
    std::printf("PREFILL_TOKENS=%d PREFILL_MS=%.2f PREFILL_TPS=%.2f PREFILL_WALL_PCT=%.1f%%\n",
                n_prompt, avg_prefill_ms, prefill_tps, prefill_wall_pct);
    std::printf("DECODE_TOKENS=%d DECODE_MS=%.2f DECODE_TPS=%.2f DECODE_WALL_PCT=%.1f%%\n",
                n_gen, avg_decode_ms, decode_tps, decode_wall_pct);
    if (model.has_mtp()) {
        auto st = model.mtp_stats();
        double ar = (st.total_drafts > 0)
                        ? (100.0 * static_cast<double>(st.total_accepted) / static_cast<double>(st.total_drafts))
                        : 0.0;
        double tps_r = (st.total_rounds > 0)
                           ? (static_cast<double>(st.total_emitted) / static_cast<double>(st.total_rounds))
                           : 0.0;
        std::printf("MTP_ROUNDS=%d MTP_ACCEPT_RATE=%.1f%% MTP_AVG_TOK_PER_ROUND=%.2f\n",
                    st.total_rounds, ar, tps_r);
    }
    return 0;
}
