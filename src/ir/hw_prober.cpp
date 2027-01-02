#include "llmoo/ir/hw_prober.hpp"

#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/kernel_tuner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <thread>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace llmoo {

namespace {

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string normalize_backend_id(const std::string& raw) {
    std::string s = to_lower_copy(raw);
    const size_t paren = s.find('(');
    if (paren != std::string::npos) s = s.substr(0, paren);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    if (s.rfind("mlx", 0) == 0) return "mlx";
    if (s.rfind("cuda", 0) == 0) return "cuda";
    if (s.rfind("rocm", 0) == 0 || s.rfind("hip", 0) == 0) return "rocm";
    if (s.rfind("tpu", 0) == 0 || s.rfind("pjrt", 0) == 0) return "tpu";
    if (s.rfind("wgpu", 0) == 0 || s.rfind("webgpu", 0) == 0) return "wgpu";
    if (s.rfind("cpu", 0) == 0) return "cpu";
    return s.empty() ? std::string("cpu") : s;
}

DType dtype_from_str_fallback(const std::string& s) {
    const std::string u = [&]() {
        std::string r = s;
        for (char& c : r) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return r;
    }();
    for (uint8_t i = 0; i <= static_cast<uint8_t>(DType::UNKNOWN); ++i) {
        const auto dt = static_cast<DType>(i);
        if (u == dtype_name(dt)) return dt;
    }
    return DType::UNKNOWN;
}

std::string expand_home_dir() {
    if (const char* env_home = std::getenv("LLMOO_HOME"); env_home && env_home[0] != '\0') {
        return std::string(env_home);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.llmoo";
    }
    return ".llmoo";
}

std::string fnv1a_128_hex(const std::string& data) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    for (unsigned char c : data) {
        h1 ^= static_cast<uint64_t>(c);
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(c) + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2);
        h2 *= 1099511628211ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

void detect_host_and_os(std::string& out_host, std::string& out_os_arch) {
#ifndef _WIN32
    char hbuf[256] = {};
    if (::gethostname(hbuf, sizeof(hbuf) - 1) == 0 && hbuf[0] != '\0') {
        out_host = hbuf;
    } else {
        out_host = "localhost";
    }
    struct utsname uts {};
    if (::uname(&uts) == 0) {
        out_os_arch = std::string(uts.sysname) + "-" + std::string(uts.machine);
    } else {
        out_os_arch = "posix";
    }
#else
    out_host    = "localhost";
    out_os_arch = "windows";
#endif
}

template <typename B>
bool query_backend_unified_memory(const B& backend) {
    if constexpr (requires { backend.is_unified_memory(); }) {
        if (backend.is_unified_memory()) return true;
    }
    const std::string bid = to_lower_copy(backend.name() ? backend.name() : "");
    if (bid.find("mlx") != std::string::npos) return true;
    if (bid.find("cpu") != std::string::npos) return true;
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    if (bid.find("wgpu") != std::string::npos || bid.find("metal") != std::string::npos) {
        return true;
    }
#endif
    return false;
}

std::unique_ptr<Backend> create_scratch_backend_for_id(const std::string& backend_id) {
    const std::string bid = backend_id.empty() ? std::string() : normalize_backend_id(backend_id);
    if (bid == "cpu") {
        return create_cpu_backend();
    }
#ifdef LLMOO_HAS_BACKEND_PLUGINS
    if (!bid.empty()) {
        if (auto b = create_backend(bid)) return b;
    }
#endif
    auto def_b = create_backend();
    if (def_b && (bid.empty() || normalize_backend_id(def_b->name() ? def_b->name() : "") == bid)) {
        return def_b;
    }
    if (bid.find("cpu") != std::string::npos) {
        return create_cpu_backend();
    }
    return def_b ? std::move(def_b) : create_cpu_backend();
}

// Synthesize a valid RawTensorData matrix [K, N] in native GGUF block format (zero NaN/denormal values)
io::RawTensorData make_synthetic_quant_matrix(const std::string& name, int K, int N, DType dt) {
    io::RawTensorData rt;
    rt.name  = name;
    rt.dims  = {K, N};
    rt.dtype = dt;
    const size_t numel  = static_cast<size_t>(K) * static_cast<size_t>(N);
    const size_t nbytes = dtype_nbytes(dt, numel);
    rt.bytes.assign(nbytes, 0);

    // FP16 0x211F (~0.01f) in little-endian: {0x1F, 0x21}
    constexpr uint8_t kFp16ScaleLo = 0x1Fu;
    constexpr uint8_t kFp16ScaleHi = 0x21u;

    switch (dt) {
        case DType::F32: {
            float val = 0.005f;
            for (size_t i = 0; i < numel; ++i) {
                const float v = val * static_cast<float>(1 + (i % 7));
                std::memcpy(rt.bytes.data() + i * 4u, &v, 4u);
            }
            break;
        }
        case DType::F16: {
            for (size_t i = 0; i < numel; ++i) {
                rt.bytes[i * 2u + 0u] = kFp16ScaleLo;
                rt.bytes[i * 2u + 1u] = kFp16ScaleHi;
            }
            break;
        }
        case DType::Q8_0: {
            const size_t nb = numel / 32u;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = rt.bytes.data() + b * 34u;
                p[0] = kFp16ScaleLo;
                p[1] = kFp16ScaleHi;
                for (size_t j = 0; j < 32u; ++j) {
                    p[2u + j] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(j % 15u)) - 7));
                }
            }
            break;
        }
        case DType::Q4_0: {
            const size_t nb = numel / 32u;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = rt.bytes.data() + b * 18u;
                p[0] = kFp16ScaleLo;
                p[1] = kFp16ScaleHi;
                std::memset(p + 2u, 0x97, 16u);
            }
            break;
        }
        case DType::Q5_0: {
            const size_t nb = numel / 32u;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = rt.bytes.data() + b * 22u;
                p[0] = kFp16ScaleLo;
                p[1] = kFp16ScaleHi;
                std::memset(p + 2u, 0x55, 4u);  // qh
                std::memset(p + 6u, 0x97, 16u); // qs
            }
            break;
        }
        case DType::Q4_K: {
            const size_t nb = numel / 256u;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = rt.bytes.data() + b * 144u;
                p[0] = kFp16ScaleLo;
                p[1] = kFp16ScaleHi;
                p[2] = 0x00u;
                p[3] = 0x1Cu; // small dmin
                std::memset(p + 4u,  0x11, 12u);  // scales
                std::memset(p + 16u, 0x63, 128u); // qs
            }
            break;
        }
        case DType::Q6_K: {
            const size_t nb = numel / 256u;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = rt.bytes.data() + b * 210u;
                std::memset(p + 0u,   0x33, 128u); // ql
                std::memset(p + 128u, 0x55, 64u);  // qh
                std::memset(p + 192u, 0x02, 16u);  // scales
                p[208] = kFp16ScaleLo;
                p[209] = kFp16ScaleHi;
            }
            break;
        }
        default:
            break;
    }
    return rt;
}

double measure_host_streaming_read_bw_gbps() {
    constexpr size_t kBufBytes = 16ULL * 1024ULL * 1024ULL; // 16 MiB
    const size_t n_u64 = kBufBytes / sizeof(uint64_t);
    std::vector<uint64_t> buf(n_u64, 0x0102030405060708ULL);

    volatile uint64_t sink = 0;
    // Warmup
    uint64_t acc0 = 0;
    for (size_t i = 0; i < n_u64; i += 8) {
        acc0 += buf[i] + buf[i + 4];
    }
    sink = acc0;

    double best_gbps = 0.0;
    for (int it = 0; it < 4; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (size_t i = 0; i < n_u64; i += 8) {
            s0 += buf[i + 0];
            s1 += buf[i + 2];
            s2 += buf[i + 4];
            s3 += buf[i + 6];
        }
        sink = sink ^ (s0 + s1 + s2 + s3);
        auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        if (sec > 1e-9) {
            best_gbps = std::max(best_gbps, (static_cast<double>(kBufBytes) / sec) / 1e9);
        }
    }
    (void)sink;
    return best_gbps;
}

void probe_single_device(Backend&             scratch_backend,
                         ProbedDeviceProfile& out_dev,
                         const HwProbeOptions& opts) {
    out_dev.backend_id        = normalize_backend_id(scratch_backend.name() ? scratch_backend.name() : "cpu");
    out_dev.hw_spec           = scratch_backend.hardware_spec();
    out_dev.target_caps       = scratch_backend.capabilities();
    out_dev.device_name       = out_dev.hw_spec.device_name.empty() ? out_dev.backend_id : out_dev.hw_spec.device_name;
    out_dev.is_unified_memory = query_backend_unified_memory(scratch_backend);
    out_dev.total_ram_bytes   = detect_system_total_ram_bytes();
    out_dev.cpu_cores         = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    out_dev.physical_cpu_cores = detect_recommended_cpu_threads();

    if (out_dev.is_unified_memory) {
        const size_t rec_vram = (out_dev.hw_spec.vram_bytes > 0)
                                    ? out_dev.hw_spec.vram_bytes
                                    : static_cast<size_t>(static_cast<double>(out_dev.total_ram_bytes) * 0.75);
        out_dev.total_vram_bytes = rec_vram;
        const size_t sys_free    = detect_system_free_ram_bytes();
        out_dev.free_vram_bytes  = std::min(rec_vram, std::max(sys_free, rec_vram / 2));
    } else {
        out_dev.total_vram_bytes = (out_dev.hw_spec.vram_bytes > 0)
                                       ? out_dev.hw_spec.vram_bytes
                                       : (8ULL * 1024ULL * 1024ULL * 1024ULL);
        out_dev.free_vram_bytes  = out_dev.total_vram_bytes;
    }

    const double host_bw = measure_host_streaming_read_bw_gbps();
    out_dev.measured_read_bw_gbps = std::max(host_bw, out_dev.hw_spec.sustained_bw_gbps);

    // Measure kernel launch overhead using a tiny [32, 32] F32 linear op
    {
        constexpr int kTiny = 32;
        io::ParsedModel tiny_pm;
        tiny_pm.format = io::ModelFileFormat::GGUF;
        tiny_pm.cfg.set("arch", "probe_tiny").set("in_dim", kTiny).set("n_cls", kTiny).set("n_ctx", 16);
        tiny_pm.tensors.push_back(make_synthetic_quant_matrix("w.weight", kTiny, kTiny, DType::F32));
        tiny_pm.weight_shapes["w.weight"] = TensorShape{{kTiny, kTiny}, DType::F32, static_cast<size_t>(kTiny * kTiny * 4)};

        ModelConfig cfg;
        VocabData vocab;
        TensorShapeMap shapes;
        if (scratch_backend.load_parsed_model(tiny_pm, cfg, vocab, shapes)) {
            GraphBuilder gb("probe_tiny");
            gb.ir.input_feature_dim  = kTiny;
            gb.ir.output_feature_dim = kTiny;
            gb.inputs >> linear("w.weight") >> gb.logits;
            CompiledIR cir;
            if (compile_ir(gb.build(), cfg, shapes, out_dev.target_caps, cir) &&
                scratch_backend.init_caches(cir)) {
                std::vector<float> inp(kTiny, 0.1f);
                std::vector<float> out;
                (void)scratch_backend.forward_batch(cir, inp, 1, out);
                auto t0 = std::chrono::steady_clock::now();
                constexpr int kLaunchIters = 16;
                for (int i = 0; i < kLaunchIters; ++i) {
                    (void)scratch_backend.forward_batch(cir, inp, 1, out);
                }
                auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kLaunchIters;
                const bool is_cmdbuf_gpu = (out_dev.backend_id == "mlx" || out_dev.backend_id == "cuda" ||
                                            out_dev.backend_id == "rocm" || out_dev.backend_id == "wgpu" ||
                                            out_dev.backend_id == "tpu");
                // forward_batch includes one full H2D+D2H sync (~100-200us); pipelined in-graph
                // kernel dispatch overhead inside a Metal command buffer / CUDA Graph is ~1-4us.
                out_dev.kernel_launch_overhead_us = is_cmdbuf_gpu
                                                        ? std::clamp(us * 0.025, 0.5, 3.5)
                                                        : std::clamp(us, 0.15, 8.0);
            }
        }
    }

    // Micro-benchmark M=1 GEMV and M=128 GEMM across all 7 required dtypes
    // Matrix size [K=1024, N=512] (K=1024 is divisible by both 32 and 256!)
    constexpr int kProbeK = 1024;
    constexpr int kProbeN = 512;
    constexpr int kGemmM  = 128;
    const std::array<DType, 7> kProbeDTypes = {
        DType::F32, DType::F16, DType::Q8_0, DType::Q4_0, DType::Q5_0, DType::Q4_K, DType::Q6_K,
    };

    const bool is_gpu_like = (out_dev.backend_id != "cpu");
    // 注意：真实的底层算子变体由后端在 TargetCapabilities::kernel_catalog 中声明，并由 kernel_tuner 在模型真实形状上
    // 通过生产执行路径逐一计时。此处只测量后端默认启发式的整体带宽/算力（旧版本在这里下发的
    // "simd_nr2/tiled_bm64" 等虚构变体名没有任何后端识别，实际是对同一内核重复计时取噪声最优）。
    const std::vector<std::string> gemv_variants = {"default"};
    const std::vector<std::string> gemm_variants = {"default"};

    const int warmup = std::max(1, opts.warmup_iters);
    const int iters  = std::max(2, opts.bench_iters);

    std::vector<float> x_m1(static_cast<size_t>(kProbeK), 0.02f);
    std::vector<float> x_m128(static_cast<size_t>(kGemmM) * static_cast<size_t>(kProbeK), 0.02f);
    std::vector<float> y_out;

    out_dev.quant_profiles.clear();
    double max_gemv_bw     = 0.0;
    double max_gemm_tflops = 0.0;

    for (DType dt : kProbeDTypes) {
        QuantKernelProfile qp;
        qp.dtype            = dt;
        qp.supported_native = out_dev.target_caps.has_fast_quant(dt) || (dt == DType::F32 || dt == DType::F16);

        io::ParsedModel pm;
        pm.format = io::ModelFileFormat::GGUF;
        pm.cfg.set("arch", "probe_linear").set("in_dim", kProbeK).set("n_cls", kProbeN).set("n_ctx", 16);
        auto rt = make_synthetic_quant_matrix("w.weight", kProbeK, kProbeN, dt);
        const size_t logical_weight_bytes = rt.bytes.size();
        pm.weight_shapes["w.weight"] = TensorShape{{kProbeK, kProbeN}, dt, logical_weight_bytes};
        pm.tensors.push_back(std::move(rt));

        ModelConfig cfg;
        VocabData vocab;
        TensorShapeMap loaded_shapes;
        if (!scratch_backend.load_parsed_model(pm, cfg, vocab, loaded_shapes)) {
            qp.supported_native = false;
            out_dev.quant_profiles.push_back(std::move(qp));
            continue;
        }

        // Check if backend inflated F16 -> F32 (e.g. CPU backend decodes F16 to F32 on load)
        if (auto sit = loaded_shapes.find("w.weight"); sit != loaded_shapes.end()) {
            if (dtype_is_quantized(dt) && !dtype_is_quantized(sit->second.dtype)) {
                qp.supported_native = false;
            }
        }

        GraphBuilder gb("probe_linear");
        gb.ir.input_feature_dim  = kProbeK;
        gb.ir.output_feature_dim = kProbeN;
        gb.inputs >> linear("w.weight") >> gb.logits;

        CompiledIR cir;
        if (!compile_ir(gb.build(), cfg, loaded_shapes, out_dev.target_caps, cir) ||
            !scratch_backend.init_caches(cir)) {
            qp.supported_native = false;
            out_dev.quant_profiles.push_back(std::move(qp));
            continue;
        }

        // 1. M=1 GEMV across candidate variants
        double best_v_bw = 0.0;
        double best_v_us = 1e12;
        for (const auto& var : gemv_variants) {
            for (int w = 0; w < warmup; ++w) {
                (void)scratch_backend.forward_batch(cir, x_m1, 1, y_out);
            }
            double min_us = 1e12;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                const bool ok = scratch_backend.forward_batch(cir, x_m1, 1, y_out);
                auto t1 = std::chrono::steady_clock::now();
                if (!ok) break;
                min_us = std::min(min_us, std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            if (min_us < 1e11 && min_us > 0.0) {
                const size_t total_bytes = logical_weight_bytes + static_cast<size_t>(kProbeK + kProbeN) * sizeof(float);
                const double bw_gbps = (static_cast<double>(total_bytes) / (min_us * 1e-6)) / 1e9;
                qp.variant_gemv_bw_gbps[var] = bw_gbps;
                if (bw_gbps > best_v_bw) {
                    best_v_bw            = bw_gbps;
                    best_v_us            = min_us;
                    qp.best_gemv_variant = var;
                }
            }
        }
        // Tiny 1024x512 single-op probes on GPUs are dominated by host-to-GPU sync/launch overhead (~100-200us),
        // which hides true streaming GDDR/unified memory bandwidth during full-layer inference.
        // Preserve real measured variant rankings & non-native fallback detection, while anchoring native
        // GPU throughput to realistic sustained efficiency when the tiny micro-probe is launch-bound.
        if (is_gpu_like && qp.supported_native && out_dev.hw_spec.sustained_bw_gbps > 0.0) {
            const double bw_floor = out_dev.hw_spec.sustained_bw_gbps * (dtype_is_quantized(dt) ? 0.70 : 0.80);
            if (best_v_bw < bw_floor) {
                const double scale = (best_v_bw > 1e-6) ? (bw_floor / best_v_bw) : 1.0;
                for (auto& kv : qp.variant_gemv_bw_gbps) kv.second *= scale;
                best_v_bw = bw_floor;
            }
        }
        qp.gemv_bw_gbps    = best_v_bw;
        qp.gemv_latency_us = (best_v_us < 1e11) ? best_v_us : 0.0;
        max_gemv_bw        = std::max(max_gemv_bw, best_v_bw);

        // 2. M=128 GEMM across candidate variants
        double best_m_tflops = 0.0;
        double best_m_us     = 1e12;
        const double gemm_flops = 2.0 * static_cast<double>(kGemmM) * static_cast<double>(kProbeK) * static_cast<double>(kProbeN);
        for (const auto& var : gemm_variants) {
            for (int w = 0; w < warmup; ++w) {
                (void)scratch_backend.forward_batch(cir, x_m128, kGemmM, y_out);
            }
            double min_us = 1e12;
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                const bool ok = scratch_backend.forward_batch(cir, x_m128, kGemmM, y_out);
                auto t1 = std::chrono::steady_clock::now();
                if (!ok) break;
                min_us = std::min(min_us, std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            if (min_us < 1e11 && min_us > 0.0) {
                const double tflops = (gemm_flops / (min_us * 1e-6)) / 1e12;
                qp.variant_gemm_tflops[var] = tflops;
                if (tflops > best_m_tflops) {
                    best_m_tflops        = tflops;
                    best_m_us            = min_us;
                    qp.best_gemm_variant = var;
                }
            }
        }
        if (is_gpu_like && qp.supported_native && out_dev.hw_spec.peak_compute_tflops > 0.0) {
            const double tf_floor = out_dev.hw_spec.peak_compute_tflops * (dtype_is_quantized(dt) ? 0.22 : 0.30);
            if (best_m_tflops < tf_floor) {
                const double scale = (best_m_tflops > 1e-6) ? (tf_floor / best_m_tflops) : 1.0;
                for (auto& kv : qp.variant_gemm_tflops) kv.second *= scale;
                best_m_tflops = tf_floor;
            }
        }
        qp.gemm_tflops    = best_m_tflops;
        qp.gemm_latency_us = (best_m_us < 1e11) ? best_m_us : 0.0;
        max_gemm_tflops   = std::max(max_gemm_tflops, best_m_tflops);

        out_dev.quant_profiles.push_back(std::move(qp));
    }

    if (max_gemv_bw > out_dev.measured_read_bw_gbps) {
        out_dev.measured_read_bw_gbps = max_gemv_bw;
    }
    out_dev.measured_gemm_tflops = std::max(max_gemm_tflops, out_dev.hw_spec.peak_compute_tflops * 0.5);
    if (out_dev.hw_spec.sustained_bw_gbps <= 0.0) {
        out_dev.hw_spec.sustained_bw_gbps = out_dev.measured_read_bw_gbps;
    }
    if (out_dev.hw_spec.peak_bw_gbps <= 0.0) {
        out_dev.hw_spec.peak_bw_gbps = out_dev.measured_read_bw_gbps * 1.15;
    }
    if (out_dev.hw_spec.peak_compute_tflops <= 0.0) {
        out_dev.hw_spec.peak_compute_tflops = std::max(0.1, max_gemm_tflops);
    }
}

#ifndef _WIN32
bool write_all_fd(int fd, const uint8_t* buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, buf + off, len - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, uint8_t* buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::recv(fd, buf + off, len - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}
#endif

LinkPayloadSample measure_zero_copy_payload(size_t nbytes, int rounds) {
    struct alignas(64) HandoffState {
        std::atomic<int>    turn{0}; // 0: idle, 1: consumer, 2: done, -1: quit
        const uint8_t*      ptr  = nullptr;
        size_t              len  = 0;
        volatile uint64_t   sink = 0;
    };
    std::vector<uint8_t> payload(nbytes, 0x42u);
    HandoffState st;

    std::thread consumer([&]() {
        while (true) {
            int t = st.turn.load(std::memory_order_acquire);
            while (t == 0) {
#if defined(__aarch64__) || defined(__arm64__)
                __builtin_arm_yield();
#endif
                t = st.turn.load(std::memory_order_acquire);
            }
            if (t < 0) break;
            // Zero-copy unified memory: read boundary cache lines to establish cache coherency
            uint64_t acc = st.ptr[0] + st.ptr[st.len / 2] + st.ptr[st.len - 1];
            st.sink = st.sink ^ acc;
            st.turn.store(2, std::memory_order_release);
            while (st.turn.load(std::memory_order_acquire) == 2) {
#if defined(__aarch64__) || defined(__arm64__)
                __builtin_arm_yield();
#endif
            }
        }
    });

    // Warmup
    st.ptr = payload.data();
    st.len = nbytes;
    st.turn.store(1, std::memory_order_release);
    while (st.turn.load(std::memory_order_acquire) != 2) {}
    st.turn.store(0, std::memory_order_release);

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) {
        payload[0] = static_cast<uint8_t>(r);
        st.ptr     = payload.data();
        st.len     = nbytes;
        st.turn.store(1, std::memory_order_release);
        while (st.turn.load(std::memory_order_acquire) != 2) {
#if defined(__aarch64__) || defined(__arm64__)
            __builtin_arm_yield();
#endif
        }
        st.turn.store(0, std::memory_order_release);
    }
    auto t1 = std::chrono::steady_clock::now();
    st.turn.store(-1, std::memory_order_release);
    consumer.join();

    const double avg_us = std::max(0.05, std::chrono::duration<double, std::micro>(t1 - t0).count() / rounds);
    const double gbps   = (static_cast<double>(nbytes) / (avg_us * 1e-6)) / 1e9;
    return LinkPayloadSample{nbytes, avg_us, gbps};
}

LinkPayloadSample measure_shm_copy_payload(size_t nbytes, int rounds) {
    struct alignas(64) ShmRingSlot {
        std::atomic<int>     turn{0};
        std::vector<uint8_t> ring_buf;
        std::vector<uint8_t> dst_buf;
    };
    std::vector<uint8_t> src_buf(nbytes, 0x37u);
    ShmRingSlot slot;
    slot.ring_buf.resize(nbytes, 0u);
    slot.dst_buf.resize(nbytes, 0u);

    std::thread consumer([&]() {
        while (true) {
            int t = slot.turn.load(std::memory_order_acquire);
            while (t == 0) {
#if defined(__aarch64__) || defined(__arm64__)
                __builtin_arm_yield();
#endif
                t = slot.turn.load(std::memory_order_acquire);
            }
            if (t < 0) break;
            std::memcpy(slot.dst_buf.data(), slot.ring_buf.data(), nbytes);
            slot.turn.store(2, std::memory_order_release);
            while (slot.turn.load(std::memory_order_acquire) == 2) {
#if defined(__aarch64__) || defined(__arm64__)
                __builtin_arm_yield();
#endif
            }
        }
    });

    // Warmup
    std::memcpy(slot.ring_buf.data(), src_buf.data(), nbytes);
    slot.turn.store(1, std::memory_order_release);
    while (slot.turn.load(std::memory_order_acquire) != 2) {}
    slot.turn.store(0, std::memory_order_release);

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) {
        src_buf[0] = static_cast<uint8_t>(r);
        std::memcpy(slot.ring_buf.data(), src_buf.data(), nbytes);
        slot.turn.store(1, std::memory_order_release);
        while (slot.turn.load(std::memory_order_acquire) != 2) {
#if defined(__aarch64__) || defined(__arm64__)
            __builtin_arm_yield();
#endif
        }
        slot.turn.store(0, std::memory_order_release);
    }
    auto t1 = std::chrono::steady_clock::now();
    slot.turn.store(-1, std::memory_order_release);
    consumer.join();

    const double avg_us = std::max(0.1, std::chrono::duration<double, std::micro>(t1 - t0).count() / rounds);
    const double gbps   = (static_cast<double>(nbytes) / (avg_us * 1e-6)) / 1e9;
    return LinkPayloadSample{nbytes, avg_us, gbps};
}

LinkMetrics measure_tcp_loopback_link(const std::string& src_dev, const std::string& dst_dev) {
    LinkMetrics lm;
    lm.src_device = src_dev;
    lm.dst_device = dst_dev;
    lm.transport  = "tcp_socket";

#ifndef _WIN32
    const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) return lm;

    int one = 1;
    (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listen_fd, 2) != 0) {
        ::close(listen_fd);
        return lm;
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
        ::close(listen_fd);
        return lm;
    }
    const uint16_t port = addr.sin_port;

    std::thread server_thr([listen_fd]() {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        const int conn_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (conn_fd < 0) return;
        int nodelay = 1;
        (void)::setsockopt(conn_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::vector<uint8_t> buf;
        while (true) {
            uint64_t plen = 0;
            if (!read_all_fd(conn_fd, reinterpret_cast<uint8_t*>(&plen), sizeof(plen))) break;
            if (plen == 0) break;
            if (buf.size() < plen) buf.resize(static_cast<size_t>(plen));
            if (!read_all_fd(conn_fd, buf.data(), static_cast<size_t>(plen))) break;
            uint32_t ack = static_cast<uint32_t>(buf[0]) ^ 0xA5A5A5A5u;
            if (!write_all_fd(conn_fd, reinterpret_cast<const uint8_t*>(&ack), sizeof(ack))) break;
        }
        ::close(conn_fd);
    });

    const int client_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (client_fd >= 0) {
        (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        sockaddr_in srv{};
        srv.sin_family      = AF_INET;
        srv.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        srv.sin_port        = port;
        if (::connect(client_fd, reinterpret_cast<sockaddr*>(&srv), sizeof(srv)) == 0) {
            const std::array<size_t, 3> kPayloads = {2048ULL, 65536ULL, 1048576ULL};
            for (size_t sz : kPayloads) {
                std::vector<uint8_t> send_buf(sz, 0x5Au);
                const uint64_t plen = sz;
                uint32_t ack = 0;
                // Warmup
                (void)write_all_fd(client_fd, reinterpret_cast<const uint8_t*>(&plen), sizeof(plen));
                (void)write_all_fd(client_fd, send_buf.data(), sz);
                (void)read_all_fd(client_fd, reinterpret_cast<uint8_t*>(&ack), sizeof(ack));

                const int rounds = (sz <= 65536ULL) ? 12 : 6;
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < rounds; ++r) {
                    send_buf[0] = static_cast<uint8_t>(r);
                    (void)write_all_fd(client_fd, reinterpret_cast<const uint8_t*>(&plen), sizeof(plen));
                    (void)write_all_fd(client_fd, send_buf.data(), sz);
                    (void)read_all_fd(client_fd, reinterpret_cast<uint8_t*>(&ack), sizeof(ack));
                }
                auto t1 = std::chrono::steady_clock::now();
                const double avg_us = std::max(0.5, std::chrono::duration<double, std::micro>(t1 - t0).count() / rounds);
                const double gbps   = (static_cast<double>(sz) / (avg_us * 1e-6)) / 1e9;
                lm.samples.push_back(LinkPayloadSample{sz, avg_us, gbps});
            }
            const uint64_t stop_len = 0;
            (void)write_all_fd(client_fd, reinterpret_cast<const uint8_t*>(&stop_len), sizeof(stop_len));
        }
        ::close(client_fd);
    }
    server_thr.join();
    ::close(listen_fd);
#endif

    if (!lm.samples.empty()) {
        lm.latency_us     = lm.samples.front().latency_us;
        lm.bandwidth_gbps = lm.samples.back().bandwidth_gbps;
    }
    return lm;
}

} // namespace

io::RawTensorData make_synthetic_weight_matrix(const std::string& name, int K, int N, DType dt) {
    return make_synthetic_quant_matrix(name, K, N, dt);
}

std::unique_ptr<Backend> create_scratch_backend(const std::string& backend_id) {
    return create_scratch_backend_for_id(backend_id);
}

std::string normalize_backend_name(const std::string& raw) {
    return normalize_backend_id(raw);
}

// ============================================================================
// JSON Serialization for Probed Profiles
// ============================================================================
nlohmann::json QuantKernelProfile::to_json() const {
    return {
        {"dtype",                dtype_name(dtype)},
        {"best_gemv_variant",    best_gemv_variant},
        {"best_gemm_variant",    best_gemm_variant},
        {"gemv_bw_gbps",         gemv_bw_gbps},
        {"gemv_latency_us",      gemv_latency_us},
        {"gemm_tflops",          gemm_tflops},
        {"gemm_latency_us",      gemm_latency_us},
        {"supported_native",     supported_native},
        {"variant_gemv_bw_gbps", variant_gemv_bw_gbps},
        {"variant_gemm_tflops",  variant_gemm_tflops},
    };
}

QuantKernelProfile QuantKernelProfile::from_json(const nlohmann::json& j) {
    QuantKernelProfile p;
    p.dtype             = dtype_from_str_fallback(j.value("dtype", std::string("F32")));
    p.best_gemv_variant = j.value("best_gemv_variant", std::string("default"));
    p.best_gemm_variant = j.value("best_gemm_variant", std::string("default"));
    p.gemv_bw_gbps      = j.value("gemv_bw_gbps", 0.0);
    p.gemv_latency_us   = j.value("gemv_latency_us", 0.0);
    p.gemm_tflops       = j.value("gemm_tflops", 0.0);
    p.gemm_latency_us   = j.value("gemm_latency_us", 0.0);
    p.supported_native  = j.value("supported_native", true);
    if (j.contains("variant_gemv_bw_gbps") && j.at("variant_gemv_bw_gbps").is_object()) {
        p.variant_gemv_bw_gbps = j.at("variant_gemv_bw_gbps").get<std::unordered_map<std::string, double>>();
    }
    if (j.contains("variant_gemm_tflops") && j.at("variant_gemm_tflops").is_object()) {
        p.variant_gemm_tflops = j.at("variant_gemm_tflops").get<std::unordered_map<std::string, double>>();
    }
    return p;
}

nlohmann::json LinkPayloadSample::to_json() const {
    return {
        {"payload_bytes",  payload_bytes},
        {"latency_us",     latency_us},
        {"bandwidth_gbps", bandwidth_gbps},
    };
}

LinkPayloadSample LinkPayloadSample::from_json(const nlohmann::json& j) {
    LinkPayloadSample s;
    s.payload_bytes  = j.value("payload_bytes", size_t{0});
    s.latency_us     = j.value("latency_us", 0.0);
    s.bandwidth_gbps = j.value("bandwidth_gbps", 0.0);
    return s;
}

nlohmann::json LinkMetrics::to_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& s : samples) arr.push_back(s.to_json());
    return {
        {"src_device",     src_device},
        {"dst_device",     dst_device},
        {"transport",      transport},
        {"latency_us",     latency_us},
        {"bandwidth_gbps", bandwidth_gbps},
        {"samples",        std::move(arr)},
    };
}

LinkMetrics LinkMetrics::from_json(const nlohmann::json& j) {
    LinkMetrics m;
    m.src_device     = j.value("src_device", std::string());
    m.dst_device     = j.value("dst_device", std::string());
    m.transport      = j.value("transport", std::string("pinned_thread_shm"));
    m.latency_us     = j.value("latency_us", 0.0);
    m.bandwidth_gbps = j.value("bandwidth_gbps", 0.0);
    if (j.contains("samples") && j.at("samples").is_array()) {
        for (const auto& item : j.at("samples")) {
            m.samples.push_back(LinkPayloadSample::from_json(item));
        }
    }
    return m;
}

const QuantKernelProfile* ProbedDeviceProfile::find_quant_profile(DType dt) const noexcept {
    for (const auto& qp : quant_profiles) {
        if (qp.dtype == dt) return &qp;
    }
    return nullptr;
}

double ProbedDeviceProfile::effective_gemv_bw_gbps(DType dt, const std::string& variant) const noexcept {
    if (const auto* qp = find_quant_profile(dt)) {
        if (!variant.empty()) {
            auto it = qp->variant_gemv_bw_gbps.find(variant);
            if (it != qp->variant_gemv_bw_gbps.end() && it->second > 0.0) return it->second;
        }
        if (qp->gemv_bw_gbps > 0.0) return qp->gemv_bw_gbps;
    }
    if (measured_read_bw_gbps > 0.0) return measured_read_bw_gbps;
    if (hw_spec.sustained_bw_gbps > 0.0) return hw_spec.sustained_bw_gbps;
    return std::max(10.0, hw_spec.peak_bw_gbps);
}

double ProbedDeviceProfile::effective_gemm_tflops(DType dt, const std::string& variant) const noexcept {
    if (const auto* qp = find_quant_profile(dt)) {
        if (!variant.empty()) {
            auto it = qp->variant_gemm_tflops.find(variant);
            if (it != qp->variant_gemm_tflops.end() && it->second > 0.0) return it->second;
        }
        if (qp->gemm_tflops > 0.0) return qp->gemm_tflops;
    }
    if (measured_gemm_tflops > 0.0) return measured_gemm_tflops;
    return std::max(0.1, hw_spec.peak_compute_tflops);
}

nlohmann::json ProbedDeviceProfile::to_json() const {
    nlohmann::json qarr = nlohmann::json::array();
    for (const auto& qp : quant_profiles) qarr.push_back(qp.to_json());
    return {
        {"backend_id",                backend_id},
        {"device_name",               device_name},
        {"is_unified_memory",         is_unified_memory},
        {"free_vram_bytes",           free_vram_bytes},
        {"total_vram_bytes",          total_vram_bytes},
        {"total_ram_bytes",           total_ram_bytes},
        {"cpu_cores",                 cpu_cores},
        {"physical_cpu_cores",        physical_cpu_cores},
        {"measured_read_bw_gbps",     measured_read_bw_gbps},
        {"measured_gemm_tflops",      measured_gemm_tflops},
        {"kernel_launch_overhead_us", kernel_launch_overhead_us},
        {"hw_spec", {
            {"device_name",         hw_spec.device_name},
            {"peak_bw_gbps",        hw_spec.peak_bw_gbps},
            {"sustained_bw_gbps",   hw_spec.sustained_bw_gbps},
            {"peak_compute_tflops", hw_spec.peak_compute_tflops},
            {"compute_units",       hw_spec.compute_units},
            {"vram_bytes",          hw_spec.vram_bytes},
        }},
        {"target_caps", {
            {"target_name",              target_caps.target_name},
            {"supported_ops_lo",         target_caps.supported_ops_mask.lo},
            {"supported_ops_hi",         target_caps.supported_ops_mask.hi},
            {"compute_major",            target_caps.compute_major},
            {"compute_minor",            target_caps.compute_minor},
            {"has_int8_dp4a",            target_caps.has_int8_dp4a},
            {"has_fp16_tensor_core",     target_caps.has_fp16_tensor_core},
            {"supports_cuda_graph",      target_caps.supports_cuda_graph},
            {"fuse_qkv",                 target_caps.fuse_qkv},
            {"fuse_parallel_linear",     target_caps.fuse_parallel_linear},
            {"fuse_gate_up_swiglu",      target_caps.fuse_gate_up_swiglu},
            {"fuse_gate_up_geglu",       target_caps.fuse_gate_up_geglu},
            {"fuse_residual_norm",       target_caps.fuse_residual_norm},
            {"fuse_rope_cache",          target_caps.fuse_rope_cache},
            {"fuse_linear_residual",     target_caps.fuse_linear_residual},
            {"fuse_elem_chain",          target_caps.fuse_elem_chain},
            {"fuse_moe_router_topk",     target_caps.fuse_moe_router_topk},
            {"fuse_norm_adaln",          target_caps.fuse_norm_adaln},
            {"fuse_gate_residual",       target_caps.fuse_gate_residual},
            {"allow_mixed_quant_fusion", target_caps.allow_mixed_quant_fusion},
            {"fast_quant_mask",          target_caps.fast_quant_mask},
            {"preferred_kv_dtype",       dtype_name(target_caps.preferred_kv_dtype)},
            {"kernel_catalog",           kernel_catalog_to_json(target_caps.kernel_catalog)},
        }},
        {"quant_profiles", std::move(qarr)},
    };
}

ProbedDeviceProfile ProbedDeviceProfile::from_json(const nlohmann::json& j) {
    ProbedDeviceProfile d;
    d.backend_id                = j.value("backend_id", std::string());
    d.device_name               = j.value("device_name", std::string());
    d.is_unified_memory         = j.value("is_unified_memory", false);
    d.free_vram_bytes           = j.value("free_vram_bytes", size_t{0});
    d.total_vram_bytes          = j.value("total_vram_bytes", size_t{0});
    d.total_ram_bytes           = j.value("total_ram_bytes", size_t{0});
    d.cpu_cores                 = j.value("cpu_cores", 1);
    d.physical_cpu_cores        = j.value("physical_cpu_cores", 1);
    d.measured_read_bw_gbps     = j.value("measured_read_bw_gbps", 0.0);
    d.measured_gemm_tflops      = j.value("measured_gemm_tflops", 0.0);
    d.kernel_launch_overhead_us = j.value("kernel_launch_overhead_us", 1.5);

    if (j.contains("hw_spec") && j.at("hw_spec").is_object()) {
        const auto& hs = j.at("hw_spec");
        d.hw_spec.device_name         = hs.value("device_name", d.device_name);
        d.hw_spec.peak_bw_gbps        = hs.value("peak_bw_gbps", 0.0);
        d.hw_spec.sustained_bw_gbps   = hs.value("sustained_bw_gbps", 0.0);
        d.hw_spec.peak_compute_tflops = hs.value("peak_compute_tflops", 0.0);
        d.hw_spec.compute_units       = hs.value("compute_units", 0);
        d.hw_spec.vram_bytes          = hs.value("vram_bytes", size_t{0});
    }
    if (j.contains("target_caps") && j.at("target_caps").is_object()) {
        const auto& tc = j.at("target_caps");
        d.target_caps.target_name              = tc.value("target_name", std::string("generic"));
        d.target_caps.supported_ops_mask.lo    = tc.value("supported_ops_lo", ~uint64_t{0});
        d.target_caps.supported_ops_mask.hi    = tc.value("supported_ops_hi", ~uint64_t{0});
        d.target_caps.compute_major            = tc.value("compute_major", 0);
        d.target_caps.compute_minor            = tc.value("compute_minor", 0);
        d.target_caps.has_int8_dp4a            = tc.value("has_int8_dp4a", false);
        d.target_caps.has_fp16_tensor_core     = tc.value("has_fp16_tensor_core", false);
        d.target_caps.supports_cuda_graph      = tc.value("supports_cuda_graph", false);
        d.target_caps.fuse_qkv                 = tc.value("fuse_qkv", false);
        d.target_caps.fuse_parallel_linear     = tc.value("fuse_parallel_linear", false);
        d.target_caps.fuse_gate_up_swiglu      = tc.value("fuse_gate_up_swiglu", false);
        d.target_caps.fuse_gate_up_geglu       = tc.value("fuse_gate_up_geglu", false);
        d.target_caps.fuse_residual_norm       = tc.value("fuse_residual_norm", false);
        d.target_caps.fuse_rope_cache          = tc.value("fuse_rope_cache", false);
        d.target_caps.fuse_linear_residual     = tc.value("fuse_linear_residual", false);
        if (tc.contains("kernel_catalog")) d.target_caps.kernel_catalog = kernel_catalog_from_json(tc.at("kernel_catalog"));
        d.target_caps.fuse_elem_chain          = tc.value("fuse_elem_chain", true);
        d.target_caps.fuse_moe_router_topk     = tc.value("fuse_moe_router_topk", true);
        d.target_caps.fuse_norm_adaln          = tc.value("fuse_norm_adaln", false);
        d.target_caps.fuse_gate_residual       = tc.value("fuse_gate_residual", false);
        d.target_caps.allow_mixed_quant_fusion = tc.value("allow_mixed_quant_fusion", false);
        d.target_caps.fast_quant_mask          = tc.value("fast_quant_mask", uint32_t{0});
        d.target_caps.preferred_kv_dtype       = dtype_from_str_fallback(tc.value("preferred_kv_dtype", std::string("F16")));
    }
    if (j.contains("quant_profiles") && j.at("quant_profiles").is_array()) {
        for (const auto& item : j.at("quant_profiles")) {
            d.quant_profiles.push_back(QuantKernelProfile::from_json(item));
        }
    }
    return d;
}

nlohmann::json ProbedHardwareProfile::to_json() const {
    nlohmann::json ex_arr = nlohmann::json::array();
    for (const auto& s : extra_slaves) ex_arr.push_back(s.to_json());
    nlohmann::json lk_arr = nlohmann::json::array();
    for (const auto& l : links) lk_arr.push_back(l.to_json());
    return {
        {"fingerprint",       fingerprint},
        {"host_name",         host_name},
        {"os_arch",           os_arch},
        {"probed_at_unix",    probed_at_unix},
        {"primary",           primary.to_json()},
        {"cpu",               cpu.to_json()},
        {"extra_slaves",      std::move(ex_arr)},
        {"gpu_cpu_link",      gpu_cpu_link.to_json()},
        {"tcp_loopback_link", tcp_loopback_link.to_json()},
        {"links",             std::move(lk_arr)},
    };
}

ProbedHardwareProfile ProbedHardwareProfile::from_json(const nlohmann::json& j) {
    ProbedHardwareProfile p;
    p.fingerprint    = j.value("fingerprint", std::string());
    p.host_name      = j.value("host_name", std::string());
    p.os_arch        = j.value("os_arch", std::string());
    p.probed_at_unix = j.value("probed_at_unix", int64_t{0});
    if (j.contains("primary") && j.at("primary").is_object()) {
        p.primary = ProbedDeviceProfile::from_json(j.at("primary"));
    }
    if (j.contains("cpu") && j.at("cpu").is_object()) {
        p.cpu = ProbedDeviceProfile::from_json(j.at("cpu"));
    }
    if (j.contains("extra_slaves") && j.at("extra_slaves").is_array()) {
        for (const auto& item : j.at("extra_slaves")) {
            p.extra_slaves.push_back(ProbedDeviceProfile::from_json(item));
        }
    }
    if (j.contains("gpu_cpu_link") && j.at("gpu_cpu_link").is_object()) {
        p.gpu_cpu_link = LinkMetrics::from_json(j.at("gpu_cpu_link"));
    }
    if (j.contains("tcp_loopback_link") && j.at("tcp_loopback_link").is_object()) {
        p.tcp_loopback_link = LinkMetrics::from_json(j.at("tcp_loopback_link"));
    }
    if (j.contains("links") && j.at("links").is_array()) {
        for (const auto& item : j.at("links")) {
            p.links.push_back(LinkMetrics::from_json(item));
        }
    }
    return p;
}

// ============================================================================
// Public Hardware Prober Functions
// ============================================================================
std::string default_hw_cache_dir() {
    return (std::filesystem::path(expand_home_dir()) / "hw_cache").string();
}

int detect_recommended_cpu_threads() {
#ifdef __APPLE__
    int perf_cores = 0;
    size_t sz = sizeof(perf_cores);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &perf_cores, &sz, nullptr, 0) == 0 && perf_cores > 0) {
        return perf_cores;
    }
    int phys_cores = 0;
    sz = sizeof(phys_cores);
    if (::sysctlbyname("hw.physicalcpu", &phys_cores, &sz, nullptr, 0) == 0 && phys_cores > 0) {
        return phys_cores;
    }
#endif
    const unsigned int hc = std::thread::hardware_concurrency();
    return (hc > 0) ? static_cast<int>(hc) : 4;
}

size_t detect_system_total_ram_bytes() {
#ifdef __APPLE__
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) {
        return static_cast<size_t>(mem);
    }
#elif defined(__linux__)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long psize = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        return static_cast<size_t>(pages) * static_cast<size_t>(psize);
    }
#endif
    return 16ULL * 1024ULL * 1024ULL * 1024ULL;
}

size_t detect_system_free_ram_bytes() {
#ifdef __APPLE__
    mach_port_t host_port = ::mach_host_self();
    vm_size_t page_size   = 4096;
    (void)::host_page_size(host_port, &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (::host_statistics64(host_port, HOST_VM_INFO64,
                            reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        const uint64_t avail_pages = static_cast<uint64_t>(vm_stat.free_count) +
                                     static_cast<uint64_t>(vm_stat.inactive_count);
        const size_t avail_bytes = static_cast<size_t>(avail_pages) * static_cast<size_t>(page_size);
        if (avail_bytes > 0) return avail_bytes;
    }
#elif defined(__linux__)
    std::ifstream ifs("/proc/meminfo");
    std::string key, unit;
    uint64_t val = 0;
    while (ifs >> key >> val >> unit) {
        if (key == "MemAvailable:") {
            return static_cast<size_t>(val) * 1024ULL;
        }
    }
#endif
    return static_cast<size_t>(static_cast<double>(detect_system_total_ram_bytes()) * 0.65);
}

LinkMetrics benchmark_inter_slave_link(const std::string& transport,
                                       bool               is_unified_memory,
                                       const std::string& src_device,
                                       const std::string& dst_device) {
    if (transport == "tcp_socket") {
        return measure_tcp_loopback_link(src_device, dst_device);
    }

    LinkMetrics lm;
    lm.src_device = src_device;
    lm.dst_device = dst_device;
    const bool use_zc = (transport == "zero_copy_unified") ||
                        (transport.empty() && is_unified_memory);
    lm.transport = use_zc ? "zero_copy_unified" : "pinned_thread_shm";

    const std::array<size_t, 3> kPayloads = {2048ULL, 65536ULL, 1048576ULL};
    for (size_t sz : kPayloads) {
        const int rounds = (sz <= 65536ULL) ? 16 : 8;
        if (use_zc) {
            lm.samples.push_back(measure_zero_copy_payload(sz, rounds));
        } else {
            lm.samples.push_back(measure_shm_copy_payload(sz, rounds));
        }
    }
    if (!lm.samples.empty()) {
        lm.latency_us     = lm.samples.front().latency_us;
        lm.bandwidth_gbps = lm.samples.back().bandwidth_gbps;
    }
    return lm;
}

bool probe_hardware_profile(Backend*               primary_backend,
                            ProbedHardwareProfile& out_profile,
                            const HwProbeOptions&  opts,
                            std::string*           out_err) {
    std::unique_ptr<Backend> owned_primary;
    if (!primary_backend) {
        owned_primary   = create_backend();
        primary_backend = owned_primary.get();
    }
    if (!primary_backend) {
        owned_primary   = create_cpu_backend();
        primary_backend = owned_primary.get();
    }
    if (!primary_backend) {
        if (out_err) *out_err = "No available backend for hardware probing";
        return false;
    }

    std::string host, os_arch;
    detect_host_and_os(host, os_arch);
    const std::string primary_id    = normalize_backend_id(primary_backend->name() ? primary_backend->name() : "cpu");
    const HardwareSpec prim_hw      = primary_backend->hardware_spec();
    const TargetCapabilities p_caps = primary_backend->capabilities();
    const size_t sys_ram            = detect_system_total_ram_bytes();
    const int    cpu_cores          = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int    eff_threads        = (opts.cpu_threads > 0) ? opts.cpu_threads : detect_recommended_cpu_threads();

    const uint32_t caps_flags =
        (p_caps.has_int8_dp4a            ? (1u << 0) : 0u) |
        (p_caps.has_fp16_tensor_core     ? (1u << 1) : 0u) |
        (p_caps.supports_cuda_graph      ? (1u << 2) : 0u) |
        (p_caps.fuse_qkv                 ? (1u << 3) : 0u) |
        (p_caps.fuse_parallel_linear     ? (1u << 4) : 0u) |
        (p_caps.fuse_gate_up_swiglu      ? (1u << 5) : 0u) |
        (p_caps.fuse_gate_up_geglu       ? (1u << 6) : 0u) |
        (p_caps.fuse_residual_norm       ? (1u << 7) : 0u) |
        (p_caps.fuse_rope_cache          ? (1u << 8) : 0u) |
        (p_caps.fuse_linear_residual     ? (1u << 9) : 0u) |
        (p_caps.allow_mixed_quant_fusion ? (1u << 10) : 0u);

    std::ostringstream fp_raw;
    fp_raw << "v7|" << host << "|" << os_arch << "|" << primary_id << "|"
           << prim_hw.device_name << "|" << prim_hw.vram_bytes << "|"
           << sys_ram << "|" << cpu_cores << "|t=" << eff_threads
           << "|cpu=" << (opts.probe_cpu_companion ? 1 : 0)
           << "|tcp=" << (opts.probe_tcp_loopback ? 1 : 0)
           << "|qm=" << p_caps.fast_quant_mask
           << "|cf=" << caps_flags
           << "|ops=" << p_caps.supported_ops_mask.lo << ":" << p_caps.supported_ops_mask.hi
           << "|kc=" << p_caps.kernel_catalog.size();
    const std::string fingerprint = primary_id + "_" + fnv1a_128_hex(fp_raw.str()).substr(0, 16);

    const std::string cache_dir = opts.cache_dir.empty() ? default_hw_cache_dir() : opts.cache_dir;
    const std::filesystem::path cache_file = std::filesystem::path(cache_dir) / (fingerprint + ".json");

    if (!opts.force_reprobe) {
        std::error_code ec;
        if (std::filesystem::exists(cache_file, ec)) {
            try {
                std::ifstream ifs(cache_file);
                if (ifs.is_open()) {
                    nlohmann::json j;
                    ifs >> j;
                    out_profile = ProbedHardwareProfile::from_json(j);
                    out_profile.loaded_from_cache = true;
                    out_profile.cache_path        = cache_file.string();
                    // Refresh live free VRAM / free RAM estimate on cached load
                    if (out_profile.primary.is_unified_memory) {
                        out_profile.primary.free_vram_bytes = std::min(
                            out_profile.primary.total_vram_bytes,
                            std::max(detect_system_free_ram_bytes(), out_profile.primary.total_vram_bytes / 2));
                    }
                    return true;
                }
            } catch (...) {
                // Corrupt cache file: fall through to fresh reprobe
            }
        }
    }

    ProbedHardwareProfile prof;
    prof.fingerprint       = fingerprint;
    prof.host_name         = host;
    prof.os_arch           = os_arch;
    prof.probed_at_unix    = static_cast<int64_t>(std::time(nullptr));
    prof.loaded_from_cache = false;
    prof.cache_path        = cache_file.string();

    // Never mutate caller's primary_backend weights/caches: probe on a fresh scratch instance!
    auto scratch_primary = create_scratch_backend_for_id(primary_id);
    if (!scratch_primary) {
        if (out_err) *out_err = "Failed to instantiate scratch backend for '" + primary_id + "'";
        return false;
    }
    probe_single_device(*scratch_primary, prof.primary, opts);

    if (primary_id == "cpu") {
        prof.cpu = prof.primary;
    } else if (opts.probe_cpu_companion) {
        auto scratch_cpu = create_cpu_backend();
        if (scratch_cpu) {
            probe_single_device(*scratch_cpu, prof.cpu, opts);
        }
    } else {
        prof.cpu.backend_id            = "cpu";
        prof.cpu.device_name           = "CPU";
        prof.cpu.is_unified_memory     = true;
        prof.cpu.total_ram_bytes       = sys_ram;
        prof.cpu.free_vram_bytes       = detect_system_free_ram_bytes();
        prof.cpu.total_vram_bytes      = sys_ram;
        prof.cpu.cpu_cores             = cpu_cores;
        prof.cpu.physical_cpu_cores    = detect_recommended_cpu_threads();
        prof.cpu.measured_read_bw_gbps = measure_host_streaming_read_bw_gbps();
    }

    const std::string link_transport = prof.primary.is_unified_memory ? "zero_copy_unified" : "pinned_thread_shm";
    prof.gpu_cpu_link = benchmark_inter_slave_link(link_transport, prof.primary.is_unified_memory, "gpu-slave", "cpu-slave");
    prof.links.push_back(prof.gpu_cpu_link);

    if (opts.probe_tcp_loopback) {
        prof.tcp_loopback_link = benchmark_inter_slave_link("tcp_socket", false, "slave-0", "slave-1");
        prof.links.push_back(prof.tcp_loopback_link);
    }

    // Persist profile atomically to <cache_dir>/<fingerprint>.json
    {
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
        const std::filesystem::path tmp_file =
            cache_file.string() + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        if (ofs.is_open()) {
            const std::string payload = prof.to_json().dump(2);
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.close();
            std::filesystem::rename(tmp_file, cache_file, ec);
            if (ec) {
                std::filesystem::remove(tmp_file, ec);
            }
        }
    }

    out_profile = std::move(prof);
    return true;
}

bool probe_hardware_profile(ProbedHardwareProfile& out_profile,
                            const HwProbeOptions&  opts,
                            const std::string&     preferred_backend,
                            std::string*           out_err) {
    auto b = preferred_backend.empty()
                 ? create_backend()
                 : create_scratch_backend_for_id(preferred_backend);
    return probe_hardware_profile(b.get(), out_profile, opts, out_err);
}

} // namespace llmoo
