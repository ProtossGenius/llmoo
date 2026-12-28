#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/roofline.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/ir/pass.hpp"

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

struct QuantKernelProfile {
    DType       dtype             = DType::F32;
    std::string best_gemv_variant = "default";
    std::string best_gemm_variant = "default";
    double      gemv_bw_gbps      = 0.0; // Micro-benchmarked M=1 effective read bandwidth (GB/s)
    double      gemv_latency_us   = 0.0; // Micro-benchmarked M=1 latency (us)
    double      gemm_tflops       = 0.0; // Micro-benchmarked M=128 compute throughput (TFLOP/s)
    double      gemm_latency_us   = 0.0; // Micro-benchmarked M=128 latency (us)
    bool        supported_native  = true;

    std::unordered_map<std::string, double> variant_gemv_bw_gbps;
    std::unordered_map<std::string, double> variant_gemm_tflops;

    nlohmann::json           to_json() const;
    static QuantKernelProfile from_json(const nlohmann::json& j);
};

struct LinkPayloadSample {
    size_t payload_bytes  = 0;   // e.g. 2048 (2KB), 65536 (64KB), 1048576 (1MB)
    double latency_us     = 0.0;
    double bandwidth_gbps = 0.0;

    nlohmann::json          to_json() const;
    static LinkPayloadSample from_json(const nlohmann::json& j);
};

struct LinkMetrics {
    std::string                    src_device;
    std::string                    dst_device;
    std::string                    transport      = "pinned_thread_shm"; // "zero_copy_unified" | "pinned_thread_shm" | "tcp_socket"
    double                         latency_us     = 0.0;                 // Base small-payload (2KB) transfer latency
    double                         bandwidth_gbps = 0.0;                 // Sustained large-payload (1MB) bandwidth
    std::vector<LinkPayloadSample> samples;                              // Measured across 2KB, 64KB, 1MB payloads

    double estimate_transfer_us(size_t nbytes) const noexcept {
        if (transport == "zero_copy_unified") return latency_us;
        const double bw_bytes_per_us = bandwidth_gbps * 1e3; // 1 GB/s = 1000 B/us
        if (bw_bytes_per_us <= 1e-6) return latency_us;
        return latency_us + static_cast<double>(nbytes) / bw_bytes_per_us;
    }

    nlohmann::json    to_json() const;
    static LinkMetrics from_json(const nlohmann::json& j);
};

struct ProbedDeviceProfile {
    std::string                     backend_id;
    std::string                     device_name;
    HardwareSpec                    hw_spec;
    TargetCapabilities              target_caps;
    bool                            is_unified_memory         = false;
    size_t                          free_vram_bytes           = 0;
    size_t                          total_vram_bytes          = 0;
    size_t                          total_ram_bytes           = 0;
    int                             cpu_cores                 = 1;
    int                             physical_cpu_cores        = 1;
    double                          measured_read_bw_gbps     = 0.0;
    double                          measured_gemm_tflops      = 0.0;
    double                          kernel_launch_overhead_us = 1.5;
    std::vector<QuantKernelProfile> quant_profiles;

    const QuantKernelProfile* find_quant_profile(DType dt) const noexcept;
    double effective_gemv_bw_gbps(DType dt, const std::string& variant = "") const noexcept;
    double effective_gemm_tflops(DType dt, const std::string& variant = "") const noexcept;

    nlohmann::json            to_json() const;
    static ProbedDeviceProfile from_json(const nlohmann::json& j);
};

struct ProbedHardwareProfile {
    std::string                      fingerprint;
    std::string                      host_name;
    std::string                      os_arch;
    int64_t                          probed_at_unix    = 0;
    bool                             loaded_from_cache = false;
    std::string                      cache_path;
    ProbedDeviceProfile              primary;
    ProbedDeviceProfile              cpu;
    std::vector<ProbedDeviceProfile> extra_slaves;
    LinkMetrics                      gpu_cpu_link;
    LinkMetrics                      tcp_loopback_link;
    std::vector<LinkMetrics>         links;

    nlohmann::json              to_json() const;
    static ProbedHardwareProfile from_json(const nlohmann::json& j);
};

struct HwProbeOptions {
    std::string cache_dir;             // Empty => ~/.llmoo/hw_cache (or $LLMOO_HOME/hw_cache)
    bool        force_reprobe       = false;
    bool        probe_cpu_companion = true;
    bool        probe_tcp_loopback  = false;
    int         cpu_threads         = 0; // 0 => hardware default
    int         warmup_iters        = 2;
    int         bench_iters         = 5;
};

std::string default_hw_cache_dir();

// 生成形状为 [K, N] 的合成权重（原生 GGUF 块格式，无 NaN/非规格化数），供探测与内核调优使用
io::RawTensorData make_synthetic_weight_matrix(const std::string& name, int K, int N, DType dt);

// 按后端 id（"cpu"|"mlx"|"cuda"|"wgpu"|...，可带设备后缀）创建一个独立的 scratch 后端实例
std::unique_ptr<Backend> create_scratch_backend(const std::string& backend_id);

// 规范化后端名称：如 "WGPU(Apple M5 Max,Metal)" -> "wgpu"
std::string normalize_backend_name(const std::string& raw);
int         detect_recommended_cpu_threads();
size_t      detect_system_total_ram_bytes();
size_t      detect_system_free_ram_bytes();

// Measures actual transfer latency & bandwidth across 2KB, 64KB, and 1MB payloads
LinkMetrics benchmark_inter_slave_link(const std::string& transport,
                                       bool               is_unified_memory = false,
                                       const std::string& src_device        = "gpu-slave",
                                       const std::string& dst_device        = "cpu-slave");

// Probes active backend (and optional CPU companion + inter-slave links), caching under <cache_dir>/<fingerprint>.json
bool probe_hardware_profile(Backend*               primary_backend,
                            ProbedHardwareProfile& out_profile,
                            const HwProbeOptions&  opts    = {},
                            std::string*           out_err = nullptr);

// Convenience overload: creates default/preferred backend automatically
bool probe_hardware_profile(ProbedHardwareProfile& out_profile,
                            const HwProbeOptions&  opts              = {},
                            const std::string&     preferred_backend = "",
                            std::string*           out_err           = nullptr);

} // namespace llmoo
