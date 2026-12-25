// FILE_PATH: src/backend/rocm/rocm_backend.hip
#include "llmoo/backend/backend.hpp"
#include "../cuda/gguf_loader.hpp"
#include "rocm_kernels.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llmoo {

namespace {

#define LLMOO_HIP_CHECK(expr)                                                           \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            std::fprintf(stderr, "[llmoo/rocm] HIP error %s at %s:%d\n",                \
                         hipGetErrorString(_err), __FILE__, __LINE__);                  \
            return false;                                                               \
        }                                                                               \
    } while (0)

int pad_up(int value, int align) {
    return ((value + align - 1) / align) * align;
}

const char* rocm_fused_step_kind_name(FusedStepKind k) {
    switch (k) {
        case FusedStepKind::SingleOp:            return "SingleOp";
        case FusedStepKind::FusedQKV:            return "FusedQKV";
        case FusedStepKind::FusedParallelLinear: return "FusedParallelLinear";
        case FusedStepKind::FusedGateUpSwiGLU:   return "FusedGateUpSwiGLU";
        case FusedStepKind::FusedGateUpGeGLU:    return "FusedGateUpGeGLU";
        case FusedStepKind::FusedResidualNorm:   return "FusedResidualNorm";
        case FusedStepKind::FusedRopeCache:      return "FusedRopeCache";
        case FusedStepKind::FusedLinearResidual: return "FusedLinearResidual";
        case FusedStepKind::FusedElemChain:      return "FusedElemChain";
        case FusedStepKind::FusedMoeRouterTopK:  return "FusedMoeRouterTopK";
        default:                                 return "Unknown";
    }
}

int ggml_type_to_quant_kind(cuda_detail::GgmlTensorType t) {
    switch (t) {
        case cuda_detail::GgmlTensorType::Q8_0: return rocm_kernels::QK_Q8_0;
        case cuda_detail::GgmlTensorType::Q4_0: return rocm_kernels::QK_Q4_0;
        case cuda_detail::GgmlTensorType::Q5_0: return rocm_kernels::QK_Q5_0;
        case cuda_detail::GgmlTensorType::Q4_K: return rocm_kernels::QK_Q4_K;
        case cuda_detail::GgmlTensorType::Q6_K: return rocm_kernels::QK_Q6_K;
        default:                                return -1;
    }
}

bool quant_needs_x_sum(cuda_detail::GgmlTensorType t) {
    return t == cuda_detail::GgmlTensorType::Q4_0 ||
           t == cuda_detail::GgmlTensorType::Q4_K;
}

bool quant_type_supported_decode(cuda_detail::GgmlTensorType t, int in_dim) {
    if (t == cuda_detail::GgmlTensorType::Q8_0 ||
        t == cuda_detail::GgmlTensorType::Q4_0 ||
        t == cuda_detail::GgmlTensorType::Q5_0) {
        return (in_dim & 31) == 0;
    }
    if (t == cuda_detail::GgmlTensorType::Q4_K ||
        t == cuda_detail::GgmlTensorType::Q6_K) {
        return (in_dim & 255) == 0;
    }
    return false;
}

struct DeviceWeight {
    std::string                 name;
    cuda_detail::GgmlTensorType type    = cuda_detail::GgmlTensorType::F32;
    std::vector<int64_t>        dims;
    int                         in_dim  = 0;
    int                         out_dim = 0;
    size_t                      numel   = 0;

    int8_t*  d_qs           = nullptr;
    __half*  d_scales       = nullptr;
    __half*  d_f16          = nullptr;
    float*   d_f32          = nullptr;
    uint8_t* d_raw          = nullptr;
    void*    h_qs           = nullptr;
    void*    h_scales       = nullptr;
    void*    h_f16          = nullptr;
    void*    h_f32          = nullptr;
    void*    h_raw          = nullptr;
    size_t   raw_bytes      = 0;
    bool     is_host_mapped = false;

    void free_dev() {
        auto free_pair = [](auto*& dp, void*& hp) {
            if (hp) {
                (void)hipHostFree(hp);
                hp = nullptr;
                dp = nullptr;
            } else if (dp) {
                (void)hipFree(dp);
                dp = nullptr;
            }
        };
        free_pair(d_qs,     h_qs);
        free_pair(d_scales, h_scales);
        free_pair(d_f16,    h_f16);
        free_pair(d_f32,    h_f32);
        free_pair(d_raw,    h_raw);
        raw_bytes      = 0;
        is_host_mapped = false;
    }
};

// Per-layer VRAM + hipHostMallocMapped split KV cache:
// When weights fit in VRAM but weights + full KV slightly exceed VRAM, layers [0..vram_layers)
// reside in device VRAM and ONLY the tail layers [vram_layers..n_layers) spill zero-copy to host RAM.
struct DeviceCache {
    ResolvedCacheSpec spec;
    __half*           d_vram_block = nullptr;
    __half*           d_host_block = nullptr;
    void*             h_host_block = nullptr;
    int               vram_layers  = 0;
    size_t            layer_elems  = 0;
    size_t            vram_bytes   = 0;
    size_t            host_bytes   = 0;

    __half* layer_ptr(int layer) const {
        const int l = std::max(0, layer);
        if (l < vram_layers && d_vram_block) {
            return d_vram_block + static_cast<size_t>(l) * layer_elems;
        }
        if (d_host_block) {
            return d_host_block + static_cast<size_t>(l - vram_layers) * layer_elems;
        }
        return d_vram_block;
    }

    void free_dev() {
        if (d_vram_block) { (void)hipFree(d_vram_block); d_vram_block = nullptr; }
        if (h_host_block) { (void)hipHostFree(h_host_block); h_host_block = nullptr; d_host_block = nullptr; }
        vram_layers = 0;
        layer_elems = 0;
        vram_bytes  = 0;
        host_bytes  = 0;
    }
};

struct RingBackup {
    std::string cache_name;
    int         layer     = -1;
    int         split_pos = 0;
    int         ring_len  = 0;
    __half*     d_buf     = nullptr;
    void*       h_buf     = nullptr;
    size_t      cap_elems = 0;

    void free_dev() {
        if (h_buf)      { (void)hipHostFree(h_buf); h_buf = nullptr; d_buf = nullptr; }
        else if (d_buf) { (void)hipFree(d_buf);     d_buf = nullptr; }
        cap_elems = 0;
        cache_name.clear();
        layer     = -1;
        split_pos = 0;
        ring_len  = 0;
    }
};

} // namespace

class RocmBackend final : public Backend {
public:
    RocmBackend() {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            (void)hipGetDeviceProperties(&prop_, dev);
            std::snprintf(name_buf_, sizeof(name_buf_), "ROCm(%s,%s)",
                          prop_.name, prop_.gcnArchName);
            // On RDNA (major >= 10), HIP multiProcessorCount reports WGPs (2 CUs per WGP).
            cu_count_ = (prop_.major >= 10)
                            ? std::max(1, prop_.multiProcessorCount * 2)
                            : std::max(1, prop_.multiProcessorCount);
            use_wmma_i8_ = (prop_.major >= 11) && (std::getenv("LLMOO_ROCM_NO_WMMA") == nullptr);
            if (const char* env_q8 = std::getenv("LLMOO_ROCM_Q8_PREFILL")) {
                if (std::strcmp(env_q8, "fp16") == 0)      q8_prefill_mode_ = 1;
                else if (std::strcmp(env_q8, "wmma") == 0) q8_prefill_mode_ = 2;
            }
            if (std::getenv("LLMOO_ROCM_2STREAM") != nullptr) {
                enable_two_stream_ = true;
            }
            if (std::getenv("LLMOO_ROCM_NO_2STREAM") != nullptr) {
                enable_two_stream_ = false;
            }
            if (std::getenv("LLMOO_ROCM_PROFILE") != nullptr) {
                rocm_profile_enabled_ = true;
            }
            if (const char* env_tm = std::getenv("LLMOO_ROCM_TILE_MB")) {
                const int mb = std::atoi(env_tm);
                if (mb >= 4 && mb <= 128) tile_mb_override_ = mb;
            }
        } else {
            std::snprintf(name_buf_, sizeof(name_buf_), "ROCm");
        }
        (void)hipStreamCreate(&stream_);
        (void)hipStreamCreateWithFlags(&dequant_stream_, hipStreamNonBlocking);
        for (int i = 0; i < 2; ++i) {
            (void)hipEventCreateWithFlags(&ev_dq_done_[i], hipEventDisableTiming);
            (void)hipEventCreateWithFlags(&ev_gemm_done_[i], hipEventDisableTiming);
            (void)hipEventRecord(ev_gemm_done_[i], stream_);
        }
        (void)hipblasCreate(&hipblas_);
        (void)hipblasSetStream(hipblas_, stream_);
        (void)hipHostMalloc(&h_tok_pinned_, sizeof(int32_t));
    }

    ~RocmBackend() override {
        release_all();
        if (h_tok_pinned_) (void)hipHostFree(h_tok_pinned_);
        if (hipblas_)      (void)hipblasDestroy(hipblas_);
        for (int i = 0; i < 2; ++i) {
            if (ev_dq_done_[i])   (void)hipEventDestroy(ev_dq_done_[i]);
            if (ev_gemm_done_[i]) (void)hipEventDestroy(ev_gemm_done_[i]);
        }
        if (dequant_stream_) (void)hipStreamDestroy(dequant_stream_);
        if (stream_)         (void)hipStreamDestroy(stream_);
    }

    const char* name() const override { return name_buf_; }

    bool is_unified_memory() const noexcept override {
        return prop_.integrated != 0;
    }

    void set_profiling_enabled(bool enabled) override {
        profiling_enabled_ = enabled;
        if (!enabled) step_telemetry_.clear();
    }

    std::vector<OpTelemetryEntry> take_step_telemetry() override {
        std::vector<OpTelemetryEntry> out;
        out.swap(step_telemetry_);
        return out;
    }

    void set_runtime_schedule_json(const std::string& json) override {
        runtime_schedule_json_ = json;
        bool new_fuse_lmhead = true;
        if (!json.empty()) {
            try {
                auto j = nlohmann::json::parse(json);
                if (j.contains("decode_fuse_lmhead_argmax") && j["decode_fuse_lmhead_argmax"].is_boolean()) {
                    new_fuse_lmhead = j["decode_fuse_lmhead_argmax"].get<bool>();
                }
            } catch (...) {
                // Keep defaults on partial/non-JSON hints
            }
        }
        if (new_fuse_lmhead != decode_fuse_lmhead_argmax_) {
            decode_fuse_lmhead_argmax_ = new_fuse_lmhead;
            destroy_decode_graph();
        }
    }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name   = name_buf_;
        hw.compute_units = cu_count_;
        hw.vram_bytes    = prop_.totalGlobalMem;
        if (prop_.memoryClockRate > 0 && prop_.memoryBusWidth > 0) {
            // On Linux ROCm/amdgpu, discrete RDNA GDDR6/GDDR7 (major >= 10, bus <= 512) reports
            // base MCLK (~1000-1500 MHz, 1/16 of effective GDDR6 transfer rate), while HBM/CDNA
            // (bus >= 1024) reports standard DDR clock (2x effective rate).
            const double clk_mult = (prop_.major >= 10 && prop_.memoryBusWidth <= 512 && prop_.memoryClockRate <= 2000000)
                                        ? 16.0
                                        : 2.0;
            hw.peak_bw_gbps = clk_mult * static_cast<double>(prop_.memoryClockRate) * 1e3 *
                              (static_cast<double>(prop_.memoryBusWidth) / 8.0) / 1e9;
            hw.sustained_bw_gbps = hw.peak_bw_gbps * 0.85;
        }
        const double ghz = (prop_.clockRate > 0) ? (static_cast<double>(prop_.clockRate) / 1e6) : 2.0;
        // RDNA3/4 (major >= 11) and CDNA2/3 (major == 9, minor >= 4): 512 FP16 matrix ops/CU/clk
        const double ops_per_cu_clk = (prop_.major >= 11 || (prop_.major == 9 && prop_.minor >= 4)) ? 512.0 : 256.0;
        hw.peak_compute_tflops = static_cast<double>(cu_count_) * ops_per_cu_clk * ghz / 1e3;
        return hw;
    }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name          = name_buf_;
        caps.compute_major        = prop_.major;
        caps.compute_minor        = prop_.minor;
        caps.has_int8_dp4a        = true;
        caps.has_fp16_tensor_core = true;
        caps.supports_cuda_graph  = true;
        caps.preferred_kv_dtype   = DType::F16;

        caps.supported_ops_mask = 0;
        caps.allow_op(OpType::EMBEDDING);
        caps.allow_op(OpType::RMS_NORM);
        caps.allow_op(OpType::LAYER_NORM);
        caps.allow_op(OpType::LINEAR);
        caps.allow_op(OpType::ROPE_NEOX);
        caps.allow_op(OpType::CACHE_APPEND);
        caps.allow_op(OpType::CACHE_RING);
        caps.allow_op(OpType::CACHE_SET);
        caps.allow_op(OpType::GQA_ATTENTION);
        caps.allow_op(OpType::SWIGLU);
        caps.allow_op(OpType::GEGLU);
        caps.allow_op(OpType::RELU);
        caps.allow_op(OpType::GELU);
        caps.allow_op(OpType::SILU);
        caps.allow_op(OpType::SIGMOID);
        caps.allow_op(OpType::RESIDUAL_ADD);
        caps.allow_op(OpType::SLICE_QKV);
        caps.allow_op(OpType::SPATIAL_MERGE);
        caps.allow_op(OpType::BIDIR_ATTENTION);
        caps.allow_op(OpType::LOGIT_SOFTCAP);
        caps.allow_op(OpType::EW_MUL);
        caps.allow_op(OpType::EW_ADD);
        caps.allow_op(OpType::SCALE);
        caps.allow_op(OpType::SLICE);
        caps.allow_op(OpType::CONV1D);
        caps.allow_op(OpType::CROSS_ATTENTION);
        caps.allow_op(OpType::MEAN_POOL);
        caps.allow_op(OpType::L2_NORM);
        caps.allow_op(OpType::TRANSPOSE);

        caps.fuse_qkv                 = true;
        caps.fuse_gate_up_swiglu      = true;
        caps.fuse_gate_up_geglu       = true;
        caps.fuse_residual_norm       = true;
        caps.fuse_rope_cache          = true;
        caps.fuse_linear_residual     = true;
        caps.fuse_elem_chain          = false;
        caps.allow_mixed_quant_fusion = true;
        caps.fast_quant_mask          = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) |
                                        dtype_bit(DType::Q5_0) | dtype_bit(DType::Q4_K) |
                                        dtype_bit(DType::Q6_K) | dtype_bit(DType::F16)  |
                                        dtype_bit(DType::F32);
        return caps;
    }

    // Estimate FP16 KV cache footprint from ModelConfig + target max_ctx.
    static size_t estimate_rocm_kv_bytes(const ModelConfig& cfg, int max_ctx) {
        const int n_layer = cfg.get_int("n_layer", 0);
        const int eff_ctx = (max_ctx > 0) ? max_ctx : cfg.get_int("n_ctx", 512);
        if (n_layer <= 0 || eff_ctx <= 0) return 0;

        const int n_head    = std::max(1, cfg.get_int("n_head", 1));
        const int n_head_kv = std::max(1, cfg.get_int("n_head_kv", n_head));
        int head_dim        = cfg.get_int("head_dim", 0);
        if (head_dim <= 0) {
            const int n_embd = cfg.get_int("n_embd", 0);
            head_dim = (n_embd > 0) ? std::max(1, n_embd / n_head) : 64;
        }
        const int swa_head_dim = cfg.get_int("attention.key_length_swa", 0);
        const int kv_head_dim  = std::max(head_dim, swa_head_dim);

        const int swa_window = std::max(
            cfg.get_int("swa_window", 0),
            std::max(cfg.get_int("sliding_window", 0),
                     cfg.get_int("attention.sliding_window", 0)));

        size_t kv_ctx_layers = 0;
        if (swa_window > 0 && eff_ctx > swa_window) {
            const int pattern = std::max(cfg.get_int("sliding_window_pattern", 0),
                                         cfg.get_int("attention.sliding_window_pattern", 0));
            if (pattern > 1) {
                const int n_global = std::max(1, (n_layer + pattern - 1) / pattern);
                const int n_swa    = std::max(0, n_layer - n_global);
                kv_ctx_layers = static_cast<size_t>(n_global) * static_cast<size_t>(eff_ctx) +
                                static_cast<size_t>(n_swa)    * static_cast<size_t>(swa_window);
            } else {
                kv_ctx_layers = static_cast<size_t>(n_layer) * static_cast<size_t>(swa_window);
            }
        } else {
            kv_ctx_layers = static_cast<size_t>(n_layer) * static_cast<size_t>(eff_ctx);
        }
        return 4ull * kv_ctx_layers * static_cast<size_t>(n_head_kv) * static_cast<size_t>(kv_head_dim);
    }

    // Universal L=512 prefill workspace & activation scratch reserve (model-dimension parameterized).
    // Guarantees slot_bufs_, FP16 dequant tiles, attention scratch, and hipBLAS workspace remain
    // resident in high-BW device VRAM even when KV caches or tail weights spill to host-mapped RAM.
    static size_t estimate_rocm_workspace_reserve_bytes(const ModelConfig& cfg) {
        constexpr size_t kMinWorkspaceReserve = 640ull * 1024ull * 1024ull;
        const size_t n_embd = static_cast<size_t>(std::max(1, cfg.get_int("n_embd", 4096)));
        const size_t n_ff   = static_cast<size_t>(std::max<int>(static_cast<int>(n_embd), cfg.get_int("n_ff", static_cast<int>(n_embd * 4))));
        constexpr size_t kRefL = 512u;
        const size_t phys_slot_bytes   = kRefL * (4u * n_embd + 3u * n_ff) * sizeof(float);
        const size_t f16_scratch_bytes = kRefL * (n_embd + n_ff) * sizeof(__half);
        const size_t tile_and_blas     = (128ull + 192ull) * 1024ull * 1024ull;
        return std::max(kMinWorkspaceReserve, phys_slot_bytes + f16_scratch_bytes + tile_and_blas);
    }

    // Weight-First dynamic VRAM reserve before uploading model weights:
    // Reserve ONLY the L=512 workspace/scratch margin — NEVER subtract max_ctx KV cache from the
    // weight upload budget! Hot weights are read 100% on every token; when weights + KV exceed VRAM,
    // init_caches places [0..vram_layers) of KV in remaining VRAM (above workspace_reserve) and
    // spills ONLY overflow tail KV layers to zero-copy hipHostMallocMapped RAM.
    static size_t estimate_rocm_vram_reserve_bytes(const ModelConfig& cfg,
                                                   int                /*max_ctx*/,
                                                   size_t             /*est_weight_bytes*/) {
        const size_t ws_reserve = estimate_rocm_workspace_reserve_bytes(cfg);
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > 0) {
            return std::min(ws_reserve, free_b / 2u);
        }
        return ws_reserve;
    }

    template <typename T>
    static bool rocm_alloc_or_mapped(T**    out_dev_ptr,
                                     void** out_host_ptr,
                                     size_t nbytes,
                                     size_t reserve_bytes = 64ull * 1024ull * 1024ull) {
        *out_dev_ptr  = nullptr;
        *out_host_ptr = nullptr;
        if (nbytes == 0) return true;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > nbytes + reserve_bytes) {
            if (hipMalloc(reinterpret_cast<void**>(out_dev_ptr), nbytes) == hipSuccess) {
                return true;
            }
            (void)hipGetLastError();
        }
        void* hptr = nullptr;
        if (hipHostMalloc(&hptr, nbytes, hipHostMallocMapped) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        void* dptr = nullptr;
        if (hipHostGetDevicePointer(&dptr, hptr, 0) != hipSuccess) {
            (void)hipHostFree(hptr);
            (void)hipGetLastError();
            return false;
        }
        *out_dev_ptr  = reinterpret_cast<T*>(dptr);
        *out_host_ptr = hptr;
        return true;
    }

    template <typename T>
    static bool rocm_upload_weight_buf(T**         out_dev_ptr,
                                       void**      out_host_ptr,
                                       const void* src_data,
                                       size_t      nbytes,
                                       bool&       out_host_mapped,
                                       size_t      reserve_bytes) {
        *out_dev_ptr  = nullptr;
        *out_host_ptr = nullptr;
        size_t free_b = 0, total_b = 0;
        if (!out_host_mapped &&
            hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
            free_b > nbytes + reserve_bytes) {
            if (hipMalloc(reinterpret_cast<void**>(out_dev_ptr), nbytes) == hipSuccess) {
                if (hipMemcpy(*out_dev_ptr, src_data, nbytes, hipMemcpyHostToDevice) == hipSuccess) {
                    return true;
                }
                (void)hipFree(*out_dev_ptr);
                *out_dev_ptr = nullptr;
            }
            (void)hipGetLastError();
        }
        // Zero-copy pinned host RAM fallback (0 bytes GPU VRAM, PCIe-mapped accessible by ROCm kernels)
        void* hptr = nullptr;
        if (hipHostMalloc(&hptr, nbytes, hipHostMallocMapped) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        std::memcpy(hptr, src_data, nbytes);
        void* dptr = nullptr;
        if (hipHostGetDevicePointer(&dptr, hptr, 0) != hipSuccess) {
            (void)hipHostFree(hptr);
            (void)hipGetLastError();
            return false;
        }
        *out_dev_ptr    = reinterpret_cast<T*>(dptr);
        *out_host_ptr   = hptr;
        out_host_mapped = true;
        return true;
    }

    static bool rocm_upload_q8_0_weight_buf(DeviceWeight&                dw,
                                            const std::vector<int8_t>&   soa_qs,
                                            const std::vector<uint16_t>& soa_d,
                                            size_t                       reserve_bytes) {
        const size_t qs_bytes = soa_qs.size() * sizeof(int8_t);
        const size_t sc_bytes = soa_d.size() * sizeof(uint16_t);
        const size_t q8_tot   = qs_bytes + sc_bytes;
        size_t free_b = 0, total_b = 0;
        const bool force_host = !(hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                                  free_b > q8_tot + reserve_bytes);
        dw.is_host_mapped = force_host;
        if (!rocm_upload_weight_buf(&dw.d_qs, &dw.h_qs, soa_qs.data(), qs_bytes, dw.is_host_mapped, reserve_bytes + sc_bytes)) {
            return false;
        }
        const size_t sc_reserve = dw.is_host_mapped
            ? reserve_bytes
            : (reserve_bytes > (4ull << 20) ? reserve_bytes - (4ull << 20) : 0);
        if (!rocm_upload_weight_buf(&dw.d_scales, &dw.h_scales, soa_d.data(), sc_bytes, dw.is_host_mapped, sc_reserve)) {
            dw.free_dev();
            return false;
        }
        return true;
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        return load_parsed_model_impl(parsed, nullptr, 0, out_cfg, out_vocab, out_weight_shapes);
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx,
                                    ModelConfig&                    out_cfg,
                                    VocabData&                      out_vocab,
                                    TensorShapeMap&                 out_weight_shapes) override {
        if (allowed_weights.empty()) {
            return load_parsed_model_impl(parsed, nullptr, max_ctx, out_cfg, out_vocab, out_weight_shapes);
        }
        std::unordered_set<std::string> keep(allowed_weights.begin(), allowed_weights.end());
        if (keep.count("output.weight")) keep.insert("token_embd.weight");
        return load_parsed_model_impl(parsed, &keep, max_ctx, out_cfg, out_vocab, out_weight_shapes);
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx) override {
        ModelConfig    tmp_cfg;
        VocabData      tmp_vocab;
        TensorShapeMap tmp_shapes;
        return load_parsed_model_filtered(parsed, allowed_weights, max_ctx, tmp_cfg, tmp_vocab, tmp_shapes);
    }

    bool load_parsed_model_impl(const io::ParsedModel&                 parsed,
                                const std::unordered_set<std::string>* keep_weights,
                                int                                    max_ctx,
                                ModelConfig&                           out_cfg,
                                VocabData&                             out_vocab,
                                TensorShapeMap&                        out_weight_shapes) {
        release_model();
        cfg_ = parsed.cfg;
        if (max_ctx > 0) cfg_.set("n_ctx", max_ctx);
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;
        out_weight_shapes.clear();

        size_t est_weight_bytes = 0;
        for (const auto& raw_t : parsed.tensors) {
            if (keep_weights && keep_weights->find(raw_t.name) == keep_weights->end()) continue;
            est_weight_bytes += raw_t.bytes.size();
        }
        const size_t vram_reserve_bytes = estimate_rocm_vram_reserve_bytes(cfg_, max_ctx, est_weight_bytes);

        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;
        max_layer_weight_elems_ = 0;
        size_t spilled_tensors = 0, spilled_bytes = 0;

        for (const auto& raw_t : parsed.tensors) {
            if (keep_weights && keep_weights->find(raw_t.name) == keep_weights->end()) continue;
            const size_t nbytes = raw_t.bytes.size();
            DeviceWeight dw;
            dw.name    = raw_t.name;
            dw.dims    = raw_t.dims;
            dw.in_dim  = raw_t.dims.empty() ? 0 : static_cast<int>(raw_t.dims[0]);
            dw.out_dim = (raw_t.dims.size() >= 2) ? static_cast<int>(raw_t.dims[1]) : dw.in_dim;
            int64_t nel = raw_t.dims.empty() ? 0 : 1;
            for (int64_t d : raw_t.dims) nel *= d;
            dw.numel = static_cast<size_t>(std::max<int64_t>(0, nel));

            if (raw_t.dtype == DType::Q8_0 && !raw_t.mlx_affine.enabled &&
                raw_t.dims.size() >= 2 && (dw.in_dim & 31) == 0) {
                dw.type = cuda_detail::GgmlTensorType::Q8_0;
                const size_t n_blocks = dw.numel / 32;
                cuda_detail::repack_q8_0_to_soa(raw_t.bytes.data(), n_blocks, soa_qs, soa_d);
                if (!rocm_upload_q8_0_weight_buf(dw, soa_qs, soa_d, vram_reserve_bytes)) return false;
            } else if (!raw_t.mlx_affine.enabled && raw_t.dims.size() >= 2 &&
                       ((raw_t.dtype == DType::Q4_0 && (dw.in_dim & 31) == 0) ||
                        (raw_t.dtype == DType::Q5_0 && (dw.in_dim & 31) == 0) ||
                        (raw_t.dtype == DType::Q4_K && (dw.in_dim & 255) == 0) ||
                        (raw_t.dtype == DType::Q6_K && (dw.in_dim & 255) == 0))) {
                dw.type = (raw_t.dtype == DType::Q4_0) ? cuda_detail::GgmlTensorType::Q4_0
                        : (raw_t.dtype == DType::Q5_0) ? cuda_detail::GgmlTensorType::Q5_0
                        : (raw_t.dtype == DType::Q4_K) ? cuda_detail::GgmlTensorType::Q4_K
                                                       : cuda_detail::GgmlTensorType::Q6_K;
                dw.raw_bytes = nbytes;
                if (!rocm_upload_weight_buf(&dw.d_raw, &dw.h_raw, raw_t.bytes.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                    return false;
                }
            } else if (raw_t.dtype == DType::F16 && raw_t.dims.size() >= 2) {
                dw.type = cuda_detail::GgmlTensorType::F16;
                if (!rocm_upload_weight_buf(&dw.d_f16, &dw.h_f16, raw_t.bytes.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                    return false;
                }
            } else if (raw_t.dtype == DType::BF16 && raw_t.dims.size() >= 2) {
                const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(raw_t.bytes.data());
                std::vector<__half> tmp_f16(dw.numel);
                for (size_t i = 0; i < dw.numel; ++i) {
                    uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &bits, sizeof(float));
                    tmp_f16[i] = __float2half(fv);
                }
                dw.type = cuda_detail::GgmlTensorType::F16;
                if (!rocm_upload_weight_buf(&dw.d_f16, &dw.h_f16, tmp_f16.data(), tmp_f16.size() * sizeof(__half), dw.is_host_mapped, vram_reserve_bytes)) {
                    return false;
                }
            } else if ((dtype_is_quantized(raw_t.dtype) || raw_t.mlx_affine.enabled) && raw_t.dims.size() >= 2) {
                std::vector<float> tmp_f32;
                if (!io::decode_tensor_f32(raw_t, tmp_f32)) return false;
                std::vector<__half> tmp_f16(tmp_f32.size());
                for (size_t i = 0; i < tmp_f32.size(); ++i) tmp_f16[i] = __float2half(tmp_f32[i]);
                dw.type = cuda_detail::GgmlTensorType::F16;
                if (!rocm_upload_weight_buf(&dw.d_f16, &dw.h_f16, tmp_f16.data(), tmp_f16.size() * sizeof(__half), dw.is_host_mapped, vram_reserve_bytes)) {
                    return false;
                }
            } else {
                std::vector<float> tmp_f32;
                if (!io::decode_tensor_f32(raw_t, tmp_f32)) return false;
                dw.type = cuda_detail::GgmlTensorType::F32;
                if (!rocm_upload_weight_buf(&dw.d_f32, &dw.h_f32, tmp_f32.data(), tmp_f32.size() * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                    return false;
                }
            }

            const DType w_dt = cuda_detail::ggml_tensor_type_to_dtype(dw.type);
            const size_t stored_bytes = (dw.type == cuda_detail::GgmlTensorType::F16) ? (dw.numel * sizeof(__half))
                                      : (dw.type == cuda_detail::GgmlTensorType::F32) ? (dw.numel * sizeof(float))
                                      : nbytes;
            if (dw.is_host_mapped) {
                ++spilled_tensors;
                spilled_bytes += stored_bytes;
            }
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, w_dt, stored_bytes};
            total_weight_bytes_          += stored_bytes;
            weights_[raw_t.name]          = std::move(dw);
        }
        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
        }
        if (spilled_tensors > 0) {
            std::fprintf(stderr,
                         "[llmoo/rocm] Host-mapped weight spill: %zu tensors (%.2f GiB) in zero-copy pinned RAM, %.2f GiB in VRAM\n",
                         spilled_tensors,
                         spilled_bytes / (1024.0 * 1024.0 * 1024.0),
                         (total_weight_bytes_ - spilled_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
        return true;
    }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        release_model();

        cuda_detail::GgufFile gf;
        if (!cuda_detail::parse_gguf_header(gguf_path, gf)) {
            std::fprintf(stderr, "[llmoo/rocm] Failed to parse GGUF header: %s\n", gguf_path);
            return false;
        }

        const int ctx_padded = pad_up(std::max(32, max_ctx), 32);
        cuda_detail::populate_model_config(gf, cfg_, ctx_padded);

        out_vocab        = VocabData{};
        out_vocab.bos_id = cfg_.get_int("bos_id", 151643);
        out_vocab.eos_id = cfg_.get_int("eos_id", 151645);
        if (auto it = gf.kv_str_arr.find("tokenizer.ggml.tokens"); it != gf.kv_str_arr.end()) {
            out_vocab.tokens = std::move(it->second);
            if (cfg_.get_int("n_vocab", 0) <= 0) cfg_.set("n_vocab", static_cast<int>(out_vocab.tokens.size()));
        }
        if (auto it = gf.kv_str_arr.find("tokenizer.ggml.merges"); it != gf.kv_str_arr.end()) {
            out_vocab.merges = std::move(it->second);
        }
        if (auto it = gf.kv_f32_arr.find("tokenizer.ggml.scores"); it != gf.kv_f32_arr.end()) {
            out_vocab.scores = std::move(it->second);
        }
        if (auto it = gf.kv_i32_arr.find("tokenizer.ggml.token_type"); it != gf.kv_i32_arr.end()) {
            out_vocab.token_types = std::move(it->second);
        }
        if (auto it = gf.kv_int.find("tokenizer.ggml.add_bos_token"); it != gf.kv_int.end()) {
            out_vocab.has_add_bos = true;
            out_vocab.add_bos     = (it->second != 0);
        } else if (cfg_.has("tokenizer.ggml.add_bos_token")) {
            out_vocab.has_add_bos = true;
            bool bval = false;
            int  ival = 0;
            if (cfg_.try_get<bool>("tokenizer.ggml.add_bos_token", bval)) out_vocab.add_bos = bval;
            else if (cfg_.try_get<int>("tokenizer.ggml.add_bos_token", ival)) out_vocab.add_bos = (ival != 0);
        }
        if (auto it = gf.kv_int.find("tokenizer.ggml.add_space_prefix"); it != gf.kv_int.end()) {
            out_vocab.has_add_space_prefix = true;
            out_vocab.add_space_prefix     = (it->second != 0);
        } else if (cfg_.has("tokenizer.ggml.add_space_prefix")) {
            out_vocab.has_add_space_prefix = true;
            bool bval = true;
            int  ival = 1;
            if (cfg_.try_get<bool>("tokenizer.ggml.add_space_prefix", bval)) out_vocab.add_space_prefix = bval;
            else if (cfg_.try_get<int>("tokenizer.ggml.add_space_prefix", ival)) out_vocab.add_space_prefix = (ival != 0);
        }
        if (!out_vocab.tokens.empty()) {
            static const std::unordered_set<std::string> kEotTokens = {
                "<end_of_turn>",
                "<|im_end|>",
                "<|eot_id|>",
                "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                "<|end|>",
            };
            std::vector<int> eos_ids = cfg_.get_int_vec("eos_ids");
            if (out_vocab.eos_id >= 0 &&
                std::find(eos_ids.begin(), eos_ids.end(), out_vocab.eos_id) == eos_ids.end()) {
                eos_ids.push_back(out_vocab.eos_id);
            }
            bool added_eot = false;
            for (size_t tid = 0; tid < out_vocab.tokens.size(); ++tid) {
                if (kEotTokens.count(out_vocab.tokens[tid]) > 0) {
                    const int id_int = static_cast<int>(tid);
                    if (std::find(eos_ids.begin(), eos_ids.end(), id_int) == eos_ids.end()) {
                        eos_ids.push_back(id_int);
                        added_eot = true;
                    }
                }
            }
            if (added_eot || (!eos_ids.empty() && !cfg_.has("eos_ids"))) {
                cfg_.set("eos_ids", eos_ids);
            }
        }

        size_t est_weight_bytes = 0;
        for (const auto& ti : gf.tensors) {
            est_weight_bytes += ti.nbytes();
        }
        const size_t vram_reserve_bytes = estimate_rocm_vram_reserve_bytes(cfg_, ctx_padded, est_weight_bytes);

        FILE* fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;

        out_weight_shapes.clear();
        std::vector<uint8_t>  raw;
        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;
        max_layer_weight_elems_ = 0;
        size_t spilled_tensors = 0, spilled_bytes = 0;

        for (const auto& ti : gf.tensors) {
            const size_t nbytes = ti.nbytes();
            if (nbytes == 0) {
                std::fprintf(stderr, "[llmoo/rocm] Unsupported tensor type %u for '%s'\n",
                             static_cast<unsigned>(ti.type), ti.name.c_str());
                std::fclose(fp);
                return false;
            }
            raw.resize(nbytes);
            if (std::fseek(fp, static_cast<long>(gf.data_offset + ti.offset), SEEK_SET) != 0 ||
                std::fread(raw.data(), 1, nbytes, fp) != nbytes) {
                std::fclose(fp);
                return false;
            }

            DeviceWeight dw;
            dw.name    = ti.name;
            dw.type    = ti.type;
            dw.dims    = ti.dims;
            dw.in_dim  = ti.dims.empty() ? 0 : static_cast<int>(ti.dims[0]);
            dw.out_dim = (ti.dims.size() >= 2) ? static_cast<int>(ti.dims[1]) : dw.in_dim;
            dw.numel   = static_cast<size_t>(ti.numel());

            if (ti.type == cuda_detail::GgmlTensorType::Q8_0 &&
                ti.dims.size() >= 2 && (dw.in_dim & 31) == 0) {
                const size_t n_blocks = dw.numel / 32;
                cuda_detail::repack_q8_0_to_soa(raw.data(), n_blocks, soa_qs, soa_d);
                if (!rocm_upload_q8_0_weight_buf(dw, soa_qs, soa_d, vram_reserve_bytes)) {
                    std::fclose(fp);
                    return false;
                }
            } else if (ti.dims.size() >= 2 &&
                       ((ti.type == cuda_detail::GgmlTensorType::Q4_0 && (dw.in_dim & 31) == 0) ||
                        (ti.type == cuda_detail::GgmlTensorType::Q5_0 && (dw.in_dim & 31) == 0) ||
                        (ti.type == cuda_detail::GgmlTensorType::Q4_K && (dw.in_dim & 255) == 0) ||
                        (ti.type == cuda_detail::GgmlTensorType::Q6_K && (dw.in_dim & 255) == 0))) {
                dw.raw_bytes = nbytes;
                if (!rocm_upload_weight_buf(&dw.d_raw, &dw.h_raw, raw.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                    std::fclose(fp);
                    return false;
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::F16) {
                if (ti.dims.size() <= 1) {
                    const uint16_t* src_f16 = reinterpret_cast<const uint16_t*>(raw.data());
                    std::vector<float> tmp_f32(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        const uint16_t h = src_f16[i];
                        const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                        const uint32_t exp  = (h >> 10) & 0x1Fu;
                        const uint32_t mant = h & 0x03FFu;
                        uint32_t bits = 0;
                        if (exp == 0) {
                            if (mant == 0) {
                                bits = sign;
                            } else {
                                float v = std::ldexp(static_cast<float>(mant), -24);
                                tmp_f32[i] = sign ? -v : v;
                                continue;
                            }
                        } else if (exp == 31) {
                            bits = sign | 0x7F800000u | (mant << 13);
                        } else {
                            bits = sign | ((exp + 112u) << 23) | (mant << 13);
                        }
                        std::memcpy(&tmp_f32[i], &bits, sizeof(float));
                    }
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    if (!rocm_upload_weight_buf(&dw.d_f32, &dw.h_f32, tmp_f32.data(), dw.numel * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    if (!rocm_upload_weight_buf(&dw.d_f16, &dw.h_f16, raw.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::F32) {
                if (!rocm_upload_weight_buf(&dw.d_f32, &dw.h_f32, raw.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                    std::fclose(fp);
                    return false;
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::BF16) {
                const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(raw.data());
                if (ti.dims.size() <= 1) {
                    std::vector<float> tmp_f32(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                        std::memcpy(&tmp_f32[i], &bits, sizeof(float));
                    }
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    if (!rocm_upload_weight_buf(&dw.d_f32, &dw.h_f32, tmp_f32.data(), dw.numel * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    std::vector<__half> tmp_f16(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                        float fv = 0.0f;
                        std::memcpy(&fv, &bits, sizeof(float));
                        tmp_f16[i] = __float2half(fv);
                    }
                    dw.type = cuda_detail::GgmlTensorType::F16;
                    if (!rocm_upload_weight_buf(&dw.d_f16, &dw.h_f16, tmp_f16.data(), dw.numel * sizeof(__half), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                }
            } else {
                // Q4_1 / Q5_1 / Q2_K / Q3_K / Q5_K / IQ4_NL / IQ4_XS or unaligned quant -> F16 (2D) / F32 (1D)
                const DType src_dt = cuda_detail::ggml_tensor_type_to_dtype(ti.type);
                if (src_dt == DType::UNKNOWN) {
                    std::fprintf(stderr, "[llmoo/rocm] Tensor type %u not supported: %s\n",
                                 static_cast<unsigned>(ti.type), ti.name.c_str());
                    std::fclose(fp);
                    return false;
                }
                io::RawTensorData rt;
                rt.name  = ti.name;
                rt.dims  = ti.dims;
                rt.dtype = src_dt;
                rt.bytes = raw;
                std::vector<float> tmp_f32;
                if (!io::decode_tensor_f32(rt, tmp_f32)) {
                    std::fprintf(stderr, "[llmoo/rocm] Failed to decode tensor type %u: %s\n",
                                 static_cast<unsigned>(ti.type), ti.name.c_str());
                    std::fclose(fp);
                    return false;
                }
                if (ti.dims.size() <= 1) {
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    if (!rocm_upload_weight_buf(&dw.d_f32, &dw.h_f32, tmp_f32.data(), tmp_f32.size() * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    std::vector<__half> tmp_f16(tmp_f32.size());
                    for (size_t i = 0; i < tmp_f32.size(); ++i) tmp_f16[i] = __float2half(tmp_f32[i]);
                    dw.type = cuda_detail::GgmlTensorType::F16;
                    if (!rocm_upload_weight_buf(&dw.d_f16, &dw.h_f16, tmp_f16.data(), tmp_f16.size() * sizeof(__half), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                }
            }

            const DType w_dt = cuda_detail::ggml_tensor_type_to_dtype(dw.type);
            const size_t stored_bytes = (dw.type == cuda_detail::GgmlTensorType::F16) ? (dw.numel * sizeof(__half))
                                      : (dw.type == cuda_detail::GgmlTensorType::F32) ? (dw.numel * sizeof(float))
                                      : nbytes;
            if (dw.is_host_mapped) {
                ++spilled_tensors;
                spilled_bytes += stored_bytes;
            }
            out_weight_shapes[ti.name] = TensorShape{ti.dims, w_dt, stored_bytes};
            total_weight_bytes_       += stored_bytes;
            weights_[ti.name]          = std::move(dw);
        }
        std::fclose(fp);

        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
        }
        if (spilled_tensors > 0) {
            std::fprintf(stderr,
                         "[llmoo/rocm] Host-mapped weight spill: %zu tensors (%.2f GiB) in zero-copy pinned RAM, %.2f GiB in VRAM\n",
                         spilled_tensors,
                         spilled_bytes / (1024.0 * 1024.0 * 1024.0),
                         (total_weight_bytes_ - spilled_bytes) / (1024.0 * 1024.0 * 1024.0));
        }

        out_cfg = cfg_;
        return true;
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        release_model();
        cfg_ = cfg;
        out_weight_shapes.clear();

        std::mt19937_64 rng(seed);
        for (const auto& p : params) {
            DeviceWeight dw;
            dw.name    = p.name;
            dw.type    = cuda_detail::GgmlTensorType::F32;
            dw.dims    = p.shape;
            dw.in_dim  = p.shape.empty() ? 0 : static_cast<int>(p.shape[0]);
            dw.out_dim = (p.shape.size() >= 2) ? static_cast<int>(p.shape[1]) : 1;
            dw.numel   = static_cast<size_t>(std::max<int64_t>(1, TensorShape{p.shape}.numel()));

            std::vector<float> host(dw.numel, 0.0f);
            const float fan_in  = static_cast<float>(std::max(1, dw.in_dim));
            const float fan_out = static_cast<float>(std::max(1, dw.out_dim));
            if (p.init == InitType::HeNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::HeUniform) {
                const float lim = std::sqrt(6.0f / fan_in);
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::XavierUniform) {
                const float lim = std::sqrt(6.0f / (fan_in + fan_out));
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::XavierNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / (fan_in + fan_out)));
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::Ones) {
                std::fill(host.begin(), host.end(), 1.0f);
            } else if (p.init == InitType::Normal) {
                std::normal_distribution<float> dist(0.0f, 0.02f);
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::Uniform) {
                std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
                for (float& v : host) v = dist(rng);
            }

            LLMOO_HIP_CHECK(hipMalloc(&dw.d_f32, dw.numel * sizeof(float)));
            LLMOO_HIP_CHECK(hipMemcpy(dw.d_f32, host.data(), dw.numel * sizeof(float), hipMemcpyHostToDevice));

            float* dm = nullptr;
            float* dv = nullptr;
            LLMOO_HIP_CHECK(hipMalloc(&dm, dw.numel * sizeof(float)));
            LLMOO_HIP_CHECK(hipMalloc(&dv, dw.numel * sizeof(float)));
            LLMOO_HIP_CHECK(hipMemset(dm, 0, dw.numel * sizeof(float)));
            LLMOO_HIP_CHECK(hipMemset(dv, 0, dw.numel * sizeof(float)));
            adam_m_[p.name] = dm;
            adam_v_[p.name] = dv;

            out_weight_shapes[p.name] = TensorShape{p.shape};
            weights_[p.name]          = std::move(dw);
        }
        adam_step_ = 0;
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        release_caches();
        destroy_decode_graph();

        size_t total_kv_bytes = 0;
        for (const auto& spec : compiled.caches) {
            total_kv_bytes += spec.total_elems * sizeof(__half);
        }

        size_t free_b = 0, total_b = 0;
        (void)hipMemGetInfo(&free_b, &total_b);
        const size_t ws_reserve = estimate_rocm_workspace_reserve_bytes(cfg_);
        // Never shrink post_cache_scratch below ws_reserve (except on <2 GiB GPUs): stealing from
        // the L=512 prefill workspace reserve for KV causes activation/dequant scratch to spill to PCIe!
        const size_t post_cache_scratch = (total_b > 0) ? std::min(ws_reserve, total_b / 4u) : ws_reserve;
        const size_t avail_kv_vram      = (free_b > post_cache_scratch) ? (free_b - post_cache_scratch) : 0u;
        const double vram_frac = (total_kv_bytes > 0 && total_kv_bytes > avail_kv_vram)
                                     ? (static_cast<double>(avail_kv_vram) / static_cast<double>(total_kv_bytes))
                                     : 1.0;

        size_t total_vram_kv = 0;
        size_t total_host_kv = 0;
        int    vram_layers_sum = 0;
        int    total_layers_sum = 0;
        for (const auto& spec : compiled.caches) {
            DeviceCache dc;
            dc.spec        = spec;
            const int n_layers = std::max(1, spec.n_layers);
            dc.layer_elems = static_cast<size_t>(spec.length) * static_cast<size_t>(spec.feature_dim);
            const size_t layer_bytes = dc.layer_elems * sizeof(__half);

            int target_vram_layers = (vram_frac >= 0.9999)
                                         ? n_layers
                                         : std::clamp(static_cast<int>(std::floor(n_layers * vram_frac)), 0, n_layers);

            // Attempt contiguous VRAM allocation for [0..vram_layers), keeping post_cache_scratch free for L=512 prefill.
            while (target_vram_layers > 0) {
                const size_t need_vram = static_cast<size_t>(target_vram_layers) * layer_bytes;
                size_t cur_free = 0, cur_tot = 0;
                if (hipMemGetInfo(&cur_free, &cur_tot) == hipSuccess &&
                    cur_free > need_vram + post_cache_scratch) {
                    if (hipMalloc(&dc.d_vram_block, need_vram) == hipSuccess) {
                        dc.vram_layers = target_vram_layers;
                        dc.vram_bytes  = need_vram;
                        (void)hipMemset(dc.d_vram_block, 0, need_vram);
                        break;
                    }
                    (void)hipGetLastError();
                }
                --target_vram_layers;
            }

            const int host_layers = n_layers - dc.vram_layers;
            if (host_layers > 0) {
                const size_t need_host = static_cast<size_t>(host_layers) * layer_bytes;
                if (hipHostMalloc(&dc.h_host_block, need_host, hipHostMallocMapped) != hipSuccess) {
                    dc.free_dev();
                    std::fprintf(stderr, "[llmoo/rocm] hipHostMalloc failed for KV cache '%s' (%.2f MiB)\n",
                                 spec.name.c_str(), need_host / (1024.0 * 1024.0));
                    return false;
                }
                void* dptr = nullptr;
                if (hipHostGetDevicePointer(&dptr, dc.h_host_block, 0) != hipSuccess) {
                    dc.free_dev();
                    return false;
                }
                dc.d_host_block = reinterpret_cast<__half*>(dptr);
                dc.host_bytes   = need_host;
                std::memset(dc.h_host_block, 0, need_host);
            }

            total_vram_kv    += dc.vram_bytes;
            total_host_kv    += dc.host_bytes;
            vram_layers_sum  += dc.vram_layers;
            total_layers_sum += n_layers;
            caches_[spec.name] = dc;
        }

        if (total_host_kv > 0) {
            const int n_banks = std::max(1, static_cast<int>(compiled.caches.size()));
            std::fprintf(stderr,
                         "[llmoo/rocm] Hybrid KV cache spill: %d/%d layers (%.2f GiB) in VRAM + %d/%d layers (%.2f GiB) in zero-copy pinned RAM (workspace_reserve=%.0f MiB, 0 OOM)\n",
                         vram_layers_sum / n_banks, total_layers_sum / n_banks,
                         total_vram_kv / (1024.0 * 1024.0 * 1024.0),
                         (total_layers_sum - vram_layers_sum) / n_banks, total_layers_sum / n_banks,
                         total_host_kv / (1024.0 * 1024.0 * 1024.0),
                         post_cache_scratch / (1024.0 * 1024.0));
        }

        if (!d_dec_tok_)     LLMOO_HIP_CHECK(hipMalloc(&d_dec_tok_, sizeof(int32_t)));
        if (!d_dec_pos_)     LLMOO_HIP_CHECK(hipMalloc(&d_dec_pos_, sizeof(int)));
        if (!d_dec_out_tok_) LLMOO_HIP_CHECK(hipMalloc(&d_dec_out_tok_, sizeof(int32_t)));
        if (!d_arg_vals_)    LLMOO_HIP_CHECK(hipMalloc(&d_arg_vals_, 256 * sizeof(float)));
        if (!d_arg_idxs_)    LLMOO_HIP_CHECK(hipMalloc(&d_arg_idxs_, 256 * sizeof(int32_t)));

        const int max_heads = std::max(1, cfg_.get_int("n_head", 32));
        const int max_hd    = std::max(64, cfg_.get_int("head_dim", 128));
        const size_t splitk_need = static_cast<size_t>(max_heads) * 8u * static_cast<size_t>(2 + max_hd);
        if (splitk_need > d_splitk_buf_elems_) {
            if (h_splitk_buf_)      { (void)hipHostFree(h_splitk_buf_); h_splitk_buf_ = nullptr; d_splitk_buf_ = nullptr; }
            else if (d_splitk_buf_) { (void)hipFree(d_splitk_buf_);     d_splitk_buf_ = nullptr; }
            if (!rocm_alloc_or_mapped(&d_splitk_buf_, &h_splitk_buf_, splitk_need * sizeof(float))) return false;
            d_splitk_buf_elems_ = splitk_need;
        }
        cached_prefill_tile_ready_ = false;
        return true;
    }

    void reset_caches() override {
        for (auto& kv : caches_) {
            auto& dc = kv.second;
            if (dc.d_vram_block && dc.vram_bytes > 0) {
                (void)hipMemsetAsync(dc.d_vram_block, 0, dc.vram_bytes, stream_);
            }
            if (dc.d_host_block && dc.host_bytes > 0) {
                (void)hipMemsetAsync(dc.d_host_block, 0, dc.host_bytes, stream_);
            }
        }
        for (int s = 0; s < 2; ++s) ring_backups_[s].cache_name.clear();
    }

    bool save_prefix_state(const std::string& path, const std::vector<int32_t>& tokens) override {
        if (caches_.empty() || tokens.empty()) return false;
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;

        constexpr char kMagic[12] = {'L','L','M','O','O','R','O','C','M','K','V','1'};
        const uint64_t n_toks   = tokens.size();
        const uint32_t n_caches = static_cast<uint32_t>(caches_.size());
        bool ok = (std::fwrite(kMagic, 1, 12, fp) == 12) &&
                  (std::fwrite(&n_toks, sizeof(n_toks), 1, fp) == 1) &&
                  (std::fwrite(tokens.data(), sizeof(int32_t), n_toks, fp) == n_toks) &&
                  (std::fwrite(&n_caches, sizeof(n_caches), 1, fp) == 1);

        std::vector<uint8_t> hbuf;
        for (const auto& [cname, dc] : caches_) {
            if (!ok) break;
            const uint32_t name_len = static_cast<uint32_t>(cname.size());
            const uint32_t mode_u32 = static_cast<uint32_t>(dc.spec.mode);
            const int32_t  n_layers = std::max(1, dc.spec.n_layers);
            const int32_t  fdim     = dc.spec.feature_dim;
            const int32_t  saved_len = (dc.spec.mode == CacheMode::Set)
                                           ? dc.spec.length
                                           : std::min<int32_t>(static_cast<int32_t>(tokens.size()), dc.spec.length);
            ok = ok &&
                 (std::fwrite(&name_len, sizeof(name_len), 1, fp) == 1) &&
                 (std::fwrite(cname.data(), 1, name_len, fp) == name_len) &&
                 (std::fwrite(&mode_u32, sizeof(mode_u32), 1, fp) == 1) &&
                 (std::fwrite(&n_layers, sizeof(n_layers), 1, fp) == 1) &&
                 (std::fwrite(&fdim, sizeof(fdim), 1, fp) == 1) &&
                 (std::fwrite(&saved_len, sizeof(saved_len), 1, fp) == 1);

            const size_t slice_bytes = static_cast<size_t>(saved_len) * static_cast<size_t>(fdim) * sizeof(__half);
            if (slice_bytes > 0) {
                hbuf.resize(slice_bytes);
                for (int32_t l = 0; l < n_layers && ok; ++l) {
                    const __half* src = dc.layer_ptr(l);
                    if (hipMemcpy(hbuf.data(), src, slice_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                        ok = false;
                        break;
                    }
                    if (std::fwrite(hbuf.data(), 1, slice_bytes, fp) != slice_bytes) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        std::fclose(fp);
        if (!ok) std::remove(path.c_str());
        return ok;
    }

    bool load_prefix_state(const std::string& path, std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;

        char magic[12] = {};
        uint64_t n_toks = 0;
        uint32_t n_caches = 0;
        if (std::fread(magic, 1, 12, fp) != 12 || std::memcmp(magic, "LLMOOROCMKV1", 12) != 0 ||
            std::fread(&n_toks, sizeof(n_toks), 1, fp) != 1 || n_toks == 0 || n_toks > (1ULL << 24)) {
            std::fclose(fp);
            return false;
        }
        std::vector<int32_t> toks(static_cast<size_t>(n_toks));
        if (std::fread(toks.data(), sizeof(int32_t), n_toks, fp) != n_toks ||
            std::fread(&n_caches, sizeof(n_caches), 1, fp) != 1 || n_caches != caches_.size()) {
            std::fclose(fp);
            return false;
        }

        reset_caches();
        std::vector<uint8_t> hbuf;
        bool ok = true;
        for (uint32_t ci = 0; ci < n_caches && ok; ++ci) {
            uint32_t name_len = 0, mode_u32 = 0;
            int32_t n_layers = 0, fdim = 0, saved_len = 0;
            if (std::fread(&name_len, sizeof(name_len), 1, fp) != 1 || name_len > 256) { ok = false; break; }
            std::string cname(name_len, '\0');
            if (std::fread(cname.data(), 1, name_len, fp) != name_len ||
                std::fread(&mode_u32, sizeof(mode_u32), 1, fp) != 1 ||
                std::fread(&n_layers, sizeof(n_layers), 1, fp) != 1 ||
                std::fread(&fdim, sizeof(fdim), 1, fp) != 1 ||
                std::fread(&saved_len, sizeof(saved_len), 1, fp) != 1) {
                ok = false;
                break;
            }
            auto it = caches_.find(cname);
            if (it == caches_.end()) { ok = false; break; }
            const auto& dc = it->second;
            if (static_cast<uint32_t>(dc.spec.mode) != mode_u32 ||
                std::max(1, dc.spec.n_layers) != n_layers ||
                dc.spec.feature_dim != fdim ||
                saved_len < 0 || saved_len > dc.spec.length) {
                ok = false;
                break;
            }
            const size_t slice_bytes = static_cast<size_t>(saved_len) * static_cast<size_t>(fdim) * sizeof(__half);
            if (slice_bytes > 0) {
                hbuf.resize(slice_bytes);
                for (int32_t l = 0; l < n_layers && ok; ++l) {
                    if (std::fread(hbuf.data(), 1, slice_bytes, fp) != slice_bytes) { ok = false; break; }
                    __half* dst = dc.layer_ptr(l);
                    if (hipMemcpyAsync(dst, hbuf.data(), slice_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        std::fclose(fp);
        if (!ok) {
            reset_caches();
            return false;
        }
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
        out_tokens = std::move(toks);
        return true;
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        const int L = static_cast<int>(tokens.size());
        const int min_ring = min_ring_cache_len(compiled);
        const bool need_ring_chunk = (L > 1 && min_ring > 0 && (n_past + L) > min_ring);
        const int max_chunk = need_ring_chunk ? std::max(1, min_ring / 2) : L;
        if (!ensure_slot_buffers(compiled, std::min(L, max_chunk))) return false;

        hipEvent_t ev_s = nullptr, ev_e = nullptr;
        if (profiling_enabled_) {
            (void)hipEventCreate(&ev_s);
            (void)hipEventCreate(&ev_e);
            (void)hipEventRecord(ev_s, stream_);
        }

        int last_chunk_len = L;
        if (L == 1) {
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_tok_, tokens.data(), sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), hipMemcpyHostToDevice, stream_));
            if (!run_decode_graph_or_eager(compiled, /*run_argmax=*/false)) {
                if (ev_s) (void)hipEventDestroy(ev_s);
                if (ev_e) (void)hipEventDestroy(ev_e);
                return false;
            }
        } else if (!need_ring_chunk) {
            if (!ensure_prefill_tokens(L)) {
                if (ev_s) (void)hipEventDestroy(ev_s);
                if (ev_e) (void)hipEventDestroy(ev_e);
                return false;
            }
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data(), static_cast<size_t>(L) * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            if (!run_prefill_plan(compiled, L, n_past, /*run_argmax=*/false, /*keep_all_logits=*/false)) {
                if (ev_s) (void)hipEventDestroy(ev_s);
                if (ev_e) (void)hipEventDestroy(ev_e);
                return false;
            }
        } else {
            if (!ensure_prefill_tokens(max_chunk)) {
                if (ev_s) (void)hipEventDestroy(ev_s);
                if (ev_e) (void)hipEventDestroy(ev_e);
                return false;
            }
            for (int off = 0; off < L; off += max_chunk) {
                const int cur_chunk = std::min(max_chunk, L - off);
                last_chunk_len = cur_chunk;
                LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data() + off,
                                               static_cast<size_t>(cur_chunk) * sizeof(int32_t),
                                               hipMemcpyHostToDevice, stream_));
                if (!run_prefill_plan(compiled, cur_chunk, n_past + off, /*run_argmax=*/false, /*keep_all_logits=*/false)) {
                    if (ev_s) (void)hipEventDestroy(ev_s);
                    if (ev_e) (void)hipEventDestroy(ev_e);
                    return false;
                }
            }
        }

        if (profiling_enabled_ && ev_e) {
            (void)hipEventRecord(ev_e, stream_);
        }

        int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            n_vocab = it->second;
        }
        const size_t last_row = (last_chunk_len > 1 && compiled.prefill_last_token_slice_op < 0)
                                    ? static_cast<size_t>(last_chunk_len - 1)
                                    : 0u;
        out_logits.resize(static_cast<size_t>(n_vocab));
        LLMOO_HIP_CHECK(hipMemcpyAsync(out_logits.data(),
                                       slot_bufs_.at("logits") + last_row * static_cast<size_t>(n_vocab),
                                       static_cast<size_t>(n_vocab) * sizeof(float),
                                       hipMemcpyDeviceToHost, stream_));
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));

        if (profiling_enabled_ && ev_s && ev_e) {
            float total_ms = 0.0f;
            (void)hipEventElapsedTime(&total_ms, ev_s, ev_e);
            (void)hipEventDestroy(ev_s);
            (void)hipEventDestroy(ev_e);
            record_step_telemetry(compiled, /*op_offset=*/0, L, static_cast<double>(total_ms), nullptr);
        }
        return true;
    }

    bool execute_subgraph(const CompiledIR&                                          compiled,
                          int                                                        op_begin,
                          int                                                        op_end,
                          const std::vector<int32_t>&                                tokens,
                          int                                                        n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) override {
        const int total_ops = static_cast<int>(compiled.ir.ops.size());
        if (op_begin < 0 || op_end > total_ops || op_begin >= op_end) return false;

        int L = static_cast<int>(tokens.size());
        if (L <= 0) {
            for (const auto& kv : in_slots) {
                auto dit = compiled.slot_feature_dims.find(kv.first);
                if (dit != compiled.slot_feature_dims.end() && dit->second > 0 && !kv.second.empty()) {
                    L = static_cast<int>(kv.second.size() / static_cast<size_t>(dit->second));
                    break;
                }
            }
        }
        if (L <= 0) return false;

        std::vector<std::string> wanted_outs;
        if (!out_slots.empty()) {
            wanted_outs.reserve(out_slots.size());
            for (const auto& kv : out_slots) wanted_outs.push_back(kv.first);
        } else {
            std::unordered_set<std::string> written;
            for (int oi = op_begin; oi < op_end; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.out.empty()) written.insert(nd.out);
                if (!nd.out2.empty()) written.insert(nd.out2);
                for (const auto& eo : nd.extra_outs) {
                    if (!eo.empty()) written.insert(eo);
                }
            }
            std::unordered_set<std::string> needed_after;
            for (int oi = op_end; oi < total_ops; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.in0.empty()) needed_after.insert(nd.in0);
                if (!nd.in1.empty()) needed_after.insert(nd.in1);
                if (!nd.in2.empty()) needed_after.insert(nd.in2);
            }
            if (written.count("logits")) needed_after.insert("logits");
            for (const auto& s : written) {
                if (needed_after.count(s)) wanted_outs.push_back(s);
            }
            if (wanted_outs.empty() && op_end > op_begin) {
                const auto& last_nd = compiled.ir.ops[static_cast<size_t>(op_end - 1)];
                if (!last_nd.out.empty()) wanted_outs.push_back(last_nd.out);
            }
        }

        CompiledIR sliced_storage;
        const CompiledIR* run_ir = &compiled;
        if (op_begin > 0 || op_end < total_ops) {
            sliced_storage = CompiledIR{};
            sliced_storage.ir.arch_name                 = compiled.ir.arch_name;
            sliced_storage.ir.llm_end_flags             = compiled.ir.llm_end_flags;
            sliced_storage.caches                       = compiled.caches;
            sliced_storage.cache_index                  = compiled.cache_index;
            sliced_storage.total_cache_bytes            = compiled.total_cache_bytes;
            sliced_storage.slot_feature_dims            = compiled.slot_feature_dims;
            sliced_storage.slot_to_phys_buf             = compiled.slot_to_phys_buf;
            sliced_storage.phys_buf_dims                = compiled.phys_buf_dims;
            sliced_storage.total_phys_buf_elems_per_tok = compiled.total_phys_buf_elems_per_tok;
            sliced_storage.prefill_last_token_slice_op  = -1;
            sliced_storage.target_caps                  = compiled.target_caps;
            sliced_storage.moe_schedules                = compiled.moe_schedules;
            sliced_storage.serving_schedule             = compiled.serving_schedule;
            sliced_storage.compute_schedule             = compiled.compute_schedule;
            sliced_storage.eos_ids                      = compiled.eos_ids;
            for (int oi = op_begin; oi < op_end; ++oi) {
                sliced_storage.ir.ops.push_back(compiled.ir.ops[static_cast<size_t>(oi)]);
                if (oi < static_cast<int>(compiled.op_shapes.size())) {
                    sliced_storage.op_shapes.push_back(compiled.op_shapes[static_cast<size_t>(oi)]);
                } else {
                    sliced_storage.op_shapes.push_back(OpShapeInfo{});
                }
            }
            for (const auto& st : compiled.exec_plan) {
                if (st.op_begin >= op_begin && st.op_end <= op_end) {
                    FusedExecStep s2 = st;
                    s2.op_begin -= op_begin;
                    s2.op_end   -= op_begin;
                    if (s2.gate_op_idx >= 0) s2.gate_op_idx -= op_begin;
                    if (s2.up_op_idx >= 0)   s2.up_op_idx   -= op_begin;
                    sliced_storage.exec_plan.push_back(s2);
                } else if (!(st.op_end <= op_begin || st.op_begin >= op_end)) {
                    const int b = std::max(st.op_begin, op_begin);
                    const int e = std::min(st.op_end, op_end);
                    for (int k = b; k < e; ++k) {
                        FusedExecStep single;
                        single.kind         = FusedStepKind::SingleOp;
                        single.op_begin     = k - op_begin;
                        single.op_end       = k - op_begin + 1;
                        single.weight_dtype = st.weight_dtype;
                        sliced_storage.exec_plan.push_back(single);
                    }
                }
            }
            run_ir = &sliced_storage;
        }

        const int min_ring = min_ring_cache_len(*run_ir);
        const bool need_ring_chunk = (L > 1 && min_ring > 0 && (n_past + L) > min_ring);
        const int max_chunk = need_ring_chunk ? std::max(1, min_ring / 2) : L;
        if (!ensure_slot_buffers(*run_ir, std::min(L, max_chunk))) return false;

        hipEvent_t ev_s = nullptr, ev_e = nullptr;
        if (profiling_enabled_) {
            (void)hipEventCreate(&ev_s);
            (void)hipEventCreate(&ev_e);
            (void)hipEventRecord(ev_s, stream_);
        }

        if (!need_ring_chunk) {
            if (!tokens.empty()) {
                if (!ensure_prefill_tokens(L)) return false;
                LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data(),
                                               static_cast<size_t>(L) * sizeof(int32_t),
                                               hipMemcpyHostToDevice, stream_));
            }
            for (const auto& kv : in_slots) {
                if (kv.second.empty()) continue;
                auto bit = slot_bufs_.find(kv.first);
                if (bit == slot_bufs_.end()) return false;
                LLMOO_HIP_CHECK(hipMemcpyAsync(bit->second, kv.second.data(),
                                               kv.second.size() * sizeof(float),
                                               hipMemcpyHostToDevice, stream_));
            }
            if (!run_prefill_plan(*run_ir, L, n_past, /*run_argmax=*/false, /*keep_all_logits=*/true)) {
                if (ev_s) (void)hipEventDestroy(ev_s);
                if (ev_e) (void)hipEventDestroy(ev_e);
                return false;
            }
            for (const auto& sname : wanted_outs) {
                auto bit = slot_bufs_.find(sname);
                if (bit == slot_bufs_.end()) continue;
                int dim = 0;
                if (auto dit = run_ir->slot_feature_dims.find(sname); dit != run_ir->slot_feature_dims.end()) dim = dit->second;
                if (dim <= 0 && sname == "logits") dim = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
                if (dim <= 0) continue;
                const size_t n_elems = static_cast<size_t>(L) * static_cast<size_t>(dim);
                auto& dst = out_slots[sname];
                dst.resize(n_elems);
                LLMOO_HIP_CHECK(hipMemcpyAsync(dst.data(), bit->second, n_elems * sizeof(float), hipMemcpyDeviceToHost, stream_));
            }
        } else {
            if (!tokens.empty() && !ensure_prefill_tokens(max_chunk)) return false;
            for (const auto& sname : wanted_outs) {
                int dim = 0;
                if (auto dit = run_ir->slot_feature_dims.find(sname); dit != run_ir->slot_feature_dims.end()) dim = dit->second;
                if (dim <= 0 && sname == "logits") dim = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
                if (dim > 0) out_slots[sname].resize(static_cast<size_t>(L) * static_cast<size_t>(dim));
            }
            for (int off = 0; off < L; off += max_chunk) {
                const int cur_chunk = std::min(max_chunk, L - off);
                if (!tokens.empty()) {
                    LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data() + off,
                                                   static_cast<size_t>(cur_chunk) * sizeof(int32_t),
                                                   hipMemcpyHostToDevice, stream_));
                }
                for (const auto& kv : in_slots) {
                    if (kv.second.empty()) continue;
                    auto bit = slot_bufs_.find(kv.first);
                    if (bit == slot_bufs_.end()) return false;
                    const size_t dim = kv.second.size() / static_cast<size_t>(L);
                    LLMOO_HIP_CHECK(hipMemcpyAsync(bit->second,
                                                   kv.second.data() + static_cast<size_t>(off) * dim,
                                                   static_cast<size_t>(cur_chunk) * dim * sizeof(float),
                                                   hipMemcpyHostToDevice, stream_));
                }
                if (!run_prefill_plan(*run_ir, cur_chunk, n_past + off, /*run_argmax=*/false, /*keep_all_logits=*/true)) {
                    if (ev_s) (void)hipEventDestroy(ev_s);
                    if (ev_e) (void)hipEventDestroy(ev_e);
                    return false;
                }
                for (const auto& sname : wanted_outs) {
                    auto bit = slot_bufs_.find(sname);
                    if (bit == slot_bufs_.end()) continue;
                    int dim = 0;
                    if (auto dit = run_ir->slot_feature_dims.find(sname); dit != run_ir->slot_feature_dims.end()) dim = dit->second;
                    if (dim <= 0 && sname == "logits") dim = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
                    if (dim <= 0) continue;
                    auto& dst = out_slots[sname];
                    LLMOO_HIP_CHECK(hipMemcpyAsync(dst.data() + static_cast<size_t>(off) * static_cast<size_t>(dim),
                                                   bit->second,
                                                   static_cast<size_t>(cur_chunk) * static_cast<size_t>(dim) * sizeof(float),
                                                   hipMemcpyDeviceToHost, stream_));
                }
            }
        }
        if (profiling_enabled_ && ev_e) {
            (void)hipEventRecord(ev_e, stream_);
        }
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));

        if (profiling_enabled_ && ev_s && ev_e) {
            float total_ms = 0.0f;
            (void)hipEventElapsedTime(&total_ms, ev_s, ev_e);
            (void)hipEventDestroy(ev_s);
            (void)hipEventDestroy(ev_e);
            record_step_telemetry(*run_ir, op_begin, L, static_cast<double>(total_ms), nullptr);
        }
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        const int L = static_cast<int>(tokens.size());
        const int min_ring = min_ring_cache_len(compiled);
        const bool need_ring_chunk = (L > 1 && min_ring > 0 && (n_past + L) > min_ring);
        const int max_chunk = need_ring_chunk ? std::max(1, min_ring / 2) : L;
        if (!ensure_slot_buffers(compiled, std::min(L, max_chunk))) return false;

        if (L == 1) {
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_tok_, tokens.data(), sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), hipMemcpyHostToDevice, stream_));
            if (!run_decode_graph_or_eager(compiled, /*run_argmax=*/true)) return false;
        } else if (!need_ring_chunk) {
            if (!ensure_prefill_tokens(L)) return false;
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data(), static_cast<size_t>(L) * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            if (!run_prefill_plan(compiled, L, n_past, /*run_argmax=*/true, /*keep_all_logits=*/false)) return false;
        } else {
            if (!ensure_prefill_tokens(max_chunk)) return false;
            for (int off = 0; off < L; off += max_chunk) {
                const int cur_chunk = std::min(max_chunk, L - off);
                const bool is_last = (off + cur_chunk >= L);
                LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data() + off,
                                               static_cast<size_t>(cur_chunk) * sizeof(int32_t),
                                               hipMemcpyHostToDevice, stream_));
                if (!run_prefill_plan(compiled, cur_chunk, n_past + off, /*run_argmax=*/is_last, /*keep_all_logits=*/false)) return false;
            }
        }

        LLMOO_HIP_CHECK(hipMemcpyAsync(h_tok_pinned_, d_dec_out_tok_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
        out_next_token = *h_tok_pinned_;
        return true;
    }

    bool decode_greedy_steps(const CompiledIR&     compiled,
                             int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             int                   eos_id,
                             int                   bos_id,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        if (n_steps <= 0) return true;
        if (!ensure_slot_buffers(compiled, 1)) return false;

        const bool use_graph = ensure_decode_graph(compiled, /*with_argmax=*/true);

        LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_tok_, &first_token, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), hipMemcpyHostToDevice, stream_));

        if (!stop_on_eos) {
            if (d_history_cap_ < n_steps) {
                if (d_history_) (void)hipFree(d_history_);
                LLMOO_HIP_CHECK(hipMalloc(&d_history_, static_cast<size_t>(n_steps) * sizeof(int32_t)));
                d_history_cap_ = n_steps;
            }
            for (int s = 0; s < n_steps; ++s) {
                if (use_graph) {
                    LLMOO_HIP_CHECK(hipGraphLaunch(decode_graph_exec_argmax_, stream_));
                } else {
                    if (!emit_decode_plan(compiled, /*with_argmax=*/true)) return false;
                }
                hipLaunchKernelGGL(rocm_kernels::advance_decode_state_kernel, dim3(1), dim3(1), 0, stream_,
                                   d_dec_tok_, d_dec_pos_, d_dec_out_tok_, d_history_, s);
            }
            out_tokens.resize(static_cast<size_t>(n_steps));
            LLMOO_HIP_CHECK(hipMemcpyAsync(out_tokens.data(), d_history_,
                                           static_cast<size_t>(n_steps) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream_));
            LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
            return true;
        }

        out_tokens.reserve(static_cast<size_t>(n_steps));
        auto is_eos_tok = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int32_t e : compiled.eos_ids) {
                if (tid == e) return true;
            }
            return false;
        };
        for (int s = 0; s < n_steps; ++s) {
            if (use_graph) {
                LLMOO_HIP_CHECK(hipGraphLaunch(decode_graph_exec_argmax_, stream_));
            } else {
                if (!emit_decode_plan(compiled, /*with_argmax=*/true)) return false;
            }
            hipLaunchKernelGGL(rocm_kernels::advance_decode_state_kernel, dim3(1), dim3(1), 0, stream_,
                               d_dec_tok_, d_dec_pos_, d_dec_out_tok_, nullptr, s);
            LLMOO_HIP_CHECK(hipMemcpyAsync(h_tok_pinned_, d_dec_out_tok_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
            const int32_t tok = *h_tok_pinned_;
            out_tokens.push_back(tok);
            if (is_eos_tok(tok)) break;
        }
        return true;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        if (batch_size <= 0) return false;
        if (!ensure_slot_buffers(compiled, batch_size)) return false;

        float* d_in = slot_bufs_.at("inputs");
        LLMOO_HIP_CHECK(hipMemcpyAsync(d_in, inputs.data(), inputs.size() * sizeof(float), hipMemcpyHostToDevice, stream_));

        prefill_q8_slot_.clear();
        prefill_q8_L_ = 0;
        prefill_f16_slot_.clear();
        prefill_f16_L_ = 0;

        int cur_L = batch_size;
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto& op = compiled.ir.ops[i];
            if (!run_single_op_prefill(op, compiled.op_shapes[i], cur_L, 0)) return false;
            if (op.op == OpType::SPATIAL_MERGE) {
                cur_L = std::max(1, cur_L / 4);
            } else if (op.op == OpType::MEAN_POOL) {
                cur_L = 1;
            } else if (op.op == OpType::CONV1D) {
                const auto& w = weights_.at(op.weight);
                const int K   = (w.dims.size() == 3) ? static_cast<int>(w.dims[1]) : 1;
                const int st  = std::max(1, op.attr.stride);
                const int pad = std::max(0, op.attr.padding);
                const int dil = std::max(1, op.attr.dilation);
                cur_L = std::max(1, (cur_L + 2 * pad - ((K - 1) * dil + 1)) / st + 1);
            }
        }

        int out_dim = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            out_dim = it->second;
        }
        out_logits.resize(static_cast<size_t>(cur_L) * static_cast<size_t>(out_dim));
        LLMOO_HIP_CHECK(hipMemcpyAsync(out_logits.data(), slot_bufs_.at("logits"),
                                       out_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream_));
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        if (batch_size <= 0) return false;
        if (!ensure_slot_buffers(compiled, batch_size)) return false;

        float* d_in = slot_bufs_.at("inputs");
        LLMOO_HIP_CHECK(hipMemcpyAsync(d_in, inputs.data(), inputs.size() * sizeof(float), hipMemcpyHostToDevice, stream_));

        prefill_q8_slot_.clear();
        prefill_q8_L_ = 0;
        prefill_f16_slot_.clear();
        prefill_f16_L_ = 0;

        const size_t n_ops = compiled.ir.ops.size();
        std::vector<float*> saved_in(n_ops, nullptr);
        std::vector<int>    saved_dim(n_ops, 0);
        auto cleanup_saved = [&]() { for (float* p : saved_in) if (p) (void)hipFree(p); };

        for (size_t i = 0; i < n_ops; ++i) {
            const auto& node = compiled.ir.ops[i];
            if (!node.in0.empty() && slot_bufs_.count(node.in0)) {
                const int d = compiled.slot_feature_dims.at(node.in0);
                const size_t bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(d) * sizeof(float);
                if (hipMalloc(&saved_in[i], bytes) != hipSuccess) { cleanup_saved(); return false; }
                (void)hipMemcpyAsync(saved_in[i], slot_bufs_.at(node.in0), bytes, hipMemcpyDeviceToDevice, stream_);
                saved_dim[i] = d;
            }
            if (!run_single_op_prefill(node, compiled.op_shapes[i], batch_size, 0)) { cleanup_saved(); return false; }
        }

        int n_cls = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            n_cls = it->second;
        }
        std::vector<float> h_logits(static_cast<size_t>(batch_size) * static_cast<size_t>(n_cls));
        LLMOO_HIP_CHECK(hipMemcpyAsync(h_logits.data(), slot_bufs_.at("logits"),
                                       h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream_));
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));

        std::vector<float> h_dlogits(h_logits.size(), 0.0f);
        double total_loss = 0.0;
        int    correct    = 0;
        const float inv_bs = 1.0f / static_cast<float>(batch_size);

        for (int b = 0; b < batch_size; ++b) {
            const float* row  = h_logits.data()  + static_cast<size_t>(b) * n_cls;
            float*       drow = h_dlogits.data() + static_cast<size_t>(b) * n_cls;
            float max_v = row[0];
            int   pred  = 0;
            for (int c = 1; c < n_cls; ++c) {
                if (row[c] > max_v) { max_v = row[c]; pred = c; }
            }
            float sum_exp = 0.0f;
            for (int c = 0; c < n_cls; ++c) {
                drow[c] = std::exp(row[c] - max_v);
                sum_exp += drow[c];
            }
            const int tgt = labels[static_cast<size_t>(b)];
            if (pred == tgt) correct += 1;
            total_loss += -(static_cast<double>(row[tgt] - max_v) - std::log(static_cast<double>(sum_exp)));
            for (int c = 0; c < n_cls; ++c) {
                float prob = drow[c] / sum_exp;
                drow[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_bs;
            }
        }

        std::unordered_map<std::string, float*> slot_grads;
        std::unordered_map<std::string, float*> param_grads;

        float* d_glogits = nullptr;
        LLMOO_HIP_CHECK(hipMalloc(&d_glogits, h_dlogits.size() * sizeof(float)));
        LLMOO_HIP_CHECK(hipMemcpyAsync(d_glogits, h_dlogits.data(), h_dlogits.size() * sizeof(float), hipMemcpyHostToDevice, stream_));
        slot_grads["logits"] = d_glogits;

        const float alpha = 1.0f;
        const float beta0 = 0.0f;

        for (int i = static_cast<int>(n_ops) - 1; i >= 0; --i) {
            const auto& node = compiled.ir.ops[static_cast<size_t>(i)];
            auto git = slot_grads.find(node.out);
            if (git == slot_grads.end()) continue;
            float* d_dy = git->second;
            float* d_x  = saved_in[static_cast<size_t>(i)];
            const int in_d = saved_dim[static_cast<size_t>(i)];

            if (node.op == OpType::RELU || node.op == OpType::SILU) {
                const int n = batch_size * in_d;
                float* d_dx = nullptr;
                (void)hipMalloc(&d_dx, static_cast<size_t>(n) * sizeof(float));
                const int blk = (n + 255) / 256;
                if (node.op == OpType::RELU) {
                    hipLaunchKernelGGL(rocm_kernels::relu_backward_kernel, dim3(blk), dim3(256), 0, stream_, d_x, d_dy, d_dx, n);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::silu_backward_kernel, dim3(blk), dim3(256), 0, stream_, d_x, d_dy, d_dx, n);
                }
                if (slot_grads.count(node.in0) && slot_grads[node.in0] != d_dy) (void)hipFree(slot_grads[node.in0]);
                slot_grads[node.in0] = d_dx;
            } else if (node.op == OpType::LINEAR) {
                const auto& w = weights_.at(node.weight);
                const int out_d = w.out_dim;

                float* d_gw = nullptr;
                (void)hipMalloc(&d_gw, w.numel * sizeof(float));
                (void)hipblasSgemm(hipblas_, HIPBLAS_OP_N, HIPBLAS_OP_T,
                                   in_d, out_d, batch_size,
                                   &alpha, d_x, in_d, d_dy, out_d,
                                   &beta0, d_gw, in_d);
                param_grads[node.weight] = d_gw;

                if (!node.bias.empty() && weights_.count(node.bias)) {
                    float* d_gb = nullptr;
                    (void)hipMalloc(&d_gb, static_cast<size_t>(out_d) * sizeof(float));
                    hipLaunchKernelGGL(rocm_kernels::reduce_cols_sum_kernel, dim3((out_d + 255) / 256), dim3(256), 0, stream_,
                                       d_dy, d_gb, batch_size, out_d);
                    param_grads[node.bias] = d_gb;
                }

                float* d_dx = nullptr;
                (void)hipMalloc(&d_dx, static_cast<size_t>(batch_size) * static_cast<size_t>(in_d) * sizeof(float));
                (void)hipblasSgemm(hipblas_, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                   in_d, batch_size, out_d,
                                   &alpha, w.d_f32, in_d, d_dy, out_d,
                                   &beta0, d_dx, in_d);
                if (slot_grads.count(node.in0) && slot_grads[node.in0] != d_dy) (void)hipFree(slot_grads[node.in0]);
                slot_grads[node.in0] = d_dx;
            }
        }

        adam_step_ += 1;
        const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step_));

        for (auto& kv : param_grads) {
            if (is_weight_frozen(kv.first, train_cfg.frozen_weights)) {
                (void)hipFree(kv.second);
                continue;
            }
            auto& w = weights_.at(kv.first);
            const int n   = static_cast<int>(w.numel);
            const int blk = (n + 255) / 256;
            if (train_cfg.optimizer == OptimizerType::SGD) {
                hipLaunchKernelGGL(rocm_kernels::sgd_step_kernel, dim3(blk), dim3(256), 0, stream_,
                                   w.d_f32, kv.second, n, train_cfg.lr, train_cfg.weight_decay);
            } else {
                float*& dm = adam_m_[kv.first];
                float*& dv = adam_v_[kv.first];
                if (!dm) {
                    LLMOO_HIP_CHECK(hipMalloc(&dm, w.numel * sizeof(float)));
                    LLMOO_HIP_CHECK(hipMemsetAsync(dm, 0, w.numel * sizeof(float), stream_));
                }
                if (!dv) {
                    LLMOO_HIP_CHECK(hipMalloc(&dv, w.numel * sizeof(float)));
                    LLMOO_HIP_CHECK(hipMemsetAsync(dv, 0, w.numel * sizeof(float), stream_));
                }
                hipLaunchKernelGGL(rocm_kernels::adamw_step_kernel, dim3(blk), dim3(256), 0, stream_,
                                   w.d_f32, kv.second, dm, dv,
                                   n, train_cfg.lr, train_cfg.beta1, train_cfg.beta2, train_cfg.eps,
                                   train_cfg.weight_decay, bc1, bc2);
            }
            (void)hipFree(kv.second);
        }
        for (auto& kv : slot_grads) if (kv.second) (void)hipFree(kv.second);
        cleanup_saved();
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));

        out_metrics.total    = batch_size;
        out_metrics.correct  = correct;
        out_metrics.loss     = total_loss / batch_size;
        out_metrics.accuracy = static_cast<double>(correct) / batch_size;
        return true;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (weights_.empty()) return false;
        out_tensors.clear();
        out_tensors.reserve(weights_.size());
        for (const auto& kv : weights_) {
            const auto& dw = kv.second;
            std::vector<float> host(dw.numel);
            if (dw.type == cuda_detail::GgmlTensorType::F32 && dw.d_f32) {
                (void)hipMemcpy(host.data(), dw.d_f32, dw.numel * sizeof(float), hipMemcpyDeviceToHost);
            } else if (dw.type == cuda_detail::GgmlTensorType::F16 && dw.d_f16) {
                std::vector<__half> h16(dw.numel);
                (void)hipMemcpy(h16.data(), dw.d_f16, dw.numel * sizeof(__half), hipMemcpyDeviceToHost);
                for (size_t i = 0; i < dw.numel; ++i) host[i] = __half2float(h16[i]);
            } else {
                continue;
            }
            out_tensors.push_back(io::ExportTensorF32{dw.name, dw.dims, std::move(host)});
        }
        return !out_tensors.empty();
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        std::vector<std::vector<float>>           host_bufs;
        std::vector<cuda_detail::GgufWriteTensor> wt;
        host_bufs.reserve(weights_.size());
        wt.reserve(weights_.size());

        for (const auto& kv : weights_) {
            const auto& dw = kv.second;
            if (dw.type != cuda_detail::GgmlTensorType::F32 || !dw.d_f32) continue;
            host_bufs.emplace_back(dw.numel);
            (void)hipMemcpy(host_bufs.back().data(), dw.d_f32, dw.numel * sizeof(float), hipMemcpyDeviceToHost);
            wt.push_back({dw.name, dw.dims, host_bufs.back().data(), dw.numel});
        }
        return cuda_detail::write_gguf_f32(gguf_path, cfg, wt);
    }

private:
    int gemv_warps_per_block(int out_dim) const {
        if (out_dim <= std::max(256, cu_count_ * 2)) return 1;
        if (out_dim <= std::max(1024, cu_count_ * 16)) return 2;
        return 4;
    }

    int gemv_splitk_factor(int out_dim, int in_dim, cuda_detail::GgmlTensorType t) const {
        if (out_dim <= 0 || out_dim >= cu_count_ * 2) return 1;
        const int unit_elems = (t == cuda_detail::GgmlTensorType::Q4_K ||
                                t == cuda_detail::GgmlTensorType::Q6_K) ? 256 : 32;
        const int n_units = in_dim / unit_elems;
        if (n_units < 16 || in_dim < 2048) return 1;
        const int target_sk = std::min(8, std::max(1, (cu_count_ * 2) / std::max(1, out_dim)));
        const int max_sk    = std::min(8, n_units / 4);
        const int sk        = std::min(target_sk, max_sk);
        return (sk >= 2) ? sk : 1;
    }

    void refresh_prefill_tile_budget() {
        size_t free_b = 0, total_b = 0;
        (void)hipMemGetInfo(&free_b, &total_b);
        cached_prefill_vram_elems_ = (free_b > (512ULL << 20))
                                         ? ((free_b - (384ULL << 20)) / (4u * sizeof(__half)))
                                         : (2ULL * 1024ULL * 1024ULL);
        cached_prefill_tile_ready_ = true;
    }

    // Working-set-aware Infinity-Cache / L2 FP16 weight tile budget (zero hardcoded chip/model names):
    // Keeps (weight_f16_tile + L * activation/output working set) strictly inside on-package cache!
    size_t prefill_f16_tile_elems(int L = 128, int in_dim = 0, int out_dim = 0) {
        if (!cached_prefill_tile_ready_) refresh_prefill_tile_budget();
        size_t target_bytes = (prop_.major >= 11 && prop_.l2CacheSize >= (4 * 1024 * 1024))
                                  ? (88ULL * 1024ULL * 1024ULL) // usable Infinity Cache (16x L2 minus tags)
                                  : (28ULL * 1024ULL * 1024ULL);
        if (tile_mb_override_ > 0) {
            target_bytes = static_cast<size_t>(tile_mb_override_) * 1024ULL * 1024ULL;
        } else if (L > 256 && (in_dim > 0 || out_dim > 0)) {
            const size_t act_ws = static_cast<size_t>(L) *
                                  (static_cast<size_t>(in_dim) * 2u + static_cast<size_t>(out_dim) * 3u);
            const size_t floor_b = (prop_.major >= 11 && prop_.l2CacheSize >= (4 * 1024 * 1024))
                                       ? (36ULL * 1024ULL * 1024ULL)
                                       : (16ULL * 1024ULL * 1024ULL);
            const size_t ceil_b  = (prop_.major >= 11 && prop_.l2CacheSize >= (4 * 1024 * 1024))
                                       ? (56ULL * 1024ULL * 1024ULL)
                                       : (28ULL * 1024ULL * 1024ULL);
            const size_t rem = (target_bytes > act_ws) ? (target_bytes - act_ws) : floor_b;
            target_bytes = std::max(floor_b, std::min(ceil_b, rem));
        }
        const size_t target_elems = target_bytes / sizeof(__half);
        return std::max<size_t>(2ULL * 1024ULL * 1024ULL, std::min(target_elems, cached_prefill_vram_elems_));
    }

    static int balanced_chunk_rows(int out_dim, int in_dim, size_t max_tile_elems) {
        const int max_r = std::max(1, std::min(out_dim, static_cast<int>(max_tile_elems / static_cast<size_t>(std::max(1, in_dim)))));
        if (max_r >= out_dim) return out_dim;
        const int n_chunks = (out_dim + max_r - 1) / max_r;
        int cr = (out_dim + n_chunks - 1) / n_chunks;
        // Align up to 64 (multiple of Tensile WMMA tile) while staying <= max_r
        const int aligned = ((cr + 63) / 64) * 64;
        if (aligned <= max_r) cr = aligned;
        return std::min(out_dim, std::max(1, cr));
    }

    const DeviceWeight* find_weight(const std::string& name) const {
        auto it = weights_.find(name);
        if (it != weights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = weights_.find("token_embd.weight");
            if (emb != weights_.end()) return &emb->second;
        }
        return nullptr;
    }

    int min_ring_cache_len(const CompiledIR& compiled) const {
        int min_len = 0;
        for (const auto& spec : compiled.caches) {
            if (spec.mode == CacheMode::Ring && spec.length > 0) {
                if (min_len == 0 || spec.length < min_len) min_len = spec.length;
            }
        }
        return min_len;
    }

    bool save_ring_backup_if_needed(const std::string& cache_name,
                                    int                layer,
                                    const __half*      layer_ptr,
                                    int                ring_len,
                                    int                feature_dim,
                                    int                cur_L,
                                    int                cur_n_past) {
        if (cur_L <= 1 || ring_len <= 0 || cur_n_past <= 0 || (cur_n_past + cur_L) <= ring_len) {
            return true;
        }
        int slot = 0;
        if (!ring_backups_[0].cache_name.empty() && ring_backups_[0].cache_name != cache_name) {
            slot = 1;
        }
        auto& bk = ring_backups_[slot];
        const size_t elems = static_cast<size_t>(ring_len) * static_cast<size_t>(feature_dim);
        if (elems > bk.cap_elems) {
            bk.free_dev();
            if (!rocm_alloc_or_mapped(&bk.d_buf, &bk.h_buf, elems * sizeof(__half))) return false;
            bk.cap_elems = elems;
        }
        LLMOO_HIP_CHECK(hipMemcpyAsync(bk.d_buf, layer_ptr, elems * sizeof(__half), hipMemcpyDeviceToDevice, stream_));
        bk.cache_name = cache_name;
        bk.layer      = layer;
        bk.split_pos  = cur_n_past;
        bk.ring_len   = ring_len;
        return true;
    }

    const __half* find_ring_backup(const std::string& cache_name, int layer, int n_past) const {
        for (int s = 0; s < 2; ++s) {
            const auto& bk = ring_backups_[s];
            if (bk.d_buf && bk.cache_name == cache_name && bk.layer == layer && bk.split_pos == n_past) {
                return bk.d_buf;
            }
        }
        return nullptr;
    }

    void record_step_telemetry(const CompiledIR&          ir,
                               int                        op_offset,
                               int                        L,
                               double                     total_ms,
                               const std::vector<double>* per_step_us) {
        const size_t n_steps = ir.exec_plan.size();
        if (n_steps == 0) return;

        std::vector<double> est_weights;
        double sum_w = 0.0;
        const bool use_measured = (per_step_us != nullptr && per_step_us->size() == n_steps);
        if (!use_measured) {
            est_weights.resize(n_steps, 3.0);
            for (size_t si = 0; si < n_steps; ++si) {
                const auto& st = ir.exec_plan[si];
                double w_cost = 3.0;
                for (int oi = st.op_begin; oi < st.op_end; ++oi) {
                    const auto& op = ir.ir.ops[static_cast<size_t>(oi)];
                    if (op.op == OpType::GQA_ATTENTION) {
                        w_cost += 12.0 * static_cast<double>(std::max(1, L));
                    } else if (!op.weight.empty()) {
                        if (const DeviceWeight* dw = find_weight(op.weight)) {
                            const DType dt = cuda_detail::ggml_tensor_type_to_dtype(dw->type);
                            const size_t wb = (dw->raw_bytes > 0) ? dw->raw_bytes : dtype_nbytes(dt, dw->numel);
                            w_cost += static_cast<double>(wb) / 800000.0;
                        }
                    }
                }
                est_weights[si] = w_cost;
                sum_w += w_cost;
            }
        }
        const double total_us = total_ms * 1000.0;
        for (size_t si = 0; si < n_steps; ++si) {
            const auto& st  = ir.exec_plan[si];
            const auto& op0 = ir.ir.ops[static_cast<size_t>(st.op_begin)];
            const DeviceWeight* primary_w = nullptr;
            std::string primary_wname = op0.weight;
            for (int oi = st.op_begin; oi < st.op_end; ++oi) {
                const auto& op = ir.ir.ops[static_cast<size_t>(oi)];
                if (!op.weight.empty()) {
                    if (const DeviceWeight* dw = find_weight(op.weight)) {
                        primary_w     = dw;
                        primary_wname = op.weight;
                        break;
                    }
                }
            }
            OpTelemetryEntry te;
            te.step_idx      = static_cast<int>(si);
            te.op_begin      = op_offset + st.op_begin;
            te.op_end        = op_offset + st.op_end;
            te.step_kind     = (st.kind == FusedStepKind::SingleOp)
                                   ? op_type_name(op0.op)
                                   : rocm_fused_step_kind_name(st.kind);
            te.weight_name   = primary_wname;
            te.planned_dtype = st.weight_dtype;
            if (primary_w) {
                te.executed_dtype = cuda_detail::ggml_tensor_type_to_dtype(primary_w->type);
                te.bytes_read     = (primary_w->raw_bytes > 0)
                                        ? primary_w->raw_bytes
                                        : dtype_nbytes(te.executed_dtype, primary_w->numel);
                te.used_fast_path = (te.planned_dtype == DType::UNKNOWN || te.executed_dtype == te.planned_dtype);
            } else {
                te.executed_dtype = DType::F32;
                te.bytes_read     = 0;
                te.used_fast_path = true;
            }
            te.latency_us = use_measured
                                ? (*per_step_us)[si]
                                : ((sum_w > 0.0) ? (total_us * est_weights[si] / sum_w) : 0.0);
            step_telemetry_.push_back(std::move(te));
        }
    }

    bool ensure_prefill_tokens(int L) {
        if (d_prefill_toks_cap_ >= L) return true;
        if (d_prefill_toks_) (void)hipFree(d_prefill_toks_);
        LLMOO_HIP_CHECK(hipMalloc(&d_prefill_toks_, static_cast<size_t>(L) * sizeof(int32_t)));
        d_prefill_toks_cap_ = L;
        return true;
    }

    bool ensure_gemv_splitk_buf(size_t need_elems) {
        if (need_elems <= d_gemv_splitk_elems_) return true;
        if (h_gemv_splitk_buf_)      { (void)hipHostFree(h_gemv_splitk_buf_); h_gemv_splitk_buf_ = nullptr; d_gemv_splitk_buf_ = nullptr; }
        else if (d_gemv_splitk_buf_) { (void)hipFree(d_gemv_splitk_buf_);     d_gemv_splitk_buf_ = nullptr; }
        if (!rocm_alloc_or_mapped(&d_gemv_splitk_buf_, &h_gemv_splitk_buf_, need_elems * sizeof(float))) return false;
        d_gemv_splitk_elems_ = need_elems;
        return true;
    }

    bool ensure_act_f16_buf(size_t need_elems, int L_rows = 0) {
        if (L_rows > 0 && static_cast<size_t>(L_rows) > d_row_scales_cap_) {
            for (int s = 0; s < 2; ++s) {
                if (h_row_scales_[s])      { (void)hipHostFree(h_row_scales_[s]); h_row_scales_[s] = nullptr; d_row_scales_[s] = nullptr; }
                else if (d_row_scales_[s]) { (void)hipFree(d_row_scales_[s]);     d_row_scales_[s] = nullptr; }
                if (!rocm_alloc_or_mapped(&d_row_scales_[s], &h_row_scales_[s], static_cast<size_t>(L_rows) * sizeof(float))) return false;
            }
            d_row_scales_cap_ = static_cast<size_t>(L_rows);
        }
        if (need_elems <= d_act_f16_elems_) return true;
        if (h_act_f16_)      { (void)hipHostFree(h_act_f16_); h_act_f16_ = nullptr; d_act_f16_ = nullptr; }
        else if (d_act_f16_) { (void)hipFree(d_act_f16_);     d_act_f16_ = nullptr; }
        if (!rocm_alloc_or_mapped(&d_act_f16_, &h_act_f16_, need_elems * sizeof(__half))) return false;
        d_act_f16_elems_ = need_elems;
        return true;
    }

    bool ensure_w_f16_tile_buf(size_t need_elems_per_slot, int num_slots) {
        for (int s = 0; s < num_slots; ++s) {
            if (need_elems_per_slot <= d_w_f16_elems_[s]) continue;
            if (h_w_f16_[s])      { (void)hipHostFree(h_w_f16_[s]); h_w_f16_[s] = nullptr; d_w_f16_[s] = nullptr; }
            else if (d_w_f16_[s]) { (void)hipFree(d_w_f16_[s]);     d_w_f16_[s] = nullptr; }
            if (!rocm_alloc_or_mapped(&d_w_f16_[s], &h_w_f16_[s], need_elems_per_slot * sizeof(__half))) return false;
            d_w_f16_elems_[s] = need_elems_per_slot;
        }
        return true;
    }

    bool ensure_tmp_f32_buf(size_t need_elems) {
        if (need_elems <= d_tmp_f32_elems_) return true;
        if (h_tmp_f32_)      { (void)hipHostFree(h_tmp_f32_); h_tmp_f32_ = nullptr; d_tmp_f32_ = nullptr; }
        else if (d_tmp_f32_) { (void)hipFree(d_tmp_f32_);     d_tmp_f32_ = nullptr; }
        if (!rocm_alloc_or_mapped(&d_tmp_f32_, &h_tmp_f32_, need_elems * sizeof(float))) return false;
        d_tmp_f32_elems_ = need_elems;
        return true;
    }

    bool ensure_tmp_f16_buf(size_t need_elems) {
        if (need_elems <= d_tmp_f16_elems_) return true;
        if (h_tmp_f16_)      { (void)hipHostFree(h_tmp_f16_); h_tmp_f16_ = nullptr; d_tmp_f16_ = nullptr; }
        else if (d_tmp_f16_) { (void)hipFree(d_tmp_f16_);     d_tmp_f16_ = nullptr; }
        if (!rocm_alloc_or_mapped(&d_tmp_f16_, &h_tmp_f16_, need_elems * sizeof(__half))) return false;
        d_tmp_f16_elems_ = need_elems;
        return true;
    }

    void free_phys_bufs() {
        for (size_t i = 0; i < phys_bufs_.size(); ++i) {
            if (i < phys_host_bufs_.size() && phys_host_bufs_[i]) {
                (void)hipHostFree(phys_host_bufs_[i]);
            } else if (phys_bufs_[i]) {
                (void)hipFree(phys_bufs_[i]);
            }
        }
        phys_bufs_.clear();
        phys_host_bufs_.clear();
        slot_bufs_.clear();
    }

    bool ensure_slot_buffers(const CompiledIR& compiled, int L) {
        if (slot_alloc_L_ >= L && !slot_bufs_.empty() &&
            slot_alloc_ir_ops_ == compiled.ir.ops.size() &&
            slot_alloc_slots_ == compiled.slot_feature_dims.size() &&
            slot_alloc_phys_elems_ == compiled.total_phys_buf_elems_per_tok) {
            return true;
        }
        if (slot_alloc_L_ > 0) destroy_decode_graph();
        free_phys_bufs();

        auto alloc_phys = [&](size_t bytes) -> float* {
            float* dp = nullptr;
            void*  hp = nullptr;
            if (!rocm_alloc_or_mapped(&dp, &hp, bytes)) return nullptr;
            phys_bufs_.push_back(dp);
            phys_host_bufs_.push_back(hp);
            return dp;
        };

        int max_dim = std::max(cfg_.get_int("n_embd", 0), cfg_.get_int("n_ff", 0));
        slot_dims_cache_ = compiled.slot_feature_dims;
        if (!compiled.phys_buf_dims.empty() && !compiled.slot_to_phys_buf.empty()) {
            const int logits_phys = compiled.slot_to_phys_buf.count("logits")
                                        ? compiled.slot_to_phys_buf.at("logits")
                                        : -1;
            std::vector<float*> base_ptrs(compiled.phys_buf_dims.size(), nullptr);
            for (size_t b = 0; b < compiled.phys_buf_dims.size(); ++b) {
                const int dim = compiled.phys_buf_dims[b];
                if (static_cast<int>(b) != logits_phys) max_dim = std::max(max_dim, dim);
                const int rows = (static_cast<int>(b) == logits_phys && compiled.prefill_last_token_slice_op >= 0) ? 1 : L;
                base_ptrs[b] = alloc_phys(static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float));
                if (!base_ptrs[b]) return false;
            }
            for (const auto& kv : compiled.slot_to_phys_buf) {
                slot_bufs_[kv.first] = base_ptrs[static_cast<size_t>(kv.second)];
            }

            std::vector<int> step_scratch_dims;
            std::vector<std::pair<std::string, size_t>> step_slot_assign;
            std::unordered_set<std::string> assigned_unmapped;
            for (const auto& step : compiled.exec_plan) {
                size_t local_idx = 0;
                auto bind_unmapped = [&](const std::string& s) {
                    if (s.empty() || s == "tokens" || s == "inputs") return;
                    if (slot_bufs_.count(s) || assigned_unmapped.count(s)) return;
                    auto dit = compiled.slot_feature_dims.find(s);
                    if (dit == compiled.slot_feature_dims.end() || dit->second <= 0) return;
                    if (local_idx >= step_scratch_dims.size()) {
                        step_scratch_dims.push_back(dit->second);
                    } else {
                        step_scratch_dims[local_idx] = std::max(step_scratch_dims[local_idx], dit->second);
                    }
                    step_slot_assign.emplace_back(s, local_idx);
                    assigned_unmapped.insert(s);
                    if (s != "logits") max_dim = std::max(max_dim, dit->second);
                    ++local_idx;
                };
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    const auto& op = compiled.ir.ops[static_cast<size_t>(oi)];
                    bind_unmapped(op.out);
                    bind_unmapped(op.out2);
                    for (const auto& eo : op.extra_outs) bind_unmapped(eo);
                }
            }
            std::vector<float*> step_scratch_ptrs(step_scratch_dims.size(), nullptr);
            for (size_t i = 0; i < step_scratch_dims.size(); ++i) {
                step_scratch_ptrs[i] = alloc_phys(static_cast<size_t>(L) * static_cast<size_t>(step_scratch_dims[i]) * sizeof(float));
                if (!step_scratch_ptrs[i]) return false;
            }
            for (const auto& [sname, sidx] : step_slot_assign) {
                slot_bufs_[sname] = step_scratch_ptrs[sidx];
            }

            int dead_max_dim = 0;
            for (const auto& kv : compiled.slot_feature_dims) {
                if (slot_bufs_.find(kv.first) == slot_bufs_.end() && kv.second > 0) {
                    dead_max_dim = std::max(dead_max_dim, kv.second);
                }
            }
            if (dead_max_dim > 0) {
                float* dead_ptr = alloc_phys(static_cast<size_t>(L) * static_cast<size_t>(dead_max_dim) * sizeof(float));
                if (!dead_ptr) return false;
                for (const auto& kv : compiled.slot_feature_dims) {
                    if (slot_bufs_.find(kv.first) == slot_bufs_.end()) {
                        slot_bufs_[kv.first] = dead_ptr;
                    }
                }
            }
        } else {
            for (const auto& kv : compiled.slot_feature_dims) {
                const int dim  = kv.second;
                max_dim        = std::max(max_dim, dim);
                const int rows = (kv.first == "logits" && compiled.prefill_last_token_slice_op >= 0) ? 1 : L;
                float* ptr     = alloc_phys(static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float));
                if (!ptr) return false;
                slot_bufs_[kv.first] = ptr;
            }
        }

        const size_t q8_need = static_cast<size_t>(L) * static_cast<size_t>(pad_up(std::max(32, max_dim), 32));
        const size_t q8_dec  = static_cast<size_t>(pad_up(std::max(32, max_dim), 32));
        if (q8_need > q8_act_cap_) {
            auto free_act = [](auto*& dp, void*& hp) {
                if (hp)      { (void)hipHostFree(hp); hp = nullptr; dp = nullptr; }
                else if (dp) { (void)hipFree(dp);     dp = nullptr; }
            };
            free_act(d_act_qs_,  h_act_qs_);
            free_act(d_act_d_,   h_act_d_);
            free_act(d_act_s_,   h_act_s_);
            free_act(d_act_qs2_, h_act_qs2_);
            free_act(d_act_d2_,  h_act_d2_);
            if (!rocm_alloc_or_mapped(&d_act_qs_,  &h_act_qs_,  q8_need * sizeof(int8_t)) ||
                !rocm_alloc_or_mapped(&d_act_d_,   &h_act_d_,   (q8_need / 32) * sizeof(float)) ||
                !rocm_alloc_or_mapped(&d_act_s_,   &h_act_s_,   (q8_need / 32) * sizeof(float)) ||
                !rocm_alloc_or_mapped(&d_act_qs2_, &h_act_qs2_, q8_dec * sizeof(int8_t)) ||
                !rocm_alloc_or_mapped(&d_act_d2_,  &h_act_d2_,  (q8_dec / 32) * sizeof(float))) {
                return false;
            }
            q8_act_cap_ = q8_need;
        }
        slot_alloc_L_          = L;
        slot_alloc_ir_ops_     = compiled.ir.ops.size();
        slot_alloc_slots_      = compiled.slot_feature_dims.size();
        slot_alloc_phys_elems_ = compiled.total_phys_buf_elems_per_tok;
        return true;
    }

    void destroy_decode_graph() {
        if (decode_graph_exec_argmax_) { (void)hipGraphExecDestroy(decode_graph_exec_argmax_); decode_graph_exec_argmax_ = nullptr; }
        if (decode_graph_argmax_)      { (void)hipGraphDestroy(decode_graph_argmax_);          decode_graph_argmax_      = nullptr; }
        if (decode_graph_exec_logits_) { (void)hipGraphExecDestroy(decode_graph_exec_logits_); decode_graph_exec_logits_ = nullptr; }
        if (decode_graph_logits_)      { (void)hipGraphDestroy(decode_graph_logits_);          decode_graph_logits_      = nullptr; }
        captured_ir_ops_ = 0;
    }

    bool ensure_decode_graph(const CompiledIR& compiled, bool with_argmax) {
        if (std::getenv("LLMOO_ROCM_NO_GRAPH") != nullptr) return false;
        hipGraphExec_t& exec_ref  = with_argmax ? decode_graph_exec_argmax_ : decode_graph_exec_logits_;
        hipGraph_t&     graph_ref = with_argmax ? decode_graph_argmax_      : decode_graph_logits_;
        if (exec_ref && captured_ir_ops_ == compiled.ir.ops.size()) return true;

        if (exec_ref)  { (void)hipGraphExecDestroy(exec_ref); exec_ref  = nullptr; }
        if (graph_ref) { (void)hipGraphDestroy(graph_ref);    graph_ref = nullptr; }

        // Pre-allocate any decode scratch buffers (e.g. Split-K GEMV) BEFORE entering stream capture!
        if (!preallocate_decode_scratch(compiled)) return false;

        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal) != hipSuccess) return false;
        const bool ok = emit_decode_plan(compiled, with_argmax);
        const hipError_t end_err = hipStreamEndCapture(stream_, &graph_ref);
        if (!ok || end_err != hipSuccess || !graph_ref) {
            if (graph_ref) { (void)hipGraphDestroy(graph_ref); graph_ref = nullptr; }
            return false;
        }
        if (hipGraphInstantiate(&exec_ref, graph_ref, nullptr, nullptr, 0) != hipSuccess) {
            (void)hipGraphDestroy(graph_ref);
            graph_ref = nullptr;
            exec_ref  = nullptr;
            return false;
        }
        captured_ir_ops_ = compiled.ir.ops.size();
        return true;
    }

    bool preallocate_decode_scratch(const CompiledIR& compiled) {
        size_t max_sk_elems = 0;
        for (const auto& op : compiled.ir.ops) {
            if (op.op != OpType::LINEAR) continue;
            const DeviceWeight* w = find_weight(op.weight);
            if (!w) continue;
            const int sk = gemv_splitk_factor(w->out_dim, w->in_dim, w->type);
            if (sk >= 2) {
                max_sk_elems = std::max(max_sk_elems, static_cast<size_t>(sk) * static_cast<size_t>(w->out_dim));
            }
        }
        if (max_sk_elems > 0) {
            return ensure_gemv_splitk_buf(max_sk_elems);
        }
        return true;
    }

    bool run_decode_graph_or_eager(const CompiledIR& compiled, bool run_argmax) {
        if (ensure_decode_graph(compiled, run_argmax)) {
            hipGraphExec_t exec = run_argmax ? decode_graph_exec_argmax_ : decode_graph_exec_logits_;
            LLMOO_HIP_CHECK(hipGraphLaunch(exec, stream_));
            return true;
        }
        if (!preallocate_decode_scratch(compiled)) return false;
        return emit_decode_plan(compiled, run_argmax);
    }

    // Helper: dequantize a row slice [r0, r0+rc) of weight w into dst_f16 on the chosen stream.
    void launch_dequant_rows_to_f16(const DeviceWeight* w,
                                    __half*             dst_f16,
                                    int                 r0,
                                    int                 rc,
                                    hipStream_t         st) {
        if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
            const size_t tot = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim);
            const size_t n8  = (tot + 7u) / 8u;
            hipLaunchKernelGGL(rocm_kernels::dequant_q8_0_soa_rows_to_f16_kernel,
                               dim3((n8 + 255u) / 256u), dim3(256), 0, st,
                               w->d_qs, w->d_scales, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
            const size_t n_thr = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 3);
            hipLaunchKernelGGL(rocm_kernels::dequant_q4_0_rows_to_f16_kernel,
                               dim3((n_thr + 255u) / 256u), dim3(256), 0, st,
                               w->d_raw, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
            const size_t n_thr = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 3);
            hipLaunchKernelGGL(rocm_kernels::dequant_q5_0_rows_to_f16_kernel,
                               dim3((n_thr + 255u) / 256u), dim3(256), 0, st,
                               w->d_raw, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
            const size_t n_thr = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 5);
            hipLaunchKernelGGL(rocm_kernels::dequant_q4_k_rows_to_f16_kernel,
                               dim3((n_thr + 255u) / 256u), dim3(256), 0, st,
                               w->d_raw, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
            const size_t n_thr = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 4);
            hipLaunchKernelGGL(rocm_kernels::dequant_q6_k_rows_to_f16_kernel,
                               dim3((n_thr + 255u) / 256u), dim3(256), 0, st,
                               w->d_raw, dst_f16, r0, rc, w->in_dim);
        }
    }

    // Ensure d_act_f16_ contains dynamically row-scaled FP16 copy of slot_in for L tokens.
    bool ensure_prefill_f16_act(const std::string& slot_in, const float* x_ptr, int L, int in_dim) {
        if (prefill_f16_slot_ == slot_in && prefill_f16_L_ == L) return true;
        const size_t x_elems = static_cast<size_t>(L) * static_cast<size_t>(in_dim);
        if (!ensure_act_f16_buf(x_elems, L)) return false;
        cur_row_scale_idx_ = 0;
        hipLaunchKernelGGL(rocm_kernels::cast_f32_to_f16_rowscaled_kernel,
                           dim3(L), dim3(256), 0, stream_,
                           x_ptr, d_act_f16_, d_row_scales_[0], L, in_dim);
        prefill_f16_slot_ = slot_in;
        prefill_f16_L_    = L;
        prefill_f16_has_scales_ = true;
        return true;
    }

    // 2-Stream Overlapped Dequant + hipblasGemmEx FP16 WMMA Prefill GEMM.
    // CRITICAL RDNA3/rocBLAS Finding: On gfx1100, hipblasGemmEx(F16*F16 -> F16, COMPUTE_32F)
    // hits 76-105 TFLOPS Tensile WMMA kernels (5.5x-7.0x faster than F16*F16 -> F32 at ~13 TFLOPS!).
    // Output chunk is written into compact FP16 staging d_tmp_f16_ and cast/accumulated into y_ptr
    // via vectorized half2/float2 cast_f16_chunk_to_f32_bias_kernel (0 bias launch, 0 F32 GEMM fallback).
    bool run_prefill_linear_fp16_wmma(const DeviceWeight* w,
                                      const float*        b_ptr,
                                      const std::string&  in_slot,
                                      const float*        x_ptr,
                                      float*              y_ptr,
                                      int                 L,
                                      float               beta_val) {
        if (!ensure_prefill_f16_act(in_slot, x_ptr, L, w->in_dim)) return false;

        const float alpha = 1.0f;
        const float zero_beta = 0.0f;
        const bool  accum = (beta_val != 0.0f);

        const float* row_scales_ptr = prefill_f16_has_scales_ ? d_row_scales_[cur_row_scale_idx_] : nullptr;
        auto launch_cast_chunk = [&](int r0, int rc) {
            const size_t tot = static_cast<size_t>(rc) * static_cast<size_t>(L);
            const size_t n_thr = (((r0 | rc | w->out_dim) & 1) == 0) ? (tot >> 1) : tot;
            hipLaunchKernelGGL(rocm_kernels::cast_f16_chunk_to_f32_bias_kernel,
                               dim3((n_thr + 255u) / 256u), dim3(256), 0, stream_,
                               d_tmp_f16_, b_ptr, row_scales_ptr, y_ptr, r0, rc, w->out_dim, L, accum);
        };

        if (w->type == cuda_detail::GgmlTensorType::F16) {
            const size_t c_elems = static_cast<size_t>(w->out_dim) * static_cast<size_t>(L);
            if (!ensure_tmp_f16_buf(c_elems)) return false;
            (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                w->out_dim, L, w->in_dim,
                                &alpha,
                                w->d_f16, HIP_R_16F, w->in_dim,
                                d_act_f16_, HIP_R_16F, w->in_dim,
                                &zero_beta,
                                d_tmp_f16_, HIP_R_16F, w->out_dim,
                                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            launch_cast_chunk(0, w->out_dim);
            return true;
        }

        const size_t max_tile_elems = prefill_f16_tile_elems(L, w->in_dim, w->out_dim);
        const int chunk_rows = balanced_chunk_rows(w->out_dim, w->in_dim, max_tile_elems);
        const int n_chunks = (w->out_dim + chunk_rows - 1) / chunk_rows;
        const size_t w_elems_per_slot = static_cast<size_t>(chunk_rows) * static_cast<size_t>(w->in_dim);
        const size_t c_elems_per_chunk = static_cast<size_t>(chunk_rows) * static_cast<size_t>(L);
        const bool use_2stream = enable_two_stream_ && (n_chunks >= 2) && (dequant_stream_ != nullptr);

        if (!ensure_w_f16_tile_buf(w_elems_per_slot, use_2stream ? 2 : 1)) return false;
        if (!ensure_tmp_f16_buf(c_elems_per_chunk)) return false;

        auto prof_cat = [&](const char* cat, auto&& fn) -> bool {
            if (!rocm_profile_enabled_) return fn();
            hipEvent_t s, e;
            (void)hipEventCreate(&s); (void)hipEventCreate(&e);
            (void)hipEventRecord(s, stream_);
            bool ok = fn();
            (void)hipEventRecord(e, stream_);
            (void)hipEventSynchronize(e);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, s, e);
            prof_ms_[cat] += ms;
            prof_cnt_[cat] += 1;
            (void)hipEventDestroy(s); (void)hipEventDestroy(e);
            return ok;
        };

        if (!use_2stream) {
            for (int r0 = 0; r0 < w->out_dim; r0 += chunk_rows) {
                const int rc = std::min(chunk_rows, w->out_dim - r0);
                prof_cat("pf_dequant", [&]() {
                    launch_dequant_rows_to_f16(w, d_w_f16_[0], r0, rc, stream_);
                    return true;
                });
                prof_cat("pf_gemm", [&]() {
                    (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                        rc, L, w->in_dim,
                                        &alpha,
                                        d_w_f16_[0], HIP_R_16F, w->in_dim,
                                        d_act_f16_, HIP_R_16F, w->in_dim,
                                        &zero_beta,
                                        d_tmp_f16_, HIP_R_16F, rc,
                                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                    return true;
                });
                prof_cat("pf_cast_out", [&]() {
                    launch_cast_chunk(r0, rc);
                    return true;
                });
            }
            (void)hipEventRecord(ev_gemm_done_[0], stream_);
        } else {
            hipEvent_t ps = nullptr, pe = nullptr;
            if (rocm_profile_enabled_) {
                (void)hipEventCreate(&ps); (void)hipEventCreate(&pe);
                (void)hipEventRecord(ps, stream_);
            }
            // Race-free 2-Stream Overlapped Double-Buffered Pipeline:
            // ALWAYS wait on ev_gemm_done_[slot] on dequant_stream_ before overwriting d_w_f16_[slot]
            // (protects against overlap with ANY previous single- or multi-chunk GEMM on stream_!).
            const int rc0 = std::min(chunk_rows, w->out_dim);
            (void)hipStreamWaitEvent(dequant_stream_, ev_gemm_done_[0], 0);
            launch_dequant_rows_to_f16(w, d_w_f16_[0], 0, rc0, dequant_stream_);
            (void)hipEventRecord(ev_dq_done_[0], dequant_stream_);

            for (int c = 0; c < n_chunks; ++c) {
                const int cur_slot = c & 1;
                const int nxt_slot = (c + 1) & 1;
                const int r0 = c * chunk_rows;
                const int rc = std::min(chunk_rows, w->out_dim - r0);

                if (c + 1 < n_chunks) {
                    (void)hipStreamWaitEvent(dequant_stream_, ev_gemm_done_[nxt_slot], 0);
                    const int r1  = (c + 1) * chunk_rows;
                    const int rc1 = std::min(chunk_rows, w->out_dim - r1);
                    launch_dequant_rows_to_f16(w, d_w_f16_[nxt_slot], r1, rc1, dequant_stream_);
                    (void)hipEventRecord(ev_dq_done_[nxt_slot], dequant_stream_);
                }

                (void)hipStreamWaitEvent(stream_, ev_dq_done_[cur_slot], 0);
                (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                    rc, L, w->in_dim,
                                    &alpha,
                                    d_w_f16_[cur_slot], HIP_R_16F, w->in_dim,
                                    d_act_f16_, HIP_R_16F, w->in_dim,
                                    &zero_beta,
                                    d_tmp_f16_, HIP_R_16F, rc,
                                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                (void)hipEventRecord(ev_gemm_done_[cur_slot], stream_);
                launch_cast_chunk(r0, rc);
            }
            if (rocm_profile_enabled_ && ps && pe) {
                (void)hipEventRecord(pe, stream_);
                (void)hipEventSynchronize(pe);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, ps, pe);
                prof_ms_["pf_2stream_tot"] += ms;
                prof_cnt_["pf_2stream_tot"] += 1;
                (void)hipEventDestroy(ps); (void)hipEventDestroy(pe);
            }
        }
        return true;
    }

    // Direct FP16-output GEMM helper (writes column-major [out_dim, L] directly into dst_f16,
    // skipping F32 materialization for intermediate FusedGateUp gate & up projections!).
    bool run_prefill_linear_to_f16_direct(const DeviceWeight* w,
                                          const std::string&  in_slot,
                                          const float*        x_ptr,
                                          __half*             dst_f16,
                                          int                 L) {
        if (!ensure_prefill_f16_act(in_slot, x_ptr, L, w->in_dim)) return false;
        const float alpha = 1.0f, zero_beta = 0.0f;
        if (w->type == cuda_detail::GgmlTensorType::F16) {
            (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                w->out_dim, L, w->in_dim,
                                &alpha,
                                w->d_f16, HIP_R_16F, w->in_dim,
                                d_act_f16_, HIP_R_16F, w->in_dim,
                                &zero_beta,
                                dst_f16, HIP_R_16F, w->out_dim,
                                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            return true;
        }
        const size_t max_tile_elems = prefill_f16_tile_elems(L, w->in_dim, w->out_dim);
        const int chunk_rows = balanced_chunk_rows(w->out_dim, w->in_dim, max_tile_elems);
        const int n_chunks   = (w->out_dim + chunk_rows - 1) / chunk_rows;
        const size_t w_elems = static_cast<size_t>(chunk_rows) * static_cast<size_t>(w->in_dim);
        const bool use_2stream = enable_two_stream_ && (n_chunks >= 2) && (dequant_stream_ != nullptr);
        if (!ensure_w_f16_tile_buf(w_elems, use_2stream ? 2 : 1)) return false;

        if (!use_2stream) {
            for (int r0 = 0; r0 < w->out_dim; r0 += chunk_rows) {
                const int rc = std::min(chunk_rows, w->out_dim - r0);
                launch_dequant_rows_to_f16(w, d_w_f16_[0], r0, rc, stream_);
                (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                    rc, L, w->in_dim,
                                    &alpha,
                                    d_w_f16_[0], HIP_R_16F, w->in_dim,
                                    d_act_f16_, HIP_R_16F, w->in_dim,
                                    &zero_beta,
                                    dst_f16 + r0, HIP_R_16F, w->out_dim,
                                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            }
            (void)hipEventRecord(ev_gemm_done_[0], stream_);
        } else {
            const int rc0 = std::min(chunk_rows, w->out_dim);
            (void)hipStreamWaitEvent(dequant_stream_, ev_gemm_done_[0], 0);
            launch_dequant_rows_to_f16(w, d_w_f16_[0], 0, rc0, dequant_stream_);
            (void)hipEventRecord(ev_dq_done_[0], dequant_stream_);
            for (int c = 0; c < n_chunks; ++c) {
                const int cur_slot = c & 1;
                const int nxt_slot = (c + 1) & 1;
                const int r0 = c * chunk_rows;
                const int rc = std::min(chunk_rows, w->out_dim - r0);
                if (c + 1 < n_chunks) {
                    (void)hipStreamWaitEvent(dequant_stream_, ev_gemm_done_[nxt_slot], 0);
                    const int r1  = (c + 1) * chunk_rows;
                    const int rc1 = std::min(chunk_rows, w->out_dim - r1);
                    launch_dequant_rows_to_f16(w, d_w_f16_[nxt_slot], r1, rc1, dequant_stream_);
                    (void)hipEventRecord(ev_dq_done_[nxt_slot], dequant_stream_);
                }
                (void)hipStreamWaitEvent(stream_, ev_dq_done_[cur_slot], 0);
                (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                    rc, L, w->in_dim,
                                    &alpha,
                                    d_w_f16_[cur_slot], HIP_R_16F, w->in_dim,
                                    d_act_f16_, HIP_R_16F, w->in_dim,
                                    &zero_beta,
                                    dst_f16 + r0, HIP_R_16F, w->out_dim,
                                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                (void)hipEventRecord(ev_gemm_done_[cur_slot], stream_);
            }
        }
        return true;
    }

    // Dispatch GQA Attention Prefill using RDNA3 FP16 WMMA FlashAttention-2 (head_dim in {64, 128, 256}),
    // falling back to 8-wave shared-memory tiled FlashAttention for any other even head_dim <= 512.
    void launch_gqa_prefill(const OpShapeInfo& sh,
                            const float*       q_ptr,
                            const __half*      k_ptr,
                            const __half*      v_ptr,
                            float*             out_ptr,
                            __half*            out_f16,
                            int                L,
                            int                n_past,
                            const __half*      prev_k = nullptr,
                            const __half*      prev_v = nullptr) {
        if (L == 1) {
            if (sh.head_dim == 64) {
                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_fast_f16_kernel<64>,
                                   dim3(sh.n_head), dim3(256), 0, stream_,
                                   q_ptr, k_ptr, v_ptr, out_ptr, sh.n_head, sh.n_head_kv, n_past, nullptr, sh.scale, sh.ring_len);
            } else if (sh.head_dim == 128) {
                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_fast_f16_kernel<128>,
                                   dim3(sh.n_head), dim3(256), 0, stream_,
                                   q_ptr, k_ptr, v_ptr, out_ptr, sh.n_head, sh.n_head_kv, n_past, nullptr, sh.scale, sh.ring_len);
            } else if (sh.head_dim == 256) {
                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_fast_f16_kernel<256>,
                                   dim3(sh.n_head), dim3(256), 0, stream_,
                                   q_ptr, k_ptr, v_ptr, out_ptr, sh.n_head, sh.n_head_kv, n_past, nullptr, sh.scale, sh.ring_len);
            } else {
                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_f16_kernel,
                                   dim3(sh.n_head), dim3(256), 0, stream_,
                                   q_ptr, k_ptr, v_ptr, out_ptr, sh.n_head, sh.n_head_kv, sh.head_dim, n_past, nullptr, sh.scale, sh.ring_len);
            }
            return;
        }

        // Hardware FP16 WMMA FlashAttention-2 on RDNA3+ (122.8 TFLOPS, 15x faster than scalar tiled GQA!)
        if (use_wmma_i8_ && L >= 16 &&
            (sh.head_dim == 64 || sh.head_dim == 128 || sh.head_dim == 256) &&
            sh.n_head_kv > 0 && (sh.n_head % sh.n_head_kv) == 0) {
            const bool use_4wave = (((L + 63) / 64) * sh.n_head >= cu_count_);
            auto launch_wmma = [&](auto hd_tag) {
                constexpr int HD = decltype(hd_tag)::value;
                if (use_4wave) {
                    dim3 grid((L + 63) / 64, sh.n_head);
                    if (sh.ring_len > 0) {
                        hipLaunchKernelGGL((rocm_kernels::gqa_attention_prefill_wmma_f16_kernel<HD, 4, true>),
                                           grid, dim3(128), 0, stream_,
                                           q_ptr, k_ptr, v_ptr, out_ptr, out_f16,
                                           L, sh.n_head, sh.n_head_kv, n_past, sh.scale, sh.ring_len, prev_k, prev_v, n_past);
                    } else {
                        hipLaunchKernelGGL((rocm_kernels::gqa_attention_prefill_wmma_f16_kernel<HD, 4, false>),
                                           grid, dim3(128), 0, stream_,
                                           q_ptr, k_ptr, v_ptr, out_ptr, out_f16,
                                           L, sh.n_head, sh.n_head_kv, n_past, sh.scale, 0, nullptr, nullptr, 0);
                    }
                } else {
                    dim3 grid((L + 15) / 16, sh.n_head);
                    if (sh.ring_len > 0) {
                        hipLaunchKernelGGL((rocm_kernels::gqa_attention_prefill_wmma_f16_kernel<HD, 1, true>),
                                           grid, dim3(32), 0, stream_,
                                           q_ptr, k_ptr, v_ptr, out_ptr, out_f16,
                                           L, sh.n_head, sh.n_head_kv, n_past, sh.scale, sh.ring_len, prev_k, prev_v, n_past);
                    } else {
                        hipLaunchKernelGGL((rocm_kernels::gqa_attention_prefill_wmma_f16_kernel<HD, 1, false>),
                                           grid, dim3(32), 0, stream_,
                                           q_ptr, k_ptr, v_ptr, out_ptr, out_f16,
                                           L, sh.n_head, sh.n_head_kv, n_past, sh.scale, 0, nullptr, nullptr, 0);
                    }
                }
            };
            if (sh.head_dim == 64)       launch_wmma(std::integral_constant<int, 64>{});
            else if (sh.head_dim == 128) launch_wmma(std::integral_constant<int, 128>{});
            else                         launch_wmma(std::integral_constant<int, 256>{});
            return;
        }

        if (sh.head_dim == 64 && sh.ring_len <= 0) {
            dim3 grid((L + 15) / 16, sh.n_head);
            hipLaunchKernelGGL(rocm_kernels::gqa_attention_prefill_tiled2d_hd64_f16_kernel,
                               grid, dim3(256), 0, stream_,
                               q_ptr, k_ptr, v_ptr, out_ptr, L, sh.n_head, sh.n_head_kv, n_past, sh.scale);
            return;
        }

        if ((sh.head_dim & 1) == 0 && sh.head_dim <= 512 && sh.n_head_kv > 0 && (sh.n_head % sh.n_head_kv) == 0) {
            const int gqa_ratio = sh.n_head / sh.n_head_kv;
            int bh = 1;
            if ((gqa_ratio & 7) == 0)      bh = 8;
            else if ((gqa_ratio & 3) == 0) bh = 4;
            else if ((gqa_ratio & 1) == 0) bh = 2;
            const int bq = 8 / bh;
            const size_t smem_bytes = static_cast<size_t>(2 * 16 * sh.head_dim) * sizeof(__half);
            dim3 grid((L + bq - 1) / bq, sh.n_head / bh);
            if (sh.ring_len > 0) {
                hipLaunchKernelGGL(rocm_kernels::gqa_attention_prefill_tiled_f16_kernel<true>,
                                   grid, dim3(256), smem_bytes, stream_,
                                   q_ptr, k_ptr, v_ptr, out_ptr,
                                   L, sh.n_head, sh.n_head_kv, sh.head_dim, n_past, sh.scale, sh.ring_len, bh, bq,
                                   prev_k, prev_v, n_past);
            } else {
                hipLaunchKernelGGL(rocm_kernels::gqa_attention_prefill_tiled_f16_kernel<false>,
                                   grid, dim3(256), smem_bytes, stream_,
                                   q_ptr, k_ptr, v_ptr, out_ptr,
                                   L, sh.n_head, sh.n_head_kv, sh.head_dim, n_past, sh.scale, 0, bh, bq,
                                   nullptr, nullptr, 0);
            }
            return;
        }

        dim3 grid(L, sh.n_head);
        hipLaunchKernelGGL(rocm_kernels::gqa_attention_prefill_fast_f16_kernel,
                           grid, dim3(128), 0, stream_,
                           q_ptr, k_ptr, v_ptr, out_ptr,
                           L, sh.n_head, sh.n_head_kv, sh.head_dim, n_past, sh.scale, sh.ring_len);
    }

    bool emit_decode_plan(const CompiledIR& compiled, bool with_argmax) {
        const auto& ops  = compiled.ir.ops;
        const auto& plan = compiled.exec_plan;
        std::string q8_ready_slot;
        bool        q8_has_sum = false;
        int8_t*     cur_qs = d_act_qs_;
        float*      cur_d  = d_act_d_;
        bool        argmax_already_done = false;

        auto ensure_q8_act = [&](const std::string& slot, int dim, bool need_sum = false) {
            if (q8_ready_slot == slot && (!need_sum || q8_has_sum)) return;
            const int n_blocks = dim >> 5;
            cur_qs = d_act_qs_;
            cur_d  = d_act_d_;
            hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                               dim3((n_blocks + 3) / 4), dim3(128), 0, stream_,
                               slot_bufs_.at(slot), cur_qs, cur_d, n_blocks, d_act_s_);
            q8_ready_slot = slot;
            q8_has_sum    = true;
        };

        auto launch_gemv = [&](const OpNode& node, const float* residual = nullptr, const std::string* out_slot_override = nullptr) -> bool {
            const DeviceWeight* w = find_weight(node.weight);
            if (!w) return false;
            const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
            const std::string& out_slot = out_slot_override ? *out_slot_override : node.out;
            float* out_ptr = slot_bufs_.at(out_slot);
            const int warps = gemv_warps_per_block(w->out_dim);
            const int grid  = (w->out_dim + warps - 1) / warps;

            // CU-aware Split-K for skinny projections (out_dim < 2*CUs, in_dim >= 2048)
            const int sk = quant_type_supported_decode(w->type, w->in_dim)
                               ? gemv_splitk_factor(w->out_dim, w->in_dim, w->type)
                               : 1;
            if (sk >= 2 && d_gemv_splitk_buf_ &&
                static_cast<size_t>(sk) * static_cast<size_t>(w->out_dim) <= d_gemv_splitk_elems_) {
                ensure_q8_act(node.in0, w->in_dim, quant_needs_x_sum(w->type));
                const int sk_warps = 1;
                dim3 g_sk((w->out_dim + sk_warps - 1) / sk_warps, sk);
                if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                    hipLaunchKernelGGL(rocm_kernels::gemv_quant_splitk_part_kernel<rocm_kernels::QK_Q8_0>,
                                       g_sk, dim3(sk_warps * 32), 0, stream_,
                                       w->d_qs, w->d_scales, nullptr, cur_qs, cur_d, d_act_s_,
                                       d_gemv_splitk_buf_, w->out_dim, w->in_dim, sk);
                } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                    hipLaunchKernelGGL(rocm_kernels::gemv_quant_splitk_part_kernel<rocm_kernels::QK_Q4_0>,
                                       g_sk, dim3(sk_warps * 32), 0, stream_,
                                       nullptr, nullptr, w->d_raw, cur_qs, cur_d, d_act_s_,
                                       d_gemv_splitk_buf_, w->out_dim, w->in_dim, sk);
                } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                    hipLaunchKernelGGL(rocm_kernels::gemv_quant_splitk_part_kernel<rocm_kernels::QK_Q5_0>,
                                       g_sk, dim3(sk_warps * 32), 0, stream_,
                                       nullptr, nullptr, w->d_raw, cur_qs, cur_d, d_act_s_,
                                       d_gemv_splitk_buf_, w->out_dim, w->in_dim, sk);
                } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                    hipLaunchKernelGGL(rocm_kernels::gemv_quant_splitk_part_kernel<rocm_kernels::QK_Q4_K>,
                                       g_sk, dim3(sk_warps * 32), 0, stream_,
                                       nullptr, nullptr, w->d_raw, cur_qs, cur_d, d_act_s_,
                                       d_gemv_splitk_buf_, w->out_dim, w->in_dim, sk);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::gemv_quant_splitk_part_kernel<rocm_kernels::QK_Q6_K>,
                                       g_sk, dim3(sk_warps * 32), 0, stream_,
                                       nullptr, nullptr, w->d_raw, cur_qs, cur_d, d_act_s_,
                                       d_gemv_splitk_buf_, w->out_dim, w->in_dim, sk);
                }
                hipLaunchKernelGGL(rocm_kernels::gemv_splitk_reduce_kernel,
                                   dim3((w->out_dim + 255) / 256), dim3(256), 0, stream_,
                                   d_gemv_splitk_buf_, b_ptr, residual, out_ptr, w->out_dim, sk);
                if (q8_ready_slot == out_slot) { q8_ready_slot.clear(); q8_has_sum = false; }
                return true;
            }

            if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/false);
                if (w->out_dim >= cu_count_ * 16) {
                    const int grid4 = (w->out_dim + 15) / 16;
                    if (residual) {
                        hipLaunchKernelGGL(rocm_kernels::gemv_q8_0_q8_1_blk32_4row_res_kernel,
                                           dim3(grid4), dim3(128), 0, stream_,
                                           w->d_qs, w->d_scales, b_ptr, residual, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::gemv_q8_0_q8_1_blk32_4row_kernel,
                                           dim3(grid4), dim3(128), 0, stream_,
                                           w->d_qs, w->d_scales, b_ptr, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
                    }
                } else if (residual) {
                    hipLaunchKernelGGL(rocm_kernels::gemv_q8_0_q8_1_res_kernel,
                                       dim3(grid), dim3(warps * 32), 0, stream_,
                                       w->d_qs, w->d_scales, b_ptr, residual, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::gemv_q8_0_q8_1_blk32_kernel,
                                       dim3(grid), dim3(warps * 32), 0, stream_,
                                       w->d_qs, w->d_scales, b_ptr, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
                }
            } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/true);
                hipLaunchKernelGGL(rocm_kernels::gemv_q4_0_q8_1_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_raw, b_ptr, residual, cur_qs, cur_d, d_act_s_, out_ptr, w->out_dim, w->in_dim);
            } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/false);
                if (w->out_dim >= cu_count_ * 8) {
                    const int grid2 = (w->out_dim + warps * 2 - 1) / (warps * 2);
                    hipLaunchKernelGGL(rocm_kernels::gemv_q5_0_q8_1_2row_kernel,
                                       dim3(grid2), dim3(warps * 32), 0, stream_,
                                       w->d_raw, b_ptr, residual, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::gemv_q5_0_q8_1_kernel,
                                       dim3(grid), dim3(warps * 32), 0, stream_,
                                       w->d_raw, b_ptr, residual, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
                }
            } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/true);
                if (w->out_dim >= cu_count_ * 8) {
                    const int grid2 = (w->out_dim + warps * 2 - 1) / (warps * 2);
                    hipLaunchKernelGGL(rocm_kernels::gemv_q4_k_q8_1_kernel,
                                       dim3(grid2), dim3(warps * 32), 0, stream_,
                                       w->d_raw, b_ptr, residual, cur_qs, cur_d, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::gemv_q4_k_q8_1_1row_kernel,
                                       dim3(grid), dim3(warps * 32), 0, stream_,
                                       w->d_raw, b_ptr, residual, cur_qs, cur_d, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                }
            } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/false);
                hipLaunchKernelGGL(rocm_kernels::gemv_q6_k_q8_1_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_raw, b_ptr, residual, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
            } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                hipLaunchKernelGGL(rocm_kernels::gemv_f16_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_f16, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim, residual);
            } else {
                hipLaunchKernelGGL(rocm_kernels::gemv_f32_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_f32, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim, residual);
            }
            if (q8_ready_slot == out_slot) { q8_ready_slot.clear(); q8_has_sum = false; }
            return true;
        };

        const int cfg_hd   = cfg_.get_int("head_dim", 0);
        const int head_dim = (cfg_hd > 0) ? cfg_hd : (cfg_.get_int("n_embd", 0) / std::max(1, cfg_.get_int("n_head", 1)));

        for (size_t si = 0; si < plan.size(); ++si) {
            const auto& step = plan[si];

            // ----------------------------------------------------------------
            // Fusion A: Universal Sandwich-Norm Fusion (PostRMSNorm + ResidualAdd + PreRMSNorm + Q8_1)
            // Collapses 2 steps (3 ops) -> 1 LDS-cached float4 launch (Gemma-3 / Gemma-2 / etc.)
            // ----------------------------------------------------------------
            if (si + 1 < plan.size() &&
                step.kind == FusedStepKind::SingleOp &&
                ops[static_cast<size_t>(step.op_begin)].op == OpType::RMS_NORM &&
                plan[si + 1].kind == FusedStepKind::FusedResidualNorm) {
                const auto& np  = ops[static_cast<size_t>(step.op_begin)];
                const auto& sp  = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& nr  = ops[static_cast<size_t>(plan[si + 1].op_begin)];
                const auto& nn  = ops[static_cast<size_t>(plan[si + 1].op_begin + 1)];
                const auto& sn  = compiled.op_shapes[static_cast<size_t>(plan[si + 1].op_begin + 1)];
                const DeviceWeight* wp = (!np.weight.empty()) ? find_weight(np.weight) : nullptr;
                const DeviceWeight* wn = (!nn.weight.empty()) ? find_weight(nn.weight) : nullptr;
                if (wp && wn && wp->in_dim == wn->in_dim && (wp->in_dim & 31) == 0 &&
                    (sp.in0_dim <= 0 || sp.in0_dim == wp->in_dim) &&
                    (nr.in0 == np.out || nr.in1 == np.out)) {
                    const std::string& x_slot = (nr.in0 == np.out) ? nr.in1 : nr.in0;
                    float* p_x      = slot_bufs_.at(x_slot);
                    float* p_resout = slot_bufs_.at(nr.out);
                    float* p_branch = slot_bufs_.at(np.in0);
                    if (p_resout == p_x && p_branch != p_x) {
                        const int D = wp->in_dim;
                        const float eps_p = (sp.eps > 0.0f) ? sp.eps : cfg_.get_float("rms_eps", 1e-6f);
                        const float eps_n = (sn.eps > 0.0f) ? sn.eps : cfg_.get_float("rms_eps", 1e-6f);
                        cur_qs = d_act_qs_;
                        cur_d  = d_act_d_;
                        hipLaunchKernelGGL(rocm_kernels::fused_postnorm_res_prenorm_quant_decode_kernel,
                                           dim3(1), dim3(256), 0, stream_,
                                           p_x, p_branch, wp->d_f32, wn->d_f32,
                                           slot_bufs_.at(nn.out), cur_qs, cur_d, d_act_s_,
                                           D, eps_p, np.attr.add_one_weight, eps_n, nn.attr.add_one_weight);
                        q8_ready_slot = nn.out;
                        q8_has_sum    = true;
                        si += 1;
                        continue;
                    }
                }
            }

            // ----------------------------------------------------------------
            // Fusion B: Universal Q/K Per-Head Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache
            // Collapses 3..5 steps (4..6 ops) into 1 single kernel launch!
            // ----------------------------------------------------------------
            {
                bool has_qk_norm = false;
                size_t rope_si = si;
                if (si + 4 < plan.size() &&
                    plan[si].kind == FusedStepKind::SingleOp &&
                    plan[si + 1].kind == FusedStepKind::SingleOp &&
                    ops[static_cast<size_t>(plan[si].op_begin)].op == OpType::RMS_NORM &&
                    ops[static_cast<size_t>(plan[si + 1].op_begin)].op == OpType::RMS_NORM) {
                    has_qk_norm = true;
                    rope_si = si + 2;
                }
                if (rope_si + 2 < plan.size() &&
                    plan[rope_si].kind == FusedStepKind::SingleOp &&
                    ops[static_cast<size_t>(plan[rope_si].op_begin)].op == OpType::ROPE_NEOX &&
                    plan[rope_si + 1].kind == FusedStepKind::FusedRopeCache &&
                    plan[rope_si + 2].kind == FusedStepKind::SingleOp &&
                    (ops[static_cast<size_t>(plan[rope_si + 2].op_begin)].op == OpType::CACHE_APPEND ||
                     ops[static_cast<size_t>(plan[rope_si + 2].op_begin)].op == OpType::CACHE_RING)) {
                    const auto& nq_rope = ops[static_cast<size_t>(plan[rope_si].op_begin)];
                    const auto& sq_rope = compiled.op_shapes[static_cast<size_t>(plan[rope_si].op_begin)];
                    const auto& nk_rope = ops[static_cast<size_t>(plan[rope_si + 1].op_begin)];
                    const auto& nk_c    = ops[static_cast<size_t>(plan[rope_si + 1].op_begin + 1)];
                    const auto& sk_rope = compiled.op_shapes[static_cast<size_t>(plan[rope_si + 1].op_begin)];
                    const auto& nv_c    = ops[static_cast<size_t>(plan[rope_si + 2].op_begin)];

                    const int cur_hd = (sq_rope.head_dim > 0) ? sq_rope.head_dim : head_dim;
                    bool qk_ok = (cur_hd <= 512) &&
                                 (nk_c.op == OpType::CACHE_APPEND || nk_c.op == OpType::CACHE_RING) &&
                                 (nk_c.layer_idx == nv_c.layer_idx) &&
                                 (sq_rope.head_dim == sk_rope.head_dim) &&
                                 (nq_rope.weight == nk_rope.weight) &&
                                 (nq_rope.attr.rope_interleaved == nk_rope.attr.rope_interleaved) &&
                                 (std::fabs(nq_rope.attr.rope_rotary - nk_rope.attr.rope_rotary) < 1e-4f);

                    const float* w_qn = nullptr;
                    const float* w_kn = nullptr;
                    float eps_q = cfg_.get_float("rms_eps", 1e-6f);
                    float eps_k = eps_q;
                    bool  add1_q = false, add1_k = false;
                    std::string q_in_slot = nq_rope.in0;
                    std::string k_in_slot = nk_rope.in0;

                    if (qk_ok && has_qk_norm) {
                        const auto& nq_n = ops[static_cast<size_t>(plan[si].op_begin)];
                        const auto& nk_n = ops[static_cast<size_t>(plan[si + 1].op_begin)];
                        const auto& sq_n = compiled.op_shapes[static_cast<size_t>(plan[si].op_begin)];
                        const auto& sk_n = compiled.op_shapes[static_cast<size_t>(plan[si + 1].op_begin)];
                        const DeviceWeight* wq = !nq_n.weight.empty() ? find_weight(nq_n.weight) : nullptr;
                        const DeviceWeight* wk = !nk_n.weight.empty() ? find_weight(nk_n.weight) : nullptr;
                        if (wq && wk && wq->in_dim == cur_hd && wk->in_dim == cur_hd &&
                            nq_n.out == nq_rope.in0 && nk_n.out == nk_rope.in0) {
                            w_qn      = wq->d_f32;
                            w_kn      = wk->d_f32;
                            eps_q     = (sq_n.eps > 0.0f) ? sq_n.eps : eps_q;
                            eps_k     = (sk_n.eps > 0.0f) ? sk_n.eps : eps_k;
                            add1_q    = nq_n.attr.add_one_weight;
                            add1_k    = nk_n.attr.add_one_weight;
                            q_in_slot = nq_n.in0;
                            k_in_slot = nk_n.in0;
                        } else {
                            qk_ok = false;
                        }
                    }

                    if (qk_ok) {
                        const auto& kc  = caches_.at(nk_c.weight);
                        const auto& vc  = caches_.at(nv_c.weight);
                        const int layer = std::max(0, nk_c.layer_idx);
                        __half* k_ptr   = kc.layer_ptr(layer);
                        __half* v_ptr   = vc.layer_ptr(layer);
                        const int cur_nh = sq_rope.n_head;
                        const int cur_kv = (sk_rope.n_head > 0) ? sk_rope.n_head : sk_rope.n_head_kv;
                        const float rbase = (sq_rope.rope_base > 0.0f) ? sq_rope.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                        const float* rf_ptr = (!nq_rope.weight.empty() && find_weight(nq_rope.weight)) ? find_weight(nq_rope.weight)->d_f32 : nullptr;
                        const int rope_dim   = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nq_rope.attr.rope_rotary));
                        const int ring_len_k = (nk_c.op == OpType::CACHE_RING) ? ((nk_c.attr.ring_len > 0) ? nk_c.attr.ring_len : kc.spec.length) : 0;
                        const int ring_len_v = (nv_c.op == OpType::CACHE_RING) ? ((nv_c.attr.ring_len > 0) ? nv_c.attr.ring_len : vc.spec.length) : 0;
                        const int total_blks = cur_nh + 2 * cur_kv;
                        const int blk_t      = (cur_hd <= 64) ? 64 : ((cur_hd <= 128) ? 128 : 256);
                        float* p_qin  = slot_bufs_.at(q_in_slot);
                        float* p_qout = slot_bufs_.at(nq_rope.out);
                        float* p_kin  = slot_bufs_.at(k_in_slot);
                        float* p_vin  = slot_bufs_.at(nv_c.in0);
                        if (p_qout == p_kin || p_qout == p_vin) {
                            // Anti-dependence guard: Q_rope's physical buffer reuses K_in/V_in;
                            // run K+V blocks before Q blocks so Q_out cannot overwrite K_in/V_in mid-flight.
                            hipLaunchKernelGGL(rocm_kernels::fused_qk_norm_rope_kv_cache_decode_kernel,
                                               dim3(2 * cur_kv), dim3(blk_t), 0, stream_,
                                               p_qin, p_qout, p_kin, k_ptr, p_vin, v_ptr,
                                               w_qn, w_kn, eps_q, add1_q, eps_k, add1_k,
                                               cur_nh, cur_kv, cur_hd, d_dec_pos_, rbase, rf_ptr,
                                               rope_dim, ring_len_k, ring_len_v, nq_rope.attr.rope_interleaved, cur_nh);
                            hipLaunchKernelGGL(rocm_kernels::fused_qk_norm_rope_kv_cache_decode_kernel,
                                               dim3(cur_nh), dim3(blk_t), 0, stream_,
                                               p_qin, p_qout, p_kin, k_ptr, p_vin, v_ptr,
                                               w_qn, w_kn, eps_q, add1_q, eps_k, add1_k,
                                               cur_nh, cur_kv, cur_hd, d_dec_pos_, rbase, rf_ptr,
                                               rope_dim, ring_len_k, ring_len_v, nq_rope.attr.rope_interleaved, 0);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::fused_qk_norm_rope_kv_cache_decode_kernel,
                                               dim3(total_blks), dim3(blk_t), 0, stream_,
                                               p_qin, p_qout, p_kin, k_ptr, p_vin, v_ptr,
                                               w_qn, w_kn, eps_q, add1_q, eps_k, add1_k,
                                               cur_nh, cur_kv, cur_hd, d_dec_pos_, rbase, rf_ptr,
                                               rope_dim, ring_len_k, ring_len_v, nq_rope.attr.rope_interleaved, 0);
                        }
                        slot_cache_map_[nk_c.out] = {nk_c.weight, layer};
                        slot_cache_map_[nv_c.out] = {nv_c.weight, layer};
                        if (q8_ready_slot == nq_rope.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        si = rope_si + 2;
                        continue;
                    }
                }
            }

            // ----------------------------------------------------------------
            // Fusion C: Universal FusedOutputHeadArgmax (when with_argmax == true)
            // Collapses LM-Head LINEAR + optional SCALE + optional LOGIT_SOFTCAP + Argmax Stage 1
            // into ONE persistent LDS-cached kernel (zero global logits write/read)!
            // ----------------------------------------------------------------
            if (with_argmax && decode_fuse_lmhead_argmax_ &&
                step.kind == FusedStepKind::SingleOp &&
                ops[static_cast<size_t>(step.op_begin)].op == OpType::LINEAR) {
                const auto& nl = ops[static_cast<size_t>(step.op_begin)];
                std::string cur_slot = nl.out;
                size_t tail_si = si;
                const float* w_scale_ptr = nullptr;
                float scale_factor = 1.0f;
                float softcap      = 0.0f;
                bool tail_valid    = true;
                for (size_t ti = si + 1; ti < plan.size(); ++ti) {
                    if (plan[ti].kind != FusedStepKind::SingleOp) { tail_valid = false; break; }
                    const auto& to = ops[static_cast<size_t>(plan[ti].op_begin)];
                    const auto& ts = compiled.op_shapes[static_cast<size_t>(plan[ti].op_begin)];
                    if (to.op == OpType::SCALE && to.in0 == cur_slot && w_scale_ptr == nullptr && softcap == 0.0f) {
                        w_scale_ptr  = (!to.weight.empty() && find_weight(to.weight)) ? find_weight(to.weight)->d_f32 : nullptr;
                        scale_factor = ts.scale;
                        cur_slot     = to.out;
                        tail_si      = ti;
                    } else if (to.op == OpType::LOGIT_SOFTCAP && to.in0 == cur_slot && softcap == 0.0f) {
                        softcap  = (ts.softcap > 0.0f) ? ts.softcap : 30.0f;
                        cur_slot = to.out;
                        tail_si  = ti;
                    } else {
                        tail_valid = false;
                        break;
                    }
                }
                if (tail_valid && tail_si == plan.size() - 1 && cur_slot == "logits") {
                    const DeviceWeight* w = find_weight(nl.weight);
                    if (w && w->out_dim >= 1024) {
                        const float* b_ptr = (!nl.bias.empty() && find_weight(nl.bias)) ? find_weight(nl.bias)->d_f32 : nullptr;
                        const int grid_blocks = std::min(256, std::max(128, cu_count_ * 2));
                        const int qk = quant_type_supported_decode(w->type, w->in_dim) ? ggml_type_to_quant_kind(w->type) : -1;
                        if (qk >= 0) {
                            ensure_q8_act(nl.in0, w->in_dim, quant_needs_x_sum(w->type));
                            const bool use_smem = (w->in_dim <= 8192);
                            const size_t smem_bytes = use_smem
                                                          ? (static_cast<size_t>(w->in_dim) +
                                                             static_cast<size_t>(w->in_dim >> 5) * sizeof(float) * (quant_needs_x_sum(w->type) ? 2u : 1u))
                                                          : 0u;
                            if (qk == rocm_kernels::QK_Q8_0) {
                                hipLaunchKernelGGL(rocm_kernels::gemv_quant_argmax_stage1_kernel<rocm_kernels::QK_Q8_0>,
                                                   dim3(grid_blocks), dim3(256), smem_bytes, stream_,
                                                   w->d_qs, w->d_scales, nullptr, b_ptr, cur_qs, cur_d, d_act_s_,
                                                   w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                                   d_arg_vals_, d_arg_idxs_, use_smem);
                            } else if (qk == rocm_kernels::QK_Q4_0) {
                                hipLaunchKernelGGL(rocm_kernels::gemv_quant_argmax_stage1_kernel<rocm_kernels::QK_Q4_0>,
                                                   dim3(grid_blocks), dim3(256), smem_bytes, stream_,
                                                   nullptr, nullptr, w->d_raw, b_ptr, cur_qs, cur_d, d_act_s_,
                                                   w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                                   d_arg_vals_, d_arg_idxs_, use_smem);
                            } else if (qk == rocm_kernels::QK_Q5_0) {
                                hipLaunchKernelGGL(rocm_kernels::gemv_quant_argmax_stage1_kernel<rocm_kernels::QK_Q5_0>,
                                                   dim3(grid_blocks), dim3(256), smem_bytes, stream_,
                                                   nullptr, nullptr, w->d_raw, b_ptr, cur_qs, cur_d, d_act_s_,
                                                   w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                                   d_arg_vals_, d_arg_idxs_, use_smem);
                            } else if (qk == rocm_kernels::QK_Q4_K) {
                                hipLaunchKernelGGL(rocm_kernels::gemv_quant_argmax_stage1_kernel<rocm_kernels::QK_Q4_K>,
                                                   dim3(grid_blocks), dim3(256), smem_bytes, stream_,
                                                   nullptr, nullptr, w->d_raw, b_ptr, cur_qs, cur_d, d_act_s_,
                                                   w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                                   d_arg_vals_, d_arg_idxs_, use_smem);
                            } else {
                                hipLaunchKernelGGL(rocm_kernels::gemv_quant_argmax_stage1_kernel<rocm_kernels::QK_Q6_K>,
                                                   dim3(grid_blocks), dim3(256), smem_bytes, stream_,
                                                   nullptr, nullptr, w->d_raw, b_ptr, cur_qs, cur_d, d_act_s_,
                                                   w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                                   d_arg_vals_, d_arg_idxs_, use_smem);
                            }
                        } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                            hipLaunchKernelGGL(rocm_kernels::gemv_f16_argmax_stage1_kernel,
                                               dim3(grid_blocks), dim3(256), 0, stream_,
                                               w->d_f16, b_ptr, slot_bufs_.at(nl.in0),
                                               w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                               d_arg_vals_, d_arg_idxs_);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::gemv_f32_argmax_stage1_kernel,
                                               dim3(grid_blocks), dim3(256), 0, stream_,
                                               w->d_f32, b_ptr, slot_bufs_.at(nl.in0),
                                               w->out_dim, w->in_dim, w_scale_ptr, scale_factor, softcap,
                                               d_arg_vals_, d_arg_idxs_);
                        }
                        hipLaunchKernelGGL(rocm_kernels::argmax_stage2_kernel, dim3(1), dim3(256), 0, stream_,
                                           d_arg_vals_, d_arg_idxs_, grid_blocks, d_dec_out_tok_);
                        argmax_already_done = true;
                        break;
                    }
                }
            }

            if (step.kind == FusedStepKind::FusedQKV) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                if (wq && wk && wv &&
                    wq->in_dim == wk->in_dim && wq->in_dim == wv->in_dim &&
                    quant_type_supported_decode(wq->type, wq->in_dim) &&
                    quant_type_supported_decode(wk->type, wk->in_dim) &&
                    quant_type_supported_decode(wv->type, wv->in_dim)) {
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    const bool need_sum = quant_needs_x_sum(wq->type) || quant_needs_x_sum(wk->type) || quant_needs_x_sum(wv->type);
                    ensure_q8_act(nq.in0, wq->in_dim, need_sum);
                    const int total_rows = wq->out_dim + wk->out_dim + wv->out_dim;
                    const int warps      = gemv_warps_per_block(total_rows);
                    const int grid       = (total_rows + warps - 1) / warps;

                    if (wq->type == wk->type && wk->type == wv->type) {
                        if (wq->type == cuda_detail::GgmlTensorType::Q8_0) {
                            hipLaunchKernelGGL(rocm_kernels::fused_qkv_q8_0_q8_1_blk32_kernel,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                               wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                               wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                               cur_qs, cur_d,
                                               slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                               wq->in_dim);
                        } else if (wq->type == cuda_detail::GgmlTensorType::Q4_0) {
                            hipLaunchKernelGGL(rocm_kernels::fused_qkv_homog_quant_q8_1_kernel<rocm_kernels::QK_Q4_0>,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                               cur_qs, cur_d, d_act_s_,
                                               slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        } else if (wq->type == cuda_detail::GgmlTensorType::Q5_0) {
                            hipLaunchKernelGGL(rocm_kernels::fused_qkv_homog_quant_q8_1_kernel<rocm_kernels::QK_Q5_0>,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                               cur_qs, cur_d, d_act_s_,
                                               slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        } else if (wq->type == cuda_detail::GgmlTensorType::Q4_K) {
                            hipLaunchKernelGGL(rocm_kernels::fused_qkv_homog_quant_q8_1_kernel<rocm_kernels::QK_Q4_K>,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                               cur_qs, cur_d, d_act_s_,
                                               slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::fused_qkv_homog_quant_q8_1_kernel<rocm_kernels::QK_Q6_K>,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                               cur_qs, cur_d, d_act_s_,
                                               slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        }
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::fused_qkv_mixed_quant_q8_1_kernel,
                                           dim3(grid), dim3(warps * 32), 0, stream_,
                                           ggml_type_to_quant_kind(wq->type), wq->d_qs, wq->d_scales, wq->d_raw, bq, wq->out_dim,
                                           ggml_type_to_quant_kind(wk->type), wk->d_qs, wk->d_scales, wk->d_raw, bk, wk->out_dim,
                                           ggml_type_to_quant_kind(wv->type), wv->d_qs, wv->d_scales, wv->d_raw, bv, wv->out_dim,
                                           cur_qs, cur_d, d_act_s_,
                                           slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                    }
                    continue;
                }
                if (!launch_gemv(nq) || !launch_gemv(nk) || !launch_gemv(nv)) return false;
                continue;
            }

            if (step.kind == FusedStepKind::FusedParallelLinear) {
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    if (!launch_gemv(ops[static_cast<size_t>(oi)])) return false;
                }
                continue;
            }

            if (step.kind == FusedStepKind::FusedLinearResidual) {
                const auto& nl = ops[static_cast<size_t>(step.op_begin)];
                const auto& na = ops[static_cast<size_t>(step.op_begin + 1)];
                const std::string& res_slot = (na.in0 == nl.out) ? na.in1 : na.in0;
                if (!launch_gemv(nl, slot_bufs_.at(res_slot), &na.out)) return false;
                continue;
            }

            if (step.kind == FusedStepKind::FusedGateUpSwiGLU ||
                step.kind == FusedStepKind::FusedGateUpGeGLU) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (wg && wu && wg->in_dim == wu->in_dim && wg->out_dim == wu->out_dim &&
                    quant_type_supported_decode(wg->type, wg->in_dim) &&
                    quant_type_supported_decode(wu->type, wu->in_dim)) {
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    const bool need_sum = quant_needs_x_sum(wg->type) || quant_needs_x_sum(wu->type);
                    ensure_q8_act(ng.in0, wg->in_dim, need_sum);

                    if (wg->type == cuda_detail::GgmlTensorType::Q8_0 &&
                        wu->type == cuda_detail::GgmlTensorType::Q8_0) {
                        bool next_consumes_q8_no_sum = false;
                        if (!is_geglu && si + 1 < plan.size()) {
                            const auto& nstep = plan[si + 1];
                            if ((nstep.kind == FusedStepKind::SingleOp || nstep.kind == FusedStepKind::FusedLinearResidual) &&
                                ops[static_cast<size_t>(nstep.op_begin)].op == OpType::LINEAR &&
                                ops[static_cast<size_t>(nstep.op_begin)].in0 == ns.out) {
                                const DeviceWeight* nw = find_weight(ops[static_cast<size_t>(nstep.op_begin)].weight);
                                if (nw && (nw->type == cuda_detail::GgmlTensorType::Q8_0 ||
                                           nw->type == cuda_detail::GgmlTensorType::Q5_0 ||
                                           nw->type == cuda_detail::GgmlTensorType::Q6_K)) {
                                    next_consumes_q8_no_sum = true;
                                }
                            }
                        }
                        if (next_consumes_q8_no_sum && (wg->out_dim & 31) == 0 && wg->out_dim >= 2048) {
                            const int n_out_blks = wg->out_dim >> 5;
                            int8_t* dst_qs = (cur_qs == d_act_qs_) ? d_act_qs2_ : d_act_qs_;
                            float*  dst_d  = (cur_d  == d_act_d_)  ? d_act_d2_  : d_act_d_;
                            hipLaunchKernelGGL(rocm_kernels::fused_gate_up_swiglu_quant_q8_1_blk32_kernel,
                                               dim3(n_out_blks), dim3(256), 0, stream_,
                                               wg->d_qs, wg->d_scales, bg,
                                               wu->d_qs, wu->d_scales, bu,
                                               cur_qs, cur_d, dst_qs, dst_d, wg->out_dim, wg->in_dim);
                            cur_qs = dst_qs;
                            cur_d  = dst_d;
                            q8_ready_slot = ns.out;
                            q8_has_sum    = false;
                        } else {
                            const int warps = gemv_warps_per_block(wg->out_dim);
                            const int grid  = (wg->out_dim + warps - 1) / warps;
                            if (is_geglu) {
                                hipLaunchKernelGGL(rocm_kernels::fused_gate_up_geglu_q8_0_q8_1_blk32_kernel,
                                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                                   wg->d_qs, wg->d_scales, bg, wu->d_qs, wu->d_scales, bu,
                                                   cur_qs, cur_d, slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                            } else {
                                hipLaunchKernelGGL(rocm_kernels::fused_gate_up_swiglu_q8_0_q8_1_blk32_kernel,
                                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                                   wg->d_qs, wg->d_scales, bg, wu->d_qs, wu->d_scales, bu,
                                                   cur_qs, cur_d, slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                            }
                            if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        }
                        continue;
                    }

                    const int warps = gemv_warps_per_block(wg->out_dim);
                    const int grid  = (wg->out_dim + warps - 1) / warps;
                    if (wg->type == wu->type) {
                        auto launch_homog = [&](auto tag_qtype) {
                            constexpr int QT = decltype(tag_qtype)::value;
                            if (is_geglu) {
                                hipLaunchKernelGGL((rocm_kernels::fused_gate_up_quant_q8_1_kernel<QT, true>),
                                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                                   wg->d_raw, bg, wu->d_raw, bu,
                                                   cur_qs, cur_d, d_act_s_, slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                            } else {
                                hipLaunchKernelGGL((rocm_kernels::fused_gate_up_quant_q8_1_kernel<QT, false>),
                                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                                   wg->d_raw, bg, wu->d_raw, bu,
                                                   cur_qs, cur_d, d_act_s_, slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                            }
                        };
                        if (wg->type == cuda_detail::GgmlTensorType::Q4_0)      launch_homog(std::integral_constant<int, rocm_kernels::QK_Q4_0>{});
                        else if (wg->type == cuda_detail::GgmlTensorType::Q5_0) launch_homog(std::integral_constant<int, rocm_kernels::QK_Q5_0>{});
                        else if (wg->type == cuda_detail::GgmlTensorType::Q4_K) launch_homog(std::integral_constant<int, rocm_kernels::QK_Q4_K>{});
                        else                                                    launch_homog(std::integral_constant<int, rocm_kernels::QK_Q6_K>{});
                    } else {
                        if (is_geglu) {
                            hipLaunchKernelGGL(rocm_kernels::fused_gate_up_mixed_quant_q8_1_kernel<true>,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               ggml_type_to_quant_kind(wg->type), wg->d_qs, wg->d_scales, wg->d_raw, bg,
                                               ggml_type_to_quant_kind(wu->type), wu->d_qs, wu->d_scales, wu->d_raw, bu,
                                               cur_qs, cur_d, d_act_s_, slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::fused_gate_up_mixed_quant_q8_1_kernel<false>,
                                               dim3(grid), dim3(warps * 32), 0, stream_,
                                               ggml_type_to_quant_kind(wg->type), wg->d_qs, wg->d_scales, wg->d_raw, bg,
                                               ggml_type_to_quant_kind(wu->type), wu->d_qs, wu->d_scales, wu->d_raw, bu,
                                               cur_qs, cur_d, d_act_s_, slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                        }
                    }
                    if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                    continue;
                }
                if (!launch_gemv(ng) || !launch_gemv(nu)) return false;
                const int n = compiled.slot_feature_dims.at(ns.out);
                if (is_geglu) {
                    hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                }
                if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                continue;
            }

            if (step.kind == FusedStepKind::FusedResidualNorm) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nn = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sn = compiled.op_shapes[static_cast<size_t>(step.op_begin + 1)];
                const DeviceWeight* wn = find_weight(nn.weight);
                if (!wn) return false;
                const int D = wn->in_dim;
                const float eps = (sn.eps > 0.0f) ? sn.eps : cfg_.get_float("rms_eps", 1e-6f);
                float* p_out = slot_bufs_.at(nr.out);
                float* p_in0 = slot_bufs_.at(nr.in0);
                float* p_in1 = slot_bufs_.at(nr.in1);
                if (p_out != p_in0 && p_out == p_in1) std::swap(p_in0, p_in1);
                if (p_out != p_in0) {
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((D + 255) / 256), dim3(256), 0, stream_,
                                       p_in0, p_in1, p_out, D);
                    if ((D & 31) == 0) {
                        cur_qs = d_act_qs_;
                        cur_d  = d_act_d_;
                        hipLaunchKernelGGL(rocm_kernels::rmsnorm_quant_q8_1_decode_kernel,
                                           dim3(1), dim3(256), 0, stream_,
                                           p_out, nullptr, wn->d_f32,
                                           slot_bufs_.at(nn.out), cur_qs, cur_d, D, eps, d_act_s_, nn.attr.add_one_weight);
                        q8_ready_slot = nn.out;
                        q8_has_sum    = true;
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel,
                                           dim3(1), dim3(256), 0, stream_,
                                           p_out, wn->d_f32, slot_bufs_.at(nn.out), 1, D, eps, nn.attr.add_one_weight);
                        q8_ready_slot.clear();
                        q8_has_sum = false;
                    }
                } else if ((D & 31) == 0) {
                    cur_qs = d_act_qs_;
                    cur_d  = d_act_d_;
                    hipLaunchKernelGGL(rocm_kernels::rmsnorm_quant_q8_1_decode_kernel,
                                       dim3(1), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), cur_qs, cur_d, D, eps, d_act_s_, nn.attr.add_one_weight);
                    q8_ready_slot = nn.out;
                    q8_has_sum    = true;
                } else {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_f32_kernel,
                                       dim3(1), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), 1, D, eps, nn.attr.add_one_weight);
                    q8_ready_slot.clear();
                    q8_has_sum = false;
                }
                continue;
            }

            if (step.kind == FusedStepKind::FusedRopeCache) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nc = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sr = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& dc = caches_.at(nc.weight);
                const int layer = std::max(0, nc.layer_idx);
                __half* layer_ptr = dc.layer_ptr(layer);
                const int cur_hd  = (sr.head_dim > 0) ? sr.head_dim : head_dim;
                const int cur_nh  = (sr.n_head > 0) ? sr.n_head : sr.n_head_kv;
                const float rbase = (sr.rope_base > 0.0f) ? sr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                const float* rf_ptr = (!nr.weight.empty() && find_weight(nr.weight)) ? find_weight(nr.weight)->d_f32 : nullptr;
                const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nr.attr.rope_rotary));
                const int ring_len = (nc.op == OpType::CACHE_RING) ? ((nc.attr.ring_len > 0) ? nc.attr.ring_len : dc.spec.length) : 0;
                const int total = cur_nh * (cur_hd >> 1);
                hipLaunchKernelGGL(rocm_kernels::fused_rope_neox_cache_append_f16_kernel,
                                   dim3((total + 127) / 128), dim3(128), 0, stream_,
                                   slot_bufs_.at(nr.in0), layer_ptr, 1, cur_nh, cur_hd, 0, d_dec_pos_, rbase, rf_ptr, rope_dim, ring_len, nr.attr.rope_interleaved);
                slot_cache_map_[nc.out] = {nc.weight, layer};
                continue;
            }

            const int s_begin = step.op_begin;
            const int s_end   = (step.kind == FusedStepKind::FusedElemChain || step.kind == FusedStepKind::FusedMoeRouterTopK)
                                    ? step.op_end : (step.op_begin + 1);
            for (int op_i = s_begin; op_i < s_end; ++op_i) {
                const auto& node = ops[static_cast<size_t>(op_i)];
                const auto& sh   = compiled.op_shapes[static_cast<size_t>(op_i)];
                switch (node.op) {
                    case OpType::EMBEDDING: {
                        const DeviceWeight* w = find_weight(node.weight);
                        if (!w) return false;
                        const int D = w->in_dim;
                        dim3 grid((D + 255) / 256, 1);
                        if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                            hipLaunchKernelGGL(rocm_kernels::embedding_q8_0_soa_kernel, grid, dim3(256), 0, stream_,
                                               w->d_qs, w->d_scales, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                            hipLaunchKernelGGL(rocm_kernels::embedding_q4_0_kernel, grid, dim3(256), 0, stream_,
                                               w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                            hipLaunchKernelGGL(rocm_kernels::embedding_q5_0_kernel, grid, dim3(256), 0, stream_,
                                               w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                            hipLaunchKernelGGL(rocm_kernels::embedding_q4_k_kernel, grid, dim3(256), 0, stream_,
                                               w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
                            hipLaunchKernelGGL(rocm_kernels::embedding_q6_k_kernel, grid, dim3(256), 0, stream_,
                                               w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                            hipLaunchKernelGGL(rocm_kernels::embedding_f16_kernel, grid, dim3(256), 0, stream_,
                                               w->d_f16, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::embedding_f32_kernel, grid, dim3(256), 0, stream_,
                                               w->d_f32, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                        }
                        q8_ready_slot.clear();
                        q8_has_sum = false;
                        break;
                    }
                    case OpType::RMS_NORM: {
                        const float eps = (sh.eps > 0.0f) ? sh.eps : cfg_.get_float("rms_eps", 1e-6f);
                        if (node.weight.empty()) {
                            const int slot_dim = sh.in0_dim;
                            const int D = (sh.head_dim > 0) ? sh.head_dim : slot_dim;
                            const int rows = (D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (slot_dim / D) : 1;
                            hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(rows), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), nullptr, slot_bufs_.at(node.out), rows, D, eps, false);
                            q8_ready_slot.clear();
                            q8_has_sum = false;
                            break;
                        }
                        const DeviceWeight* w = find_weight(node.weight);
                        if (!w) return false;
                        const int D = w->in_dim;
                        const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                        if (D > 0 && slot_dim > D && (slot_dim % D) == 0) {
                            const int rows = slot_dim / D;
                            hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(rows), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), rows, D, eps, node.attr.add_one_weight);
                            q8_ready_slot.clear();
                            q8_has_sum = false;
                        } else if ((D & 31) == 0) {
                            cur_qs = d_act_qs_;
                            cur_d  = d_act_d_;
                            hipLaunchKernelGGL(rocm_kernels::rmsnorm_quant_q8_1_decode_kernel, dim3(1), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), nullptr, w->d_f32,
                                               slot_bufs_.at(node.out), cur_qs, cur_d, D, eps, d_act_s_, node.attr.add_one_weight);
                            q8_ready_slot = node.out;
                            q8_has_sum    = true;
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(1), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), 1, D, eps, node.attr.add_one_weight);
                            q8_ready_slot.clear();
                            q8_has_sum = false;
                        }
                        break;
                    }
                    case OpType::LAYER_NORM: {
                        const DeviceWeight* w = find_weight(node.weight);
                        if (!w) return false;
                        const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                        const int D = w->in_dim;
                        const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                        const int rows = (D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (slot_dim / D) : 1;
                        hipLaunchKernelGGL(rocm_kernels::layernorm_f32_kernel, dim3(rows), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), w->d_f32, b_ptr, slot_bufs_.at(node.out), rows, D, sh.eps);
                        q8_ready_slot.clear();
                        q8_has_sum = false;
                        break;
                    }
                    case OpType::LINEAR: {
                        if (!launch_gemv(node)) return false;
                        break;
                    }
                    case OpType::ROPE_NEOX: {
                        const float* rf_ptr = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(sh.head_dim) * node.attr.rope_rotary));
                        const int total = sh.n_head * (sh.head_dim >> 1);
                        hipLaunchKernelGGL(rocm_kernels::rope_neox_kernel, dim3((total + 127) / 128), dim3(128), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                                           1, sh.n_head, sh.head_dim, 0, d_dec_pos_, sh.rope_base, rf_ptr, rope_dim, node.attr.rope_interleaved);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::CACHE_APPEND: {
                        const auto& dc = caches_.at(node.weight);
                        const int layer = std::max(0, node.layer_idx);
                        __half* layer_ptr = dc.layer_ptr(layer);
                        const int dim = dc.spec.feature_dim;
                        hipLaunchKernelGGL(rocm_kernels::cache_append_f16_kernel, dim3((dim + 127) / 128), dim3(128), 0, stream_,
                                           slot_bufs_.at(node.in0), layer_ptr, 1, dim, 0, d_dec_pos_);
                        slot_cache_map_[node.out] = {node.weight, layer};
                        break;
                    }
                    case OpType::CACHE_RING: {
                        const auto& dc = caches_.at(node.weight);
                        const int layer = std::max(0, node.layer_idx);
                        const int ring_len = (sh.ring_len > 0) ? sh.ring_len : dc.spec.length;
                        __half* layer_ptr = dc.layer_ptr(layer);
                        const int dim = dc.spec.feature_dim;
                        hipLaunchKernelGGL(rocm_kernels::cache_ring_f16_kernel, dim3((dim + 127) / 128), dim3(128), 0, stream_,
                                           slot_bufs_.at(node.in0), layer_ptr, 1, dim, 0, d_dec_pos_, ring_len);
                        slot_cache_map_[node.out] = {node.weight, layer};
                        break;
                    }
                    case OpType::GQA_ATTENTION: {
                        const auto& kref = slot_cache_map_.at(node.in1);
                        const auto& vref = slot_cache_map_.at(node.in2);
                        const auto& kc   = caches_.at(kref.first);
                        const auto& vc   = caches_.at(vref.first);
                        const __half* k_ptr = kc.layer_ptr(kref.second);
                        const __half* v_ptr = vc.layer_ptr(vref.second);

                        // Fuse Q8_1 quantization directly into GQA output when the next op is a quantized LINEAR (`wo`)!
                        bool fuse_q8_out = false;
                        if (si + 1 < plan.size() && (sh.head_dim == 64 || sh.head_dim == 128 || sh.head_dim == 256)) {
                            const auto& nstep = plan[si + 1];
                            if ((nstep.kind == FusedStepKind::SingleOp || nstep.kind == FusedStepKind::FusedLinearResidual) &&
                                ops[static_cast<size_t>(nstep.op_begin)].op == OpType::LINEAR &&
                                ops[static_cast<size_t>(nstep.op_begin)].in0 == node.out) {
                                const DeviceWeight* nw = find_weight(ops[static_cast<size_t>(nstep.op_begin)].weight);
                                if (nw && quant_type_supported_decode(nw->type, nw->in_dim)) {
                                    fuse_q8_out = true;
                                }
                            }
                        }
                        int8_t* o_qs = fuse_q8_out ? d_act_qs_ : nullptr;
                        float*  o_d  = fuse_q8_out ? d_act_d_  : nullptr;
                        float*  o_s  = fuse_q8_out ? d_act_s_  : nullptr;

                        const int split_k = (sh.head_dim <= 256 && d_splitk_buf_ && sh.n_head < cu_count_)
                                                ? std::min(8, std::max(1, cu_count_ / std::max(1, sh.n_head)))
                                                : 1;
                        if (split_k >= 2) {
                            const size_t ml_cnt = static_cast<size_t>(sh.n_head) * static_cast<size_t>(split_k);
                            float* p_m   = d_splitk_buf_;
                            float* p_l   = p_m + ml_cnt;
                            float* p_acc = p_l + ml_cnt;
                            if (sh.head_dim == 64) {
                                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_part_fast_f16_kernel<64>,
                                                   dim3(sh.n_head, split_k), dim3(256), 0, stream_,
                                                   slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                                   sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                            } else if (sh.head_dim == 128) {
                                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_part_fast_f16_kernel<128>,
                                                   dim3(sh.n_head, split_k), dim3(256), 0, stream_,
                                                   slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                                   sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                            } else if (sh.head_dim == 256) {
                                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_part_fast_f16_kernel<256>,
                                                   dim3(sh.n_head, split_k), dim3(256), 0, stream_,
                                                   slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                                   sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                            } else {
                                hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_part_f16_kernel,
                                                   dim3(sh.n_head, split_k), dim3(256), 0, stream_,
                                                   slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                                   sh.n_head, sh.n_head_kv, sh.head_dim, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                            }
                            hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_reduce_kernel,
                                               dim3(sh.n_head), dim3(sh.head_dim), 0, stream_,
                                               p_m, p_l, p_acc, slot_bufs_.at(node.out), sh.n_head, sh.head_dim, split_k,
                                               o_qs, o_d, o_s);
                        } else if (sh.head_dim == 64) {
                            hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_fast_f16_kernel<64>,
                                               dim3(sh.n_head), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                               sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, o_qs, o_d, o_s);
                        } else if (sh.head_dim == 128) {
                            hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_fast_f16_kernel<128>,
                                               dim3(sh.n_head), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                               sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, o_qs, o_d, o_s);
                        } else if (sh.head_dim == 256) {
                            hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_fast_f16_kernel<256>,
                                               dim3(sh.n_head), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                               sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, o_qs, o_d, o_s);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_f16_kernel,
                                               dim3(sh.n_head), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                               sh.n_head, sh.n_head_kv, sh.head_dim, 0, d_dec_pos_, sh.scale, sh.ring_len);
                        }
                        if (fuse_q8_out) {
                            cur_qs        = d_act_qs_;
                            cur_d         = d_act_d_;
                            q8_ready_slot = node.out;
                            q8_has_sum    = true;
                        } else if (q8_ready_slot == node.out) {
                            q8_ready_slot.clear();
                            q8_has_sum = false;
                        }
                        break;
                    }
                    case OpType::SLICE_QKV: {
                        const std::string& k_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[0] : node.out2;
                        const std::string& v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : "";
                        const int d = sh.out_dim;
                        hipLaunchKernelGGL(rocm_kernels::slice_qkv_f32_kernel, dim3((d + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), slot_bufs_.at(k_slot), slot_bufs_.at(v_slot), 1, d);
                        q8_ready_slot.clear();
                        q8_has_sum = false;
                        break;
                    }
                    case OpType::BIDIR_ATTENTION: {
                        hipLaunchKernelGGL(rocm_kernels::bidir_attention_f32_kernel, dim3(1, std::max(1, sh.n_head)), dim3(32), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                           slot_bufs_.at(node.out), 1, std::max(1, sh.n_head), sh.head_dim, sh.scale);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::SPATIAL_MERGE: {
                        const int d = sh.in0_dim;
                        hipLaunchKernelGGL(rocm_kernels::spatial_merge_2x2_f32_kernel, dim3((4 * d + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, d);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::SWIGLU: {
                        const int n = sh.out_dim;
                        hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::GEGLU: {
                        const int n = sh.out_dim;
                        hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::RESIDUAL_ADD: {
                        const int n = compiled.slot_feature_dims.at(node.out);
                        float* p_out = slot_bufs_.at(node.out);
                        float* p_in0 = slot_bufs_.at(node.in0);
                        float* p_in1 = slot_bufs_.at(node.in1);
                        if (p_out == p_in0) {
                            hipLaunchKernelGGL(rocm_kernels::residual_add_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               p_in0, p_in1, n);
                        } else if (p_out == p_in1) {
                            hipLaunchKernelGGL(rocm_kernels::residual_add_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               p_in1, p_in0, n);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               p_in0, p_in1, p_out, n);
                        }
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::LOGIT_SOFTCAP: {
                        const int n = sh.out_dim;
                        const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                        hipLaunchKernelGGL(rocm_kernels::logit_softcap_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n, cap);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::EW_MUL: {
                        const int n = sh.out_dim;
                        hipLaunchKernelGGL(rocm_kernels::ew_mul_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::EW_ADD: {
                        const int n = sh.out_dim;
                        hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::SCALE: {
                        const int n = sh.out_dim;
                        const float* ws = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                        hipLaunchKernelGGL(rocm_kernels::scale_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), ws, sh.scale, slot_bufs_.at(node.out), n);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::SLICE: {
                        const int n = sh.out_dim;
                        hipLaunchKernelGGL(rocm_kernels::slice_feat_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.in0_dim, node.attr.slice_offset, n);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::CONV1D: {
                        const auto& w = weights_.at(node.weight);
                        const float* b = (!node.bias.empty() && weights_.count(node.bias)) ? weights_.at(node.bias).d_f32 : nullptr;
                        const int K = (w.dims.size() == 3) ? static_cast<int>(w.dims[1]) : 1;
                        hipLaunchKernelGGL(rocm_kernels::conv1d_f32_kernel, dim3((sh.out_dim + 255) / 256, 1), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), w.d_f32, b, slot_bufs_.at(node.out),
                                           1, sh.in0_dim, K, sh.out_dim, std::max(1, node.attr.stride),
                                           std::max(0, node.attr.padding), std::max(1, node.attr.dilation),
                                           std::max(1, node.attr.groups), 1);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::CROSS_ATTENTION: {
                        const int nh  = std::max(1, sh.n_head);
                        const int hd  = std::max(1, sh.head_dim);
                        const int nkv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, sh.in1_dim / hd);
                        hipLaunchKernelGGL(rocm_kernels::cross_attention_f32_kernel, dim3(1, nh), dim3(32), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                           slot_bufs_.at(node.out), 1, 1, nh, nkv, hd, sh.scale);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::MEAN_POOL: {
                        hipLaunchKernelGGL(rocm_kernels::mean_pool_f32_kernel, dim3((sh.out_dim + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.out_dim);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::L2_NORM: {
                        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                        hipLaunchKernelGGL(rocm_kernels::l2_norm_f32_kernel, dim3(1), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.out_dim, eps);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::TRANSPOSE: {
                        hipLaunchKernelGGL(rocm_kernels::transpose_2d_f32_kernel, dim3((sh.out_dim + 255) / 256), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.out_dim);
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::RELU:
                    case OpType::SILU:
                    case OpType::SIGMOID:
                    case OpType::GELU: {
                        const int n = compiled.slot_feature_dims.at(node.out);
                        if (node.op == OpType::RELU) {
                            hipLaunchKernelGGL(rocm_kernels::relu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                        } else if (node.op == OpType::SILU) {
                            hipLaunchKernelGGL(rocm_kernels::silu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                        } else if (node.op == OpType::SIGMOID) {
                            hipLaunchKernelGGL(rocm_kernels::sigmoid_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::gelu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                               slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                        }
                        if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum = false; }
                        break;
                    }
                    case OpType::TOPK:
                    case OpType::MOE_DISPATCH:
                        return false;
                    default:
                        return false;
                }
            }
        }

        if (with_argmax && !argmax_already_done) {
            int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
            if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
                n_vocab = it->second;
            }
            hipLaunchKernelGGL(rocm_kernels::argmax_stage1_kernel, dim3(256), dim3(256), 0, stream_,
                               slot_bufs_.at("logits"), n_vocab, d_arg_vals_, d_arg_idxs_);
            hipLaunchKernelGGL(rocm_kernels::argmax_stage2_kernel, dim3(1), dim3(256), 0, stream_,
                               d_arg_vals_, d_arg_idxs_, 256, d_dec_out_tok_);
        }
        return true;
    }

    bool should_use_fp16_wmma_for_q8_prefill(int L) const {
        if (q8_prefill_mode_ == 1) return true;
        if (q8_prefill_mode_ == 2) return false;
        // On RDNA3 (gfx1100), hipblasGemmEx(F16*F16->F16, COMPUTE_32F) reaches 76-105 TFLOPS,
        // vastly outperforming hand-written INT8 WMMA at L >= 64!
        return !use_wmma_i8_ || (L >= 64);
    }

    bool run_prefill_plan(const CompiledIR& compiled,
                          int               L,
                          int               n_past,
                          bool              run_argmax,
                          bool              keep_all_logits) {
        const auto& ops      = compiled.ir.ops;
        const auto& plan     = compiled.exec_plan;
        const int   slice_op = keep_all_logits ? -1 : compiled.prefill_last_token_slice_op;
        int         cur_L      = L;
        int         cur_n_past = n_past;
        prefill_q8_slot_.clear();
        prefill_q8_L_ = 0;
        prefill_f16_slot_.clear();
        prefill_f16_L_ = 0;
        for (int s = 0; s < 2; ++s) ring_backups_[s].cache_name.clear();

        if (rocm_profile_enabled_ && L > 1) {
            prof_ms_.clear();
            prof_cnt_.clear();
        }
        const int cfg_hd   = cfg_.get_int("head_dim", 0);
        const int head_dim = (cfg_hd > 0) ? cfg_hd : (cfg_.get_int("n_embd", 0) / std::max(1, cfg_.get_int("n_head", 1)));

        auto next_step_uses_fp16_wmma = [&](size_t next_si, const std::string& slot_name) -> bool {
            if (cur_L <= 1 || next_si >= plan.size()) return false;
            const auto& ns = plan[next_si];
            if (ns.kind != FusedStepKind::FusedQKV &&
                ns.kind != FusedStepKind::FusedGateUpSwiGLU &&
                ns.kind != FusedStepKind::FusedGateUpGeGLU &&
                ns.kind != FusedStepKind::SingleOp &&
                ns.kind != FusedStepKind::FusedLinearResidual) {
                return false;
            }
            const auto& op0 = ops[static_cast<size_t>(ns.op_begin)];
            if (op0.op != OpType::LINEAR || op0.in0 != slot_name) return false;
            const DeviceWeight* w = find_weight(op0.weight);
            if (!w) return false;
            if (w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                w->type == cuda_detail::GgmlTensorType::Q4_K ||
                w->type == cuda_detail::GgmlTensorType::Q6_K ||
                w->type == cuda_detail::GgmlTensorType::F16) {
                return true;
            }
            if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                return should_use_fp16_wmma_for_q8_prefill(cur_L);
            }
            return false;
        };

        for (size_t si = 0; si < plan.size(); ++si) {
            const auto& step = plan[si];

            if (slice_op >= 0 && step.op_begin == slice_op && cur_L > 1) {
                for (const auto& sname : compiled.slice_live_slots) {
                    const int dim = compiled.slot_feature_dims.at(sname);
                    float* buf = slot_bufs_.at(sname);
                    LLMOO_HIP_CHECK(hipMemcpyAsync(
                        buf, buf + static_cast<size_t>(cur_L - 1) * static_cast<size_t>(dim),
                        static_cast<size_t>(dim) * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                }
                cur_n_past = n_past + cur_L - 1;
                cur_L = 1;
                prefill_q8_slot_.clear();
                prefill_q8_L_ = 0;
                prefill_f16_slot_.clear();
                prefill_f16_L_ = 0;
            }

            // ----------------------------------------------------------------
            // Prefill Fusion A: Sandwich-Norm (PostRMSNorm + ResidualAdd + PreRMSNorm + direct FP16)
            // ----------------------------------------------------------------
            if (cur_L > 1 && si + 1 < plan.size() &&
                step.kind == FusedStepKind::SingleOp &&
                ops[static_cast<size_t>(step.op_begin)].op == OpType::RMS_NORM &&
                plan[si + 1].kind == FusedStepKind::FusedResidualNorm &&
                (slice_op < 0 || plan[si + 1].op_begin != slice_op)) {
                const auto& np = ops[static_cast<size_t>(step.op_begin)];
                const auto& sp = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& nr = ops[static_cast<size_t>(plan[si + 1].op_begin)];
                const auto& nn = ops[static_cast<size_t>(plan[si + 1].op_begin + 1)];
                const auto& sn = compiled.op_shapes[static_cast<size_t>(plan[si + 1].op_begin + 1)];
                const DeviceWeight* wp = !np.weight.empty() ? find_weight(np.weight) : nullptr;
                const DeviceWeight* wn = !nn.weight.empty() ? find_weight(nn.weight) : nullptr;
                if (wp && wn && wp->in_dim == wn->in_dim &&
                    (sp.in0_dim <= 0 || sp.in0_dim == wp->in_dim) &&
                    (nr.in0 == np.out || nr.in1 == np.out)) {
                    const std::string& x_slot = (nr.in0 == np.out) ? nr.in1 : nr.in0;
                    float* p_x      = slot_bufs_.at(x_slot);
                    float* p_resout = slot_bufs_.at(nr.out);
                    float* p_branch = slot_bufs_.at(np.in0);
                    if (p_resout == p_x && p_branch != p_x) {
                        const int D = wp->in_dim;
                        const float eps_p = (sp.eps > 0.0f) ? sp.eps : cfg_.get_float("rms_eps", 1e-6f);
                        const float eps_n = (sn.eps > 0.0f) ? sn.eps : cfg_.get_float("rms_eps", 1e-6f);
                        const bool emit_f16 = next_step_uses_fp16_wmma(si + 2, nn.out);
                        __half* out_f16 = nullptr;
                        float*  out_rs  = nullptr;
                        if (emit_f16) {
                            if (!ensure_act_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(D), cur_L)) return false;
                            out_f16 = d_act_f16_;
                            cur_row_scale_idx_ = 0;
                            out_rs  = d_row_scales_[0];
                        }
                        hipLaunchKernelGGL(rocm_kernels::fused_postnorm_res_prenorm_prefill_kernel,
                                           dim3(cur_L), dim3(256), 0, stream_,
                                           p_x, p_branch, wp->d_f32, wn->d_f32,
                                           slot_bufs_.at(nn.out), out_f16, out_rs, cur_L, D,
                                           eps_p, np.attr.add_one_weight, eps_n, nn.attr.add_one_weight);
                        prefill_q8_slot_.clear();
                        if (emit_f16) {
                            prefill_f16_slot_       = nn.out;
                            prefill_f16_L_          = cur_L;
                            prefill_f16_has_scales_ = true;
                        } else if (prefill_f16_slot_ == nn.out || prefill_f16_slot_ == nr.out) {
                            prefill_f16_slot_.clear();
                        }
                        si += 1;
                        continue;
                    }
                }
            }

            // ----------------------------------------------------------------
            // Prefill Fusion B: Q/K Per-Head Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache
            // ----------------------------------------------------------------
            if (cur_L > 1) {
                bool has_qk_norm = false;
                size_t rope_si = si;
                if (si + 4 < plan.size() &&
                    plan[si].kind == FusedStepKind::SingleOp &&
                    plan[si + 1].kind == FusedStepKind::SingleOp &&
                    ops[static_cast<size_t>(plan[si].op_begin)].op == OpType::RMS_NORM &&
                    ops[static_cast<size_t>(plan[si + 1].op_begin)].op == OpType::RMS_NORM) {
                    has_qk_norm = true;
                    rope_si = si + 2;
                }
                if (rope_si + 2 < plan.size() &&
                    plan[rope_si].kind == FusedStepKind::SingleOp &&
                    ops[static_cast<size_t>(plan[rope_si].op_begin)].op == OpType::ROPE_NEOX &&
                    plan[rope_si + 1].kind == FusedStepKind::FusedRopeCache &&
                    plan[rope_si + 2].kind == FusedStepKind::SingleOp &&
                    (ops[static_cast<size_t>(plan[rope_si + 2].op_begin)].op == OpType::CACHE_APPEND ||
                     ops[static_cast<size_t>(plan[rope_si + 2].op_begin)].op == OpType::CACHE_RING)) {
                    const auto& nq_rope = ops[static_cast<size_t>(plan[rope_si].op_begin)];
                    const auto& sq_rope = compiled.op_shapes[static_cast<size_t>(plan[rope_si].op_begin)];
                    const auto& nk_rope = ops[static_cast<size_t>(plan[rope_si + 1].op_begin)];
                    const auto& nk_c    = ops[static_cast<size_t>(plan[rope_si + 1].op_begin + 1)];
                    const auto& sk_rope = compiled.op_shapes[static_cast<size_t>(plan[rope_si + 1].op_begin)];
                    const auto& nv_c    = ops[static_cast<size_t>(plan[rope_si + 2].op_begin)];

                    const int cur_hd = (sq_rope.head_dim > 0) ? sq_rope.head_dim : head_dim;
                    bool qk_ok = (cur_hd <= 512) &&
                                 (nk_c.op == OpType::CACHE_APPEND || nk_c.op == OpType::CACHE_RING) &&
                                 (nk_c.layer_idx == nv_c.layer_idx) &&
                                 (sq_rope.head_dim == sk_rope.head_dim) &&
                                 (nq_rope.weight == nk_rope.weight) &&
                                 (nq_rope.attr.rope_interleaved == nk_rope.attr.rope_interleaved) &&
                                 (std::fabs(nq_rope.attr.rope_rotary - nk_rope.attr.rope_rotary) < 1e-4f);

                    const float* w_qn = nullptr;
                    const float* w_kn = nullptr;
                    float eps_q = cfg_.get_float("rms_eps", 1e-6f);
                    float eps_k = eps_q;
                    bool  add1_q = false, add1_k = false;
                    std::string q_in_slot = nq_rope.in0;
                    std::string k_in_slot = nk_rope.in0;

                    if (qk_ok && has_qk_norm) {
                        const auto& nq_n = ops[static_cast<size_t>(plan[si].op_begin)];
                        const auto& nk_n = ops[static_cast<size_t>(plan[si + 1].op_begin)];
                        const auto& sq_n = compiled.op_shapes[static_cast<size_t>(plan[si].op_begin)];
                        const auto& sk_n = compiled.op_shapes[static_cast<size_t>(plan[si + 1].op_begin)];
                        const DeviceWeight* wq = !nq_n.weight.empty() ? find_weight(nq_n.weight) : nullptr;
                        const DeviceWeight* wk = !nk_n.weight.empty() ? find_weight(nk_n.weight) : nullptr;
                        if (wq && wk && wq->in_dim == cur_hd && wk->in_dim == cur_hd &&
                            nq_n.out == nq_rope.in0 && nk_n.out == nk_rope.in0) {
                            w_qn      = wq->d_f32;
                            w_kn      = wk->d_f32;
                            eps_q     = (sq_n.eps > 0.0f) ? sq_n.eps : eps_q;
                            eps_k     = (sk_n.eps > 0.0f) ? sk_n.eps : eps_k;
                            add1_q    = nq_n.attr.add_one_weight;
                            add1_k    = nk_n.attr.add_one_weight;
                            q_in_slot = nq_n.in0;
                            k_in_slot = nk_n.in0;
                        } else {
                            qk_ok = false;
                        }
                    }

                    if (qk_ok) {
                        const auto& kc  = caches_.at(nk_c.weight);
                        const auto& vc  = caches_.at(nv_c.weight);
                        const int layer = std::max(0, nk_c.layer_idx);
                        __half* k_ptr   = kc.layer_ptr(layer);
                        __half* v_ptr   = vc.layer_ptr(layer);
                        const int cur_nh = sq_rope.n_head;
                        const int cur_kv = (sk_rope.n_head > 0) ? sk_rope.n_head : sk_rope.n_head_kv;
                        const float rbase = (sq_rope.rope_base > 0.0f) ? sq_rope.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                        const float* rf_ptr = (!nq_rope.weight.empty() && find_weight(nq_rope.weight)) ? find_weight(nq_rope.weight)->d_f32 : nullptr;
                        const int rope_dim   = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nq_rope.attr.rope_rotary));
                        const int ring_len_k = (nk_c.op == OpType::CACHE_RING) ? ((nk_c.attr.ring_len > 0) ? nk_c.attr.ring_len : kc.spec.length) : 0;
                        const int ring_len_v = (nv_c.op == OpType::CACHE_RING) ? ((nv_c.attr.ring_len > 0) ? nv_c.attr.ring_len : vc.spec.length) : 0;

                        if (ring_len_k > 0) {
                            if (!save_ring_backup_if_needed(nk_c.weight, layer, k_ptr, ring_len_k, kc.spec.feature_dim, cur_L, cur_n_past)) return false;
                        }
                        if (ring_len_v > 0) {
                            if (!save_ring_backup_if_needed(nv_c.weight, layer, v_ptr, ring_len_v, vc.spec.feature_dim, cur_L, cur_n_past)) return false;
                        }

                        const int total_blks = cur_nh + 2 * cur_kv;
                        const int blk_t      = (cur_hd <= 64) ? 64 : ((cur_hd <= 128) ? 128 : 256);
                        float* p_qin  = slot_bufs_.at(q_in_slot);
                        float* p_qout = slot_bufs_.at(nq_rope.out);
                        float* p_kin  = slot_bufs_.at(k_in_slot);
                        float* p_vin  = slot_bufs_.at(nv_c.in0);
                        if (p_qout == p_kin || p_qout == p_vin) {
                            // Anti-dependence guard: Q_rope's physical buffer reuses K_in/V_in;
                            // run K+V blocks before Q blocks so Q_out cannot overwrite K_in/V_in mid-flight.
                            hipLaunchKernelGGL(rocm_kernels::fused_qk_norm_rope_kv_cache_prefill_kernel,
                                               dim3(cur_L, 2 * cur_kv), dim3(blk_t), 0, stream_,
                                               p_qin, p_qout, p_kin, k_ptr, p_vin, v_ptr,
                                               w_qn, w_kn, eps_q, add1_q, eps_k, add1_k,
                                               cur_L, cur_nh, cur_kv, cur_hd, cur_n_past, rbase, rf_ptr,
                                               rope_dim, ring_len_k, ring_len_v, nq_rope.attr.rope_interleaved, cur_nh);
                            hipLaunchKernelGGL(rocm_kernels::fused_qk_norm_rope_kv_cache_prefill_kernel,
                                               dim3(cur_L, cur_nh), dim3(blk_t), 0, stream_,
                                               p_qin, p_qout, p_kin, k_ptr, p_vin, v_ptr,
                                               w_qn, w_kn, eps_q, add1_q, eps_k, add1_k,
                                               cur_L, cur_nh, cur_kv, cur_hd, cur_n_past, rbase, rf_ptr,
                                               rope_dim, ring_len_k, ring_len_v, nq_rope.attr.rope_interleaved, 0);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::fused_qk_norm_rope_kv_cache_prefill_kernel,
                                               dim3(cur_L, total_blks), dim3(blk_t), 0, stream_,
                                               p_qin, p_qout, p_kin, k_ptr, p_vin, v_ptr,
                                               w_qn, w_kn, eps_q, add1_q, eps_k, add1_k,
                                               cur_L, cur_nh, cur_kv, cur_hd, cur_n_past, rbase, rf_ptr,
                                               rope_dim, ring_len_k, ring_len_v, nq_rope.attr.rope_interleaved, 0);
                        }
                        slot_cache_map_[nk_c.out] = {nk_c.weight, layer};
                        slot_cache_map_[nv_c.out] = {nv_c.weight, layer};
                        if (prefill_q8_slot_ == nq_rope.out) prefill_q8_slot_.clear();
                        if (prefill_f16_slot_ == nq_rope.out) prefill_f16_slot_.clear();
                        si = rope_si + 2;
                        continue;
                    }
                }
            }

            if (step.kind == FusedStepKind::FusedResidualNorm) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nn = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sn = compiled.op_shapes[static_cast<size_t>(step.op_begin + 1)];
                const DeviceWeight* wn = find_weight(nn.weight);
                if (!wn) return false;
                const float eps = (sn.eps > 0.0f) ? sn.eps : cfg_.get_float("rms_eps", 1e-6f);
                float* p_out = slot_bufs_.at(nr.out);
                float* p_in0 = slot_bufs_.at(nr.in0);
                float* p_in1 = slot_bufs_.at(nr.in1);
                if (p_out != p_in0 && p_out == p_in1) std::swap(p_in0, p_in1);
                const bool emit_f16 = next_step_uses_fp16_wmma(si + 1, nn.out);
                if (p_out != p_in0) {
                    const int tot = cur_L * wn->in_dim;
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream_,
                                       p_in0, p_in1, p_out, tot);
                    if (emit_f16) {
                        if (!ensure_act_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(wn->in_dim), cur_L)) return false;
                        cur_row_scale_idx_ = 0;
                        hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_to_f16_prefill_kernel,
                                           dim3(cur_L), dim3(256), 0, stream_,
                                           p_out, nullptr, wn->d_f32, slot_bufs_.at(nn.out), d_act_f16_, d_row_scales_[0],
                                           cur_L, wn->in_dim, eps, nn.attr.add_one_weight);
                        prefill_f16_slot_       = nn.out;
                        prefill_f16_L_          = cur_L;
                        prefill_f16_has_scales_ = true;
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(cur_L), dim3(256), 0, stream_,
                                           p_out, wn->d_f32, slot_bufs_.at(nn.out), cur_L, wn->in_dim, eps, nn.attr.add_one_weight);
                        if (prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
                    }
                    prefill_q8_slot_.clear();
                } else if (emit_f16) {
                    if (!ensure_act_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(wn->in_dim), cur_L)) return false;
                    cur_row_scale_idx_ = 0;
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_to_f16_prefill_kernel,
                                       dim3(cur_L), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32, slot_bufs_.at(nn.out), d_act_f16_, d_row_scales_[0],
                                       cur_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    prefill_f16_slot_       = nn.out;
                    prefill_f16_L_          = cur_L;
                    prefill_f16_has_scales_ = true;
                    prefill_q8_slot_.clear();
                } else if (!nn.attr.add_one_weight && (wn->in_dim & 31) == 0) {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel,
                                       dim3(cur_L), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), d_act_qs_, d_act_d_, cur_L, wn->in_dim, eps, nullptr, false);
                    prefill_q8_slot_ = nn.out;
                    prefill_q8_L_    = cur_L;
                    if (prefill_f16_slot_ == nr.in0 || prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
                } else {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_f32_kernel,
                                       dim3(cur_L), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), cur_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    if (prefill_q8_slot_ == nr.in0 || prefill_q8_slot_ == nn.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nr.in0 || prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
                }
                continue;
            }

            // ----------------------------------------------------------------
            // Prefill Fusion C: FusedLinearResidual (uses beta=1.0f directly in GEMM!)
            // ----------------------------------------------------------------
            if (step.kind == FusedStepKind::FusedLinearResidual && cur_L > 1) {
                const auto& nl = ops[static_cast<size_t>(step.op_begin)];
                const auto& na = ops[static_cast<size_t>(step.op_begin + 1)];
                const std::string& res_slot = (na.in0 == nl.out) ? na.in1 : na.in0;
                const DeviceWeight* w = find_weight(nl.weight);
                float* p_res = slot_bufs_.at(res_slot);
                float* p_out = slot_bufs_.at(na.out);
                const float* b_ptr = (!nl.bias.empty() && find_weight(nl.bias)) ? find_weight(nl.bias)->d_f32 : nullptr;
                if (w && p_res == p_out &&
                    (w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                     w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                     w->type == cuda_detail::GgmlTensorType::Q4_K ||
                     w->type == cuda_detail::GgmlTensorType::Q6_K ||
                     w->type == cuda_detail::GgmlTensorType::F16  ||
                     (w->type == cuda_detail::GgmlTensorType::Q8_0 && should_use_fp16_wmma_for_q8_prefill(cur_L)))) {
                    if (!run_prefill_linear_fp16_wmma(w, b_ptr, nl.in0, slot_bufs_.at(nl.in0), p_out, cur_L, /*beta=*/1.0f)) {
                        return false;
                    }
                    if (prefill_q8_slot_ == na.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == na.out) prefill_f16_slot_.clear();
                    continue;
                }
            }

            // ----------------------------------------------------------------
            // Prefill Fusion D: FusedQKV (INT8 WMMA for Q8_0, or packed FP16 WMMA!)
            // ----------------------------------------------------------------
            if (step.kind == FusedStepKind::FusedQKV && cur_L > 1) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                if (wq && wk && wv &&
                    wq->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wk->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wv->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    !should_use_fp16_wmma_for_q8_prefill(cur_L) &&
                    (wq->in_dim & 31) == 0 &&
                    (wq->out_dim & 63) == 0 && (wk->out_dim & 63) == 0 && (wv->out_dim & 63) == 0) {
                    if (prefill_q8_slot_ != nq.in0 || prefill_q8_L_ != cur_L) {
                        const int total_blocks = cur_L * (wq->in_dim >> 5);
                        hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                                           dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                           slot_bufs_.at(nq.in0), d_act_qs_, d_act_d_, total_blocks, nullptr);
                        prefill_q8_slot_ = nq.in0;
                        prefill_q8_L_    = cur_L;
                    }
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    const int tot_qkv = wq->out_dim + wk->out_dim + wv->out_dim;
                    dim3 grid(tot_qkv >> 6, (cur_L + 63) / 64);
                    if (use_wmma_i8_) {
                        hipLaunchKernelGGL(rocm_kernels::fused_qkv_gemm_q8_0_q8_1_wmma_64x64_kernel,
                                           grid, dim3(128), 0, stream_,
                                           wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                           wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                           wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                           d_act_qs_, d_act_d_,
                                           slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                           cur_L, wq->in_dim);
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::fused_qkv_gemm_q8_0_q8_1_64x64_kernel,
                                           grid, dim3(256), 0, stream_,
                                           wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                           wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                           wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                           d_act_qs_, d_act_d_,
                                           slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                           cur_L, wq->in_dim);
                    }
                    if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nq.out || prefill_f16_slot_ == nk.out || prefill_f16_slot_ == nv.out) prefill_f16_slot_.clear();
                    continue;
                }
                // Packed single-GEMM FP16 WMMA for quantized Q+K+V when all 3 fit inside 1 FP16 tile!
                auto is_dq_quant = [](const DeviceWeight* w) {
                    return w && (w->type == cuda_detail::GgmlTensorType::Q8_0 ||
                                 w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                                 w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                                 w->type == cuda_detail::GgmlTensorType::Q4_K ||
                                 w->type == cuda_detail::GgmlTensorType::Q6_K);
                };
                if (is_dq_quant(wq) && is_dq_quant(wk) && is_dq_quant(wv) &&
                    wq->in_dim == wk->in_dim && wq->in_dim == wv->in_dim) {
                    const int tot_rows = wq->out_dim + wk->out_dim + wv->out_dim;
                    const size_t tot_w_elems = static_cast<size_t>(tot_rows) * static_cast<size_t>(wq->in_dim);
                    const size_t tile_lim    = prefill_f16_tile_elems(cur_L, wq->in_dim, tot_rows);
                    if (tot_w_elems <= tile_lim) {
                        if (!ensure_prefill_f16_act(nq.in0, slot_bufs_.at(nq.in0), cur_L, wq->in_dim)) return false;
                        if (!ensure_w_f16_tile_buf(tot_w_elems, 1)) return false;
                        if (!ensure_tmp_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(tot_rows))) return false;
                        __half* w_q = d_w_f16_[0];
                        __half* w_k = w_q + static_cast<size_t>(wq->out_dim) * static_cast<size_t>(wq->in_dim);
                        __half* w_v = w_k + static_cast<size_t>(wk->out_dim) * static_cast<size_t>(wk->in_dim);
                        launch_dequant_rows_to_f16(wq, w_q, 0, wq->out_dim, stream_);
                        launch_dequant_rows_to_f16(wk, w_k, 0, wk->out_dim, stream_);
                        launch_dequant_rows_to_f16(wv, w_v, 0, wv->out_dim, stream_);
                        const float alpha = 1.0f, beta = 0.0f;
                        (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                            tot_rows, cur_L, wq->in_dim,
                                            &alpha,
                                            d_w_f16_[0], HIP_R_16F, wq->in_dim,
                                            d_act_f16_, HIP_R_16F, wq->in_dim,
                                            &beta,
                                            d_tmp_f16_, HIP_R_16F, tot_rows,
                                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                        (void)hipEventRecord(ev_gemm_done_[0], stream_);
                        const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                        const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                        const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                        const size_t tot_out = static_cast<size_t>(cur_L) * static_cast<size_t>(tot_rows);
                        const size_t n_thr   = (((wq->out_dim | wk->out_dim | wv->out_dim) & 1) == 0) ? (tot_out >> 1) : tot_out;
                        const float* qkv_rs = prefill_f16_has_scales_ ? d_row_scales_[cur_row_scale_idx_] : nullptr;
                        hipLaunchKernelGGL(rocm_kernels::split_qkv_f16_bias_f32_kernel,
                                           dim3((n_thr + 255u) / 256u), dim3(256), 0, stream_,
                                           d_tmp_f16_, bq, bk, bv, qkv_rs,
                                           slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                           cur_L, wq->out_dim, wk->out_dim, wv->out_dim);
                        if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) prefill_q8_slot_.clear();
                        if (prefill_f16_slot_ == nq.out || prefill_f16_slot_ == nk.out || prefill_f16_slot_ == nv.out) prefill_f16_slot_.clear();
                        continue;
                    }
                    // When Q+K+V exceeds 1 tile (14B/27B/32B), run Q normally + pack K+V into 1 single GEMM!
                    const int kv_rows = wk->out_dim + wv->out_dim;
                    const size_t kv_w_elems = static_cast<size_t>(kv_rows) * static_cast<size_t>(wk->in_dim);
                    if (kv_w_elems <= tile_lim) {
                        const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                        if (!run_prefill_linear_fp16_wmma(wq, bq, nq.in0, slot_bufs_.at(nq.in0), slot_bufs_.at(nq.out), cur_L, 0.0f)) return false;
                        if (!ensure_w_f16_tile_buf(kv_w_elems, 1)) return false;
                        if (!ensure_tmp_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(kv_rows))) return false;
                        __half* w_k = d_w_f16_[0];
                        __half* w_v = w_k + static_cast<size_t>(wk->out_dim) * static_cast<size_t>(wk->in_dim);
                        launch_dequant_rows_to_f16(wk, w_k, 0, wk->out_dim, stream_);
                        launch_dequant_rows_to_f16(wv, w_v, 0, wv->out_dim, stream_);
                        const float alpha = 1.0f, beta = 0.0f;
                        (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                            kv_rows, cur_L, wk->in_dim,
                                            &alpha,
                                            d_w_f16_[0], HIP_R_16F, wk->in_dim,
                                            d_act_f16_, HIP_R_16F, wk->in_dim,
                                            &beta,
                                            d_tmp_f16_, HIP_R_16F, kv_rows,
                                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                        (void)hipEventRecord(ev_gemm_done_[0], stream_);
                        const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                        const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                        const size_t kv_out = static_cast<size_t>(cur_L) * static_cast<size_t>(kv_rows);
                        const size_t n_thr  = (((wk->out_dim | wv->out_dim) & 1) == 0) ? (kv_out >> 1) : kv_out;
                        const float* kv_rs  = prefill_f16_has_scales_ ? d_row_scales_[cur_row_scale_idx_] : nullptr;
                        hipLaunchKernelGGL(rocm_kernels::split_qkv_f16_bias_f32_kernel,
                                           dim3((n_thr + 255u) / 256u), dim3(256), 0, stream_,
                                           d_tmp_f16_, nullptr, bk, bv, kv_rs,
                                           nullptr, slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                           cur_L, 0, wk->out_dim, wv->out_dim);
                        if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) prefill_q8_slot_.clear();
                        if (prefill_f16_slot_ == nq.out || prefill_f16_slot_ == nk.out || prefill_f16_slot_ == nv.out) prefill_f16_slot_.clear();
                        continue;
                    }
                }
            }

            // ----------------------------------------------------------------
            // Prefill Fusion E: FusedGateUp (SwiGLU / GeGLU) -> packed FP16 WMMA when <= tile,
            // or 2-stream FP16 WMMA + fused activation directly to d_act_f16_!
            // ----------------------------------------------------------------
            if ((step.kind == FusedStepKind::FusedGateUpSwiGLU || step.kind == FusedStepKind::FusedGateUpGeGLU) && cur_L > 1) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                auto is_dq_quant = [](const DeviceWeight* w) {
                    return w && (w->type == cuda_detail::GgmlTensorType::Q8_0 ||
                                 w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                                 w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                                 w->type == cuda_detail::GgmlTensorType::Q4_K ||
                                 w->type == cuda_detail::GgmlTensorType::Q6_K);
                };
                const bool use_fp16_gu = is_dq_quant(wg) && is_dq_quant(wu) &&
                                         wg->in_dim == wu->in_dim && wg->out_dim == wu->out_dim &&
                                         !(wg->type == cuda_detail::GgmlTensorType::Q8_0 &&
                                           wu->type == cuda_detail::GgmlTensorType::Q8_0 &&
                                           !should_use_fp16_wmma_for_q8_prefill(cur_L));
                if (use_fp16_gu) {
                    const size_t tot_w_elems = 2u * static_cast<size_t>(wg->out_dim) * static_cast<size_t>(wg->in_dim);
                    const bool emit_f16_down = next_step_uses_fp16_wmma(si + 1, ns.out);
                    if (tot_w_elems <= prefill_f16_tile_elems(cur_L, wg->in_dim, wg->out_dim * 2)) {
                        if (!ensure_prefill_f16_act(ng.in0, slot_bufs_.at(ng.in0), cur_L, wg->in_dim)) return false;
                        if (!ensure_w_f16_tile_buf(tot_w_elems, 1)) return false;
                        const size_t gu_elems = static_cast<size_t>(cur_L) * static_cast<size_t>(wg->out_dim * 2);
                        if (!ensure_tmp_f16_buf(gu_elems)) return false;
                        launch_dequant_rows_to_f16(wg, d_w_f16_[0], 0, wg->out_dim, stream_);
                        launch_dequant_rows_to_f16(wu, d_w_f16_[0] + static_cast<size_t>(wg->out_dim) * static_cast<size_t>(wg->in_dim),
                                                   0, wu->out_dim, stream_);
                        const float alpha = 1.0f, beta = 0.0f;
                        (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                            wg->out_dim * 2, cur_L, wg->in_dim,
                                            &alpha,
                                            d_w_f16_[0], HIP_R_16F, wg->in_dim,
                                            d_act_f16_, HIP_R_16F, wg->in_dim,
                                            &beta,
                                            d_tmp_f16_, HIP_R_16F, wg->out_dim * 2,
                                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                        (void)hipEventRecord(ev_gemm_done_[0], stream_);
                        const float* in_rs = prefill_f16_has_scales_ ? d_row_scales_[cur_row_scale_idx_] : nullptr;
                        const int nxt_rs_idx = 1 - cur_row_scale_idx_;
                        __half* out_f16 = nullptr;
                        float*  out_rs  = nullptr;
                        if (emit_f16_down) {
                            if (!ensure_act_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(wg->out_dim), cur_L)) return false;
                            out_f16 = d_act_f16_;
                            out_rs  = d_row_scales_[nxt_rs_idx];
                        }
                        const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                        const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                        float* out_f32_ptr = emit_f16_down ? nullptr : slot_bufs_.at(ns.out);
                        if (is_geglu) {
                            hipLaunchKernelGGL(rocm_kernels::fused_packed_gate_up_f16_act_to_f16_kernel<true>,
                                               dim3(cur_L), dim3(256), 0, stream_,
                                               d_tmp_f16_, bg, bu, in_rs, out_f16, out_rs, out_f32_ptr, cur_L, wg->out_dim);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::fused_packed_gate_up_f16_act_to_f16_kernel<false>,
                                               dim3(cur_L), dim3(256), 0, stream_,
                                               d_tmp_f16_, bg, bu, in_rs, out_f16, out_rs, out_f32_ptr, cur_L, wg->out_dim);
                        }
                        prefill_q8_slot_.clear();
                        if (emit_f16_down) {
                            cur_row_scale_idx_      = nxt_rs_idx;
                            prefill_f16_slot_       = ns.out;
                            prefill_f16_L_          = cur_L;
                            prefill_f16_has_scales_ = true;
                        } else {
                            prefill_f16_slot_.clear();
                        }
                        continue;
                    }
                    // Large FFN (e.g. 14B/27B/32B): keep BOTH gate & up in compact FP16 inside d_tmp_f16_
                    // (ZERO F32 cast_f16_chunk_to_f32 round-trip!), then fuse SwiGLU/GeGLU -> dynamic scaled d_act_f16_!
                    const size_t n_act = static_cast<size_t>(cur_L) * static_cast<size_t>(wg->out_dim);
                    if (!ensure_tmp_f16_buf(2u * n_act)) return false;
                    __half* d_gate_f16 = d_tmp_f16_;
                    __half* d_up_f16   = d_tmp_f16_ + n_act;
                    if (!run_prefill_linear_to_f16_direct(wg, ng.in0, slot_bufs_.at(ng.in0), d_gate_f16, cur_L) ||
                        !run_prefill_linear_to_f16_direct(wu, nu.in0, slot_bufs_.at(nu.in0), d_up_f16, cur_L)) {
                        return false;
                    }
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    const float* in_rs = prefill_f16_has_scales_ ? d_row_scales_[cur_row_scale_idx_] : nullptr;
                    const int nxt_rs_idx = 1 - cur_row_scale_idx_;
                    __half* out_f16 = nullptr;
                    float*  out_rs  = nullptr;
                    if (emit_f16_down) {
                        if (!ensure_act_f16_buf(n_act, cur_L)) return false;
                        out_f16 = d_act_f16_;
                        out_rs  = d_row_scales_[nxt_rs_idx];
                    }
                    float* out_f32_ptr = emit_f16_down ? nullptr : slot_bufs_.at(ns.out);
                    if (is_geglu) {
                        hipLaunchKernelGGL(rocm_kernels::fused_split_gate_up_f16_act_to_f16_kernel<true>,
                                           dim3(cur_L), dim3(256), 0, stream_,
                                           d_gate_f16, d_up_f16, bg, bu, in_rs, out_f16, out_rs, out_f32_ptr, cur_L, wg->out_dim);
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::fused_split_gate_up_f16_act_to_f16_kernel<false>,
                                           dim3(cur_L), dim3(256), 0, stream_,
                                           d_gate_f16, d_up_f16, bg, bu, in_rs, out_f16, out_rs, out_f32_ptr, cur_L, wg->out_dim);
                    }
                    prefill_q8_slot_.clear();
                    if (emit_f16_down) {
                        cur_row_scale_idx_      = nxt_rs_idx;
                        prefill_f16_slot_       = ns.out;
                        prefill_f16_L_          = cur_L;
                        prefill_f16_has_scales_ = true;
                    } else {
                        prefill_f16_slot_.clear();
                    }
                    continue;
                }
            }

            if (step.kind == FusedStepKind::FusedRopeCache) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nc = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sr = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& dc = caches_.at(nc.weight);
                const int layer = std::max(0, nc.layer_idx);
                __half* layer_ptr = dc.layer_ptr(layer);
                const int cur_hd  = (sr.head_dim > 0) ? sr.head_dim : head_dim;
                const int cur_nh  = (sr.n_head > 0) ? sr.n_head : sr.n_head_kv;
                const float rbase = (sr.rope_base > 0.0f) ? sr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                const float* rf_ptr = (!nr.weight.empty() && find_weight(nr.weight)) ? find_weight(nr.weight)->d_f32 : nullptr;
                const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nr.attr.rope_rotary));
                const int ring_len = (nc.op == OpType::CACHE_RING) ? ((nc.attr.ring_len > 0) ? nc.attr.ring_len : dc.spec.length) : 0;
                if (ring_len > 0) {
                    if (!save_ring_backup_if_needed(nc.weight, layer, layer_ptr, ring_len, dc.spec.feature_dim, cur_L, cur_n_past)) return false;
                }
                const int total = cur_L * cur_nh * (cur_hd >> 1);
                hipLaunchKernelGGL(rocm_kernels::fused_rope_neox_cache_append_f16_kernel,
                                   dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(nr.in0), layer_ptr, cur_L, cur_nh, cur_hd, cur_n_past, nullptr, rbase, rf_ptr, rope_dim, ring_len, nr.attr.rope_interleaved);
                slot_cache_map_[nc.out] = {nc.weight, layer};
                continue;
            }

            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                const auto& node = ops[static_cast<size_t>(oi)];
                bool allow_q8_only = false;
                bool emit_f16_next = false;
                if ((node.op == OpType::SWIGLU || node.op == OpType::GEGLU) &&
                    oi + 1 < static_cast<int>(ops.size())) {
                    const auto& next = ops[static_cast<size_t>(oi + 1)];
                    if (next.op == OpType::LINEAR && next.in0 == node.out) {
                        const DeviceWeight* nw = find_weight(next.weight);
                        if (nw && nw->type == cuda_detail::GgmlTensorType::Q8_0 && !should_use_fp16_wmma_for_q8_prefill(cur_L)) {
                            allow_q8_only = true;
                        } else if (nw && cur_L > 1 &&
                                   (nw->type == cuda_detail::GgmlTensorType::Q4_0 ||
                                    nw->type == cuda_detail::GgmlTensorType::Q5_0 ||
                                    nw->type == cuda_detail::GgmlTensorType::Q4_K ||
                                    nw->type == cuda_detail::GgmlTensorType::Q6_K ||
                                    nw->type == cuda_detail::GgmlTensorType::F16  ||
                                    (nw->type == cuda_detail::GgmlTensorType::Q8_0 && should_use_fp16_wmma_for_q8_prefill(cur_L)))) {
                            emit_f16_next = true;
                        }
                    }
                } else if ((node.op == OpType::RMS_NORM || node.op == OpType::GQA_ATTENTION) && cur_L > 1) {
                    emit_f16_next = next_step_uses_fp16_wmma(si + 1, node.out);
                }
                if (!run_single_op_prefill(node, compiled.op_shapes[static_cast<size_t>(oi)], cur_L, cur_n_past, allow_q8_only, emit_f16_next)) {
                    return false;
                }
            }
        }

        if (run_argmax) {
            int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
            if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
                n_vocab = it->second;
            }
            const size_t last_row = (cur_L > 1) ? static_cast<size_t>(cur_L - 1) : 0u;
            hipLaunchKernelGGL(rocm_kernels::argmax_stage1_kernel, dim3(256), dim3(256), 0, stream_,
                               slot_bufs_.at("logits") + last_row * static_cast<size_t>(n_vocab), n_vocab, d_arg_vals_, d_arg_idxs_);
            hipLaunchKernelGGL(rocm_kernels::argmax_stage2_kernel, dim3(1), dim3(256), 0, stream_,
                               d_arg_vals_, d_arg_idxs_, 256, d_dec_out_tok_);
        }
        if (rocm_profile_enabled_ && L > 1) {
            (void)hipStreamSynchronize(stream_);
            double tot = 0.0;
            for (const auto& kv : prof_ms_) tot += kv.second;
            std::fprintf(stderr, "[ROCM_PROF L=%d] total_accounted=%.2f ms:\n", L, tot);
            std::vector<std::pair<std::string, double>> items(prof_ms_.begin(), prof_ms_.end());
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (const auto& it : items) {
                std::fprintf(stderr, "  %-20s : %7.2f ms (%5.1f%%, n=%d)\n",
                             it.first.c_str(), it.second, (tot > 0.0 ? 100.0 * it.second / tot : 0.0), prof_cnt_[it.first]);
            }
        }
        return true;
    }

    bool run_single_op_prefill(const OpNode&      node,
                               const OpShapeInfo& sh,
                               int                L,
                               int                n_past,
                               bool               allow_q8_only_act = false,
                               bool               emit_f16_act      = false) {
        switch (node.op) {
            case OpType::EMBEDDING: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const int D = w->in_dim;
                dim3 grid((D + 255) / 256, L);
                if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                    hipLaunchKernelGGL(rocm_kernels::embedding_q8_0_soa_kernel, grid, dim3(256), 0, stream_,
                                       w->d_qs, w->d_scales, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                    hipLaunchKernelGGL(rocm_kernels::embedding_q4_0_kernel, grid, dim3(256), 0, stream_,
                                       w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                    hipLaunchKernelGGL(rocm_kernels::embedding_q5_0_kernel, grid, dim3(256), 0, stream_,
                                       w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                    hipLaunchKernelGGL(rocm_kernels::embedding_q4_k_kernel, grid, dim3(256), 0, stream_,
                                       w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
                    hipLaunchKernelGGL(rocm_kernels::embedding_q6_k_kernel, grid, dim3(256), 0, stream_,
                                       w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                    hipLaunchKernelGGL(rocm_kernels::embedding_f16_kernel, grid, dim3(256), 0, stream_,
                                       w->d_f16, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::embedding_f32_kernel, grid, dim3(256), 0, stream_,
                                       w->d_f32, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::RMS_NORM: {
                const float eps = (sh.eps > 0.0f) ? sh.eps : cfg_.get_float("rms_eps", 1e-6f);
                if (node.weight.empty()) {
                    const int slot_dim = sh.in0_dim;
                    const int D = (sh.head_dim > 0) ? sh.head_dim : slot_dim;
                    const int total_rows = L * ((D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (slot_dim / D) : 1);
                    hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(total_rows), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), nullptr, slot_bufs_.at(node.out), total_rows, D, eps, false);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                    return true;
                }
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const int D = w->in_dim;
                const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                if (D > 0 && slot_dim > D && (slot_dim % D) == 0) {
                    const int total_rows = L * (slot_dim / D);
                    hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(total_rows), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), total_rows, D, eps, node.attr.add_one_weight);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                } else if (emit_f16_act && L > 1) {
                    if (!ensure_act_f16_buf(static_cast<size_t>(L) * static_cast<size_t>(D), L)) return false;
                    cur_row_scale_idx_ = 0;
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_to_f16_prefill_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), nullptr, w->d_f32, slot_bufs_.at(node.out), d_act_f16_, d_row_scales_[0],
                                       L, D, eps, node.attr.add_one_weight);
                    prefill_f16_slot_       = node.out;
                    prefill_f16_L_          = L;
                    prefill_f16_has_scales_ = true;
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                } else if (!node.attr.add_one_weight && (D & 31) == 0) {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), nullptr, w->d_f32,
                                       slot_bufs_.at(node.out), d_act_qs_, d_act_d_, L, D, eps, nullptr, false);
                    prefill_q8_slot_ = node.out;
                    prefill_q8_L_    = L;
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                } else {
                    hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), L, D, eps, node.attr.add_one_weight);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                }
                return true;
            }
            case OpType::LAYER_NORM: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                const int D = w->in_dim;
                const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                const int total_rows = (D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (L * (slot_dim / D)) : L;
                hipLaunchKernelGGL(rocm_kernels::layernorm_f32_kernel, dim3(total_rows), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), w->d_f32, b_ptr, slot_bufs_.at(node.out), total_rows, D, sh.eps);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::LINEAR: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                float* x_ptr = slot_bufs_.at(node.in0);
                float* y_ptr = slot_bufs_.at(node.out);

                if (w->type == cuda_detail::GgmlTensorType::Q8_0 && (w->in_dim & 31) == 0) {
                    if (L == 1) {
                        if (prefill_q8_slot_ != node.in0 || prefill_q8_L_ != 1) {
                            const int total_blocks = w->in_dim >> 5;
                            hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                                               dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                               x_ptr, d_act_qs_, d_act_d_, total_blocks, nullptr);
                            prefill_q8_slot_ = node.in0;
                            prefill_q8_L_    = 1;
                        }
                        if (w->out_dim >= cu_count_ * 16) {
                            const int grid4 = (w->out_dim + 15) / 16;
                            hipLaunchKernelGGL(rocm_kernels::gemv_q8_0_q8_1_blk32_4row_kernel,
                                               dim3(grid4), dim3(128), 0, stream_,
                                               w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        } else {
                            const int warps   = gemv_warps_per_block(w->out_dim);
                            const int grid_mv = (w->out_dim + warps - 1) / warps;
                            hipLaunchKernelGGL(rocm_kernels::gemv_q8_0_q8_1_blk32_kernel,
                                               dim3(grid_mv), dim3(warps * 32), 0, stream_,
                                               w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        }
                    } else if (should_use_fp16_wmma_for_q8_prefill(L)) {
                        if (!run_prefill_linear_fp16_wmma(w, b_ptr, node.in0, x_ptr, y_ptr, L, 0.0f)) return false;
                    } else {
                        if (prefill_q8_slot_ != node.in0 || prefill_q8_L_ != L) {
                            const int total_blocks = L * (w->in_dim >> 5);
                            hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                                               dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                               x_ptr, d_act_qs_, d_act_d_, total_blocks, nullptr);
                            prefill_q8_slot_ = node.in0;
                            prefill_q8_L_    = L;
                        }
                        if (use_wmma_i8_) {
                            if (w->out_dim >= 1024 && L >= 64) {
                                dim3 grid((w->out_dim + 127) / 128, (L + 63) / 64);
                                hipLaunchKernelGGL(rocm_kernels::gemm_q8_0_q8_1_wmma_128x64_kernel,
                                                   grid, dim3(256), 0, stream_,
                                                   w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                            } else {
                                dim3 grid((w->out_dim + 63) / 64, (L + 63) / 64);
                                hipLaunchKernelGGL(rocm_kernels::gemm_q8_0_q8_1_wmma_64x64_kernel,
                                                   grid, dim3(128), 0, stream_,
                                                   w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                            }
                        } else if (w->out_dim >= 1024 && L >= 64) {
                            dim3 grid((w->out_dim + 127) / 128, (L + 63) / 64);
                            hipLaunchKernelGGL(rocm_kernels::gemm_q8_0_q8_1_sdot4_128x64_kernel,
                                               grid, dim3(256), 0, stream_,
                                               w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                        } else {
                            dim3 grid((w->out_dim + 63) / 64, (L + 63) / 64);
                            hipLaunchKernelGGL(rocm_kernels::gemm_q8_0_q8_1_sdot4_64x64_kernel,
                                               grid, dim3(256), 0, stream_,
                                               w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                        }
                    }
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                    return true;
                }

                // Native Q4_0 / Q5_0 / Q4_K / Q6_K: L==1 dp4a Wave32 GEMV; L>1 2-stream FP16 WMMA
                if (w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                    w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                    w->type == cuda_detail::GgmlTensorType::Q4_K ||
                    w->type == cuda_detail::GgmlTensorType::Q6_K) {
                    if (L == 1) {
                        const int total_blocks = w->in_dim >> 5;
                        hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                                           dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                           x_ptr, d_act_qs_, d_act_d_, total_blocks, d_act_s_);
                        const int warps   = gemv_warps_per_block(w->out_dim);
                        const int grid_mv = (w->out_dim + warps - 1) / warps;
                        if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                            hipLaunchKernelGGL(rocm_kernels::gemv_q4_0_q8_1_kernel, dim3(grid_mv), dim3(warps * 32), 0, stream_,
                                               w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, d_act_s_, y_ptr, w->out_dim, w->in_dim);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                            if (w->out_dim >= cu_count_ * 8) {
                                const int grid2 = (w->out_dim + warps * 2 - 1) / (warps * 2);
                                hipLaunchKernelGGL(rocm_kernels::gemv_q5_0_q8_1_2row_kernel, dim3(grid2), dim3(warps * 32), 0, stream_,
                                                   w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                            } else {
                                hipLaunchKernelGGL(rocm_kernels::gemv_q5_0_q8_1_kernel, dim3(grid_mv), dim3(warps * 32), 0, stream_,
                                                   w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                            }
                        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                            const int grid2 = (w->out_dim + warps * 2 - 1) / (warps * 2);
                            hipLaunchKernelGGL(rocm_kernels::gemv_q4_k_q8_1_kernel, dim3(grid2), dim3(warps * 32), 0, stream_,
                                               w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, d_act_s_, y_ptr, w->out_dim, w->in_dim);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::gemv_q6_k_q8_1_kernel, dim3(grid_mv), dim3(warps * 32), 0, stream_,
                                               w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        }
                        if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                        if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                        return true;
                    }
                    if (!run_prefill_linear_fp16_wmma(w, b_ptr, node.in0, x_ptr, y_ptr, L, 0.0f)) return false;
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                    return true;
                }

                // Native F16 weights: direct FP16 WMMA GEMM via hipblasGemmEx (NO F16->F32 inflation!)
                if (w->type == cuda_detail::GgmlTensorType::F16) {
                    if (L == 1) {
                        const int warps = gemv_warps_per_block(w->out_dim);
                        const int grid  = (w->out_dim + warps - 1) / warps;
                        hipLaunchKernelGGL(rocm_kernels::gemv_f16_kernel, dim3(grid), dim3(warps * 32), 0, stream_,
                                           w->d_f16, b_ptr, x_ptr, y_ptr, w->out_dim, w->in_dim, nullptr);
                    } else {
                        if (!run_prefill_linear_fp16_wmma(w, b_ptr, node.in0, x_ptr, y_ptr, L, 0.0f)) return false;
                    }
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                    return true;
                }

                // F32 weights (or unaligned Q8_0 fallback): exact FP32 hipblasSgemm
                const float* w_f32 = w->d_f32;
                if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                    if (w->numel > max_layer_weight_elems_) {
                        if (d_dequant_buf_) (void)hipFree(d_dequant_buf_);
                        LLMOO_HIP_CHECK(hipMalloc(&d_dequant_buf_, w->numel * sizeof(float)));
                        max_layer_weight_elems_ = w->numel;
                    }
                    const size_t n4 = (w->numel + 3) / 4;
                    hipLaunchKernelGGL(rocm_kernels::dequant_q8_0_soa_to_f32_kernel,
                                       dim3((n4 + 255) / 256), dim3(256), 0, stream_,
                                       w->d_qs, w->d_scales, d_dequant_buf_, w->numel);
                    w_f32 = d_dequant_buf_;
                }

                if (L == 1) {
                    const int warps = gemv_warps_per_block(w->out_dim);
                    const int grid  = (w->out_dim + warps - 1) / warps;
                    hipLaunchKernelGGL(rocm_kernels::gemv_f32_kernel, dim3(grid), dim3(warps * 32), 0, stream_,
                                       w_f32, b_ptr, x_ptr, y_ptr, w->out_dim, w->in_dim, nullptr);
                } else {
                    const float alpha = 1.0f, beta = 0.0f;
                    (void)hipblasSgemm(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                       w->out_dim, L, w->in_dim,
                                       &alpha, w_f32, w->in_dim, x_ptr, w->in_dim,
                                       &beta, y_ptr, w->out_dim);
                    if (b_ptr) {
                        const int tot = L * w->out_dim;
                        hipLaunchKernelGGL(rocm_kernels::add_bias_rows_kernel,
                                           dim3((tot + 255) / 256), dim3(256), 0, stream_,
                                           y_ptr, b_ptr, L, w->out_dim);
                    }
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::ROPE_NEOX: {
                const float* rf_ptr = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                const int rope_dim = static_cast<int>(std::lround(static_cast<float>(sh.head_dim) * node.attr.rope_rotary));
                const int total = L * sh.n_head * (sh.head_dim >> 1);
                hipLaunchKernelGGL(rocm_kernels::rope_neox_kernel, dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                                   L, sh.n_head, sh.head_dim, n_past, nullptr, sh.rope_base, rf_ptr, rope_dim, node.attr.rope_interleaved);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::CACHE_APPEND: {
                const auto& dc = caches_.at(node.weight);
                const int layer = std::max(0, node.layer_idx);
                __half* layer_ptr = dc.layer_ptr(layer);
                const int total = L * dc.spec.feature_dim;
                hipLaunchKernelGGL(rocm_kernels::cache_append_f16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), layer_ptr, L, dc.spec.feature_dim, n_past, nullptr);
                slot_cache_map_[node.out] = {node.weight, layer};
                return true;
            }
            case OpType::CACHE_RING: {
                const auto& dc = caches_.at(node.weight);
                const int layer = std::max(0, node.layer_idx);
                const int ring_len = (sh.ring_len > 0) ? sh.ring_len : dc.spec.length;
                __half* layer_ptr = dc.layer_ptr(layer);
                if (!save_ring_backup_if_needed(node.weight, layer, layer_ptr, ring_len, dc.spec.feature_dim, L, n_past)) return false;
                const int total = L * dc.spec.feature_dim;
                hipLaunchKernelGGL(rocm_kernels::cache_ring_f16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), layer_ptr, L, dc.spec.feature_dim, n_past, nullptr, ring_len);
                slot_cache_map_[node.out] = {node.weight, layer};
                return true;
            }
            case OpType::GQA_ATTENTION: {
                const auto& kref = slot_cache_map_.at(node.in1);
                const auto& vref = slot_cache_map_.at(node.in2);
                const auto& kc   = caches_.at(kref.first);
                const auto& vc   = caches_.at(vref.first);
                const __half* k_ptr  = kc.layer_ptr(kref.second);
                const __half* v_ptr  = vc.layer_ptr(vref.second);
                const __half* prev_k = (sh.ring_len > 0) ? find_ring_backup(kref.first, kref.second, n_past) : nullptr;
                const __half* prev_v = (sh.ring_len > 0) ? find_ring_backup(vref.first, vref.second, n_past) : nullptr;
                hipEvent_t ps = nullptr, pe = nullptr;
                if (rocm_profile_enabled_ && L > 1) {
                    (void)hipEventCreate(&ps); (void)hipEventCreate(&pe);
                    (void)hipEventRecord(ps, stream_);
                }
                // Let wo run cast_f32_to_f16_rowscaled_kernel so attn_out also gets dynamic per-token FP16 scaling!
                launch_gqa_prefill(sh, slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out), nullptr, L, n_past, prev_k, prev_v);
                if (rocm_profile_enabled_ && L > 1 && ps && pe) {
                    (void)hipEventRecord(pe, stream_);
                    (void)hipEventSynchronize(pe);
                    float ms = 0.0f;
                    (void)hipEventElapsedTime(&ms, ps, pe);
                    prof_ms_["pf_gqa_attn"] += ms;
                    prof_cnt_["pf_gqa_attn"] += 1;
                    (void)hipEventDestroy(ps); (void)hipEventDestroy(pe);
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::SWIGLU: {
                const int d = sh.out_dim > 0 ? sh.out_dim : cfg_.get_int("n_ff", 0);
                if (allow_q8_only_act && (d & 31) == 0) {
                    const int total_blocks = L * (d >> 5);
                    hipLaunchKernelGGL(rocm_kernels::fused_swiglu_quant_q8_1_kernel,
                                       dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_qs_, d_act_d_, total_blocks);
                    prefill_q8_slot_ = node.out;
                    prefill_q8_L_    = L;
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                } else if (emit_f16_act && L > 1) {
                    const size_t n = static_cast<size_t>(L) * static_cast<size_t>(d);
                    if (!ensure_act_f16_buf(n, L)) return false;
                    hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255u) / 256u), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), static_cast<int>(n));
                    cur_row_scale_idx_ = 0;
                    hipLaunchKernelGGL(rocm_kernels::cast_f32_to_f16_rowscaled_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.out), d_act_f16_, d_row_scales_[0], L, d);
                    prefill_f16_slot_       = node.out;
                    prefill_f16_L_          = L;
                    prefill_f16_has_scales_ = true;
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                } else {
                    const int n = L * d;
                    hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                }
                return true;
            }
            case OpType::GEGLU: {
                const int d = sh.out_dim > 0 ? sh.out_dim : cfg_.get_int("n_ff", 0);
                if (allow_q8_only_act && (d & 31) == 0) {
                    const int total_blocks = L * (d >> 5);
                    hipLaunchKernelGGL(rocm_kernels::fused_geglu_quant_q8_1_kernel,
                                       dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_qs_, d_act_d_, total_blocks);
                    prefill_q8_slot_ = node.out;
                    prefill_q8_L_    = L;
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                } else if (emit_f16_act && L > 1) {
                    const size_t n = static_cast<size_t>(L) * static_cast<size_t>(d);
                    if (!ensure_act_f16_buf(n, L)) return false;
                    hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255u) / 256u), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), static_cast<int>(n));
                    cur_row_scale_idx_ = 0;
                    hipLaunchKernelGGL(rocm_kernels::cast_f32_to_f16_rowscaled_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.out), d_act_f16_, d_row_scales_[0], L, d);
                    prefill_f16_slot_       = node.out;
                    prefill_f16_L_          = L;
                    prefill_f16_has_scales_ = true;
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                } else {
                    const int n = L * d;
                    hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                }
                return true;
            }
            case OpType::RESIDUAL_ADD: {
                const int d = (sh.out_dim > 0) ? sh.out_dim : cfg_.get_int("n_embd", 0);
                const int n = L * d;
                float* p_out = slot_bufs_.at(node.out);
                float* p_in0 = slot_bufs_.at(node.in0);
                float* p_in1 = slot_bufs_.at(node.in1);
                if (p_out == p_in0) {
                    hipLaunchKernelGGL(rocm_kernels::residual_add_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       p_in0, p_in1, n);
                } else if (p_out == p_in1) {
                    hipLaunchKernelGGL(rocm_kernels::residual_add_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       p_in1, p_in0, n);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       p_in0, p_in1, p_out, n);
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::SLICE_QKV: {
                const std::string& k_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[0] : node.out2;
                const std::string& v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : "";
                const int d = sh.out_dim;
                const int total = L * d;
                hipLaunchKernelGGL(rocm_kernels::slice_qkv_f32_kernel, dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), slot_bufs_.at(k_slot), slot_bufs_.at(v_slot), L, d);
                if (prefill_q8_slot_ == node.out || prefill_q8_slot_ == k_slot || prefill_q8_slot_ == v_slot) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out || prefill_f16_slot_ == k_slot || prefill_f16_slot_ == v_slot) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::BIDIR_ATTENTION: {
                const int nh = std::max(1, sh.n_head);
                if (L > 1 && sh.head_dim > 0 && sh.head_dim <= 256) {
                    const size_t smem_bytes = static_cast<size_t>(2 * 16 * sh.head_dim) * sizeof(float);
                    hipLaunchKernelGGL(rocm_kernels::bidir_attention_f32_tiled_kernel,
                                       dim3((L + 7) / 8, nh), dim3(256), smem_bytes, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                       slot_bufs_.at(node.out), L, nh, sh.head_dim, sh.scale);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::bidir_attention_f32_kernel, dim3(L, nh), dim3(32), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                       slot_bufs_.at(node.out), L, nh, sh.head_dim, sh.scale);
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::SPATIAL_MERGE: {
                const int d = sh.in0_dim;
                const int n_out = std::max(1, L / 4);
                const int total = n_out * 4 * d;
                hipLaunchKernelGGL(rocm_kernels::spatial_merge_2x2_f32_kernel, dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n_out, d);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::LOGIT_SOFTCAP: {
                const int n = L * sh.out_dim;
                const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                hipLaunchKernelGGL(rocm_kernels::logit_softcap_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n, cap);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::EW_MUL: {
                const int n = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::ew_mul_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::EW_ADD: {
                const int n = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::SCALE: {
                const int n = L * sh.out_dim;
                const float* ws = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                hipLaunchKernelGGL(rocm_kernels::scale_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), ws, sh.scale, slot_bufs_.at(node.out), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::SLICE: {
                const int n = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::slice_feat_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.in0_dim, node.attr.slice_offset, sh.out_dim);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::CONV1D: {
                const auto& w = weights_.at(node.weight);
                const float* b = (!node.bias.empty() && weights_.count(node.bias)) ? weights_.at(node.bias).d_f32 : nullptr;
                const int K = (w.dims.size() == 3) ? static_cast<int>(w.dims[1]) : 1;
                const int st = std::max(1, node.attr.stride);
                const int pad = std::max(0, node.attr.padding);
                const int dil = std::max(1, node.attr.dilation);
                const int l_out = std::max(1, (L + 2 * pad - ((K - 1) * dil + 1)) / st + 1);
                hipLaunchKernelGGL(rocm_kernels::conv1d_f32_kernel, dim3((sh.out_dim + 255) / 256, l_out), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), w.d_f32, b, slot_bufs_.at(node.out),
                                   L, sh.in0_dim, K, sh.out_dim, st, pad, dil, std::max(1, node.attr.groups), l_out);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::CROSS_ATTENTION: {
                const int nh  = std::max(1, sh.n_head);
                const int hd  = std::max(1, sh.head_dim);
                const int nkv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, sh.in1_dim / hd);
                hipLaunchKernelGGL(rocm_kernels::cross_attention_f32_kernel, dim3(L, nh), dim3(32), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                   slot_bufs_.at(node.out), L, L, nh, nkv, hd, sh.scale);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::MEAN_POOL: {
                hipLaunchKernelGGL(rocm_kernels::mean_pool_f32_kernel, dim3((sh.out_dim + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.out_dim);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::L2_NORM: {
                const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                hipLaunchKernelGGL(rocm_kernels::l2_norm_f32_kernel, dim3(L), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.out_dim, eps);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::TRANSPOSE: {
                const int tot = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::transpose_2d_f32_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.out_dim);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            case OpType::RELU:
            case OpType::SILU:
            case OpType::SIGMOID:
            case OpType::GELU: {
                const int n_ff = cfg_.get_int("n_ff", 0);
                int dim = n_ff > 0 ? n_ff : cfg_.get_int("n_embd", 0);
                if (dim <= 0) dim = 128;
                auto it = slot_dims_cache_.find(node.out);
                if (it != slot_dims_cache_.end() && it->second > 0) dim = it->second;
                const int n   = L * dim;
                const int blk = (n + 255) / 256;
                if (node.op == OpType::RELU) {
                    hipLaunchKernelGGL(rocm_kernels::relu_kernel, dim3(blk), dim3(256), 0, stream_, slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                } else if (node.op == OpType::SILU) {
                    hipLaunchKernelGGL(rocm_kernels::silu_kernel, dim3(blk), dim3(256), 0, stream_, slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                } else if (node.op == OpType::SIGMOID) {
                    hipLaunchKernelGGL(rocm_kernels::sigmoid_kernel, dim3(blk), dim3(256), 0, stream_, slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                } else {
                    hipLaunchKernelGGL(rocm_kernels::gelu_kernel, dim3(blk), dim3(256), 0, stream_, slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                return true;
            }
            default:
                return false;
        }
    }

    void release_caches() {
        for (auto& kv : caches_) kv.second.free_dev();
        caches_.clear();
        slot_cache_map_.clear();
        for (int s = 0; s < 2; ++s) ring_backups_[s].free_dev();
    }

    void release_model() {
        destroy_decode_graph();
        release_caches();
        for (auto& kv : weights_) kv.second.free_dev();
        weights_.clear();
        for (auto& kv : adam_m_) if (kv.second) (void)hipFree(kv.second);
        for (auto& kv : adam_v_) if (kv.second) (void)hipFree(kv.second);
        adam_m_.clear();
        adam_v_.clear();
        free_phys_bufs();
        slot_dims_cache_.clear();
        slot_alloc_L_          = 0;
        slot_alloc_ir_ops_     = 0;
        slot_alloc_slots_      = 0;
        slot_alloc_phys_elems_ = 0;
        if (d_dequant_buf_) { (void)hipFree(d_dequant_buf_); d_dequant_buf_ = nullptr; max_layer_weight_elems_ = 0; }
        total_weight_bytes_ = 0;
        cached_prefill_tile_ready_ = false;
    }

    void release_all() {
        release_model();
        auto free_pair = [](auto*& dp, void*& hp) {
            if (hp)      { (void)hipHostFree(hp); hp = nullptr; dp = nullptr; }
            else if (dp) { (void)hipFree(dp);     dp = nullptr; }
        };
        if (d_prefill_toks_) { (void)hipFree(d_prefill_toks_); d_prefill_toks_ = nullptr; d_prefill_toks_cap_ = 0; }
        if (d_dec_tok_)      { (void)hipFree(d_dec_tok_);      d_dec_tok_      = nullptr; }
        if (d_dec_pos_)      { (void)hipFree(d_dec_pos_);      d_dec_pos_      = nullptr; }
        if (d_dec_out_tok_)  { (void)hipFree(d_dec_out_tok_);  d_dec_out_tok_  = nullptr; }
        if (d_arg_vals_)     { (void)hipFree(d_arg_vals_);     d_arg_vals_     = nullptr; }
        if (d_arg_idxs_)     { (void)hipFree(d_arg_idxs_);     d_arg_idxs_     = nullptr; }
        free_pair(d_act_qs_,  h_act_qs_);
        free_pair(d_act_d_,   h_act_d_);
        free_pair(d_act_s_,   h_act_s_);
        free_pair(d_act_qs2_, h_act_qs2_);
        free_pair(d_act_d2_,  h_act_d2_);
        q8_act_cap_ = 0;
        free_pair(d_act_f16_, h_act_f16_);
        d_act_f16_elems_ = 0;
        for (int s = 0; s < 2; ++s) {
            free_pair(d_row_scales_[s], h_row_scales_[s]);
        }
        d_row_scales_cap_ = 0;
        for (int s = 0; s < 2; ++s) {
            free_pair(d_w_f16_[s], h_w_f16_[s]);
            d_w_f16_elems_[s] = 0;
        }
        free_pair(d_tmp_f32_, h_tmp_f32_);
        d_tmp_f32_elems_ = 0;
        free_pair(d_tmp_f16_, h_tmp_f16_);
        d_tmp_f16_elems_ = 0;
        free_pair(d_splitk_buf_, h_splitk_buf_);
        d_splitk_buf_elems_ = 0;
        free_pair(d_gemv_splitk_buf_, h_gemv_splitk_buf_);
        d_gemv_splitk_elems_ = 0;
        if (d_history_)      { (void)hipFree(d_history_); d_history_ = nullptr; d_history_cap_ = 0; }
    }

    // Compile-time dispatch_op completeness methods for all 64 LLMOO_OP_LIST entries
    struct DispatchStubCtx {};
#define LLMOO_ROCM_OP_STUB(NAME) void op_##NAME(const OpNode&, DispatchStubCtx&) {}
    LLMOO_OP_LIST(LLMOO_ROCM_OP_STUB)
#undef LLMOO_ROCM_OP_STUB

private:
    hipDeviceProp_t prop_{};
    char            name_buf_[128]   = {};
    int             cu_count_        = 1;
    hipStream_t     stream_          = nullptr;
    hipStream_t     dequant_stream_  = nullptr;
    hipEvent_t      ev_dq_done_[2]   = {nullptr, nullptr};
    hipEvent_t      ev_gemm_done_[2] = {nullptr, nullptr};
    hipblasHandle_t hipblas_         = nullptr;

    ModelConfig cfg_;
    std::unordered_map<std::string, DeviceWeight> weights_;
    std::unordered_map<std::string, float*>       adam_m_;
    std::unordered_map<std::string, float*>       adam_v_;
    int                                           adam_step_ = 0;

    std::unordered_map<std::string, DeviceCache>                 caches_;
    RingBackup                                                   ring_backups_[2];
    std::vector<float*>                                          phys_bufs_;
    std::vector<void*>                                           phys_host_bufs_;
    std::unordered_map<std::string, std::pair<std::string, int>> slot_cache_map_;

    std::unordered_map<std::string, float*> slot_bufs_;
    std::unordered_map<std::string, int>    slot_dims_cache_;
    int                                     slot_alloc_L_          = 0;
    size_t                                  slot_alloc_ir_ops_     = 0;
    size_t                                  slot_alloc_slots_      = 0;
    size_t                                  slot_alloc_phys_elems_ = 0;

    float*      d_dequant_buf_          = nullptr;
    size_t      max_layer_weight_elems_ = 0;
    size_t      total_weight_bytes_     = 0;
    int32_t*    d_prefill_toks_         = nullptr;
    int         d_prefill_toks_cap_     = 0;

    int32_t*    d_dec_tok_              = nullptr;
    int*        d_dec_pos_              = nullptr;
    int32_t*    d_dec_out_tok_          = nullptr;
    int32_t*    h_tok_pinned_           = nullptr;
    float*      d_arg_vals_             = nullptr;
    int32_t*    d_arg_idxs_             = nullptr;

    bool        use_wmma_i8_                = false;
    int         q8_prefill_mode_            = 0; // 0=auto, 1=fp16_wmma, 2=i8_wmma
    int         tile_mb_override_           = 0;
    size_t      cached_prefill_vram_elems_  = 0;
    bool        cached_prefill_tile_ready_  = false;
    bool        enable_two_stream_          = false;
    bool        rocm_profile_enabled_       = false;
    std::unordered_map<std::string, double> prof_ms_;
    std::unordered_map<std::string, int>    prof_cnt_;
    bool        decode_fuse_lmhead_argmax_  = true;
    bool        profiling_enabled_          = false;
    std::string runtime_schedule_json_;
    std::vector<OpTelemetryEntry> step_telemetry_;

    int8_t*     d_act_qs_               = nullptr;
    void*       h_act_qs_               = nullptr;
    float*      d_act_d_                = nullptr;
    void*       h_act_d_                = nullptr;
    float*      d_act_s_                = nullptr;
    void*       h_act_s_                = nullptr;
    int8_t*     d_act_qs2_              = nullptr;
    void*       h_act_qs2_              = nullptr;
    float*      d_act_d2_               = nullptr;
    void*       h_act_d2_               = nullptr;
    size_t      q8_act_cap_             = 0;

    __half*     d_act_f16_              = nullptr;
    void*       h_act_f16_              = nullptr;
    size_t      d_act_f16_elems_        = 0;
    float*      d_row_scales_[2]        = {nullptr, nullptr};
    void*       h_row_scales_[2]        = {nullptr, nullptr};
    size_t      d_row_scales_cap_       = 0;
    int         cur_row_scale_idx_      = 0;
    bool        prefill_f16_has_scales_ = false;
    __half*     d_w_f16_[2]             = {nullptr, nullptr};
    void*       h_w_f16_[2]             = {nullptr, nullptr};
    size_t      d_w_f16_elems_[2]       = {0, 0};
    float*      d_tmp_f32_              = nullptr;
    void*       h_tmp_f32_              = nullptr;
    size_t      d_tmp_f32_elems_        = 0;
    __half*     d_tmp_f16_              = nullptr;
    void*       h_tmp_f16_              = nullptr;
    size_t      d_tmp_f16_elems_        = 0;

    float*      d_splitk_buf_           = nullptr;
    void*       h_splitk_buf_           = nullptr;
    size_t      d_splitk_buf_elems_     = 0;
    float*      d_gemv_splitk_buf_      = nullptr;
    void*       h_gemv_splitk_buf_      = nullptr;
    size_t      d_gemv_splitk_elems_    = 0;

    std::string prefill_q8_slot_;
    int         prefill_q8_L_           = 0;
    std::string prefill_f16_slot_;
    int         prefill_f16_L_          = 0;
    int32_t*    d_history_              = nullptr;
    int         d_history_cap_          = 0;

    hipGraph_t     decode_graph_argmax_      = nullptr;
    hipGraphExec_t decode_graph_exec_argmax_ = nullptr;
    hipGraph_t     decode_graph_logits_      = nullptr;
    hipGraphExec_t decode_graph_exec_logits_ = nullptr;
    size_t         captured_ir_ops_          = 0;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<RocmBackend>();
}

} // namespace llmoo
