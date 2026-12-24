// FILE_PATH: src/backend/rocm/rocm_backend.hip
#include "llmoo/backend/backend.hpp"
#include "../cuda/gguf_loader.hpp"
#include "rocm_kernels.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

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

struct DeviceWeight {
    std::string                 name;
    cuda_detail::GgmlTensorType type    = cuda_detail::GgmlTensorType::F32;
    std::vector<int64_t>        dims;
    int                         in_dim  = 0;
    int                         out_dim = 0;
    size_t                      numel   = 0;

    int8_t*  d_qs      = nullptr;
    __half*  d_scales  = nullptr;
    __half*  d_f16     = nullptr;
    float*   d_f32     = nullptr;
    uint8_t* d_raw     = nullptr;
    size_t   raw_bytes = 0;

    void free_dev() {
        if (d_qs)     { (void)hipFree(d_qs);     d_qs     = nullptr; }
        if (d_scales) { (void)hipFree(d_scales); d_scales = nullptr; }
        if (d_f16)    { (void)hipFree(d_f16);    d_f16    = nullptr; }
        if (d_f32)    { (void)hipFree(d_f32);    d_f32    = nullptr; }
        if (d_raw)    { (void)hipFree(d_raw);    d_raw    = nullptr; raw_bytes = 0; }
    }
};

struct DeviceCache {
    ResolvedCacheSpec spec;
    __half*           d_f16 = nullptr;
    size_t            bytes = 0;

    void free_dev() {
        if (d_f16) { (void)hipFree(d_f16); d_f16 = nullptr; }
        bytes = 0;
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
            use_wmma_i8_ = (std::strstr(prop_.gcnArchName, "gfx11") != nullptr ||
                            std::strstr(prop_.gcnArchName, "gfx12") != nullptr) &&
                           (std::getenv("LLMOO_ROCM_NO_WMMA") == nullptr);
        } else {
            std::snprintf(name_buf_, sizeof(name_buf_), "ROCm");
        }
        (void)hipStreamCreate(&stream_);
        (void)hipblasCreate(&hipblas_);
        (void)hipblasSetStream(hipblas_, stream_);
        (void)hipHostMalloc(&h_tok_pinned_, sizeof(int32_t));
    }

    ~RocmBackend() override {
        release_all();
        if (h_tok_pinned_) (void)hipHostFree(h_tok_pinned_);
        if (hipblas_)      (void)hipblasDestroy(hipblas_);
        if (stream_)       (void)hipStreamDestroy(stream_);
    }

    const char* name() const override { return name_buf_; }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name   = name_buf_;
        hw.compute_units = prop_.multiProcessorCount;
        hw.vram_bytes    = prop_.totalGlobalMem;
        if (prop_.memoryClockRate > 0 && prop_.memoryBusWidth > 0) {
            // Note: GDDR6 effective transfer rate is 2x memoryClockRate (DDR) on Linux ROCm sysfs,
            // though some ROCm 7.x drivers report base/idle clock or 0.
            hw.peak_bw_gbps = 2.0 * static_cast<double>(prop_.memoryClockRate) * 1e3 *
                              (static_cast<double>(prop_.memoryBusWidth) / 8.0) / 1e9;
            hw.sustained_bw_gbps = hw.peak_bw_gbps * 0.85;
        }
        const bool is_7900xtx = (std::strstr(prop_.name, "7900 XTX") != nullptr) ||
                                (std::strstr(prop_.gcnArchName, "gfx1100") != nullptr &&
                                 prop_.totalGlobalMem >= (23ULL << 30));
        if (is_7900xtx) {
            // AMD Radeon RX 7900 XTX: 384-bit GDDR6 @ 20 Gbps = 960 GB/s peak, ~816 GB/s sustained;
            // 96 CUs RDNA3 FP16 WMMA = 122.8 TFLOP/s dense (245.6 TOP/s INT8 WMMA)
            if (hw.peak_bw_gbps < 900.0) {
                hw.peak_bw_gbps      = 960.0;
                hw.sustained_bw_gbps = 816.0;
            }
            hw.peak_compute_tflops = 122.8;
        } else {
            const double ghz = (prop_.clockRate > 0) ? (static_cast<double>(prop_.clockRate) / 1e6) : 2.0;
            const double ops_per_cu_clk = use_wmma_i8_ ? 512.0 : 256.0;
            hw.peak_compute_tflops = static_cast<double>(std::max(1, prop_.multiProcessorCount)) * ops_per_cu_clk * ghz / 1e3;
        }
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
        caps.allow_mixed_quant_fusion = false;
        caps.fast_quant_mask          = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) |
                                        dtype_bit(DType::Q4_K) | dtype_bit(DType::Q6_K) |
                                        dtype_bit(DType::F16)  | dtype_bit(DType::F32);
        return caps;
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        release_model();
        cfg_      = parsed.cfg;
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;
        out_weight_shapes.clear();

        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;
        max_layer_weight_elems_ = 0;

        for (const auto& raw_t : parsed.tensors) {
            const size_t nbytes = raw_t.bytes.size();
            DeviceWeight dw;
            dw.name    = raw_t.name;
            dw.dims    = raw_t.dims;
            dw.in_dim  = raw_t.dims.empty() ? 0 : static_cast<int>(raw_t.dims[0]);
            dw.out_dim = (raw_t.dims.size() >= 2) ? static_cast<int>(raw_t.dims[1]) : dw.in_dim;
            int64_t nel = raw_t.dims.empty() ? 0 : 1;
            for (int64_t d : raw_t.dims) nel *= d;
            dw.numel = static_cast<size_t>(std::max<int64_t>(0, nel));

            if (raw_t.dtype == DType::Q8_0 && !raw_t.mlx_affine.enabled) {
                dw.type = cuda_detail::GgmlTensorType::Q8_0;
                const size_t n_blocks = dw.numel / 32;
                cuda_detail::repack_q8_0_to_soa(raw_t.bytes.data(), n_blocks, soa_qs, soa_d);
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_qs, soa_qs.size() * sizeof(int8_t)));
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_scales, soa_d.size() * sizeof(uint16_t)));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_qs, soa_qs.data(), soa_qs.size() * sizeof(int8_t), hipMemcpyHostToDevice));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_scales, soa_d.data(), soa_d.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            } else if (!raw_t.mlx_affine.enabled &&
                       (raw_t.dtype == DType::Q4_0 || raw_t.dtype == DType::Q4_K || raw_t.dtype == DType::Q6_K)) {
                dw.type = (raw_t.dtype == DType::Q4_0) ? cuda_detail::GgmlTensorType::Q4_0
                        : (raw_t.dtype == DType::Q4_K ? cuda_detail::GgmlTensorType::Q4_K : cuda_detail::GgmlTensorType::Q6_K);
                dw.raw_bytes = nbytes;
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_raw, nbytes));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_raw, raw_t.bytes.data(), nbytes, hipMemcpyHostToDevice));
            } else if (raw_t.dtype == DType::F16 && raw_t.dims.size() >= 2) {
                dw.type = cuda_detail::GgmlTensorType::F16;
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_f16, nbytes));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_f16, raw_t.bytes.data(), nbytes, hipMemcpyHostToDevice));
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
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_f16, dw.numel * sizeof(__half)));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_f16, tmp_f16.data(), dw.numel * sizeof(__half), hipMemcpyHostToDevice));
            } else if ((dtype_is_quantized(raw_t.dtype) || raw_t.mlx_affine.enabled) && raw_t.dims.size() >= 2) {
                // Q4_1 / Q5_0 / Q5_1 / Q2_K / Q3_K / Q5_K / IQ4_NL / IQ4_XS / MLX affine -> FP16 WMMA path
                std::vector<float> tmp_f32;
                if (!io::decode_tensor_f32(raw_t, tmp_f32)) return false;
                std::vector<__half> tmp_f16(tmp_f32.size());
                for (size_t i = 0; i < tmp_f32.size(); ++i) tmp_f16[i] = __float2half(tmp_f32[i]);
                dw.type = cuda_detail::GgmlTensorType::F16;
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_f16, tmp_f16.size() * sizeof(__half)));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_f16, tmp_f16.data(), tmp_f16.size() * sizeof(__half), hipMemcpyHostToDevice));
            } else {
                std::vector<float> tmp_f32;
                if (!io::decode_tensor_f32(raw_t, tmp_f32)) return false;
                dw.type = cuda_detail::GgmlTensorType::F32;
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_f32, tmp_f32.size() * sizeof(float)));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_f32, tmp_f32.data(), tmp_f32.size() * sizeof(float), hipMemcpyHostToDevice));
            }

            const DType w_dt = cuda_detail::ggml_tensor_type_to_dtype(dw.type);
            const size_t stored_bytes = (dw.type == cuda_detail::GgmlTensorType::F16) ? (dw.numel * sizeof(__half))
                                      : (dw.type == cuda_detail::GgmlTensorType::F32) ? (dw.numel * sizeof(float))
                                      : nbytes;
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, w_dt, stored_bytes};
            total_weight_bytes_          += stored_bytes;
            weights_[raw_t.name]          = std::move(dw);
        }
        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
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

        cuda_detail::populate_model_config(gf, cfg_, pad_up(std::max(32, max_ctx), 32));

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

        FILE* fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;

        out_weight_shapes.clear();
        std::vector<uint8_t>  raw;
        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;
        max_layer_weight_elems_ = 0;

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

            if (ti.type == cuda_detail::GgmlTensorType::Q8_0) {
                const size_t n_blocks = dw.numel / 32;
                cuda_detail::repack_q8_0_to_soa(raw.data(), n_blocks, soa_qs, soa_d);
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_qs, soa_qs.size() * sizeof(int8_t)));
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_scales, soa_d.size() * sizeof(uint16_t)));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_qs, soa_qs.data(), soa_qs.size() * sizeof(int8_t), hipMemcpyHostToDevice));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_scales, soa_d.data(), soa_d.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            } else if (ti.type == cuda_detail::GgmlTensorType::Q4_0 ||
                       ti.type == cuda_detail::GgmlTensorType::Q4_K ||
                       ti.type == cuda_detail::GgmlTensorType::Q6_K) {
                dw.raw_bytes = nbytes;
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_raw, nbytes));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_raw, raw.data(), nbytes, hipMemcpyHostToDevice));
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
                    LLMOO_HIP_CHECK(hipMalloc(&dw.d_f32, dw.numel * sizeof(float)));
                    LLMOO_HIP_CHECK(hipMemcpy(dw.d_f32, tmp_f32.data(), dw.numel * sizeof(float), hipMemcpyHostToDevice));
                } else {
                    LLMOO_HIP_CHECK(hipMalloc(&dw.d_f16, nbytes));
                    LLMOO_HIP_CHECK(hipMemcpy(dw.d_f16, raw.data(), nbytes, hipMemcpyHostToDevice));
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::F32) {
                LLMOO_HIP_CHECK(hipMalloc(&dw.d_f32, nbytes));
                LLMOO_HIP_CHECK(hipMemcpy(dw.d_f32, raw.data(), nbytes, hipMemcpyHostToDevice));
            } else if (ti.type == cuda_detail::GgmlTensorType::BF16) {
                const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(raw.data());
                if (ti.dims.size() <= 1) {
                    std::vector<float> tmp_f32(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                        std::memcpy(&tmp_f32[i], &bits, sizeof(float));
                    }
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    LLMOO_HIP_CHECK(hipMalloc(&dw.d_f32, dw.numel * sizeof(float)));
                    LLMOO_HIP_CHECK(hipMemcpy(dw.d_f32, tmp_f32.data(), dw.numel * sizeof(float), hipMemcpyHostToDevice));
                } else {
                    std::vector<__half> tmp_f16(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                        float fv = 0.0f;
                        std::memcpy(&fv, &bits, sizeof(float));
                        tmp_f16[i] = __float2half(fv);
                    }
                    dw.type = cuda_detail::GgmlTensorType::F16;
                    LLMOO_HIP_CHECK(hipMalloc(&dw.d_f16, dw.numel * sizeof(__half)));
                    LLMOO_HIP_CHECK(hipMemcpy(dw.d_f16, tmp_f16.data(), dw.numel * sizeof(__half), hipMemcpyHostToDevice));
                }
            } else {
                // Q4_1 / Q5_0 / Q5_1 / Q2_K / Q3_K / Q5_K / IQ4_NL / IQ4_XS -> unified decoder + F16 (2D) / F32 (1D)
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
                    LLMOO_HIP_CHECK(hipMalloc(&dw.d_f32, tmp_f32.size() * sizeof(float)));
                    LLMOO_HIP_CHECK(hipMemcpy(dw.d_f32, tmp_f32.data(), tmp_f32.size() * sizeof(float), hipMemcpyHostToDevice));
                } else {
                    std::vector<__half> tmp_f16(tmp_f32.size());
                    for (size_t i = 0; i < tmp_f32.size(); ++i) tmp_f16[i] = __float2half(tmp_f32[i]);
                    dw.type = cuda_detail::GgmlTensorType::F16;
                    LLMOO_HIP_CHECK(hipMalloc(&dw.d_f16, tmp_f16.size() * sizeof(__half)));
                    LLMOO_HIP_CHECK(hipMemcpy(dw.d_f16, tmp_f16.data(), tmp_f16.size() * sizeof(__half), hipMemcpyHostToDevice));
                }
            }

            if (ti.name != "token_embd.weight" &&
                ti.name != "output.weight" &&
                ti.name != "per_layer_token_embd.weight" &&
                ti.dims.size() == 2) {
                max_layer_weight_elems_ = std::max(max_layer_weight_elems_, dw.numel);
            }

            const DType w_dt = cuda_detail::ggml_tensor_type_to_dtype(dw.type);
            const size_t stored_bytes = (dw.type == cuda_detail::GgmlTensorType::F16) ? (dw.numel * sizeof(__half))
                                      : (dw.type == cuda_detail::GgmlTensorType::F32) ? (dw.numel * sizeof(float))
                                      : nbytes;
            out_weight_shapes[ti.name] = TensorShape{ti.dims, w_dt, stored_bytes};
            total_weight_bytes_       += stored_bytes;
            weights_[ti.name]          = std::move(dw);
        }
        std::fclose(fp);

        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
        }
        // Defer d_dequant_buf_ allocation lazily until an unquantized fallback SGEMM actually needs it
        // (saves ~462 MB VRAM on 27B models so 21GB Gemma-3-27B fits cleanly inside 24GB RX 7900 XTX!)
        max_layer_weight_elems_ = 0;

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

        for (const auto& spec : compiled.caches) {
            DeviceCache dc;
            dc.spec  = spec;
            dc.bytes = spec.total_elems * sizeof(__half);
            LLMOO_HIP_CHECK(hipMalloc(&dc.d_f16, dc.bytes));
            LLMOO_HIP_CHECK(hipMemset(dc.d_f16, 0, dc.bytes));
            caches_[spec.name] = dc;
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
            if (d_splitk_buf_) (void)hipFree(d_splitk_buf_);
            LLMOO_HIP_CHECK(hipMalloc(&d_splitk_buf_, splitk_need * sizeof(float)));
            d_splitk_buf_elems_ = splitk_need;
        }
        return true;
    }

    void reset_caches() override {
        for (auto& kv : caches_) {
            if (kv.second.d_f16 && kv.second.bytes > 0) {
                (void)hipMemsetAsync(kv.second.d_f16, 0, kv.second.bytes, stream_);
            }
        }
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        const int L = static_cast<int>(tokens.size());
        if (!ensure_slot_buffers(compiled, L)) return false;

        if (L == 1) {
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_tok_, tokens.data(), sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), hipMemcpyHostToDevice, stream_));
            if (!run_decode_graph_or_eager(compiled, /*run_argmax=*/false)) return false;
        } else {
            if (!ensure_prefill_tokens(L)) return false;
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data(), L * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            if (!run_prefill_plan(compiled, L, n_past, /*run_argmax=*/false)) return false;
        }

        int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            n_vocab = it->second;
        }
        out_logits.resize(static_cast<size_t>(n_vocab));
        LLMOO_HIP_CHECK(hipMemcpyAsync(out_logits.data(), slot_bufs_.at("logits"),
                                       static_cast<size_t>(n_vocab) * sizeof(float),
                                       hipMemcpyDeviceToHost, stream_));
        LLMOO_HIP_CHECK(hipStreamSynchronize(stream_));
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        const int L = static_cast<int>(tokens.size());
        if (!ensure_slot_buffers(compiled, L)) return false;

        if (L == 1) {
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_tok_, tokens.data(), sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), hipMemcpyHostToDevice, stream_));
            if (!run_decode_graph_or_eager(compiled, /*run_argmax=*/true)) return false;
        } else {
            if (!ensure_prefill_tokens(L)) return false;
            LLMOO_HIP_CHECK(hipMemcpyAsync(d_prefill_toks_, tokens.data(), L * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            if (!run_prefill_plan(compiled, L, n_past, /*run_argmax=*/true)) return false;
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
        if (out_dim <= 256) return 1;
        if (out_dim <= 2048) return 2;
        return 4;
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

    bool ensure_prefill_tokens(int L) {
        if (d_prefill_toks_cap_ >= L) return true;
        if (d_prefill_toks_) (void)hipFree(d_prefill_toks_);
        LLMOO_HIP_CHECK(hipMalloc(&d_prefill_toks_, static_cast<size_t>(L) * sizeof(int32_t)));
        d_prefill_toks_cap_ = L;
        return true;
    }

    bool ensure_slot_buffers(const CompiledIR& compiled, int L) {
        if (slot_alloc_L_ >= L && !slot_bufs_.empty() &&
            slot_alloc_ir_ops_ == compiled.ir.ops.size() &&
            slot_alloc_slots_ == compiled.slot_feature_dims.size() &&
            slot_alloc_phys_elems_ == compiled.total_phys_buf_elems_per_tok) {
            return true;
        }
        if (slot_alloc_L_ > 0) destroy_decode_graph();

        for (float* p : phys_bufs_) if (p) (void)hipFree(p);
        phys_bufs_.clear();
        slot_bufs_.clear();

        int max_dim = std::max(cfg_.get_int("n_embd", 0), cfg_.get_int("n_ff", 0));
        slot_dims_cache_ = compiled.slot_feature_dims;
        if (!compiled.phys_buf_dims.empty() && !compiled.slot_to_phys_buf.empty()) {
            const int logits_phys = compiled.slot_to_phys_buf.count("logits")
                                        ? compiled.slot_to_phys_buf.at("logits")
                                        : -1;
            phys_bufs_.resize(compiled.phys_buf_dims.size(), nullptr);
            for (size_t b = 0; b < compiled.phys_buf_dims.size(); ++b) {
                const int dim  = compiled.phys_buf_dims[b];
                if (static_cast<int>(b) != logits_phys) max_dim = std::max(max_dim, dim);
                const int rows = (static_cast<int>(b) == logits_phys && compiled.prefill_last_token_slice_op >= 0) ? 1 : L;
                LLMOO_HIP_CHECK(hipMalloc(&phys_bufs_[b], static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float)));
            }
            for (const auto& kv : compiled.slot_to_phys_buf) {
                slot_bufs_[kv.first] = phys_bufs_[static_cast<size_t>(kv.second)];
            }

            // Share a small per-step scratch pool across all layers for fused-internal temporaries
            // omitted from slot_to_phys_buf (gate/up in FusedGateUp*, rope_out, lin_out).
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
                LLMOO_HIP_CHECK(hipMalloc(&step_scratch_ptrs[i],
                                          static_cast<size_t>(L) * static_cast<size_t>(step_scratch_dims[i]) * sizeof(float)));
                phys_bufs_.push_back(step_scratch_ptrs[i]);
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
                float* dead_ptr = nullptr;
                LLMOO_HIP_CHECK(hipMalloc(&dead_ptr, static_cast<size_t>(L) * static_cast<size_t>(dead_max_dim) * sizeof(float)));
                phys_bufs_.push_back(dead_ptr);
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
                float* ptr     = nullptr;
                LLMOO_HIP_CHECK(hipMalloc(&ptr, static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float)));
                phys_bufs_.push_back(ptr);
                slot_bufs_[kv.first] = ptr;
            }
        }

        const size_t q8_need = static_cast<size_t>(L) * static_cast<size_t>(pad_up(max_dim, 32));
        const size_t q8_dec  = static_cast<size_t>(pad_up(max_dim, 32));
        if (q8_need > static_cast<size_t>(q8_act_cap_)) {
            if (d_act_qs_)  (void)hipFree(d_act_qs_);
            if (d_act_d_)   (void)hipFree(d_act_d_);
            if (d_act_s_)   (void)hipFree(d_act_s_);
            if (d_act_qs2_) (void)hipFree(d_act_qs2_);
            if (d_act_d2_)  (void)hipFree(d_act_d2_);
            LLMOO_HIP_CHECK(hipMalloc(&d_act_qs_,  q8_need * sizeof(int8_t)));
            LLMOO_HIP_CHECK(hipMalloc(&d_act_d_,   (q8_need / 32) * sizeof(float)));
            LLMOO_HIP_CHECK(hipMalloc(&d_act_s_,   (q8_need / 32) * sizeof(float)));
            LLMOO_HIP_CHECK(hipMalloc(&d_act_qs2_, q8_dec * sizeof(int8_t)));
            LLMOO_HIP_CHECK(hipMalloc(&d_act_d2_,  (q8_dec / 32) * sizeof(float)));
            q8_act_cap_ = static_cast<int>(q8_need);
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

    bool run_decode_graph_or_eager(const CompiledIR& compiled, bool run_argmax) {
        if (ensure_decode_graph(compiled, run_argmax)) {
            hipGraphExec_t exec = run_argmax ? decode_graph_exec_argmax_ : decode_graph_exec_logits_;
            LLMOO_HIP_CHECK(hipGraphLaunch(exec, stream_));
            return true;
        }
        return emit_decode_plan(compiled, run_argmax);
    }

    bool emit_decode_plan(const CompiledIR& compiled, bool with_argmax) {
        const auto& ops = compiled.ir.ops;
        std::string q8_ready_slot;
        bool        q8_has_sum_ = false;
        int8_t*     cur_qs = d_act_qs_;
        float*      cur_d  = d_act_d_;

        auto ensure_q8_act = [&](const std::string& slot, int dim, bool need_sum = false) {
            if (q8_ready_slot == slot && (!need_sum || q8_has_sum_)) return;
            const int n_blocks = dim >> 5;
            cur_qs = d_act_qs_;
            cur_d  = d_act_d_;
            hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                               dim3((n_blocks + 3) / 4), dim3(128), 0, stream_,
                               slot_bufs_.at(slot), cur_qs, cur_d, n_blocks, d_act_s_);
            q8_ready_slot = slot;
            q8_has_sum_   = true;
        };

        auto launch_gemv = [&](const OpNode& node, const float* residual = nullptr, const std::string* out_slot_override = nullptr) -> bool {
            const DeviceWeight* w = find_weight(node.weight);
            if (!w) return false;
            const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
            const std::string& out_slot = out_slot_override ? *out_slot_override : node.out;
            float* out_ptr = slot_bufs_.at(out_slot);
            const int warps = gemv_warps_per_block(w->out_dim);
            const int grid  = (w->out_dim + warps - 1) / warps;

            if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/false);
                if (w->out_dim >= 1024) {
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
            } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/true);
                const int grid2 = (w->out_dim + warps * 2 - 1) / (warps * 2);
                hipLaunchKernelGGL(rocm_kernels::gemv_q4_k_q8_1_kernel,
                                   dim3(grid2), dim3(warps * 32), 0, stream_,
                                   w->d_raw, b_ptr, residual, cur_qs, cur_d, d_act_s_, out_ptr, w->out_dim, w->in_dim);
            } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
                ensure_q8_act(node.in0, w->in_dim, /*need_sum=*/false);
                hipLaunchKernelGGL(rocm_kernels::gemv_q6_k_q8_1_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_raw, b_ptr, residual, cur_qs, cur_d, out_ptr, w->out_dim, w->in_dim);
            } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                hipLaunchKernelGGL(rocm_kernels::gemv_f16_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_f16, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim);
                if (residual) {
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((w->out_dim + 255) / 256), dim3(256), 0, stream_,
                                       out_ptr, residual, out_ptr, w->out_dim);
                }
            } else {
                hipLaunchKernelGGL(rocm_kernels::gemv_f32_kernel,
                                   dim3(grid), dim3(warps * 32), 0, stream_,
                                   w->d_f32, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim);
                if (residual) {
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((w->out_dim + 255) / 256), dim3(256), 0, stream_,
                                       out_ptr, residual, out_ptr, w->out_dim);
                }
            }
            if (q8_ready_slot == out_slot) { q8_ready_slot.clear(); q8_has_sum_ = false; }
            return true;
        };

        const int cfg_hd   = cfg_.get_int("head_dim", 0);
        const int head_dim = (cfg_hd > 0) ? cfg_hd : (cfg_.get_int("n_embd", 0) / std::max(1, cfg_.get_int("n_head", 1)));

        for (size_t si = 0; si < compiled.exec_plan.size(); ++si) {
            const auto& step = compiled.exec_plan[si];
            // 识别并三合一融合: ROPE_NEOX(Q) + FusedRopeCache(K) + CACHE_APPEND(V) -> 1 次内核启动
            if (si + 2 < compiled.exec_plan.size() &&
                step.kind == FusedStepKind::SingleOp &&
                ops[static_cast<size_t>(step.op_begin)].op == OpType::ROPE_NEOX &&
                compiled.exec_plan[si + 1].kind == FusedStepKind::FusedRopeCache &&
                compiled.exec_plan[si + 2].kind == FusedStepKind::SingleOp &&
                ops[static_cast<size_t>(compiled.exec_plan[si + 2].op_begin)].op == OpType::CACHE_APPEND) {
                const auto& nq_rope = ops[static_cast<size_t>(step.op_begin)];
                const auto& sq_rope = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& nk_rope = ops[static_cast<size_t>(compiled.exec_plan[si + 1].op_begin)];
                const auto& nk_c    = ops[static_cast<size_t>(compiled.exec_plan[si + 1].op_begin + 1)];
                const auto& nv_c    = ops[static_cast<size_t>(compiled.exec_plan[si + 2].op_begin)];
                const auto& sk_rope = compiled.op_shapes[static_cast<size_t>(compiled.exec_plan[si + 1].op_begin)];
                if (nq_rope.in0 == nq_rope.out &&
                    nk_c.op == OpType::CACHE_APPEND &&
                    !nq_rope.attr.rope_interleaved &&
                    !nk_rope.attr.rope_interleaved &&
                    nq_rope.attr.rope_rotary >= 0.999f &&
                    nk_rope.attr.rope_rotary >= 0.999f &&
                    nk_c.layer_idx == nv_c.layer_idx &&
                    sq_rope.head_dim == sk_rope.head_dim &&
                    nq_rope.weight == nk_rope.weight) {
                    const auto& kc = caches_.at(nk_c.weight);
                    const auto& vc = caches_.at(nv_c.weight);
                    const int layer = std::max(0, nk_c.layer_idx);
                    __half* k_ptr = kc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(kc.spec.length) * static_cast<size_t>(kc.spec.feature_dim);
                    __half* v_ptr = vc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(vc.spec.length) * static_cast<size_t>(vc.spec.feature_dim);
                    const int cur_hd = (sq_rope.head_dim > 0) ? sq_rope.head_dim : head_dim;
                    const int cur_nh = sq_rope.n_head;
                    const int cur_kv = (sk_rope.n_head > 0) ? sk_rope.n_head : sk_rope.n_head_kv;
                    const float rbase = (sq_rope.rope_base > 0.0f) ? sq_rope.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                    const float* rf_ptr = (!nq_rope.weight.empty() && find_weight(nq_rope.weight)) ? find_weight(nq_rope.weight)->d_f32 : nullptr;
                    const int max_pairs = std::max(cur_nh, cur_kv) * (cur_hd >> 1);
                    hipLaunchKernelGGL(rocm_kernels::fused_qkv_rope_cache_f16_kernel,
                                       dim3((max_pairs + 127) / 128), dim3(128), 0, stream_,
                                       slot_bufs_.at(nq_rope.in0), slot_bufs_.at(nk_rope.in0), slot_bufs_.at(nv_c.in0),
                                       k_ptr, v_ptr, 1, cur_nh, cur_kv, cur_hd, 0, d_dec_pos_, rbase, rf_ptr);
                    slot_cache_map_[nk_c.out] = {nk_c.weight, layer};
                    slot_cache_map_[nv_c.out] = {nv_c.weight, layer};
                    if (q8_ready_slot == nq_rope.out) q8_ready_slot.clear();
                    si += 2;
                    continue;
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
                    wq->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wk->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wv->type == cuda_detail::GgmlTensorType::Q8_0) {
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    ensure_q8_act(nq.in0, wq->in_dim);
                    const int total_rows = wq->out_dim + wk->out_dim + wv->out_dim;
                    const int warps      = gemv_warps_per_block(total_rows);
                    const int grid       = (total_rows + warps - 1) / warps;
                    hipLaunchKernelGGL(rocm_kernels::fused_qkv_q8_0_q8_1_blk32_kernel,
                                       dim3(grid), dim3(warps * 32), 0, stream_,
                                       wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                       wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                       wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                       cur_qs, cur_d,
                                       slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                       wq->in_dim);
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

            if (step.kind == FusedStepKind::FusedGateUpSwiGLU) {
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (wg && wu &&
                    wg->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wu->type == cuda_detail::GgmlTensorType::Q8_0) {
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    ensure_q8_act(ng.in0, wg->in_dim, /*need_sum=*/false);
                    bool next_consumes_q8_no_sum = false;
                    if (si + 1 < compiled.exec_plan.size()) {
                        const auto& nstep = compiled.exec_plan[si + 1];
                        if ((nstep.kind == FusedStepKind::SingleOp || nstep.kind == FusedStepKind::FusedLinearResidual) &&
                            ops[static_cast<size_t>(nstep.op_begin)].op == OpType::LINEAR &&
                            ops[static_cast<size_t>(nstep.op_begin)].in0 == ns.out) {
                            const DeviceWeight* nw = find_weight(ops[static_cast<size_t>(nstep.op_begin)].weight);
                            if (nw && (nw->type == cuda_detail::GgmlTensorType::Q8_0 || nw->type == cuda_detail::GgmlTensorType::Q6_K)) {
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
                                           cur_qs, cur_d,
                                           dst_qs, dst_d, wg->out_dim, wg->in_dim);
                        cur_qs = dst_qs;
                        cur_d  = dst_d;
                        q8_ready_slot = ns.out;
                        q8_has_sum_   = false;
                    } else {
                        const int warps = gemv_warps_per_block(wg->out_dim);
                        const int grid  = (wg->out_dim + warps - 1) / warps;
                        hipLaunchKernelGGL(rocm_kernels::fused_gate_up_swiglu_q8_0_q8_1_blk32_kernel,
                                           dim3(grid), dim3(warps * 32), 0, stream_,
                                           wg->d_qs, wg->d_scales, bg,
                                           wu->d_qs, wu->d_scales, bu,
                                           cur_qs, cur_d,
                                           slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                        if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    }
                    continue;
                }
                if (!launch_gemv(ng) || !launch_gemv(nu)) return false;
                const int n = compiled.slot_feature_dims.at(ns.out);
                hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                continue;
            }

            if (step.kind == FusedStepKind::FusedGateUpGeGLU) {
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (wg && wu &&
                    wg->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wu->type == cuda_detail::GgmlTensorType::Q8_0) {
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    ensure_q8_act(ng.in0, wg->in_dim, /*need_sum=*/false);
                    const int warps = gemv_warps_per_block(wg->out_dim);
                    const int grid  = (wg->out_dim + warps - 1) / warps;
                    hipLaunchKernelGGL(rocm_kernels::fused_gate_up_geglu_q8_0_q8_1_blk32_kernel,
                                       dim3(grid), dim3(warps * 32), 0, stream_,
                                       wg->d_qs, wg->d_scales, bg,
                                       wu->d_qs, wu->d_scales, bu,
                                       cur_qs, cur_d,
                                       slot_bufs_.at(ns.out), wg->out_dim, wg->in_dim);
                    if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    continue;
                }
                if (!launch_gemv(ng) || !launch_gemv(nu)) return false;
                const int n = compiled.op_shapes[static_cast<size_t>(step.op_begin + 2)].out_dim;
                hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                if (q8_ready_slot == ns.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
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
                        hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel,
                                           dim3(1), dim3(256), 0, stream_,
                                           p_out, nullptr, wn->d_f32,
                                           slot_bufs_.at(nn.out), cur_qs, cur_d, 1, D, eps, d_act_s_, nn.attr.add_one_weight);
                        q8_ready_slot = nn.out;
                        q8_has_sum_   = true;
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel,
                                           dim3(1), dim3(256), 0, stream_,
                                           p_out, wn->d_f32, slot_bufs_.at(nn.out), 1, D, eps, nn.attr.add_one_weight);
                        q8_ready_slot.clear();
                        q8_has_sum_ = false;
                    }
                } else if ((D & 31) == 0) {
                    cur_qs = d_act_qs_;
                    cur_d  = d_act_d_;
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel,
                                       dim3(1), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), cur_qs, cur_d, 1, D, eps, d_act_s_, nn.attr.add_one_weight);
                    q8_ready_slot = nn.out;
                    q8_has_sum_   = true;
                } else {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_f32_kernel,
                                       dim3(1), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), 1, D, eps, nn.attr.add_one_weight);
                    q8_ready_slot.clear();
                    q8_has_sum_ = false;
                }
                continue;
            }

            if (step.kind == FusedStepKind::FusedRopeCache) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nc = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sr = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& dc = caches_.at(nc.weight);
                const int layer = std::max(0, nc.layer_idx);
                __half* layer_ptr = dc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(dc.spec.length) * static_cast<size_t>(dc.spec.feature_dim);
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
                    q8_has_sum_ = false;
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
                        q8_has_sum_ = false;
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
                        q8_has_sum_ = false;
                    } else if ((D & 31) == 0) {
                        cur_qs = d_act_qs_;
                        cur_d  = d_act_d_;
                        hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel, dim3(1), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), nullptr, w->d_f32,
                                           slot_bufs_.at(node.out), cur_qs, cur_d, 1, D, eps, d_act_s_, node.attr.add_one_weight);
                        q8_ready_slot = node.out;
                        q8_has_sum_   = true;
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(1), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), 1, D, eps, node.attr.add_one_weight);
                        q8_ready_slot.clear();
                        q8_has_sum_ = false;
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
                    q8_has_sum_ = false;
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
                    if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    break;
                }
                case OpType::CACHE_APPEND: {
                    const auto& dc = caches_.at(node.weight);
                    const int layer = std::max(0, node.layer_idx);
                    __half* layer_ptr = dc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(dc.spec.length) * static_cast<size_t>(dc.spec.feature_dim);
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
                    __half* layer_ptr = dc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(dc.spec.length) * static_cast<size_t>(dc.spec.feature_dim);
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
                    const __half* k_ptr = kc.d_f16 + static_cast<size_t>(kref.second) * static_cast<size_t>(kc.spec.length) * static_cast<size_t>(kc.spec.feature_dim);
                    const __half* v_ptr = vc.d_f16 + static_cast<size_t>(vref.second) * static_cast<size_t>(vc.spec.length) * static_cast<size_t>(vc.spec.feature_dim);
                    const int cu_cnt  = std::max(1, prop_.multiProcessorCount);
                    const int split_k = (sh.head_dim <= 256 && d_splitk_buf_ && sh.n_head < cu_cnt * 2)
                                            ? std::min(8, std::max(1, (cu_cnt * 2) / std::max(1, sh.n_head)))
                                            : 1;
                    if (split_k >= 2) {
                        const size_t ml_cnt = static_cast<size_t>(sh.n_head) * static_cast<size_t>(split_k);
                        float* p_m   = d_splitk_buf_;
                        float* p_l   = p_m + ml_cnt;
                        float* p_acc = p_l + ml_cnt;
                        hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_part_f16_kernel,
                                           dim3(sh.n_head, split_k), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                           sh.n_head, sh.n_head_kv, sh.head_dim, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                        hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_splitk_reduce_kernel,
                                           dim3(sh.n_head), dim3(sh.head_dim), 0, stream_,
                                           p_m, p_l, p_acc, slot_bufs_.at(node.out), sh.n_head, sh.head_dim, split_k);
                    } else {
                        hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_f16_kernel, dim3(sh.n_head), dim3(256), 0, stream_,
                                           slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                           sh.n_head, sh.n_head_kv, sh.head_dim, 0, d_dec_pos_, sh.scale, sh.ring_len);
                    }
                    if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    break;
                }
                case OpType::SLICE_QKV: {
                    const std::string& k_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[0] : node.out2;
                    const std::string& v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : "";
                    const int d = sh.out_dim;
                    hipLaunchKernelGGL(rocm_kernels::slice_qkv_f32_kernel, dim3((d + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), slot_bufs_.at(k_slot), slot_bufs_.at(v_slot), 1, d);
                    q8_ready_slot.clear();
                    q8_has_sum_ = false;
                    break;
                }
                case OpType::BIDIR_ATTENTION: {
                    hipLaunchKernelGGL(rocm_kernels::bidir_attention_f32_kernel, dim3(1, std::max(1, sh.n_head)), dim3(32), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                       slot_bufs_.at(node.out), 1, std::max(1, sh.n_head), sh.head_dim, sh.scale);
                    if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    break;
                }
                case OpType::SPATIAL_MERGE: {
                    const int d = sh.in0_dim;
                    hipLaunchKernelGGL(rocm_kernels::spatial_merge_2x2_f32_kernel, dim3((4 * d + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, d);
                    if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    break;
                }
                case OpType::SWIGLU: {
                    const int n = sh.out_dim;
                    hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::GEGLU: {
                    const int n = sh.out_dim;
                    hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    const int n = compiled.slot_feature_dims.at(node.out);
                    hipLaunchKernelGGL(rocm_kernels::residual_add_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::LOGIT_SOFTCAP: {
                    const int n = sh.out_dim;
                    const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                    hipLaunchKernelGGL(rocm_kernels::logit_softcap_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n, cap);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::EW_MUL: {
                    const int n = sh.out_dim;
                    hipLaunchKernelGGL(rocm_kernels::ew_mul_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::EW_ADD: {
                    const int n = sh.out_dim;
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::SCALE: {
                    const int n = sh.out_dim;
                    const float* ws = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                    hipLaunchKernelGGL(rocm_kernels::scale_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), ws, sh.scale, slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::SLICE: {
                    const int n = sh.out_dim;
                    hipLaunchKernelGGL(rocm_kernels::slice_feat_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.in0_dim, node.attr.slice_offset, n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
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
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::CROSS_ATTENTION: {
                    const int nh  = std::max(1, sh.n_head);
                    const int hd  = std::max(1, sh.head_dim);
                    const int nkv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, sh.in1_dim / hd);
                    hipLaunchKernelGGL(rocm_kernels::cross_attention_f32_kernel, dim3(1, nh), dim3(32), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                       slot_bufs_.at(node.out), 1, 1, nh, nkv, hd, sh.scale);
                    if (q8_ready_slot == node.out) { q8_ready_slot.clear(); q8_has_sum_ = false; }
                    break;
                }
                case OpType::MEAN_POOL: {
                    hipLaunchKernelGGL(rocm_kernels::mean_pool_f32_kernel, dim3((sh.out_dim + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.out_dim);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::L2_NORM: {
                    const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    hipLaunchKernelGGL(rocm_kernels::l2_norm_f32_kernel, dim3(1), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.out_dim, eps);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::TRANSPOSE: {
                    hipLaunchKernelGGL(rocm_kernels::transpose_2d_f32_kernel, dim3((sh.out_dim + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.out_dim);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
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
                    break;
                }
                case OpType::TOPK:
                case OpType::MOE_DISPATCH:
                    return false;
                default:
                    return false;
            }
            } // end op_i loop
        }

        if (with_argmax) {
            hipLaunchKernelGGL(rocm_kernels::argmax_stage1_kernel, dim3(256), dim3(256), 0, stream_,
                               slot_bufs_.at("logits"), cfg_.get_int("n_vocab", 0), d_arg_vals_, d_arg_idxs_);
            hipLaunchKernelGGL(rocm_kernels::argmax_stage2_kernel, dim3(1), dim3(256), 0, stream_,
                               d_arg_vals_, d_arg_idxs_, 256, d_dec_out_tok_);
        }
        return true;
    }

    bool run_prefill_plan(const CompiledIR& compiled, int L, int n_past, bool run_argmax) {
        const auto& ops      = compiled.ir.ops;
        const int   slice_op = compiled.prefill_last_token_slice_op;
        int         cur_L    = L;
        int         cur_n_past = n_past;
        prefill_q8_slot_.clear();
        prefill_q8_L_ = 0;

        const int cfg_hd   = cfg_.get_int("head_dim", 0);
        const int head_dim = (cfg_hd > 0) ? cfg_hd : (cfg_.get_int("n_embd", 0) / std::max(1, cfg_.get_int("n_head", 1)));

        for (const auto& step : compiled.exec_plan) {
            if (step.op_begin == slice_op && cur_L > 1) {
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
                if (p_out != p_in0) {
                    const int tot = cur_L * wn->in_dim;
                    hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream_,
                                       p_in0, p_in1, p_out, tot);
                    hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(cur_L), dim3(256), 0, stream_,
                                       p_out, wn->d_f32, slot_bufs_.at(nn.out), cur_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    prefill_q8_slot_.clear();
                } else if (!nn.attr.add_one_weight && (wn->in_dim & 31) == 0) {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel,
                                       dim3(cur_L), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), d_act_qs_, d_act_d_, cur_L, wn->in_dim, eps, nullptr, false);
                    prefill_q8_slot_ = nn.out;
                    prefill_q8_L_    = cur_L;
                } else {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_f32_kernel,
                                       dim3(cur_L), dim3(256), 0, stream_,
                                       p_in0, p_in1, wn->d_f32,
                                       slot_bufs_.at(nn.out), cur_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    if (prefill_q8_slot_ == nr.in0 || prefill_q8_slot_ == nn.out) prefill_q8_slot_.clear();
                }
                continue;
            }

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
                    if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) {
                        prefill_q8_slot_.clear();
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
                __half* layer_ptr = dc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(dc.spec.length) * static_cast<size_t>(dc.spec.feature_dim);
                const int cur_hd  = (sr.head_dim > 0) ? sr.head_dim : head_dim;
                const int cur_nh  = (sr.n_head > 0) ? sr.n_head : sr.n_head_kv;
                const float rbase = (sr.rope_base > 0.0f) ? sr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                const float* rf_ptr = (!nr.weight.empty() && find_weight(nr.weight)) ? find_weight(nr.weight)->d_f32 : nullptr;
                const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nr.attr.rope_rotary));
                const int ring_len = (nc.op == OpType::CACHE_RING) ? ((nc.attr.ring_len > 0) ? nc.attr.ring_len : dc.spec.length) : 0;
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
                if ((node.op == OpType::SWIGLU || node.op == OpType::GEGLU) &&
                    oi + 1 < static_cast<int>(ops.size())) {
                    const auto& next = ops[static_cast<size_t>(oi + 1)];
                    if (next.op == OpType::LINEAR && next.in0 == node.out) {
                        const DeviceWeight* nw = find_weight(next.weight);
                        if (nw && nw->type == cuda_detail::GgmlTensorType::Q8_0) {
                            allow_q8_only = true;
                        }
                    }
                }
                if (!run_single_op_prefill(node, compiled.op_shapes[static_cast<size_t>(oi)], cur_L, cur_n_past, allow_q8_only)) {
                    return false;
                }
            }
        }

        if (run_argmax) {
            hipLaunchKernelGGL(rocm_kernels::argmax_stage1_kernel, dim3(256), dim3(256), 0, stream_,
                               slot_bufs_.at("logits"), cfg_.get_int("n_vocab", 0), d_arg_vals_, d_arg_idxs_);
            hipLaunchKernelGGL(rocm_kernels::argmax_stage2_kernel, dim3(1), dim3(256), 0, stream_,
                               d_arg_vals_, d_arg_idxs_, 256, d_dec_out_tok_);
        }
        return true;
    }

    bool run_single_op_prefill(const OpNode& node, const OpShapeInfo& sh, int L, int n_past, bool allow_q8_only_act = false) {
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
                } else if (!node.attr.add_one_weight && (D & 31) == 0) {
                    hipLaunchKernelGGL(rocm_kernels::fused_residual_rmsnorm_quant_q8_1_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), nullptr, w->d_f32,
                                       slot_bufs_.at(node.out), d_act_qs_, d_act_d_, L, D, eps, nullptr, false);
                    prefill_q8_slot_ = node.out;
                    prefill_q8_L_    = L;
                } else {
                    hipLaunchKernelGGL(rocm_kernels::rmsnorm_f32_kernel, dim3(L), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), L, D, eps, node.attr.add_one_weight);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
                return true;
            }
            case OpType::LINEAR: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                float* x_ptr = slot_bufs_.at(node.in0);
                float* y_ptr = slot_bufs_.at(node.out);

                if (w->type == cuda_detail::GgmlTensorType::Q8_0 && (w->in_dim & 31) == 0) {
                    if (prefill_q8_slot_ != node.in0 || prefill_q8_L_ != L) {
                        const int total_blocks = L * (w->in_dim >> 5);
                        hipLaunchKernelGGL(rocm_kernels::quantize_f32_to_q8_1_kernel,
                                           dim3((total_blocks + 3) / 4), dim3(128), 0, stream_,
                                           x_ptr, d_act_qs_, d_act_d_, total_blocks, nullptr);
                        prefill_q8_slot_ = node.in0;
                        prefill_q8_L_    = L;
                    }
                    if (L == 1) {
                        if (w->out_dim >= 4096) {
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
                    } else if (use_wmma_i8_) {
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
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    return true;
                }

                // Native Q4_0 / Q4_K / Q6_K: L==1 dp4a Wave32 GEMV; L>1 row-chunked FP16 dequant + hipblasGemmEx RDNA3 FP16 WMMA
                if (w->type == cuda_detail::GgmlTensorType::Q4_0 ||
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
                        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                            const int grid2 = (w->out_dim + warps * 2 - 1) / (warps * 2);
                            hipLaunchKernelGGL(rocm_kernels::gemv_q4_k_q8_1_kernel, dim3(grid2), dim3(warps * 32), 0, stream_,
                                               w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, d_act_s_, y_ptr, w->out_dim, w->in_dim);
                        } else {
                            hipLaunchKernelGGL(rocm_kernels::gemv_q6_k_q8_1_kernel, dim3(grid_mv), dim3(warps * 32), 0, stream_,
                                               w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        }
                        if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                        return true;
                    }
                    // Scale FP16 prefill staging tile conservatively on huge >18GB models so 21GB 27B models fit inside 24GB VRAM
                    const size_t max_w_f16 = (total_weight_bytes_ > (18ULL << 30))
                                                 ? (12ULL * 1024ULL * 1024ULL)   // 24 MB tile on 21GB 27B models
                                                 : (52ULL * 1024ULL * 1024ULL);  // 104 MB single-shot tile on <=18GB models
                    const size_t x_elems    = static_cast<size_t>(L) * static_cast<size_t>(w->in_dim);
                    const int    chunk_rows = std::max(1, std::min(w->out_dim, static_cast<int>(max_w_f16 / std::max(1, w->in_dim))));
                    const size_t w_elems    = static_cast<size_t>(chunk_rows) * static_cast<size_t>(w->in_dim);
                    const size_t c_elems    = static_cast<size_t>(chunk_rows) * static_cast<size_t>(L);
                    const size_t need_f16   = x_elems + w_elems + c_elems;
                    if (need_f16 > d_fp16_buf_elems_) {
                        if (d_fp16_buf_) (void)hipFree(d_fp16_buf_);
                        LLMOO_HIP_CHECK(hipMalloc(&d_fp16_buf_, need_f16 * sizeof(__half)));
                        d_fp16_buf_elems_ = need_f16;
                    }
                    __half* d_x_f16 = d_fp16_buf_;
                    __half* d_w_f16 = d_x_f16 + x_elems;
                    __half* d_c_f16 = d_w_f16 + w_elems;
                    hipLaunchKernelGGL(rocm_kernels::cast_f32_to_f16_kernel, dim3((x_elems + 255) / 256), dim3(256), 0, stream_,
                                       x_ptr, d_x_f16, x_elems);

                    const float alpha = 1.0f, beta = 0.0f;
                    for (int r0 = 0; r0 < w->out_dim; r0 += chunk_rows) {
                        const int rc = std::min(chunk_rows, w->out_dim - r0);
                        if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                            const size_t nb = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 5);
                            hipLaunchKernelGGL(rocm_kernels::dequant_q4_0_rows_to_f16_kernel, dim3((nb + 255) / 256), dim3(256), 0, stream_,
                                               w->d_raw, d_w_f16, r0, rc, w->in_dim);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                            const size_t nsb = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 8);
                            hipLaunchKernelGGL(rocm_kernels::dequant_q4_k_rows_to_f16_kernel, dim3((nsb + 7) / 8), dim3(256), 0, stream_,
                                               w->d_raw, d_w_f16, r0, rc, w->in_dim);
                        } else {
                            const size_t nsb = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 8);
                            hipLaunchKernelGGL(rocm_kernels::dequant_q6_k_rows_to_f16_kernel, dim3((nsb + 7) / 8), dim3(256), 0, stream_,
                                               w->d_raw, d_w_f16, r0, rc, w->in_dim);
                        }
                        (void)hipblasGemmEx(hipblas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                            rc, L, w->in_dim,
                                            &alpha,
                                            d_w_f16, HIP_R_16F, w->in_dim,
                                            d_x_f16, HIP_R_16F, w->in_dim,
                                            &beta,
                                            d_c_f16, HIP_R_16F, rc,
                                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                        const size_t tot_c = static_cast<size_t>(rc) * static_cast<size_t>(L);
                        hipLaunchKernelGGL(rocm_kernels::cast_f16_chunk_to_f32_bias_kernel, dim3((tot_c + 255) / 256), dim3(256), 0, stream_,
                                           d_c_f16, b_ptr, y_ptr, r0, rc, w->out_dim, L);
                    }
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                    return true;
                }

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
                } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                    if (w->numel > max_layer_weight_elems_) {
                        if (d_dequant_buf_) (void)hipFree(d_dequant_buf_);
                        LLMOO_HIP_CHECK(hipMalloc(&d_dequant_buf_, w->numel * sizeof(float)));
                        max_layer_weight_elems_ = w->numel;
                    }
                    hipLaunchKernelGGL(rocm_kernels::dequant_f16_to_f32_kernel,
                                       dim3((w->numel + 255) / 256), dim3(256), 0, stream_,
                                       w->d_f16, d_dequant_buf_, w->numel);
                    w_f32 = d_dequant_buf_;
                }

                const float alpha = 1.0f;
                const float beta  = 0.0f;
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
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
                return true;
            }
            case OpType::CACHE_APPEND: {
                const auto& dc = caches_.at(node.weight);
                const int layer = std::max(0, node.layer_idx);
                __half* layer_ptr = dc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(dc.spec.length) * static_cast<size_t>(dc.spec.feature_dim);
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
                __half* layer_ptr = dc.d_f16 + static_cast<size_t>(layer) * static_cast<size_t>(dc.spec.length) * static_cast<size_t>(dc.spec.feature_dim);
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
                const __half* k_ptr = kc.d_f16 + static_cast<size_t>(kref.second) * static_cast<size_t>(kc.spec.length) * static_cast<size_t>(kc.spec.feature_dim);
                const __half* v_ptr = vc.d_f16 + static_cast<size_t>(vref.second) * static_cast<size_t>(vc.spec.length) * static_cast<size_t>(vc.spec.feature_dim);
                if (L == 1) {
                    hipLaunchKernelGGL(rocm_kernels::gqa_attention_decode_f16_kernel, dim3(sh.n_head), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                       sh.n_head, sh.n_head_kv, sh.head_dim, n_past, nullptr, sh.scale, sh.ring_len);
                } else if (sh.head_dim == 64 && sh.ring_len <= 0) {
                    dim3 grid((L + 15) / 16, sh.n_head);
                    hipLaunchKernelGGL(rocm_kernels::gqa_attention_prefill_tiled2d_hd64_f16_kernel, grid, dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                       L, sh.n_head, sh.n_head_kv, n_past, sh.scale);
                } else {
                    dim3 grid(L, sh.n_head);
                    hipLaunchKernelGGL(rocm_kernels::gqa_attention_prefill_fast_f16_kernel, grid, dim3(128), 0, stream_,
                                       slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                                       L, sh.n_head, sh.n_head_kv, sh.head_dim, n_past, sh.scale, sh.ring_len);
                }
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
                } else {
                    const int n = L * d;
                    hipLaunchKernelGGL(rocm_kernels::swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
                } else {
                    const int n = L * d;
                    hipLaunchKernelGGL(rocm_kernels::geglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                       slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                }
                return true;
            }
            case OpType::RESIDUAL_ADD: {
                const int d = (sh.out_dim > 0) ? sh.out_dim : cfg_.get_int("n_embd", 0);
                const int n = L * d;
                hipLaunchKernelGGL(rocm_kernels::residual_add_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
                return true;
            }
            case OpType::BIDIR_ATTENTION: {
                hipLaunchKernelGGL(rocm_kernels::bidir_attention_f32_kernel, dim3(L, std::max(1, sh.n_head)), dim3(32), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                                   slot_bufs_.at(node.out), L, std::max(1, sh.n_head), sh.head_dim, sh.scale);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::SPATIAL_MERGE: {
                const int d = sh.in0_dim;
                const int n_out = std::max(1, L / 4);
                const int total = n_out * 4 * d;
                hipLaunchKernelGGL(rocm_kernels::spatial_merge_2x2_f32_kernel, dim3((total + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n_out, d);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::LOGIT_SOFTCAP: {
                const int n = L * sh.out_dim;
                const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                hipLaunchKernelGGL(rocm_kernels::logit_softcap_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n, cap);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::EW_MUL: {
                const int n = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::ew_mul_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::EW_ADD: {
                const int n = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::ew_add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::SCALE: {
                const int n = L * sh.out_dim;
                const float* ws = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                hipLaunchKernelGGL(rocm_kernels::scale_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), ws, sh.scale, slot_bufs_.at(node.out), n);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::SLICE: {
                const int n = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::slice_feat_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.in0_dim, node.attr.slice_offset, sh.out_dim);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
                return true;
            }
            case OpType::MEAN_POOL: {
                hipLaunchKernelGGL(rocm_kernels::mean_pool_f32_kernel, dim3((sh.out_dim + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.out_dim);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::L2_NORM: {
                const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                hipLaunchKernelGGL(rocm_kernels::l2_norm_f32_kernel, dim3(L), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.out_dim, eps);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                return true;
            }
            case OpType::TRANSPOSE: {
                const int tot = L * sh.out_dim;
                hipLaunchKernelGGL(rocm_kernels::transpose_2d_f32_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream_,
                                   slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.out_dim);
                if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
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
        for (float* p : phys_bufs_) if (p) (void)hipFree(p);
        phys_bufs_.clear();
        slot_bufs_.clear();
        slot_dims_cache_.clear();
        slot_alloc_L_          = 0;
        slot_alloc_ir_ops_     = 0;
        slot_alloc_slots_      = 0;
        slot_alloc_phys_elems_ = 0;
        if (d_dequant_buf_) { (void)hipFree(d_dequant_buf_); d_dequant_buf_ = nullptr; max_layer_weight_elems_ = 0; }
        total_weight_bytes_ = 0;
    }

    void release_all() {
        release_model();
        if (d_prefill_toks_) { (void)hipFree(d_prefill_toks_); d_prefill_toks_ = nullptr; d_prefill_toks_cap_ = 0; }
        if (d_dec_tok_)      { (void)hipFree(d_dec_tok_);      d_dec_tok_      = nullptr; }
        if (d_dec_pos_)      { (void)hipFree(d_dec_pos_);      d_dec_pos_      = nullptr; }
        if (d_dec_out_tok_)  { (void)hipFree(d_dec_out_tok_);  d_dec_out_tok_  = nullptr; }
        if (d_arg_vals_)     { (void)hipFree(d_arg_vals_);     d_arg_vals_     = nullptr; }
        if (d_arg_idxs_)     { (void)hipFree(d_arg_idxs_);     d_arg_idxs_     = nullptr; }
        if (d_act_qs_)       { (void)hipFree(d_act_qs_);       d_act_qs_       = nullptr; }
        if (d_act_d_)        { (void)hipFree(d_act_d_);        d_act_d_        = nullptr; }
        if (d_act_s_)        { (void)hipFree(d_act_s_);        d_act_s_        = nullptr; }
        if (d_act_qs2_)      { (void)hipFree(d_act_qs2_);      d_act_qs2_      = nullptr; }
        if (d_act_d2_)       { (void)hipFree(d_act_d2_);       d_act_d2_       = nullptr; q8_act_cap_ = 0; }
        if (d_fp16_buf_)     { (void)hipFree(d_fp16_buf_);     d_fp16_buf_     = nullptr; d_fp16_buf_elems_ = 0; }
        if (d_splitk_buf_)   { (void)hipFree(d_splitk_buf_);   d_splitk_buf_   = nullptr; d_splitk_buf_elems_ = 0; }
        if (d_history_)      { (void)hipFree(d_history_);      d_history_      = nullptr; d_history_cap_ = 0; }
    }

    // Compile-time dispatch_op completeness methods for all 64 LLMOO_OP_LIST entries
    struct DispatchStubCtx {};
#define LLMOO_ROCM_OP_STUB(NAME) void op_##NAME(const OpNode&, DispatchStubCtx&) {}
    LLMOO_OP_LIST(LLMOO_ROCM_OP_STUB)
#undef LLMOO_ROCM_OP_STUB

private:
    hipDeviceProp_t prop_{};
    char            name_buf_[128] = {};
    hipStream_t     stream_        = nullptr;
    hipblasHandle_t hipblas_       = nullptr;

    ModelConfig cfg_;
    std::unordered_map<std::string, DeviceWeight> weights_;
    std::unordered_map<std::string, float*>       adam_m_;
    std::unordered_map<std::string, float*>       adam_v_;
    int                                           adam_step_ = 0;

    std::unordered_map<std::string, DeviceCache>                 caches_;
    std::vector<float*>                                          phys_bufs_;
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
    bool        use_wmma_i8_            = false;
    int8_t*     d_act_qs_               = nullptr;
    float*      d_act_d_                = nullptr;
    float*      d_act_s_                = nullptr;
    int8_t*     d_act_qs2_              = nullptr;
    float*      d_act_d2_               = nullptr;
    int         q8_act_cap_             = 0;
    __half*     d_fp16_buf_             = nullptr;
    size_t      d_fp16_buf_elems_       = 0;
    float*      d_splitk_buf_           = nullptr;
    size_t      d_splitk_buf_elems_     = 0;
    std::string prefill_q8_slot_;
    int         prefill_q8_L_           = 0;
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
