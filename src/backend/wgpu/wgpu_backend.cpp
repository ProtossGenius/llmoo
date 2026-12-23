#include "wgpu_backend.hpp"
#include "wgpu_shaders.hpp"
#include "../cuda/gguf_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <unordered_map>

namespace llmoo {

namespace {

using wgpu_hal::BufferBinding;
using wgpu_hal::BufferHandle;
using wgpu_hal::PipelineHandle;
using wgpu_hal::WgpuHal;

inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t grid_1d_256(uint32_t n, uint32_t max_wg = 65535u) noexcept {
    if (n == 0u) return 0u;
    return std::min(div_ceil_u32(n, 256u), max_wg);
}

inline DType ggml_type_to_dtype(cuda_detail::GgmlTensorType t) noexcept {
    switch (t) {
        case cuda_detail::GgmlTensorType::F32:  return DType::F32;
        case cuda_detail::GgmlTensorType::F16:  return DType::F16;
        case cuda_detail::GgmlTensorType::BF16: return DType::BF16;
        case cuda_detail::GgmlTensorType::Q8_0: return DType::Q8_0;
        case cuda_detail::GgmlTensorType::Q4_0: return DType::Q4_0;
        case cuda_detail::GgmlTensorType::Q4_1: return DType::Q4_1;
        case cuda_detail::GgmlTensorType::Q5_0: return DType::Q5_0;
        case cuda_detail::GgmlTensorType::Q4_K: return DType::Q4_K;
        case cuda_detail::GgmlTensorType::Q6_K: return DType::Q6_K;
        default:                                return DType::UNKNOWN;
    }
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;
    uint32_t       bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float rd_f16_le(const uint8_t* p) noexcept {
    const uint16_t v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return fp16_to_fp32(v);
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

bool dequantize_host_to_f32(DType dtype, const uint8_t* raw, size_t numel, std::vector<float>& out) {
    out.resize(numel);
    if (numel == 0) return true;
    switch (dtype) {
        case DType::F32:
            std::memcpy(out.data(), raw, numel * sizeof(float));
            return true;
        case DType::F16: {
            for (size_t i = 0; i < numel; ++i) {
                out[i] = rd_f16_le(raw + i * 2);
            }
            return true;
        }
        case DType::BF16: {
            for (size_t i = 0; i < numel; ++i) {
                const uint16_t v = static_cast<uint16_t>(raw[i * 2]) |
                                   (static_cast<uint16_t>(raw[i * 2 + 1]) << 8);
                out[i] = bf16_to_fp32(v);
            }
            return true;
        }
        case DType::Q8_0: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 34;
                const float d = rd_f16_le(bp);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (size_t i = 0; i < 32; ++i) {
                    out[b * 32 + i] = d * static_cast<float>(qs[i]);
                }
            }
            return true;
        }
        case DType::Q4_0: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 18;
                const float d = rd_f16_le(bp);
                const uint8_t* qs = bp + 2;
                for (size_t j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = d * static_cast<float>(static_cast<int>(qs[j] & 0xF) - 8);
                    out[b * 32 + j + 16] = d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
                }
            }
            return true;
        }
        case DType::Q4_K: {
            const size_t n_sb = numel / 256;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 144;
                const float d    = rd_f16_le(bp);
                const float dmin = rd_f16_le(bp + 2);
                const uint8_t* sc = bp + 4;
                const uint8_t* qs = bp + 16;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4_host(2 * g + 0, sc, sc0, m0);
                    get_scale_min_k4_host(2 * g + 1, sc, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = qs[g * 32 + l];
                        out[sb * 256 + (2 * g + 0) * 32 + l] = d0 * static_cast<float>(q & 0xF) - min0;
                        out[sb * 256 + (2 * g + 1) * 32 + l] = d1 * static_cast<float>(q >> 4)  - min1;
                    }
                }
            }
            return true;
        }
        case DType::Q6_K: {
            const size_t n_sb = numel / 256;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 210;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float    d  = rd_f16_le(bp + 208);
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_p = ql + n * 64;
                    const uint8_t* qh_p = qh + n * 32;
                    const int8_t*  sc_p = sc + n * 8;
                    float* on = out.data() + sb * 256 + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4;
                        const uint8_t qlo0 = ql_p[l];
                        const uint8_t qlo1 = ql_p[l + 32];
                        const uint8_t qhi  = qh_p[l];
                        const int q1 = static_cast<int>((qlo0 & 0xF) | (((qhi >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((qlo1 & 0xF) | (((qhi >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((qlo0 >> 4)  | (((qhi >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((qlo1 >> 4)  | (((qhi >> 6) & 3) << 4)) - 32;
                        on[l +  0] = d * sc_p[is + 0] * q1;
                        on[l + 32] = d * sc_p[is + 2] * q2;
                        on[l + 64] = d * sc_p[is + 4] * q3;
                        on[l + 96] = d * sc_p[is + 6] * q4;
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

struct GpuTensor {
    int          cols     = 0;
    int          rows     = 0;
    BufferHandle buf      = {};
    bool         is_cache = false;
    int          ring_len = 0;

    size_t numel() const noexcept {
        return (rows > 0 && cols > 0) ? static_cast<size_t>(rows) * static_cast<size_t>(cols) : 0u;
    }
};

struct GpuWeight {
    std::string          name;
    std::vector<int64_t> dims;
    DType                dtype     = DType::F32;
    int                  cols      = 0; // in_features
    int                  rows      = 0; // out_features
    size_t               numel     = 0;
    size_t               raw_bytes = 0;
    BufferHandle         buf       = {};
};

struct GpuCacheBank {
    ResolvedCacheSpec         spec;
    std::vector<BufferHandle> layers;
    std::vector<int>          filled;
};

// Bucketed GPU scratch buffer pool to avoid per-step GPU allocation overhead
struct ScratchPool {
    std::unordered_map<size_t, std::vector<BufferHandle>> free_buckets;
    std::vector<std::pair<size_t, BufferHandle>>          in_use;

    static size_t bucket_size(size_t bytes) noexcept {
        size_t b = 256;
        while (b < bytes) b <<= 1;
        return b;
    }

    BufferHandle acquire(WgpuHal& hal, size_t bytes) {
        const size_t bsz = bucket_size(std::max<size_t>(16, bytes));
        auto& vec = free_buckets[bsz];
        BufferHandle h{};
        if (!vec.empty()) {
            h = vec.back();
            vec.pop_back();
        } else {
            h = hal.create_buffer(bsz, wgpu_hal::BUF_DEFAULT, "llmoo_scratch");
        }
        if (h.valid()) {
            in_use.push_back({bsz, h});
        }
        return h;
    }

    void release_all() {
        for (auto& [bsz, h] : in_use) {
            free_buckets[bsz].push_back(h);
        }
        in_use.clear();
    }

    void destroy_all(WgpuHal& hal) {
        release_all();
        for (auto& [_, vec] : free_buckets) {
            for (auto& h : vec) hal.destroy_buffer(h);
        }
        free_buckets.clear();
    }
};

// Uniform parameter blocks (strictly 16-byte aligned, matching WGSL structs)
struct alignas(16) EmbParams       { uint32_t L, D, vocab_size, pad0; };
struct alignas(16) MatmulParams    { uint32_t M, N, K, has_bias, transpose_b, grid_x, pad0, pad1; };
struct alignas(16) RmsNormParams   { uint32_t rows, cols, group_dim, has_weight, add_one; float eps; uint32_t pad0, pad1; };
struct alignas(16) LayerNormParams { uint32_t rows, cols, has_weight, has_bias; float eps; uint32_t pad0, pad1, pad2; };
struct alignas(16) L2NormParams    { uint32_t rows, cols; float eps; uint32_t pad0; };
struct alignas(16) RopeParams      { uint32_t L, n_head, head_dim, rope_dim, n_past, interleaved, has_freqs, freqs_len; float freq_base, freq_scale; uint32_t inverse, pad0; };
struct alignas(16) CacheParams     { uint32_t L, D, n_past, cache_len, mode, ring_len, pad0, pad1; };
struct alignas(16) AttnParams      { uint32_t Lq, Lk, n_head, n_head_kv, head_dim, n_past, ring_len, attn_mode; float scale, softcap; uint32_t pad0, pad1; };
struct alignas(16) UnaryParams     { uint32_t n, op_code, use_w_scalar, pad0; float alpha; uint32_t pad1, pad2, pad3; };
struct alignas(16) BinaryParams    { uint32_t n, cols, b_len, op_code, b_mode, pad0, pad1, pad2; };
struct alignas(16) AddInplParams   { uint32_t n, pad0; float alpha; uint32_t pad1; };
struct alignas(16) SliceParams     { uint32_t rows, in_cols, offset, out_cols; };
struct alignas(16) SliceQkvParams  { uint32_t rows, d, pad0, pad1; };
struct alignas(16) Dim2Params      { uint32_t rows, cols, pad0, pad1; };
struct alignas(16) Conv1DParams    { uint32_t L_in, C_in, L_out, C_out, K, stride, padding, dilation, groups, w_cin, has_bias, pad0; };
struct alignas(16) ArgmaxParams    { uint32_t offset, len, pad0, pad1; };
struct alignas(16) CeParams        { uint32_t rows, cols; float inv_scale; int32_t ignore_index; uint32_t grid_x, pad0, pad1, pad2; };
struct alignas(16) MseParams       { uint32_t n; float inv_n; uint32_t pad0, pad1; };
struct alignas(16) BwdDwParams     { uint32_t M, N, K, accumulate; };
struct alignas(16) BwdDbParams     { uint32_t M, N, accumulate, pad0; };
struct alignas(16) ActBwdParams    { uint32_t n, op_code; float alpha; uint32_t pad0; };
struct alignas(16) GluBwdParams    { uint32_t n, op_code, pad0, pad1; };
struct alignas(16) RmsBwdDwParams  { uint32_t rows, cols, group_dim, accumulate; float eps; uint32_t pad0, pad1, pad2; };
struct alignas(16) LnBwdDxParams   { uint32_t rows, cols, has_weight, pad0; float eps; uint32_t pad1, pad2, pad3; };
struct alignas(16) LnBwdDwDbParams { uint32_t rows, cols, has_weight, has_bias, accumulate; float eps; uint32_t pad0, pad1; };
struct alignas(16) AttnBwdParams   { uint32_t L, n_head, n_head_kv, head_dim, causal; float scale; uint32_t pad0, pad1; };
struct alignas(16) GradNormParams  { uint32_t n, pad0, pad1, pad2; };
struct alignas(16) AdamWParams     { uint32_t n, pad0; float lr, wd, beta1, beta2, eps, bc1, bc2, grad_scale; uint32_t pad1, pad2; };
struct alignas(16) SgdParams       { uint32_t n, use_momentum; float lr, wd, momentum, grad_scale; uint32_t pad0, pad1; };

} // namespace

struct WgpuBackend::Impl {
    mutable WgpuHal                                  hal;
    std::string                                      name_str = "WGPU";
    ModelConfig                                      cfg;
    std::unordered_map<std::string, GpuWeight>       weights;
    std::vector<std::string>                         weight_order;
    std::unordered_map<std::string, GpuCacheBank>    caches;
    std::unordered_map<std::string, BufferHandle>    adam_m;
    std::unordered_map<std::string, BufferHandle>    adam_v;
    int                                              adam_step = 0;

    ScratchPool scratch;

    // Persistent host-upload / readback helper buffers
    BufferHandle d_tokens{};
    BufferHandle d_inputs{};
    BufferHandle d_labels{};
    BufferHandle d_targets{};
    BufferHandle d_losses{};
    BufferHandle d_corrects{};
    BufferHandle d_argmax{};
    BufferHandle d_norm_part{};

    struct ExecCtx {
        int                                        batch       = 1;
        int                                        n_past      = 0;
        bool                                       is_training = false;
        BufferHandle                               tokens_buf{};
        int                                        n_tokens    = 0;
        const CompiledIR*                          compiled    = nullptr;
        size_t                                     op_idx      = 0;
        std::unordered_map<std::string, GpuTensor> slots;
    };

    Impl() {
        if (hal.init()) {
            name_str = hal.device_name();
            d_argmax = hal.create_buffer(16, wgpu_hal::BUF_DEFAULT, "llmoo_argmax");
        } else {
            name_str = "WGPU(unavailable)";
        }
    }

    ~Impl() {
        release_all();
    }

    void release_weights_and_opt() {
        for (auto& [_, w] : weights) hal.destroy_buffer(w.buf);
        weights.clear();
        weight_order.clear();
        for (auto& [_, b] : adam_m) hal.destroy_buffer(b);
        for (auto& [_, b] : adam_v) hal.destroy_buffer(b);
        adam_m.clear();
        adam_v.clear();
        adam_step = 0;
    }

    void release_caches() {
        for (auto& [_, bank] : caches) {
            for (auto& b : bank.layers) hal.destroy_buffer(b);
        }
        caches.clear();
    }

    void release_all() {
        scratch.destroy_all(hal);
        release_caches();
        release_weights_and_opt();
        hal.destroy_buffer(d_tokens);
        hal.destroy_buffer(d_inputs);
        hal.destroy_buffer(d_labels);
        hal.destroy_buffer(d_targets);
        hal.destroy_buffer(d_losses);
        hal.destroy_buffer(d_corrects);
        hal.destroy_buffer(d_argmax);
        hal.destroy_buffer(d_norm_part);
    }

    BufferHandle ensure_buf(BufferHandle& buf, size_t needed_bytes, const char* label) {
        if (buf.valid() && buf.size >= needed_bytes) return buf;
        hal.destroy_buffer(buf);
        buf = hal.create_buffer(std::max<size_t>(256, needed_bytes), wgpu_hal::BUF_DEFAULT, label);
        return buf;
    }

    GpuTensor alloc_tensor(int cols, int rows) {
        const size_t nbytes = static_cast<size_t>(std::max(1, rows)) *
                              static_cast<size_t>(std::max(1, cols)) * sizeof(float);
        return GpuTensor{cols, rows, scratch.acquire(hal, nbytes), false, 0};
    }

    const GpuWeight* find_weight(const std::string& wname) const {
        auto it = weights.find(wname);
        if (it != weights.end()) return &it->second;
        if (wname == "output.weight") {
            auto e = weights.find("token_embd.weight");
            if (e != weights.end()) return &e->second;
        }
        return nullptr;
    }

    // Pipeline helpers
    PipelineHandle pipe(const char* key, const char* src) {
        return hal.get_or_create_pipeline(key, src, "main");
    }

    void dispatch_unary(BufferHandle x, BufferHandle y, uint32_t n, uint32_t op_code,
                        float alpha = 1.0f, BufferHandle w_scalar = {}) {
        UnaryParams p{};
        p.n            = n;
        p.op_code      = op_code;
        p.use_w_scalar = w_scalar.valid() ? 1u : 0u;
        p.alpha        = alpha;
        BufferHandle ws = w_scalar.valid() ? w_scalar : hal.dummy_buffer();
        hal.dispatch(pipe("unary", wgpu_shaders::kUnary), {x, ws, y}, &p, sizeof(p), grid_1d_256(n));
    }

    void dispatch_binary(BufferHandle a, BufferHandle b, BufferHandle y,
                         uint32_t n, uint32_t cols, uint32_t b_len, uint32_t op_code, uint32_t b_mode = 0u) {
        BinaryParams p{};
        p.n       = n;
        p.cols    = cols;
        p.b_len   = b_len;
        p.op_code = op_code;
        p.b_mode  = b_mode;
        hal.dispatch(pipe("binary", wgpu_shaders::kBinary), {a, b, y}, &p, sizeof(p), grid_1d_256(n));
    }

    void dispatch_add_inplace(BufferHandle src, BufferHandle dst, uint32_t n, float alpha = 1.0f) {
        AddInplParams p{n, 0u, alpha, 0u};
        hal.dispatch(pipe("add_inplace", wgpu_shaders::kAddInplace), {src, dst}, &p, sizeof(p), grid_1d_256(n));
    }

    void dispatch_matmul_f32(BufferHandle x, BufferHandle w, BufferHandle bias, BufferHandle y,
                             uint32_t M, uint32_t N, uint32_t K, bool has_bias, bool transpose_b) {
        BufferHandle bbuf = (has_bias && bias.valid()) ? bias : hal.dummy_buffer();
        if (M == 1u) {
            const uint32_t gx = std::min<uint32_t>(N, 32768u);
            const uint32_t gy = div_ceil_u32(N, gx);
            MatmulParams p{M, N, K, (has_bias && bias.valid()) ? 1u : 0u, transpose_b ? 1u : 0u, gx, 0u, 0u};
            hal.dispatch(pipe("gemv_f32", wgpu_shaders::kGemvF32), {x, w, bbuf, y}, &p, sizeof(p), gx, gy, 1u);
        } else {
            MatmulParams p{M, N, K, (has_bias && bias.valid()) ? 1u : 0u, transpose_b ? 1u : 0u, 0u, 0u, 0u};
            hal.dispatch(pipe("matmul_f32_tiled", wgpu_shaders::kMatmulF32Tiled),
                         {x, w, bbuf, y}, &p, sizeof(p), div_ceil_u32(N, 16u), div_ceil_u32(M, 16u), 1u);
        }
    }

    void dispatch_linear_quant(DType dt, BufferHandle x, BufferHandle w, BufferHandle bias, BufferHandle y,
                               uint32_t M, uint32_t N, uint32_t K, bool has_bias) {
        BufferHandle bbuf = (has_bias && bias.valid()) ? bias : hal.dummy_buffer();
        const uint32_t gx = std::min<uint32_t>(N, 32768u);
        const uint32_t gy = div_ceil_u32(N, gx);
        MatmulParams p{M, N, K, (has_bias && bias.valid()) ? 1u : 0u, 1u, gx, 0u, 0u};
        PipelineHandle ph{};
        switch (dt) {
            case DType::F16:  ph = pipe("linear_f16",  wgpu_shaders::kLinearF16);  break;
            case DType::BF16: ph = pipe("linear_bf16", wgpu_shaders::kLinearBF16); break;
            case DType::Q8_0: ph = pipe("linear_q8_0", wgpu_shaders::kLinearQ8_0); break;
            case DType::Q4_0: ph = pipe("linear_q4_0", wgpu_shaders::kLinearQ4_0); break;
            case DType::Q4_K: ph = pipe("linear_q4_k", wgpu_shaders::kLinearQ4_K); break;
            case DType::Q6_K: ph = pipe("linear_q6_k", wgpu_shaders::kLinearQ6_K); break;
            default:          ph = pipe("gemv_f32",    wgpu_shaders::kGemvF32);    break;
        }
        hal.dispatch(ph, {x, w, bbuf, y}, &p, sizeof(p), gx, gy, M);
    }

    // ========================================================================
    // Universal Op Dispatch (ALL 37 LLMOO_OP_LIST entries)
    // ========================================================================
    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        if (!c.tokens_buf.valid() || c.n_tokens <= 0) return;
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const uint32_t L = static_cast<uint32_t>(c.n_tokens);
        const uint32_t D = static_cast<uint32_t>(w->cols);
        const uint32_t V = static_cast<uint32_t>(w->rows);
        GpuTensor out = alloc_tensor(w->cols, c.n_tokens);
        EmbParams p{L, D, V, 0u};
        PipelineHandle ph{};
        switch (w->dtype) {
            case DType::F32:  ph = pipe("emb_f32",  wgpu_shaders::kEmbeddingF32);  break;
            case DType::F16:  ph = pipe("emb_f16",  wgpu_shaders::kEmbeddingF16);  break;
            case DType::BF16: ph = pipe("emb_bf16", wgpu_shaders::kEmbeddingBF16); break;
            case DType::Q8_0: ph = pipe("emb_q8_0", wgpu_shaders::kEmbeddingQ8_0); break;
            case DType::Q4_0: ph = pipe("emb_q4_0", wgpu_shaders::kEmbeddingQ4_0); break;
            case DType::Q4_K: ph = pipe("emb_q4_k", wgpu_shaders::kEmbeddingQ4_K); break;
            case DType::Q6_K: ph = pipe("emb_q6_k", wgpu_shaders::kEmbeddingQ6_K); break;
            default:          ph = pipe("emb_f32",  wgpu_shaders::kEmbeddingF32);  break;
        }
        hal.dispatch(ph, {w->buf, c.tokens_buf, out.buf}, &p, sizeof(p), div_ceil_u32(D, 256u), L, 1u);
        c.slots[node.out] = out;
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : cfg.get_float("rms_eps", 1e-6f);
        const int norm_d   = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : x.cols);
        const int n_grp    = (norm_d > 0 && (x.cols % norm_d) == 0) ? (x.cols / norm_d) : 1;
        const int g_dim    = x.cols / n_grp;
        GpuTensor y        = alloc_tensor(x.cols, x.rows);
        RmsNormParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(g_dim),
            w ? 1u : 0u,
            node.attr.add_one_weight ? 1u : 0u,
            eps, 0u, 0u
        };
        BufferHandle wbuf = w ? w->buf : hal.dummy_buffer();
        hal.dispatch(pipe("rms_norm", wgpu_shaders::kRmsNorm), {x.buf, wbuf, y.buf}, &p, sizeof(p),
                     static_cast<uint32_t>(n_grp), static_cast<uint32_t>(x.rows), 1u);
        c.slots[node.out] = y;
    }

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = (!node.bias.empty()) ? find_weight(node.bias) : nullptr;
        GpuTensor y        = alloc_tensor(w->rows, x.rows);
        const uint32_t M   = static_cast<uint32_t>(x.rows);
        const uint32_t N   = static_cast<uint32_t>(w->rows);
        const uint32_t K   = static_cast<uint32_t>(w->cols);
        if (w->dtype == DType::F32) {
            dispatch_matmul_f32(x.buf, w->buf, b ? b->buf : BufferHandle{}, y.buf, M, N, K, b != nullptr, true);
        } else {
            dispatch_linear_quant(w->dtype, x.buf, w->buf, b ? b->buf : BufferHandle{}, y.buf, M, N, K, b != nullptr);
        }
        c.slots[node.out] = y;
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                     : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg.get_int("head_dim", 64));
        const int nh = x.cols / std::max(1, hd);
        const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const float rbase   = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f);
        const float fscale  = cfg.get_float("rope_freq_scale", 1.0f);
        const GpuWeight* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

        GpuTensor y = alloc_tensor(x.cols, x.rows);
        RopeParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(hd),
            static_cast<uint32_t>(rope_dims),
            static_cast<uint32_t>(std::max(0, c.n_past)),
            node.attr.rope_interleaved ? 1u : 0u,
            freqs ? 1u : 0u,
            freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
            rbase,
            fscale,
            0u, 0u
        };
        const uint32_t total_pairs = static_cast<uint32_t>(x.rows * nh * (hd / 2));
        BufferHandle fbuf = freqs ? freqs->buf : hal.dummy_buffer();
        hal.dispatch(pipe("rope", wgpu_shaders::kRope), {x.buf, fbuf, y.buf}, &p, sizeof(p), grid_1d_256(total_pairs));
        c.slots[node.out] = y;
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        auto& bank = caches.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const uint32_t D = static_cast<uint32_t>(bank.spec.feature_dim);
        const uint32_t L = static_cast<uint32_t>(src.rows);
        CacheParams p{L, D, static_cast<uint32_t>(std::max(0, c.n_past)),
                      static_cast<uint32_t>(bank.spec.length), 0u, 0u, 0u, 0u};
        hal.dispatch(pipe("cache_write", wgpu_shaders::kCacheWrite), {src.buf, bank.layers[l]},
                     &p, sizeof(p), grid_1d_256(L * D));
        const int total_len = std::min(bank.spec.length, c.n_past + src.rows);
        bank.filled[l] = total_len;
        c.slots[node.out] = GpuTensor{bank.spec.feature_dim, total_len, bank.layers[l], true, 0};
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        auto& bank = caches.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len : bank.spec.length;
        const uint32_t D = static_cast<uint32_t>(bank.spec.feature_dim);
        const uint32_t L = static_cast<uint32_t>(src.rows);
        CacheParams p{L, D, static_cast<uint32_t>(std::max(0, c.n_past)),
                      static_cast<uint32_t>(bank.spec.length), 1u, static_cast<uint32_t>(rlen), 0u, 0u};
        hal.dispatch(pipe("cache_write", wgpu_shaders::kCacheWrite), {src.buf, bank.layers[l]},
                     &p, sizeof(p), grid_1d_256(L * D));
        const int total_len = c.n_past + src.rows;
        bank.filled[l] = std::min(rlen, total_len);
        c.slots[node.out] = GpuTensor{bank.spec.feature_dim, total_len, bank.layers[l], true, rlen};
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        auto& bank = caches.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const uint32_t D = static_cast<uint32_t>(bank.spec.feature_dim);
        const uint32_t L = static_cast<uint32_t>(std::min(src.rows, bank.spec.length));
        CacheParams p{L, D, 0u, static_cast<uint32_t>(bank.spec.length), 2u, 0u, 0u, 0u};
        hal.dispatch(pipe("cache_write", wgpu_shaders::kCacheWrite), {src.buf, bank.layers[l]},
                     &p, sizeof(p), grid_1d_256(L * D));
        bank.filled[l] = static_cast<int>(L);
        c.slots[node.out] = GpuTensor{bank.spec.feature_dim, static_cast<int>(L), bank.layers[l], true, 0};
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int nh   = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg.get_int("n_head", 1));
        const int nkv  = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, cfg.get_int("n_head_kv", 1));
        const int hd   = (sh && sh->head_dim > 0) ? sh->head_dim : (q.cols / nh);
        const float sc = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len
                       : ((sh && sh->ring_len > 0) ? sh->ring_len : k.ring_len);
        const float cap = (sh && sh->softcap > 0.0f) ? sh->softcap : node.attr.softcap;

        GpuTensor out = alloc_tensor(nh * hd, q.rows);
        AttnParams p{
            static_cast<uint32_t>(q.rows),
            static_cast<uint32_t>(k.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(nkv),
            static_cast<uint32_t>(hd),
            static_cast<uint32_t>(std::max(0, c.n_past)),
            static_cast<uint32_t>(std::max(0, rlen)),
            0u,
            sc, cap, 0u, 0u
        };
        hal.dispatch(pipe("attention", wgpu_shaders::kAttention), {q.buf, k.buf, v.buf, out.buf},
                     &p, sizeof(p), static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
        c.slots[node.out] = out;
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int nh   = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg.get_int("n_head", 1));
        const int hd   = (node.attr.head_dim > 0) ? node.attr.head_dim : (q.cols / nh);
        const int nkv  = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.cols / std::max(1, hd));
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));

        GpuTensor out = alloc_tensor(nh * hd, q.rows);
        AttnParams p{
            static_cast<uint32_t>(q.rows),
            static_cast<uint32_t>(k.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(nkv),
            static_cast<uint32_t>(hd),
            0u, 0u, 1u,
            sc, node.attr.softcap, 0u, 0u
        };
        hal.dispatch(pipe("attention", wgpu_shaders::kAttention), {q.buf, k.buf, v.buf, out.buf},
                     &p, sizeof(p), static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
        c.slots[node.out] = out;
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int nh   = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg.get_int("n_head", 1));
        const int hd   = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, q.cols / nh);
        const int nkv  = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.cols / hd);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));

        GpuTensor out = alloc_tensor(nh * hd, q.rows);
        AttnParams p{
            static_cast<uint32_t>(q.rows),
            static_cast<uint32_t>(k.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(nkv),
            static_cast<uint32_t>(hd),
            0u, 0u, 2u,
            sc, node.attr.softcap, 0u, 0u
        };
        hal.dispatch(pipe("attention", wgpu_shaders::kAttention), {q.buf, k.buf, v.buf, out.buf},
                     &p, sizeof(p), static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
        c.slots[node.out] = out;
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        GpuTensor y   = alloc_tensor(g.cols, g.rows);
        dispatch_binary(g.buf, u.buf, y.buf, static_cast<uint32_t>(g.numel()),
                        static_cast<uint32_t>(g.cols), static_cast<uint32_t>(u.numel()), 4u, 0u);
        c.slots[node.out] = y;
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        GpuTensor y   = alloc_tensor(g.cols, g.rows);
        dispatch_binary(g.buf, u.buf, y.buf, static_cast<uint32_t>(g.numel()),
                        static_cast<uint32_t>(g.cols), static_cast<uint32_t>(u.numel()), 5u, 0u);
        c.slots[node.out] = y;
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        GpuTensor y        = alloc_tensor(x.cols, x.rows);
        LayerNormParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            w ? 1u : 0u,
            b ? 1u : 0u,
            eps, 0u, 0u, 0u
        };
        hal.dispatch(pipe("layer_norm", wgpu_shaders::kLayerNorm),
                     {x.buf, w ? w->buf : hal.dummy_buffer(), b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), static_cast<uint32_t>(x.rows), 1u, 1u);
        c.slots[node.out] = y;
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int d   = x.cols / 3;
        GpuTensor q   = alloc_tensor(d, x.rows);
        GpuTensor k   = alloc_tensor(d, x.rows);
        GpuTensor v   = alloc_tensor(d, x.rows);
        SliceQkvParams p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(d), 0u, 0u};
        hal.dispatch(pipe("slice_qkv", wgpu_shaders::kSliceQkv), {x.buf, q.buf, k.buf, v.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.rows * d)));
        c.slots[node.out] = q;
        if (node.extra_outs.size() >= 2) {
            c.slots[node.extra_outs[0]] = k;
            c.slots[node.extra_outs[1]] = v;
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor out = alloc_tensor(x.cols * 4, std::max(1, x.rows / 4));
        hal.copy_buffer(x.buf, 0, out.buf, 0, x.numel() * sizeof(float));
        c.slots[node.out] = out;
    }

    void op_LOGIT_SOFTCAP(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        const float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 12u, cap);
        c.slots[node.out] = y;
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 0u);
        c.slots[node.out] = y;
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 1u);
        c.slots[node.out] = y;
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 2u);
        c.slots[node.out] = y;
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 3u);
        c.slots[node.out] = y;
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        GpuTensor y   = alloc_tensor(a.cols, a.rows);
        uint32_t b_mode = 0u;
        if (b.numel() == 1u) b_mode = 2u;
        else if (b.rows == 1 && b.cols == a.cols && a.rows > 1) b_mode = 1u;
        else if (b.cols == 1 && b.rows == a.rows && a.cols > 1) b_mode = 3u;
        dispatch_binary(a.buf, b.buf, y.buf, static_cast<uint32_t>(a.numel()),
                        static_cast<uint32_t>(a.cols), static_cast<uint32_t>(b.numel()), 2u, b_mode);
        c.slots[node.out] = y;
    }

    void op_EW_ADD(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        GpuTensor y   = alloc_tensor(a.cols, a.rows);
        uint32_t b_mode = 0u;
        if (b.numel() == 1u) b_mode = 2u;
        else if (b.rows == 1 && b.cols == a.cols && a.rows > 1) b_mode = 1u;
        else if (b.cols == 1 && b.rows == a.rows && a.cols > 1) b_mode = 3u;
        dispatch_binary(a.buf, b.buf, y.buf, static_cast<uint32_t>(a.numel()),
                        static_cast<uint32_t>(a.cols), static_cast<uint32_t>(b.numel()), 0u, b_mode);
        c.slots[node.out] = y;
    }

    void op_SCALE(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        GpuTensor y        = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 11u,
                       node.attr.scale, w ? w->buf : BufferHandle{});
        c.slots[node.out] = y;
    }

    void op_SLICE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int off = node.attr.slice_offset;
        const int len = node.attr.slice_len;
        GpuTensor y   = alloc_tensor(len, x.rows);
        SliceParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(off),
            static_cast<uint32_t>(len)
        };
        hal.dispatch(pipe("slice_feat", wgpu_shaders::kSliceFeat), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.rows * len)));
        c.slots[node.out] = y;
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);

        int w_cin  = x.cols;
        int K      = 1;
        int cout_c = w->rows;
        if (w->dims.size() == 3) {
            w_cin  = static_cast<int>(w->dims[0]);
            K      = static_cast<int>(w->dims[1]);
            cout_c = static_cast<int>(w->dims[2]);
        } else if (w->cols > 0 && w_cin > 0 && (w->cols % w_cin) == 0) {
            K = w->cols / w_cin;
        }
        const int stride = std::max(1, node.attr.stride);
        const int pad    = std::max(0, node.attr.padding);
        const int dil    = std::max(1, node.attr.dilation);
        const int groups = std::max(1, node.attr.groups);
        const int eff_k  = (K - 1) * dil + 1;
        const int l_out  = std::max(1, (x.rows + 2 * pad - eff_k) / stride + 1);

        GpuTensor y = alloc_tensor(cout_c, l_out);
        Conv1DParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(l_out),
            static_cast<uint32_t>(cout_c),
            static_cast<uint32_t>(K),
            static_cast<uint32_t>(stride),
            static_cast<uint32_t>(pad),
            static_cast<uint32_t>(dil),
            static_cast<uint32_t>(groups),
            static_cast<uint32_t>(w_cin),
            b ? 1u : 0u,
            0u
        };
        hal.dispatch(pipe("conv1d", wgpu_shaders::kConv1D),
                     {x.buf, w->buf, b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(l_out * cout_c)));
        c.slots[node.out] = y;
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, 1);
        Dim2Params p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), 0u, 0u};
        hal.dispatch(pipe("mean_pool", wgpu_shaders::kMeanPool), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.cols)));
        c.slots[node.out] = y;
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x   = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        GpuTensor y     = alloc_tensor(x.cols, x.rows);
        L2NormParams p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), eps, 0u};
        hal.dispatch(pipe("l2_norm", wgpu_shaders::kL2Norm), {x.buf, y.buf},
                     &p, sizeof(p), static_cast<uint32_t>(x.rows), 1u, 1u);
        c.slots[node.out] = y;
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.rows, x.cols);
        Dim2Params p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), 0u, 0u};
        hal.dispatch(pipe("transpose_2d", wgpu_shaders::kTranspose2D), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.numel())));
        c.slots[node.out] = y;
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        // Write to fresh output buffer to stay strictly alias-free and preserve saved activations in training
        GpuTensor y = alloc_tensor(a.cols, a.rows);
        dispatch_binary(a.buf, b.buf, y.buf, static_cast<uint32_t>(a.numel()),
                        static_cast<uint32_t>(a.cols), static_cast<uint32_t>(b.numel()), 0u, 0u);
        c.slots[node.out] = y;
    }

    // Qwen4 / Cascade stubs (disallowed in capabilities(); CASCADE_GQA_ATTENTION auto-lowers to GQA_ATTENTION)
    void op_HC_EXPAND(const OpNode&, ExecCtx&) {}
    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}
    void op_CASCADE_GQA_ATTENTION(const OpNode& node, ExecCtx& c) { op_GQA_ATTENTION(node, c); }

    // ========================================================================
    // Full GPU Autograd Backward Pass + AdamW / SGD Optimizer Step
    // ========================================================================
    struct SavedOpInputs {
        GpuTensor in0;
        GpuTensor in1;
        GpuTensor in2;
        GpuTensor out;
    };

    bool run_backward_and_optimize(const CompiledIR&                 compiled,
                                   const std::vector<SavedOpInputs>& saved,
                                   const GpuTensor&                  d_logits_in,
                                   BufferHandle                      tokens_buf,
                                   int                               n_tokens,
                                   const TrainConfig&                train_cfg,
                                   float                             max_grad_norm) {
        std::unordered_map<std::string, GpuTensor> slot_grads;
        std::unordered_map<std::string, GpuTensor> weight_grads;

        auto clone_tensor = [&](const GpuTensor& t) -> GpuTensor {
            GpuTensor copy = alloc_tensor(t.cols, t.rows);
            hal.copy_buffer(t.buf, 0, copy.buf, 0, t.numel() * sizeof(float));
            return copy;
        };

        auto accum_slot_grad = [&](const std::string& sname, const GpuTensor& dg, bool can_steal) {
            if (sname.empty() || !dg.buf.valid()) return;
            auto it = slot_grads.find(sname);
            if (it == slot_grads.end()) {
                slot_grads[sname] = can_steal ? dg : clone_tensor(dg);
            } else {
                if (it->second.buf == dg.buf) {
                    GpuTensor sum = alloc_tensor(dg.cols, dg.rows);
                    dispatch_binary(it->second.buf, dg.buf, sum.buf,
                                    static_cast<uint32_t>(dg.numel()),
                                    static_cast<uint32_t>(dg.cols),
                                    static_cast<uint32_t>(dg.numel()), 0u, 0u);
                    it->second = sum;
                } else {
                    dispatch_add_inplace(dg.buf, it->second.buf, static_cast<uint32_t>(dg.numel()), 1.0f);
                }
            }
        };

        auto get_or_alloc_wgrad = [&](const std::string& wname, const GpuWeight& w, bool& is_accum) -> GpuTensor& {
            auto it = weight_grads.find(wname);
            if (it != weight_grads.end()) {
                is_accum = true;
                return it->second;
            }
            is_accum = false;
            GpuTensor g = alloc_tensor(w.cols, w.rows);
            auto [ins, _] = weight_grads.emplace(wname, g);
            return ins->second;
        };

        slot_grads["logits"] = d_logits_in;

        for (int i = static_cast<int>(compiled.ir.ops.size()) - 1; i >= 0; --i) {
            const OpNode&        node = compiled.ir.ops[static_cast<size_t>(i)];
            const SavedOpInputs& sv   = saved[static_cast<size_t>(i)];
            auto git = slot_grads.find(node.out);
            if (git == slot_grads.end()) continue;
            GpuTensor dy = git->second;
            // Remove consumed output grad unless residual overwrote in0 in-place
            if (node.op != OpType::RESIDUAL_ADD) {
                slot_grads.erase(git);
            }

            switch (node.op) {
                case OpType::LINEAR: {
                    const GpuWeight* w = find_weight(node.weight);
                    if (!w || w->dtype != DType::F32) break;
                    const uint32_t M = static_cast<uint32_t>(sv.in0.rows);
                    const uint32_t N = static_cast<uint32_t>(w->rows);
                    const uint32_t K = static_cast<uint32_t>(w->cols);

                    if (!is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        BwdDwParams dp{M, N, K, acc ? 1u : 0u};
                        hal.dispatch(pipe("linear_bwd_dw", wgpu_shaders::kLinearBwdDw),
                                     {dy.buf, sv.in0.buf, gw.buf}, &dp, sizeof(dp),
                                     div_ceil_u32(K, 16u), div_ceil_u32(N, 16u), 1u);
                    }
                    if (!node.bias.empty()) {
                        const GpuWeight* b = find_weight(node.bias);
                        if (b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights)) {
                            bool acc = false;
                            auto& gb = get_or_alloc_wgrad(b->name, *b, acc);
                            BwdDbParams bp{M, N, acc ? 1u : 0u, 0u};
                            hal.dispatch(pipe("linear_bwd_dbias", wgpu_shaders::kLinearBwdDbias),
                                         {dy.buf, gb.buf}, &bp, sizeof(bp), N, 1u, 1u);
                        }
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(static_cast<int>(K), static_cast<int>(M));
                        // dX[M, K] = dY[M, N] @ W[N, K] (transpose_b = false!)
                        dispatch_matmul_f32(dy.buf, w->buf, BufferHandle{}, dx.buf, M, K, N, false, false);
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::RELU:
                case OpType::GELU:
                case OpType::SILU:
                case OpType::SIGMOID:
                case OpType::LOGIT_SOFTCAP: {
                    uint32_t code = 0u;
                    float alpha = 0.0f;
                    if (node.op == OpType::RELU)          code = 0u;
                    else if (node.op == OpType::GELU)     code = 1u;
                    else if (node.op == OpType::SILU)     code = 2u;
                    else if (node.op == OpType::SIGMOID)  code = 3u;
                    else { code = 5u; alpha = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f; }
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    ActBwdParams ap{static_cast<uint32_t>(sv.in0.numel()), code, alpha, 0u};
                    hal.dispatch(pipe("act_bwd", wgpu_shaders::kActBwd), {sv.in0.buf, dy.buf, dx.buf},
                                 &ap, sizeof(ap), grid_1d_256(static_cast<uint32_t>(sv.in0.numel())));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::SWIGLU:
                case OpType::GEGLU: {
                    GpuTensor dgate = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    GpuTensor dup   = alloc_tensor(sv.in1.cols, sv.in1.rows);
                    GluBwdParams gp{static_cast<uint32_t>(sv.in0.numel()),
                                    (node.op == OpType::SWIGLU) ? 0u : 1u, 0u, 0u};
                    hal.dispatch(pipe("glu_bwd", wgpu_shaders::kGluBwd),
                                 {sv.in0.buf, sv.in1.buf, dy.buf, dgate.buf, dup.buf},
                                 &gp, sizeof(gp), grid_1d_256(static_cast<uint32_t>(sv.in0.numel())));
                    accum_slot_grad(node.in0, dgate, true);
                    accum_slot_grad(node.in1, dup, true);
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    // node.out == node.in0: dy stays in slot_grads[node.in0], also flows to node.in1
                    accum_slot_grad(node.in1, dy, false);
                    break;
                }
                case OpType::EW_ADD: {
                    accum_slot_grad(node.in0, dy, false);
                    accum_slot_grad(node.in1, dy, false);
                    break;
                }
                case OpType::EW_MUL: {
                    GpuTensor da = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    GpuTensor db = alloc_tensor(sv.in1.cols, sv.in1.rows);
                    Dim2Params mp{static_cast<uint32_t>(sv.in0.numel()), 0u, 0u, 0u};
                    hal.dispatch(pipe("ew_mul_bwd", wgpu_shaders::kEwMulBwd),
                                 {sv.in0.buf, sv.in1.buf, dy.buf, da.buf, db.buf},
                                 &mp, sizeof(mp), grid_1d_256(static_cast<uint32_t>(sv.in0.numel())));
                    accum_slot_grad(node.in0, da, true);
                    accum_slot_grad(node.in1, db, true);
                    break;
                }
                case OpType::SCALE: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    dispatch_unary(dy.buf, dx.buf, static_cast<uint32_t>(dy.numel()), 11u,
                                   node.attr.scale, w ? w->buf : BufferHandle{});
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::RMS_NORM: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : cfg.get_float("rms_eps", 1e-6f);
                    const int norm_d   = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : sv.in0.cols);
                    const int n_grp    = (norm_d > 0 && (sv.in0.cols % norm_d) == 0) ? (sv.in0.cols / norm_d) : 1;
                    const int g_dim    = sv.in0.cols / n_grp;

                    if (w && w->dtype == DType::F32 && !is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        RmsBwdDwParams dwp{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            static_cast<uint32_t>(g_dim),
                            acc ? 1u : 0u,
                            eps, 0u, 0u, 0u
                        };
                        hal.dispatch(pipe("rms_norm_bwd_dw", wgpu_shaders::kRmsNormBwdDw),
                                     {sv.in0.buf, dy.buf, gw.buf}, &dwp, sizeof(dwp),
                                     grid_1d_256(static_cast<uint32_t>(g_dim)));
                    }
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    RmsNormParams rp{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(sv.in0.cols),
                        static_cast<uint32_t>(g_dim),
                        w ? 1u : 0u,
                        node.attr.add_one_weight ? 1u : 0u,
                        eps, 0u, 0u
                    };
                    hal.dispatch(pipe("rms_norm_bwd_dx", wgpu_shaders::kRmsNormBwdDx),
                                 {sv.in0.buf, w ? w->buf : hal.dummy_buffer(), dy.buf, dx.buf},
                                 &rp, sizeof(rp),
                                 static_cast<uint32_t>(n_grp), static_cast<uint32_t>(sv.in0.rows), 1u);
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::LAYER_NORM: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                    const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    const bool train_w = w && w->dtype == DType::F32 && !is_weight_frozen(w->name, train_cfg.frozen_weights);
                    const bool train_b = b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights);
                    if (train_w || train_b) {
                        bool acc_w = false, acc_b = false;
                        BufferHandle gw_buf = train_w ? get_or_alloc_wgrad(w->name, *w, acc_w).buf : hal.dummy_buffer();
                        BufferHandle gb_buf = train_b ? get_or_alloc_wgrad(b->name, *b, acc_b).buf : hal.dummy_buffer();
                        LnBwdDwDbParams p{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            train_w ? 1u : 0u,
                            train_b ? 1u : 0u,
                            (acc_w || acc_b) ? 1u : 0u,
                            eps, 0u, 0u
                        };
                        hal.dispatch(pipe("ln_bwd_dwdb", wgpu_shaders::kLayerNormBwdDwDb),
                                     {sv.in0.buf, dy.buf, gw_buf, gb_buf}, &p, sizeof(p),
                                     grid_1d_256(static_cast<uint32_t>(sv.in0.cols)));
                    }
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    LnBwdDxParams dxp{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(sv.in0.cols),
                        w ? 1u : 0u, 0u,
                        eps, 0u, 0u, 0u
                    };
                    hal.dispatch(pipe("ln_bwd_dx", wgpu_shaders::kLayerNormBwdDx),
                                 {sv.in0.buf, w ? w->buf : hal.dummy_buffer(), dy.buf, dx.buf},
                                 &dxp, sizeof(dxp), static_cast<uint32_t>(sv.in0.rows), 1u, 1u);
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size())
                                                ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                    const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                                 : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg.get_int("head_dim", 64));
                    const int nh = sv.in0.cols / std::max(1, hd);
                    const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
                    const float rbase   = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f);
                    const float fscale  = cfg.get_float("rope_freq_scale", 1.0f);
                    const GpuWeight* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    RopeParams p{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(nh),
                        static_cast<uint32_t>(hd),
                        static_cast<uint32_t>(rope_dims),
                        0u,
                        node.attr.rope_interleaved ? 1u : 0u,
                        freqs ? 1u : 0u,
                        freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
                        rbase,
                        fscale,
                        1u, 0u // inverse = 1
                    };
                    const uint32_t total_pairs = static_cast<uint32_t>(sv.in0.rows * nh * (hd / 2));
                    hal.dispatch(pipe("rope", wgpu_shaders::kRope),
                                 {dy.buf, freqs ? freqs->buf : hal.dummy_buffer(), dx.buf},
                                 &p, sizeof(p), grid_1d_256(total_pairs));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::CACHE_APPEND:
                case OpType::CACHE_RING:
                case OpType::CACHE_SET: {
                    accum_slot_grad(node.in0, dy, true);
                    break;
                }
                case OpType::GQA_ATTENTION:
                case OpType::BIDIR_ATTENTION: {
                    const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size())
                                                ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                    const int nh   = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg.get_int("n_head", 1));
                    const int nkv  = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, cfg.get_int("n_head_kv", 1));
                    const int hd   = (sh && sh->head_dim > 0) ? sh->head_dim : (sv.in0.cols / nh);
                    const float sc = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                    const uint32_t causal = (node.op == OpType::GQA_ATTENTION) ? 1u : 0u;

                    GpuTensor dq = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    GpuTensor dk = alloc_tensor(sv.in1.cols, sv.in1.rows);
                    GpuTensor dv = alloc_tensor(sv.in2.cols, sv.in2.rows);
                    AttnBwdParams ap{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(nh),
                        static_cast<uint32_t>(nkv),
                        static_cast<uint32_t>(hd),
                        causal, sc, 0u, 0u
                    };
                    hal.dispatch(pipe("attn_bwd_dq", wgpu_shaders::kAttentionBwdDq),
                                 {sv.in0.buf, sv.in1.buf, sv.in2.buf, dy.buf, dq.buf},
                                 &ap, sizeof(ap), static_cast<uint32_t>(nh), static_cast<uint32_t>(sv.in0.rows), 1u);
                    hal.dispatch(pipe("attn_bwd_dkv", wgpu_shaders::kAttentionBwdDkv),
                                 {sv.in0.buf, sv.in1.buf, sv.in2.buf, dy.buf, dk.buf, dv.buf},
                                 &ap, sizeof(ap), static_cast<uint32_t>(nkv), static_cast<uint32_t>(sv.in1.rows), 1u);
                    accum_slot_grad(node.in0, dq, true);
                    accum_slot_grad(node.in1, dk, true);
                    accum_slot_grad(node.in2, dv, true);
                    break;
                }
                case OpType::EMBEDDING: {
                    const GpuWeight* w = find_weight(node.weight);
                    if (w && w->dtype == DType::F32 && tokens_buf.valid() && n_tokens > 0 &&
                        !is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        if (!acc) {
                            hal.clear_buffer(gw.buf, 0, gw.numel() * sizeof(float));
                        }
                        EmbParams ep{
                            static_cast<uint32_t>(n_tokens),
                            static_cast<uint32_t>(w->cols),
                            static_cast<uint32_t>(w->rows),
                            0u
                        };
                        hal.dispatch(pipe("emb_bwd", wgpu_shaders::kEmbeddingBwd),
                                     {tokens_buf, dy.buf, gw.buf}, &ep, sizeof(ep),
                                     grid_1d_256(static_cast<uint32_t>(w->cols)));
                    }
                    break;
                }
                case OpType::TRANSPOSE: {
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    Dim2Params tp{static_cast<uint32_t>(dy.rows), static_cast<uint32_t>(dy.cols), 0u, 0u};
                    hal.dispatch(pipe("transpose_2d", wgpu_shaders::kTranspose2D), {dy.buf, dx.buf},
                                 &tp, sizeof(tp), grid_1d_256(static_cast<uint32_t>(dy.numel())));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::SPATIAL_MERGE: {
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    hal.copy_buffer(dy.buf, 0, dx.buf, 0, dy.numel() * sizeof(float));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                default:
                    break;
            }
        }

        // Optional global gradient norm clipping on GPU
        float grad_scale = 1.0f;
        if (max_grad_norm > 0.0f && !weight_grads.empty()) {
            double total_sq = 0.0;
            constexpr uint32_t kNormWg = 64u;
            ensure_buf(d_norm_part, kNormWg * sizeof(float), "llmoo_norm_part");
            std::vector<float> h_part(kNormWg, 0.0f);
            for (const auto& [pname, g] : weight_grads) {
                if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
                const uint32_t n = static_cast<uint32_t>(g.numel());
                const uint32_t gx = std::min(kNormWg, div_ceil_u32(n, 256u));
                GradNormParams np{n, 0u, 0u, 0u};
                hal.dispatch(pipe("grad_norm_sq", wgpu_shaders::kGradNormSq),
                             {g.buf, d_norm_part}, &np, sizeof(np), gx, 1u, 1u);
                if (!hal.read_buffer(d_norm_part, h_part.data(), gx * sizeof(float), 0)) return false;
                for (uint32_t k = 0; k < gx; ++k) total_sq += static_cast<double>(h_part[k]);
            }
            const double norm = std::sqrt(total_sq);
            if (norm > static_cast<double>(max_grad_norm) && norm > 1e-12) {
                grad_scale = static_cast<float>(static_cast<double>(max_grad_norm) / norm);
            }
        }

        // Optimizer update on GPU (AdamW / SGD)
        adam_step += 1;
        const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step));
        const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step));

        for (const auto& [pname, g] : weight_grads) {
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            auto wit = weights.find(pname);
            if (wit == weights.end() || wit->second.dtype != DType::F32) continue;
            auto& w = wit->second;
            const uint32_t n = static_cast<uint32_t>(w.numel);

            if (train_cfg.optimizer == OptimizerType::SGD) {
                SgdParams sp{n, 0u, train_cfg.lr, train_cfg.weight_decay, 0.0f, grad_scale, 0u, 0u};
                hal.dispatch(pipe("sgd_step", wgpu_shaders::kSgd),
                             {g.buf, w.buf, hal.dummy_buffer()}, &sp, sizeof(sp), grid_1d_256(n));
            } else {
                auto& mb = adam_m[pname];
                auto& vb = adam_v[pname];
                if (!mb.valid()) {
                    mb = hal.create_buffer(w.numel * sizeof(float), wgpu_hal::BUF_DEFAULT, "llmoo_adam_m");
                    hal.clear_buffer(mb);
                }
                if (!vb.valid()) {
                    vb = hal.create_buffer(w.numel * sizeof(float), wgpu_hal::BUF_DEFAULT, "llmoo_adam_v");
                    hal.clear_buffer(vb);
                }
                AdamWParams ap{
                    n, 0u,
                    train_cfg.lr,
                    train_cfg.weight_decay,
                    train_cfg.beta1,
                    train_cfg.beta2,
                    train_cfg.eps,
                    bc1, bc2, grad_scale,
                    0u, 0u
                };
                hal.dispatch(pipe("adamw_step", wgpu_shaders::kAdamW),
                             {g.buf, w.buf, mb, vb}, &ap, sizeof(ap), grid_1d_256(n));
            }
        }
        return true;
    }

    int resolve_input_dim(const CompiledIR& compiled) const {
        if (auto it = compiled.slot_feature_dims.find("inputs");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            return it->second;
        }
        return cfg.get_any_or<int>({"input_dim", "in_dim"}, 0);
    }

    bool execute_tokens_internal(const CompiledIR&           compiled,
                                 const std::vector<int32_t>& tokens,
                                 int                         n_past,
                                 GpuTensor&                  out_logits_tensor) {
        if (!hal.is_ready() || tokens.empty()) return false;
        const size_t tok_bytes = tokens.size() * sizeof(int32_t);
        ensure_buf(d_tokens, tok_bytes, "llmoo_tokens");
        if (!hal.write_buffer(d_tokens, tokens.data(), tok_bytes, 0)) return false;

        ExecCtx ctx;
        ctx.batch      = static_cast<int>(tokens.size());
        ctx.n_past     = n_past;
        ctx.tokens_buf = d_tokens;
        ctx.n_tokens   = static_cast<int>(tokens.size());
        ctx.compiled   = &compiled;

        const int slice_op = (tokens.size() > 1 && compiled.prefill_last_token_slice_op > 0 &&
                              !compiled.slice_live_slots.empty())
                                 ? compiled.prefill_last_token_slice_op
                                 : -1;

        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            if (static_cast<int>(i) == slice_op) {
                for (const auto& sname : compiled.slice_live_slots) {
                    auto sit = ctx.slots.find(sname);
                    if (sit != ctx.slots.end() && !sit->second.is_cache && sit->second.rows > 1) {
                        const auto& src = sit->second;
                        GpuTensor last  = alloc_tensor(src.cols, 1);
                        const size_t row_bytes = static_cast<size_t>(src.cols) * sizeof(float);
                        const size_t src_off   = static_cast<size_t>(src.rows - 1) * row_bytes;
                        hal.copy_buffer(src.buf, src_off, last.buf, 0, row_bytes);
                        sit->second = last;
                    }
                }
                ctx.n_past += static_cast<int>(tokens.size()) - 1;
            }
            ctx.op_idx = i;
            dispatch_op(*this, compiled.ir.ops[i], ctx);
        }

        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) return false;
        out_logits_tensor = it->second;
        return true;
    }
};

// ============================================================================
// WgpuBackend Public Methods
// ============================================================================

WgpuBackend::WgpuBackend() : impl_(std::make_unique<Impl>()) {}
WgpuBackend::~WgpuBackend() = default;

const char* WgpuBackend::name() const {
    return impl_->name_str.c_str();
}

wgpu_hal::WgpuHal& WgpuBackend::hal() noexcept { return impl_->hal; }
const wgpu_hal::WgpuHal& WgpuBackend::hal() const noexcept { return impl_->hal; }

TargetCapabilities WgpuBackend::capabilities() const {
    TargetCapabilities caps;
    caps.target_name        = impl_->name_str;
    caps.supported_ops_mask = 0;
    caps.allow_op(OpType::EMBEDDING);
    caps.allow_op(OpType::RMS_NORM);
    caps.allow_op(OpType::LINEAR);
    caps.allow_op(OpType::ROPE_NEOX);
    caps.allow_op(OpType::CACHE_APPEND);
    caps.allow_op(OpType::CACHE_RING);
    caps.allow_op(OpType::CACHE_SET);
    caps.allow_op(OpType::GQA_ATTENTION);
    caps.allow_op(OpType::BIDIR_ATTENTION);
    caps.allow_op(OpType::SWIGLU);
    caps.allow_op(OpType::GEGLU);
    caps.allow_op(OpType::LAYER_NORM);
    caps.allow_op(OpType::SLICE_QKV);
    caps.allow_op(OpType::SPATIAL_MERGE);
    caps.allow_op(OpType::LOGIT_SOFTCAP);
    caps.allow_op(OpType::RELU);
    caps.allow_op(OpType::GELU);
    caps.allow_op(OpType::SILU);
    caps.allow_op(OpType::SIGMOID);
    caps.allow_op(OpType::EW_MUL);
    caps.allow_op(OpType::EW_ADD);
    caps.allow_op(OpType::SCALE);
    caps.allow_op(OpType::SLICE);
    caps.allow_op(OpType::CONV1D);
    caps.allow_op(OpType::CROSS_ATTENTION);
    caps.allow_op(OpType::MEAN_POOL);
    caps.allow_op(OpType::L2_NORM);
    caps.allow_op(OpType::TRANSPOSE);
    caps.allow_op(OpType::RESIDUAL_ADD);
    caps.preferred_kv_dtype = DType::F32;
    caps.fast_quant_mask    = dtype_bit(DType::F32) | dtype_bit(DType::F16) | dtype_bit(DType::BF16) |
                              dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) |
                              dtype_bit(DType::Q4_K) | dtype_bit(DType::Q6_K);
    return caps;
}

HardwareSpec WgpuBackend::hardware_spec() const {
    HardwareSpec hw;
    hw.device_name         = impl_->name_str;
    hw.peak_bw_gbps        = 200.0;
    hw.sustained_bw_gbps   = 150.0;
    hw.peak_compute_tflops = 10.0;
    hw.compute_units       = 16;
    hw.vram_bytes          = impl_->hal.limits().max_buffer_size;
    return hw;
}

bool WgpuBackend::load_gguf(const char*     gguf_path,
                            int             max_ctx,
                            ModelConfig&    out_cfg,
                            VocabData&      out_vocab,
                            TensorShapeMap& out_weight_shapes) {
    if (!impl_->hal.is_ready() || !gguf_path) return false;

    cuda_detail::GgufFile gf;
    if (!cuda_detail::parse_gguf_header(gguf_path, gf)) {
        std::fprintf(stderr, "[llmoo/wgpu] Failed to parse GGUF: %s\n", gguf_path);
        return false;
    }

    cuda_detail::populate_model_config(gf, impl_->cfg, std::max(32, max_ctx));
    out_cfg = impl_->cfg;

    out_vocab = VocabData{};
    if (auto it = gf.kv_str_arr.find("tokenizer.ggml.tokens"); it != gf.kv_str_arr.end()) {
        out_vocab.tokens = it->second;
    }
    if (auto it = gf.kv_str_arr.find("tokenizer.ggml.merges"); it != gf.kv_str_arr.end()) {
        out_vocab.merges = it->second;
    }
    if (auto it = gf.kv_f32_arr.find("tokenizer.ggml.scores"); it != gf.kv_f32_arr.end()) {
        out_vocab.scores = it->second;
    }
    if (auto it = gf.kv_i32_arr.find("tokenizer.ggml.token_type"); it != gf.kv_i32_arr.end()) {
        out_vocab.token_types = it->second;
    }
    out_vocab.bos_id = impl_->cfg.get_int("bos_id", 151643);
    out_vocab.eos_id = impl_->cfg.get_int("eos_id", 151645);

    FILE* fp = std::fopen(gguf_path, "rb");
    if (!fp) return false;

    impl_->release_weights_and_opt();
    out_weight_shapes.clear();

    std::vector<uint8_t> raw_buf;
    std::vector<float>   f32_tmp;

    for (const auto& ti : gf.tensors) {
        const DType dt = ggml_type_to_dtype(ti.type);
        if (dt == DType::UNKNOWN) {
            std::fprintf(stderr, "[llmoo/wgpu] Unsupported GGUF tensor type %u for '%s'\n",
                         static_cast<unsigned>(ti.type), ti.name.c_str());
            std::fclose(fp);
            return false;
        }
        const size_t nbytes = ti.nbytes();
        const size_t numel  = static_cast<size_t>(ti.numel());
        raw_buf.resize(nbytes);
        if (std::fseek(fp, static_cast<long>(gf.data_offset + ti.offset), SEEK_SET) != 0 ||
            (nbytes > 0 && std::fread(raw_buf.data(), 1, nbytes, fp) != nbytes)) {
            std::fclose(fp);
            return false;
        }

        GpuWeight gw;
        gw.name = ti.name;
        gw.dims = ti.dims;
        if (ti.dims.size() == 1) {
            gw.cols = static_cast<int>(ti.dims[0]);
            gw.rows = 1;
        } else if (ti.dims.size() == 2) {
            gw.cols = static_cast<int>(ti.dims[0]);
            gw.rows = static_cast<int>(ti.dims[1]);
        } else if (ti.dims.size() == 3) {
            gw.cols = static_cast<int>(ti.dims[0] * ti.dims[1]);
            gw.rows = static_cast<int>(ti.dims[2]);
        } else {
            std::fclose(fp);
            return false;
        }
        gw.numel = numel;

        // Keep 1D tensors (norms, biases, rope_freqs, scalars) in F32 for universal WGSL shader access;
        // Keep 2D weights in native quantized format (F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K) for GPU dequant-in-shader!
        const bool keep_native_quant = (ti.dims.size() == 2) &&
                                       (dt == DType::F32 || dt == DType::F16 || dt == DType::BF16 ||
                                        dt == DType::Q8_0 || dt == DType::Q4_0 ||
                                        dt == DType::Q4_K || dt == DType::Q6_K);
        if (keep_native_quant) {
            gw.dtype     = dt;
            gw.raw_bytes = nbytes;
            gw.buf       = impl_->hal.create_buffer(nbytes, wgpu_hal::BUF_DEFAULT, ti.name.c_str());
            if (!gw.buf.valid() || !impl_->hal.write_buffer(gw.buf, raw_buf.data(), nbytes, 0)) {
                std::fclose(fp);
                return false;
            }
        } else {
            if (!dequantize_host_to_f32(dt, raw_buf.data(), numel, f32_tmp)) {
                std::fclose(fp);
                return false;
            }
            gw.dtype     = DType::F32;
            gw.raw_bytes = numel * sizeof(float);
            gw.buf       = impl_->hal.create_buffer(gw.raw_bytes, wgpu_hal::BUF_DEFAULT, ti.name.c_str());
            if (!gw.buf.valid() || !impl_->hal.write_buffer(gw.buf, f32_tmp.data(), gw.raw_bytes, 0)) {
                std::fclose(fp);
                return false;
            }
        }

        out_weight_shapes[ti.name] = TensorShape{ti.dims, gw.dtype, gw.raw_bytes};
        impl_->weight_order.push_back(ti.name);
        impl_->weights[ti.name] = std::move(gw);
    }

    std::fclose(fp);
    return true;
}

bool WgpuBackend::load_raw_tensors(const ModelConfig&                    cfg,
                                   const std::vector<WgpuRawTensorDesc>& tensors,
                                   TensorShapeMap&                       out_weight_shapes) {
    if (!impl_->hal.is_ready()) return false;
    impl_->cfg = cfg;
    impl_->release_weights_and_opt();
    out_weight_shapes.clear();

    std::vector<float> f32_tmp;
    for (const auto& td : tensors) {
        if (td.name.empty() || td.dims.empty() || (!td.data && td.nbytes > 0)) return false;
        GpuWeight gw;
        gw.name = td.name;
        gw.dims = td.dims;
        int64_t numel64 = 1;
        for (int64_t d : td.dims) numel64 *= d;
        gw.numel = static_cast<size_t>(std::max<int64_t>(0, numel64));

        if (td.dims.size() == 1) {
            gw.cols = static_cast<int>(td.dims[0]);
            gw.rows = 1;
        } else if (td.dims.size() == 2) {
            gw.cols = static_cast<int>(td.dims[0]);
            gw.rows = static_cast<int>(td.dims[1]);
        } else if (td.dims.size() == 3) {
            gw.cols = static_cast<int>(td.dims[0] * td.dims[1]);
            gw.rows = static_cast<int>(td.dims[2]);
        } else {
            return false;
        }

        const size_t expected_bytes = (td.nbytes > 0) ? td.nbytes : dtype_nbytes(td.dtype, gw.numel);
        const bool keep_native_quant = (td.dims.size() == 2) &&
                                       (td.dtype == DType::F32 || td.dtype == DType::F16 || td.dtype == DType::BF16 ||
                                        td.dtype == DType::Q8_0 || td.dtype == DType::Q4_0 ||
                                        td.dtype == DType::Q4_K || td.dtype == DType::Q6_K);
        if (keep_native_quant) {
            gw.dtype     = td.dtype;
            gw.raw_bytes = expected_bytes;
            gw.buf       = impl_->hal.create_buffer(expected_bytes, wgpu_hal::BUF_DEFAULT, td.name.c_str());
            if (!gw.buf.valid() || !impl_->hal.write_buffer(gw.buf, td.data, expected_bytes, 0)) return false;
        } else {
            if (!dequantize_host_to_f32(td.dtype, static_cast<const uint8_t*>(td.data), gw.numel, f32_tmp)) {
                return false;
            }
            gw.dtype     = DType::F32;
            gw.raw_bytes = gw.numel * sizeof(float);
            gw.buf       = impl_->hal.create_buffer(gw.raw_bytes, wgpu_hal::BUF_DEFAULT, td.name.c_str());
            if (!gw.buf.valid() || !impl_->hal.write_buffer(gw.buf, f32_tmp.data(), gw.raw_bytes, 0)) return false;
        }

        out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
        impl_->weight_order.push_back(td.name);
        impl_->weights[td.name] = std::move(gw);
    }
    return true;
}

bool WgpuBackend::read_all_weights_f32(
    std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>>& out) const {
    out.clear();
    if (!impl_->hal.is_ready() || impl_->weight_order.empty()) return false;
    out.reserve(impl_->weight_order.size());

    std::vector<uint8_t> raw_tmp;
    for (const auto& wname : impl_->weight_order) {
        auto it = impl_->weights.find(wname);
        if (it == impl_->weights.end()) return false;
        const auto& gw = it->second;
        std::vector<float> vals(gw.numel, 0.0f);
        if (gw.dtype == DType::F32) {
            if (gw.numel > 0 && !impl_->hal.read_buffer(gw.buf, vals.data(), gw.numel * sizeof(float), 0)) {
                return false;
            }
        } else {
            raw_tmp.resize(gw.raw_bytes);
            if (gw.raw_bytes > 0 && !impl_->hal.read_buffer(gw.buf, raw_tmp.data(), gw.raw_bytes, 0)) {
                return false;
            }
            if (!dequantize_host_to_f32(gw.dtype, raw_tmp.data(), gw.numel, vals)) return false;
        }
        out.emplace_back(gw.name, gw.dims, std::move(vals));
    }
    return true;
}

bool WgpuBackend::init_empty(const ModelConfig&            cfg,
                             const std::vector<ParamSpec>& params,
                             uint64_t                      seed,
                             TensorShapeMap&               out_weight_shapes) {
    if (!impl_->hal.is_ready()) return false;
    impl_->cfg = cfg;
    impl_->release_weights_and_opt();
    out_weight_shapes.clear();

    std::mt19937_64 rng(seed);
    std::vector<float> host_data;

    for (const auto& p : params) {
        GpuWeight gw;
        gw.name  = p.name;
        gw.dims  = p.shape;
        gw.dtype = DType::F32;

        if (p.shape.size() == 1) {
            gw.cols = static_cast<int>(p.shape[0]);
            gw.rows = 1;
        } else if (p.shape.size() == 2) {
            gw.cols = static_cast<int>(p.shape[0]);
            gw.rows = static_cast<int>(p.shape[1]);
        } else if (p.shape.size() == 3) {
            gw.cols = static_cast<int>(p.shape[0] * p.shape[1]);
            gw.rows = static_cast<int>(p.shape[2]);
        } else {
            return false;
        }

        gw.numel     = static_cast<size_t>(gw.rows) * static_cast<size_t>(gw.cols);
        gw.raw_bytes = gw.numel * sizeof(float);
        host_data.assign(gw.numel, 0.0f);

        const float fan_in  = static_cast<float>(std::max(1, gw.cols));
        const float fan_out = static_cast<float>(std::max(1, gw.rows));
        if (p.init == InitType::HeNormal) {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::XavierUniform) {
            const float lim = std::sqrt(6.0f / (fan_in + fan_out));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::Ones) {
            std::fill(host_data.begin(), host_data.end(), 1.0f);
        } else if (p.init == InitType::Normal) {
            std::normal_distribution<float> dist(0.0f, 0.02f);
            for (float& v : host_data) v = dist(rng);
        }

        gw.buf = impl_->hal.create_buffer(gw.raw_bytes, wgpu_hal::BUF_DEFAULT, p.name.c_str());
        if (!gw.buf.valid() || !impl_->hal.write_buffer(gw.buf, host_data.data(), gw.raw_bytes, 0)) {
            return false;
        }

        out_weight_shapes[p.name] = TensorShape{p.shape, DType::F32, gw.raw_bytes};
        impl_->weight_order.push_back(p.name);
        impl_->weights[p.name] = std::move(gw);
    }
    return true;
}

bool WgpuBackend::init_caches(const CompiledIR& compiled) {
    if (!impl_->hal.is_ready()) return false;
    impl_->release_caches();
    for (const auto& spec : compiled.caches) {
        GpuCacheBank bank;
        bank.spec = spec;
        const size_t layer_bytes = static_cast<size_t>(spec.length) *
                                   static_cast<size_t>(spec.feature_dim) * sizeof(float);
        bank.layers.resize(static_cast<size_t>(spec.n_layers));
        bank.filled.assign(static_cast<size_t>(spec.n_layers), 0);
        for (int l = 0; l < spec.n_layers; ++l) {
            bank.layers[static_cast<size_t>(l)] =
                impl_->hal.create_buffer(layer_bytes, wgpu_hal::BUF_DEFAULT, spec.name.c_str());
            if (!bank.layers[static_cast<size_t>(l)].valid()) return false;
            impl_->hal.clear_buffer(bank.layers[static_cast<size_t>(l)]);
        }
        impl_->caches.emplace(spec.name, std::move(bank));
    }
    return impl_->hal.submit(false);
}

void WgpuBackend::reset_caches() {
    for (auto& [_, bank] : impl_->caches) {
        for (auto& b : bank.layers) impl_->hal.clear_buffer(b);
        std::fill(bank.filled.begin(), bank.filled.end(), 0);
    }
    impl_->hal.submit(false);
}

void WgpuBackend::truncate_caches(int n_past) {
    for (auto& [_, bank] : impl_->caches) {
        for (auto& f : bank.filled) f = std::min(f, std::max(0, n_past));
    }
}

bool WgpuBackend::execute(const CompiledIR&           compiled,
                          const std::vector<int32_t>& tokens,
                          int                         n_past,
                          std::vector<float>&         out_logits) {
    impl_->hal.clear_error();
    GpuTensor logits_t;
    if (!impl_->execute_tokens_internal(compiled, tokens, n_past, logits_t)) {
        impl_->scratch.release_all();
        return false;
    }

    const int    cols      = logits_t.cols;
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t last_off  = static_cast<size_t>(logits_t.rows - 1) * row_bytes;
    out_logits.resize(static_cast<size_t>(cols));
    const bool ok = impl_->hal.read_buffer(logits_t.buf, out_logits.data(), row_bytes, last_off);
    impl_->scratch.release_all();
    return ok && !impl_->hal.has_error();
}

bool WgpuBackend::execute_greedy(const CompiledIR&           compiled,
                                 const std::vector<int32_t>& tokens,
                                 int                         n_past,
                                 int32_t&                    out_next_token) {
    impl_->hal.clear_error();
    GpuTensor logits_t;
    if (!impl_->execute_tokens_internal(compiled, tokens, n_past, logits_t)) {
        impl_->scratch.release_all();
        return false;
    }
    const uint32_t off = static_cast<uint32_t>((logits_t.rows - 1) * logits_t.cols);
    const uint32_t len = static_cast<uint32_t>(logits_t.cols);
    ArgmaxParams ap{off, len, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("argmax", wgpu_shaders::kArgmax),
                        {logits_t.buf, impl_->d_argmax}, &ap, sizeof(ap), 1u, 1u, 1u);
    int32_t best = 0;
    const bool ok = impl_->hal.read_buffer(impl_->d_argmax, &best, sizeof(int32_t), 0);
    impl_->scratch.release_all();
    if (!ok || impl_->hal.has_error()) return false;
    out_next_token = best;
    return true;
}

bool WgpuBackend::forward_batch(const CompiledIR&         compiled,
                                const std::vector<float>& inputs,
                                int                       batch_size,
                                std::vector<float>&       out_logits) {
    if (!impl_->hal.is_ready() || batch_size <= 0) return false;
    const int in_dim = impl_->resolve_input_dim(compiled);
    if (in_dim <= 0) return false;
    const size_t in_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float);
    if (inputs.size() * sizeof(float) < in_bytes) return false;

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_inputs, in_bytes, "llmoo_inputs");
    if (!impl_->hal.write_buffer(impl_->d_inputs, inputs.data(), in_bytes, 0)) return false;

    Impl::ExecCtx ctx;
    ctx.batch    = batch_size;
    ctx.compiled = &compiled;
    ctx.slots["inputs"] = GpuTensor{in_dim, batch_size, impl_->d_inputs, false, 0};

    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        ctx.op_idx = i;
        dispatch_op(*impl_, compiled.ir.ops[i], ctx);
    }

    auto it = ctx.slots.find("logits");
    if (it == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const auto& lt = it->second;
    out_logits.resize(lt.numel());
    const bool ok = impl_->hal.read_buffer(lt.buf, out_logits.data(), lt.numel() * sizeof(float), 0);
    impl_->scratch.release_all();
    return ok && !impl_->hal.has_error();
}

bool WgpuBackend::train_step(const CompiledIR&           compiled,
                             const std::vector<float>&   inputs,
                             const std::vector<int32_t>& labels,
                             int                         batch_size,
                             const TrainConfig&          train_cfg,
                             TrainMetrics&               out_metrics) {
    if (!impl_->hal.is_ready() || batch_size <= 0) return false;
    if (static_cast<int>(labels.size()) < batch_size) return false;
    const int in_dim = impl_->resolve_input_dim(compiled);
    if (in_dim <= 0) return false;

    const size_t in_bytes  = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float);
    const size_t lbl_bytes = static_cast<size_t>(batch_size) * sizeof(int32_t);
    if (inputs.size() * sizeof(float) < in_bytes) return false;

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_inputs, in_bytes, "llmoo_train_in");
    impl_->ensure_buf(impl_->d_labels, lbl_bytes, "llmoo_train_lbl");
    impl_->ensure_buf(impl_->d_losses, static_cast<size_t>(batch_size) * sizeof(float), "llmoo_train_loss");
    impl_->ensure_buf(impl_->d_corrects, static_cast<size_t>(batch_size) * sizeof(uint32_t), "llmoo_train_corr");

    if (!impl_->hal.write_buffer(impl_->d_inputs, inputs.data(), in_bytes, 0)) return false;
    if (!impl_->hal.write_buffer(impl_->d_labels, labels.data(), lbl_bytes, 0)) return false;

    // 1. Forward pass on GPU saving op inputs for backward
    Impl::ExecCtx ctx;
    ctx.batch       = batch_size;
    ctx.is_training = true;
    ctx.compiled    = &compiled;
    ctx.slots["inputs"] = GpuTensor{in_dim, batch_size, impl_->d_inputs, false, 0};

    std::vector<Impl::SavedOpInputs> saved(compiled.ir.ops.size());
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        ctx.op_idx = i;
        if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
        if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
        if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
        dispatch_op(*impl_, node, ctx);
        if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
    }

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const GpuTensor& logits = lit->second;
    const uint32_t rows = static_cast<uint32_t>(logits.rows);
    const uint32_t cols = static_cast<uint32_t>(logits.cols);

    int valid_cnt = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (labels[r] >= 0 && static_cast<uint32_t>(labels[r]) < cols) ++valid_cnt;
    }
    const float inv_scale = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

    // 2. Softmax + Cross-Entropy forward & dLogits on GPU
    GpuTensor dlogits = impl_->alloc_tensor(logits.cols, logits.rows);
    const uint32_t gx = std::min<uint32_t>(rows, 32768u);
    const uint32_t gy = div_ceil_u32(rows, gx);
    CeParams cep{rows, cols, inv_scale, -1, gx, 0u, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("cross_entropy_fwd_bwd", wgpu_shaders::kCrossEntropyFwdBwd),
                        {logits.buf, impl_->d_labels, dlogits.buf, impl_->d_losses, impl_->d_corrects},
                        &cep, sizeof(cep), gx, gy, 1u);

    // 3. Full GPU backward + AdamW/SGD update (all batched in same submission!)
    if (!impl_->run_backward_and_optimize(compiled, saved, dlogits, BufferHandle{}, 0, train_cfg, 0.0f)) {
        impl_->scratch.release_all();
        return false;
    }

    // 4. Single batched GPU flush + tiny loss/correct readback
    std::vector<float>    h_losses(rows, 0.0f);
    std::vector<uint32_t> h_corrs(rows, 0u);
    const bool ok1 = impl_->hal.read_buffer(impl_->d_losses, h_losses.data(), rows * sizeof(float), 0);
    const bool ok2 = impl_->hal.read_buffer(impl_->d_corrects, h_corrs.data(), rows * sizeof(uint32_t), 0);
    impl_->scratch.release_all();
    if (!ok1 || !ok2 || impl_->hal.has_error()) return false;

    double sum_loss = 0.0;
    int    correct  = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        sum_loss += static_cast<double>(h_losses[r]);
        correct  += static_cast<int>(h_corrs[r]);
    }
    out_metrics.total    = valid_cnt;
    out_metrics.correct  = correct;
    out_metrics.loss     = (valid_cnt > 0) ? (sum_loss / static_cast<double>(valid_cnt)) : 0.0;
    out_metrics.accuracy = (valid_cnt > 0) ? (static_cast<double>(correct) / static_cast<double>(valid_cnt)) : 0.0;
    return true;
}

bool WgpuBackend::train_step_tokens(const CompiledIR&           compiled,
                                    const std::vector<int32_t>& tokens,
                                    const std::vector<int32_t>& targets,
                                    const TrainConfig&          train_cfg,
                                    TrainMetrics&               out_metrics,
                                    float                       max_grad_norm) {
    if (!impl_->hal.is_ready() || tokens.empty() || targets.size() != tokens.size()) return false;
    const uint32_t L = static_cast<uint32_t>(tokens.size());

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_tokens, L * sizeof(int32_t), "llmoo_lm_tokens");
    impl_->ensure_buf(impl_->d_labels, L * sizeof(int32_t), "llmoo_lm_targets");
    impl_->ensure_buf(impl_->d_losses, L * sizeof(float), "llmoo_lm_losses");
    impl_->ensure_buf(impl_->d_corrects, L * sizeof(uint32_t), "llmoo_lm_corrs");

    if (!impl_->hal.write_buffer(impl_->d_tokens, tokens.data(), L * sizeof(int32_t), 0)) return false;
    if (!impl_->hal.write_buffer(impl_->d_labels, targets.data(), L * sizeof(int32_t), 0)) return false;

    Impl::ExecCtx ctx;
    ctx.batch       = static_cast<int>(L);
    ctx.n_past      = 0;
    ctx.is_training = true;
    ctx.tokens_buf  = impl_->d_tokens;
    ctx.n_tokens    = static_cast<int>(L);
    ctx.compiled    = &compiled;

    std::vector<Impl::SavedOpInputs> saved(compiled.ir.ops.size());
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        ctx.op_idx = i;
        if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
        if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
        if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
        dispatch_op(*impl_, node, ctx);
        if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
    }

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const GpuTensor& logits = lit->second;
    const uint32_t rows = static_cast<uint32_t>(logits.rows);
    const uint32_t cols = static_cast<uint32_t>(logits.cols);

    int valid_cnt = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (targets[r] >= 0 && static_cast<uint32_t>(targets[r]) < cols) ++valid_cnt;
    }
    const float inv_scale = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

    GpuTensor dlogits = impl_->alloc_tensor(logits.cols, logits.rows);
    const uint32_t gx = std::min<uint32_t>(rows, 32768u);
    const uint32_t gy = div_ceil_u32(rows, gx);
    CeParams cep{rows, cols, inv_scale, -1, gx, 0u, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("cross_entropy_fwd_bwd", wgpu_shaders::kCrossEntropyFwdBwd),
                        {logits.buf, impl_->d_labels, dlogits.buf, impl_->d_losses, impl_->d_corrects},
                        &cep, sizeof(cep), gx, gy, 1u);

    if (!impl_->run_backward_and_optimize(compiled, saved, dlogits, impl_->d_tokens,
                                          static_cast<int>(L), train_cfg, max_grad_norm)) {
        impl_->scratch.release_all();
        return false;
    }

    std::vector<float>    h_losses(rows, 0.0f);
    std::vector<uint32_t> h_corrs(rows, 0u);
    const bool ok1 = impl_->hal.read_buffer(impl_->d_losses, h_losses.data(), rows * sizeof(float), 0);
    const bool ok2 = impl_->hal.read_buffer(impl_->d_corrects, h_corrs.data(), rows * sizeof(uint32_t), 0);
    impl_->scratch.release_all();
    if (!ok1 || !ok2 || impl_->hal.has_error()) return false;

    double sum_loss = 0.0;
    int    correct  = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        sum_loss += static_cast<double>(h_losses[r]);
        correct  += static_cast<int>(h_corrs[r]);
    }
    out_metrics.total    = valid_cnt;
    out_metrics.correct  = correct;
    out_metrics.loss     = (valid_cnt > 0) ? (sum_loss / static_cast<double>(valid_cnt)) : 0.0;
    out_metrics.accuracy = (valid_cnt > 0) ? (static_cast<double>(correct) / static_cast<double>(valid_cnt)) : 0.0;
    return true;
}

bool WgpuBackend::train_step_mse(const CompiledIR&         compiled,
                                 const std::vector<float>& inputs,
                                 const std::vector<float>& targets,
                                 int                       batch_size,
                                 const TrainConfig&        train_cfg,
                                 TrainMetrics&             out_metrics,
                                 float                     max_grad_norm) {
    if (!impl_->hal.is_ready() || batch_size <= 0) return false;
    const int in_dim = impl_->resolve_input_dim(compiled);
    if (in_dim <= 0) return false;

    const size_t in_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float);
    if (inputs.size() * sizeof(float) < in_bytes) return false;

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_inputs, in_bytes, "llmoo_mse_in");
    if (!impl_->hal.write_buffer(impl_->d_inputs, inputs.data(), in_bytes, 0)) return false;

    Impl::ExecCtx ctx;
    ctx.batch       = batch_size;
    ctx.is_training = true;
    ctx.compiled    = &compiled;
    ctx.slots["inputs"] = GpuTensor{in_dim, batch_size, impl_->d_inputs, false, 0};

    std::vector<Impl::SavedOpInputs> saved(compiled.ir.ops.size());
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        ctx.op_idx = i;
        if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
        if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
        if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
        dispatch_op(*impl_, node, ctx);
        if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
    }

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const GpuTensor& pred = lit->second;
    const uint32_t n = static_cast<uint32_t>(pred.numel());
    if (targets.size() < n) {
        impl_->scratch.release_all();
        return false;
    }

    impl_->ensure_buf(impl_->d_targets, n * sizeof(float), "llmoo_mse_tgt");
    impl_->ensure_buf(impl_->d_losses, n * sizeof(float), "llmoo_mse_sqerr");
    if (!impl_->hal.write_buffer(impl_->d_targets, targets.data(), n * sizeof(float), 0)) {
        impl_->scratch.release_all();
        return false;
    }

    GpuTensor dpred = impl_->alloc_tensor(pred.cols, pred.rows);
    MseParams mp{n, (n > 0u) ? (1.0f / static_cast<float>(n)) : 0.0f, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("mse_loss_fwd_bwd", wgpu_shaders::kMseLossFwdBwd),
                        {pred.buf, impl_->d_targets, dpred.buf, impl_->d_losses},
                        &mp, sizeof(mp), grid_1d_256(n));

    if (!impl_->run_backward_and_optimize(compiled, saved, dpred, BufferHandle{}, 0, train_cfg, max_grad_norm)) {
        impl_->scratch.release_all();
        return false;
    }

    std::vector<float> h_sq(n, 0.0f);
    const bool ok = impl_->hal.read_buffer(impl_->d_losses, h_sq.data(), n * sizeof(float), 0);
    impl_->scratch.release_all();
    if (!ok || impl_->hal.has_error()) return false;

    double sum_sq = 0.0;
    for (float v : h_sq) sum_sq += static_cast<double>(v);
    out_metrics.total    = batch_size;
    out_metrics.correct  = 0;
    out_metrics.loss     = (n > 0u) ? (sum_sq / static_cast<double>(n)) : 0.0;
    out_metrics.accuracy = 0.0;
    return true;
}

bool WgpuBackend::save_gguf(const char* gguf_path, const ModelConfig& cfg) const {
    if (!gguf_path) return false;
    std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> all_w;
    if (!read_all_weights_f32(all_w)) return false;

    std::vector<cuda_detail::GgufWriteTensor> wt;
    wt.reserve(all_w.size());
    for (const auto& [wname, dims, data] : all_w) {
        wt.push_back({wname, dims, data.data(), data.size()});
    }
    return cuda_detail::write_gguf_f32(gguf_path, cfg, wt);
}

#ifdef LLMOO_BACKEND_WGPU
std::unique_ptr<Backend> create_backend() {
    return std::make_unique<WgpuBackend>();
}
#endif

} // namespace llmoo
