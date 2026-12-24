#include "llmoo/backend/backend.hpp"
#include "llmoo/core/json.hpp"
#include "qwen4_ple.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mx = mlx::core;

namespace llmoo {

namespace {

int get_meta_int(const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
                 const std::string& key,
                 int def_val) {
    auto it = meta.find(key);
    if (it == meta.end()) return def_val;
    if (const auto* arr = std::get_if<mx::array>(&it->second)) {
        mx::array a = *arr;
        mx::eval(a);
        if (a.size() < 1) return def_val;
        switch (a.dtype().val()) {
            case mx::Dtype::Val::uint32: return static_cast<int>(a.item<uint32_t>());
            case mx::Dtype::Val::int32:  return static_cast<int>(a.item<int32_t>());
            case mx::Dtype::Val::uint64: return static_cast<int>(a.item<uint64_t>());
            case mx::Dtype::Val::int64:  return static_cast<int>(a.item<int64_t>());
            default:                     return def_val;
        }
    }
    return def_val;
}

float get_meta_float(const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
                     const std::string& key,
                     float def_val) {
    auto it = meta.find(key);
    if (it == meta.end()) return def_val;
    if (const auto* arr = std::get_if<mx::array>(&it->second)) {
        mx::array a = *arr;
        mx::eval(a);
        if (a.size() < 1) return def_val;
        if (a.dtype() == mx::float32) return a.item<float>();
        if (a.dtype() == mx::float16) return static_cast<float>(a.item<mx::float16_t>());
    }
    return def_val;
}

std::string get_meta_str(const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
                         const std::string& key,
                         const std::string& def_val) {
    auto it = meta.find(key);
    if (it == meta.end()) return def_val;
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return def_val;
}

std::string strip_weight_suffix(const std::string& name) {
    const std::string suffix = ".weight";
    if (name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return name.substr(0, name.size() - suffix.size());
    }
    return name;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool starts_with(const std::string& s, const char* prefix) {
    const size_t plen = std::strlen(prefix);
    return s.size() >= plen && s.compare(0, plen, prefix) == 0;
}

int pad_up(int value, int align) {
    return ((value + align - 1) / align) * align;
}

inline void get_scale_min_k4_mlx(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

mx::Dtype to_mlx_dtype(DType dt) {
    switch (dt) {
        case DType::F16:  return mx::float16;
        case DType::BF16: return mx::bfloat16;
        case DType::I64:  return mx::int64;
        default:          return mx::float32;
    }
}

void init_host_weights(std::vector<float>& buf,
                       const ParamSpec&    spec,
                       std::mt19937_64&    rng) {
    const int64_t fan_in  = spec.shape.empty() ? 1 : spec.shape[0];
    const int64_t fan_out = (spec.shape.size() >= 2) ? spec.shape[1] : fan_in;
    switch (spec.init) {
        case InitType::Zeros:
            std::fill(buf.begin(), buf.end(), 0.0f);
            break;
        case InitType::Ones:
            std::fill(buf.begin(), buf.end(), 1.0f);
            break;
        case InitType::HeNormal: {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, fan_in))));
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::HeUniform: {
            float lim = std::sqrt(6.0f / static_cast<float>(std::max<int64_t>(1, fan_in)));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::XavierUniform: {
            float lim = std::sqrt(6.0f / static_cast<float>(std::max<int64_t>(1, fan_in + fan_out)));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::XavierNormal: {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, fan_in + fan_out))));
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::Normal: {
            std::normal_distribution<float> dist(0.0f, 0.02f);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::Uniform: {
            std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
            for (float& v : buf) v = dist(rng);
            break;
        }
    }
}

} // namespace

class MlxBackend final : public Backend {
public:
    struct QuantWeight {
        mx::array   w;      // [..., out_features, packed_in] (uint32)
        mx::array   scales; // [..., out_features, n_groups]  (float16 / bfloat16)
        mx::array   biases; // [..., out_features, n_groups]  (float16 / bfloat16)
        int         group_size   = 32;
        int         bits         = 8;
        int         out_features = 0;
        int         in_features  = 0;
        std::string mode         = "affine";
    };

    struct LinearRef {
        const QuantWeight* qw   = nullptr;
        const mx::array*   dw   = nullptr;
        const mx::array*   bias = nullptr;

        bool valid() const noexcept { return qw != nullptr || dw != nullptr; }

        mx::array apply(const mx::array& x) const {
            mx::array y = qw
                ? mx::quantized_matmul(x, qw->w, qw->scales, qw->biases,
                                       true, qw->group_size, qw->bits, qw->mode)
                : mx::matmul(x, mx::transpose(*dw));
            if (bias) y = mx::add(y, *bias);
            return y;
        }
    };

    struct FusedLinear {
        int                      in_slot  = -1;
        std::vector<int>         out_slots;
        mx::Shape                split_indices;
        int                      uniform_splits = 0;
        QuantWeight              qw;
        std::optional<mx::array> bias;
    };

    struct FusedDenseLinear {
        int                      in_slot  = -1;
        std::vector<int>         out_slots;
        mx::Shape                split_indices;
        int                      uniform_splits = 0;
        mx::array                w = mx::array(0.0f); // [N_total, K]
        std::optional<mx::array> bias;
    };

    // 供复合算子内部使用的多输出融合量化投影（如 QKV+Idx、DeltaNet in_proj、SharedExpert gate+up+gate_s）
    struct FusedProj {
        bool                     fused = false;
        std::optional<QuantWeight> fused_qw;
        mx::Shape                split_indices;
        std::vector<LinearRef>   fallback;

        std::vector<mx::array> apply(const mx::array& x) const {
            if (fused && fused_qw.has_value()) {
                mx::array merged = mx::quantized_matmul(
                    x, fused_qw->w, fused_qw->scales, fused_qw->biases,
                    true, fused_qw->group_size, fused_qw->bits, fused_qw->mode);
                return mx::split(merged, split_indices, -1);
            }
            std::vector<mx::array> outs;
            outs.reserve(fallback.size());
            for (const auto& lr : fallback) outs.push_back(lr.apply(x));
            return outs;
        }
    };

    struct HcPreMixPlan {
        mx::array                norm_w1;      // [hc_count, hidden_size] float32 (1 + weight)
        LinearRef                down;
        LinearRef                up;
        std::optional<mx::array> inject_w_bf16; // [hc_count, hc_hidden] bf16（小矩阵预先反量化以走高并行融合核）
        LinearRef                inject;        // 回退引用
    };

    struct PlePlan {
        size_t    table_idx = 0;
        FusedProj kv_proj;         // key_proj + value_proj
        mx::array norm_key_w1;     // [1, 1, hc_count, hidden_size] float32
        mx::array norm_query_w1;   // [1, 1, hc_count, hidden_size] float32
        mx::array norm_conv_w1;    // [1, 1, hc_count, hidden_size] float32
        mx::array conv1d_w;        // [hc_hidden, kernel, 1] bf16
        mx::array conv_w_decode;   // [kernel, hc_hidden] f32（用于单 token 快速点积）
        int       dilation  = 3;
        int       state_len = 9;
        mx::array conv_state;      // [1, state_len, hc_hidden] bf16
        std::optional<mx::array> verify_conv_in; // MTP 验证回滚用 [1, state_len + L, hc_hidden]
    };

    struct GatedDeltaPlan {
        FusedProj in_proj;         // qkv + z + b + a
        mx::array conv1d_w;        // [conv_dim, 4, 1] bf16
        mx::array conv_w_decode;   // [4, conv_dim] f32
        mx::array neg_exp_a_log;   // [num_v_heads] f32 (-exp(A_log))
        mx::array dt_bias_f32;     // [num_v_heads] f32
        mx::array norm_w;          // [head_v_dim] bf16
        LinearRef out_proj;
        int       conv_dim  = 8192;
        int       state_len = 3;
        mx::array conv_state;      // [1, 3, conv_dim] bf16
        mx::array ssm_state;       // [1, Hv, Dv, Dk] f32
        std::optional<mx::array> verify_conv_in;    // MTP 验证回滚用 [1, 3 + L, conv_dim]
        std::optional<mx::array> verify_ssm_states; // MTP 验证回滚用 [L, 1, Hv, Dv, Dk] f32
    };

    struct CacheBank;

    struct QsaAttnPlan {
        FusedProj qkv_idx_proj;    // q_proj + k_proj + v_proj + indexer.index_qk_proj
        mx::array q_norm_w1;       // [head_dim] bf16 (1 + weight)
        mx::array k_norm_w1;       // [head_dim] bf16 (1 + weight)
        mx::array idx_q_norm_w1;   // [idx_head_dim] bf16 (1 + weight)
        mx::array idx_k_norm_w1;   // [idx_head_dim] bf16 (1 + weight)
        LinearRef o_proj;
        int       layer_idx = -1;
        CacheBank* k_cache     = nullptr;
        CacheBank* v_cache     = nullptr;
        CacheBank* idx_k_cache = nullptr;
        std::optional<mx::array> cached_block_keys; // [1, 1, n_blocks, idx_head_dim]
    };

    struct SparseMoePlan {
        LinearRef                  gate;
        bool                       fused_switch_gu = false;
        std::optional<QuantWeight> switch_gu_fused; // [E, 2*inter, D]
        const QuantWeight*         switch_gate = nullptr;
        const QuantWeight*         switch_up   = nullptr;
        const QuantWeight*         switch_down = nullptr;
        FusedProj                  shared_gu;       // shared_gate + shared_up (N=1024, 64-aligned!)
        std::optional<mx::array>   shared_gate_bf16; // [1, D] bf16（单行小权重预先反量化）
        LinearRef                  shared_gate_ref;  // 回退引用
        LinearRef                  shared_down;
    };

    struct CacheBank {
        ResolvedCacheSpec      spec;
        bool                   sdpa_layout = false; // [1, n_head_kv, len, head_dim]
        int                    n_head_kv   = 0;
        int                    head_dim    = 0;
        mx::Dtype              dtype       = mx::float16;
        std::vector<mx::array> layers;
        std::vector<int>       layer_capacity;
    };

    struct MtpPlan {
        bool                         ready                 = false;
        mx::array                    pre_fc_norm_emb_w1    = mx::array(0.0f); // [D] f32
        mx::array                    pre_fc_norm_hidden_w1 = mx::array(0.0f); // [hc*D] f32（全局 8192 RMSNorm）
        LinearRef                    fc_embedding;
        LinearRef                    fc_hidden;
        std::optional<HcPreMixPlan>  attn_hc;
        std::optional<QsaAttnPlan>   qsa;
        std::optional<HcPreMixPlan>  mlp_hc;
        std::optional<SparseMoePlan> moe;
        std::optional<HcPreMixPlan>  final_hc;
        CacheBank                    k_cache;
        CacheBank                    v_cache;
        CacheBank                    idx_k_cache;
        int                          next_pos       = 0;
        int                          round_appended = 0;
        bool                         seeded         = false;
        std::optional<mx::array>     seed_tok;    // [1] int32
        std::optional<mx::array>     seed_hidden; // [1, 1, hc*D] bf16
    };

    enum class StepKind : uint8_t {
        Op,
        FusedLinear,
        FusedDenseLinear,
        FusedResidualRmsNorm,
        FusedHcInjectPreMix,
        FusedElemChain,
        FusedMoeRouterTopK,
    };

    struct FusedElemChainPlan {
        int                           op_begin = 0;
        int                           op_end   = 0;
        int                           in_slot  = -1;
        int                           out_slot = -1;
        std::vector<const mx::array*> weights;
    };

    struct FusedRouterTopKPlan {
        int                           op_begin   = 0;
        int                           op_end     = 0;
        int                           in_slot    = -1;
        int                           probs_slot = -1;
        int                           idx_slot   = -1;
        std::vector<const mx::array*> weights;
    };

    struct CompiledStep {
        StepKind           kind             = StepKind::Op;
        size_t             orig_op_idx      = 0;
        OpType             op               = OpType::LINEAR;
        int                layer_idx        = -1;
        int                in0              = -1;
        int                in1              = -1;
        int                in2              = -1;
        int                out              = -1;
        int                out2             = -1;
        int                out3             = -1; // FusedHcInjectPreMix 写回更新后的 hyper 槽位
        // Decode 跨模块尾融合：将后继 HC_INJECT (+ partial sum_sq) 融合进 GDN out_proj / QSA o_proj / MoE down_combine
        bool               hc_inject_next   = false;
        bool               hc_from_part_sq  = false;
        int                hc_hyper_in      = -1;
        int                hc_inj_w_in      = -1;
        int                hc_hyper_out     = -1;
        const QuantWeight* qw               = nullptr;
        const mx::array*   dw               = nullptr;
        const mx::array*   dbias            = nullptr;
        CacheBank*         cache            = nullptr;
        size_t             fused_idx        = 0;
    };

    struct MlxPagedBank {
        std::vector<mx::array> layers; // each [num_pages * page_size, feature_dim]
        int                    page_size   = 16;
        int                    num_pages   = 0;
        int                    feature_dim = 0;
        int                    window      = 0;
    };

    struct MlxSlotBank {
        std::vector<mx::array> layers; // each [max_concurrent_seqs, state_len, feature_dim]
        int                    max_concurrent_seqs = 256;
        int                    state_len           = 1;
        int                    feature_dim         = 0;
    };

    struct MlxPagedPoolState {
        uint64_t                                     reset_generation = 0;
        std::unordered_map<std::string, MlxPagedBank> paged_banks;
        std::unordered_map<std::string, MlxSlotBank>  slot_banks;
    };

    struct MlxPagedCacheRef {
        std::string cache_name;
        int         layer_idx = 0;
        int         window    = 0;
    };

    struct ExecCtx {
        int                                        n_tokens = 1;
        int                                        n_past   = 0;
        int                                        head_dim = 64;
        std::unordered_map<std::string, mx::array> slots;
        const std::unordered_map<std::string, mx::array>* param_override = nullptr;
    };

    MlxBackend() {
        // 避免过大的单命令缓冲（如 4096 MB）在长 prefill 时长时间占满 GPU 导致 WindowServer/watchdogd 超时
        setenv("MLX_MAX_MB_PER_BUFFER", "512", /*overwrite=*/0);
        // 保证 F32 算子严格遵循 IEEE FP32 精度（BF16/FP16/量化推理仍 100% 走 Apple Silicon NAX 加速）
        setenv("MLX_ENABLE_TF32", "0", /*overwrite=*/0);
        mx::set_default_device(mx::Device::gpu);
        const auto& info = mx::device_info();
        size_t max_ws = 0;
        if (auto it = info.find("max_recommended_working_set_size"); it != info.end()) {
            if (const auto* sz = std::get_if<size_t>(&it->second); sz && *sz > 0) {
                max_ws = *sz;
            }
        }
        if (max_ws > 0) {
            size_t wired_lim = (max_ws / 100) * 78;
            if (const char* env = std::getenv("LLMOO_MLX_WIRED_LIMIT_GB")) {
                const double gb = std::atof(env);
                if (gb > 0.0) wired_lim = static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0);
            }
            size_t mem_lim = (max_ws / 100) * 86;
            if (const char* env = std::getenv("LLMOO_MLX_MEMORY_LIMIT_GB")) {
                const double gb = std::atof(env);
                if (gb > 0.0) mem_lim = static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0);
            }
            wired_lim = std::min(wired_lim, max_ws);
            mem_lim   = std::min(mem_lim, max_ws);
            mx::set_wired_limit(wired_lim);
            mx::set_memory_limit(mem_lim);
            size_t cache_lim = static_cast<size_t>(4ULL) << 30;
            if (const char* env = std::getenv("LLMOO_MLX_CACHE_LIMIT_MB")) {
                const double mb = std::atof(env);
                if (mb >= 0.0) cache_lim = static_cast<size_t>(mb * 1024.0 * 1024.0);
            }
            mx::set_cache_limit(cache_lim);
            std::printf("[llmoo/mlx] Memory limits: max_ws=%.1fGB, wired=%.1fGB, mem=%.1fGB, cache=%.1fGB\n",
                        max_ws / (1024.0 * 1024.0 * 1024.0),
                        wired_lim / (1024.0 * 1024.0 * 1024.0),
                        mem_lim / (1024.0 * 1024.0 * 1024.0),
                        cache_lim / (1024.0 * 1024.0 * 1024.0));
        }
        if (auto it = info.find("device_name"); it != info.end()) {
            if (const auto* s = std::get_if<std::string>(&it->second)) {
                device_name_ = "MLX(" + *s + ")";
            }
        }
        if (device_name_.empty()) device_name_ = "MLX_GPU";

        if (const char* env = std::getenv("LLMOO_MTP")) {
            mtp_requested_ = (std::strcmp(env, "0") != 0);
        }
        if (const char* env = std::getenv("LLMOO_MTP_DRAFTS")) {
            const int v = std::atoi(env);
            mtp_n_drafts_ = (v <= 0) ? 0 : std::clamp(v, 1, 8);
        }

        init_compiled_kernels();
    }

    const char* name() const override { return device_name_.c_str(); }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name = device_name_;
        const auto& info = mx::device_info();
        if (auto it = info.find("max_recommended_working_set_size"); it != info.end()) {
            if (const auto* sz = std::get_if<size_t>(&it->second)) hw.vram_bytes = *sz;
        }
        // Apple Silicon 芯片物理规格映射（优先精确匹配 M5/M4/M3/M2/M1 系列）
        if (device_name_.find("M5 Max") != std::string::npos) {
            hw.peak_bw_gbps = 614.4; hw.sustained_bw_gbps = 553.6; hw.peak_compute_tflops = 128.0; hw.compute_units = 40;
        } else if (device_name_.find("M5 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 307.2; hw.sustained_bw_gbps = 275.0; hw.peak_compute_tflops = 64.0;  hw.compute_units = 20;
        } else if (device_name_.find("M4 Max") != std::string::npos) {
            hw.peak_bw_gbps = 546.0; hw.sustained_bw_gbps = 490.0; hw.peak_compute_tflops = 56.0;  hw.compute_units = 40;
        } else if (device_name_.find("M4 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 273.0; hw.sustained_bw_gbps = 245.0; hw.peak_compute_tflops = 28.0;  hw.compute_units = 20;
        } else if (device_name_.find("M3 Max") != std::string::npos) {
            hw.peak_bw_gbps = 400.0; hw.sustained_bw_gbps = 360.0; hw.peak_compute_tflops = 40.0;  hw.compute_units = 40;
        } else if (device_name_.find("M2 Ultra") != std::string::npos || device_name_.find("M1 Ultra") != std::string::npos) {
            hw.peak_bw_gbps = 800.0; hw.sustained_bw_gbps = 700.0; hw.peak_compute_tflops = 54.0;  hw.compute_units = 64;
        } else if (device_name_.find("Ultra") != std::string::npos) {
            hw.peak_bw_gbps = 800.0; hw.sustained_bw_gbps = 720.0; hw.peak_compute_tflops = 112.0; hw.compute_units = 64;
        } else if (device_name_.find("Max") != std::string::npos) {
            hw.peak_bw_gbps = 400.0; hw.sustained_bw_gbps = 360.0; hw.peak_compute_tflops = 40.0;  hw.compute_units = 32;
        } else {
            hw.peak_bw_gbps = 150.0; hw.sustained_bw_gbps = 130.0; hw.peak_compute_tflops = 16.0;  hw.compute_units = 10;
        }
        return hw;
    }

    void set_mtp_config(bool enabled, int n_drafts) override {
        mtp_requested_ = enabled;
        mtp_n_drafts_  = (n_drafts <= 0) ? 0 : std::clamp(n_drafts, 1, 8);
    }

    bool     has_mtp() const noexcept override { return mtp_.ready; }
    MtpStats mtp_stats() const noexcept override { return mtp_stats_; }
    void     reset_mtp_stats() noexcept override { mtp_stats_ = {}; }

    bool upload_raw_tensor_mlx(const io::RawTensorData& raw_t,
                               std::vector<mx::array>&  to_eval,
                               TensorShapeMap&          out_weight_shapes) {
        if (raw_t.dims.empty()) return true;

        const size_t nd = raw_t.dims.size();
        const int64_t in_f  = raw_t.dims[0];
        const int64_t out_f = (nd >= 2) ? raw_t.dims[1] : 1;
        int64_t outer_rows  = 1;
        for (size_t d = 2; d < nd; ++d) outer_rows *= raw_t.dims[d];
        const int64_t total_rows = out_f * outer_rows;

        auto make_leading_shape = [&]() -> mx::Shape {
            mx::Shape s;
            s.reserve(nd);
            for (size_t d = nd; d-- > 1; ) {
                s.push_back(static_cast<int>(raw_t.dims[d]));
            }
            return s;
        };

        auto commit_quant = [&](mx::array qw_w, mx::array qw_s, mx::array qw_b,
                                int gs, int bits, const std::string& mode,
                                size_t storage_bytes) {
            if (nd == 2 && cfg_.get_bool("attn_output_gate", false) &&
                ends_with(raw_t.name, "self_attn.q_proj.weight")) {
                const int nh = cfg_.get_int("n_head", 0);
                const int hd = cfg_.get_int("head_dim", 0);
                if (nh > 0 && hd > 0 && out_f == 2 * static_cast<int64_t>(nh) * hd) {
                    auto deinterleave = [&](const mx::array& m) {
                        const int cols = m.shape(1);
                        return mx::reshape(
                            mx::transpose(mx::reshape(m, {nh, 2, hd, cols}), {1, 0, 2, 3}),
                            {static_cast<int>(out_f), cols});
                    };
                    qw_w = deinterleave(qw_w);
                    qw_s = deinterleave(qw_s);
                    qw_b = deinterleave(qw_b);
                }
            }
            QuantWeight qw{
                std::move(qw_w),
                std::move(qw_s),
                std::move(qw_b),
                gs,
                bits,
                static_cast<int>(out_f),
                static_cast<int>(in_f),
                mode
            };
            to_eval.push_back(qw.w);
            to_eval.push_back(qw.scales);
            to_eval.push_back(qw.biases);
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, raw_t.dtype, storage_bytes};
            qweights_.emplace(raw_t.name, std::move(qw));
        };

        // 1. Native lossless MLX affine quantized weights (2D/3D+)
        if (nd >= 2 && raw_t.mlx_affine.enabled) {
            const int bits = raw_t.mlx_affine.bits;
            const int gs   = raw_t.mlx_affine.group_size;
            if (bits > 0 && gs > 0 && in_f > 0 && total_rows > 0 &&
                (in_f % gs) == 0 && ((in_f * bits) % 32) == 0) {
                const int64_t packed_in = (in_f * bits) / 32;
                const int64_t n_groups  = in_f / gs;
                const size_t  need_w    = static_cast<size_t>(total_rows * packed_in) * sizeof(uint32_t);
                const size_t  sb_esz    = (raw_t.mlx_affine.scale_dtype == DType::F32) ? 4u : 2u;
                const size_t  need_sb   = static_cast<size_t>(total_rows * n_groups) * sb_esz;
                if (raw_t.bytes.size() >= need_w &&
                    raw_t.mlx_affine.scales.size() >= need_sb &&
                    raw_t.mlx_affine.biases.size() >= need_sb) {
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(packed_in));
                    sb_shape.push_back(static_cast<int>(n_groups));

                    mx::array w_arr(reinterpret_cast<const uint32_t*>(raw_t.bytes.data()), w_shape, mx::uint32);
                    mx::array s_arr = [&]() -> mx::array {
                        if (raw_t.mlx_affine.scale_dtype == DType::BF16) {
                            return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw_t.mlx_affine.scales.data()), sb_shape, mx::bfloat16);
                        }
                        if (raw_t.mlx_affine.scale_dtype == DType::F16) {
                            return mx::array(reinterpret_cast<const mx::float16_t*>(raw_t.mlx_affine.scales.data()), sb_shape, mx::float16);
                        }
                        return mx::array(reinterpret_cast<const float*>(raw_t.mlx_affine.scales.data()), sb_shape, mx::float32);
                    }();
                    mx::array b_arr = [&]() -> mx::array {
                        if (raw_t.mlx_affine.scale_dtype == DType::BF16) {
                            return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw_t.mlx_affine.biases.data()), sb_shape, mx::bfloat16);
                        }
                        if (raw_t.mlx_affine.scale_dtype == DType::F16) {
                            return mx::array(reinterpret_cast<const mx::float16_t*>(raw_t.mlx_affine.biases.data()), sb_shape, mx::float16);
                        }
                        return mx::array(reinterpret_cast<const float*>(raw_t.mlx_affine.biases.data()), sb_shape, mx::float32);
                    }();
                    const size_t storage_bytes = raw_t.bytes.size() + raw_t.mlx_affine.scales.size() + raw_t.mlx_affine.biases.size();
                    commit_quant(std::move(w_arr), std::move(s_arr), std::move(b_arr), gs, bits, "affine", storage_bytes);
                    return true;
                }
            }
        }

        // 2. Bit-exact lossless GGUF quantized conversion -> MLX QuantWeight (mode="affine")
        if (nd >= 2 && in_f > 0 && total_rows > 0) {
            if (raw_t.dtype == DType::Q8_0 && (in_f % 32) == 0) {
                const int64_t n_groups = in_f / 32;
                const size_t  n_blocks = static_cast<size_t>(total_rows * n_groups);
                if (raw_t.bytes.size() >= n_blocks * 34u) {
                    std::vector<uint32_t>      w_u32(n_blocks * 8u);
                    std::vector<mx::float16_t> scales(n_blocks);
                    std::vector<mx::float16_t> biases(n_blocks);
                    const uint8_t* src = raw_t.bytes.data();
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const uint8_t* bp = src + b * 34u;
                        mx::float16_t d_f16;
                        std::memcpy(&d_f16, bp, 2);
                        scales[b] = d_f16;
                        biases[b] = mx::float16_t(-128.0f * static_cast<float>(d_f16));
                        const uint8_t* qs = bp + 2;
                        uint32_t* wp = w_u32.data() + b * 8u;
                        for (int w = 0; w < 8; ++w) {
                            uint32_t word = 0;
                            std::memcpy(&word, qs + w * 4, 4);
                            wp[w] = word ^ 0x80808080u;
                        }
                    }
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(in_f / 4));
                    sb_shape.push_back(static_cast<int>(n_groups));
                    commit_quant(mx::array(w_u32.data(), w_shape, mx::uint32),
                                 mx::array(scales.data(), sb_shape, mx::float16),
                                 mx::array(biases.data(), sb_shape, mx::float16),
                                 32, 8, "affine", raw_t.bytes.size());
                    return true;
                }
            } else if (raw_t.dtype == DType::Q4_0 && (in_f % 32) == 0) {
                const int64_t n_groups = in_f / 32;
                const size_t  n_blocks = static_cast<size_t>(total_rows * n_groups);
                if (raw_t.bytes.size() >= n_blocks * 18u) {
                    std::vector<uint32_t>      w_u32(n_blocks * 4u);
                    std::vector<mx::float16_t> scales(n_blocks);
                    std::vector<mx::float16_t> biases(n_blocks);
                    const uint8_t* src = raw_t.bytes.data();
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const uint8_t* bp = src + b * 18u;
                        mx::float16_t d_f16;
                        std::memcpy(&d_f16, bp, 2);
                        scales[b] = d_f16;
                        biases[b] = mx::float16_t(-8.0f * static_cast<float>(d_f16));
                        const uint8_t* qs = bp + 2;
                        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                        for (int k = 0; k < 8; ++k) {
                            w0 |= static_cast<uint32_t>(qs[k] & 0x0Fu) << (4 * k);
                            w1 |= static_cast<uint32_t>(qs[8 + k] & 0x0Fu) << (4 * k);
                            w2 |= static_cast<uint32_t>(qs[k] >> 4) << (4 * k);
                            w3 |= static_cast<uint32_t>(qs[8 + k] >> 4) << (4 * k);
                        }
                        uint32_t* wp = w_u32.data() + b * 4u;
                        wp[0] = w0; wp[1] = w1; wp[2] = w2; wp[3] = w3;
                    }
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(in_f / 8));
                    sb_shape.push_back(static_cast<int>(n_groups));
                    commit_quant(mx::array(w_u32.data(), w_shape, mx::uint32),
                                 mx::array(scales.data(), sb_shape, mx::float16),
                                 mx::array(biases.data(), sb_shape, mx::float16),
                                 32, 4, "affine", raw_t.bytes.size());
                    return true;
                }
            } else if (raw_t.dtype == DType::Q4_1 && (in_f % 32) == 0) {
                const int64_t n_groups = in_f / 32;
                const size_t  n_blocks = static_cast<size_t>(total_rows * n_groups);
                if (raw_t.bytes.size() >= n_blocks * 20u) {
                    std::vector<uint32_t>      w_u32(n_blocks * 4u);
                    std::vector<mx::float16_t> scales(n_blocks);
                    std::vector<mx::float16_t> biases(n_blocks);
                    const uint8_t* src = raw_t.bytes.data();
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const uint8_t* bp = src + b * 20u;
                        mx::float16_t d_f16, m_f16;
                        std::memcpy(&d_f16, bp, 2);
                        std::memcpy(&m_f16, bp + 2, 2);
                        scales[b] = d_f16;
                        biases[b] = m_f16;
                        const uint8_t* qs = bp + 4;
                        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                        for (int k = 0; k < 8; ++k) {
                            w0 |= static_cast<uint32_t>(qs[k] & 0x0Fu) << (4 * k);
                            w1 |= static_cast<uint32_t>(qs[8 + k] & 0x0Fu) << (4 * k);
                            w2 |= static_cast<uint32_t>(qs[k] >> 4) << (4 * k);
                            w3 |= static_cast<uint32_t>(qs[8 + k] >> 4) << (4 * k);
                        }
                        uint32_t* wp = w_u32.data() + b * 4u;
                        wp[0] = w0; wp[1] = w1; wp[2] = w2; wp[3] = w3;
                    }
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(in_f / 8));
                    sb_shape.push_back(static_cast<int>(n_groups));
                    commit_quant(mx::array(w_u32.data(), w_shape, mx::uint32),
                                 mx::array(scales.data(), sb_shape, mx::float16),
                                 mx::array(biases.data(), sb_shape, mx::float16),
                                 32, 4, "affine", raw_t.bytes.size());
                    return true;
                }
            } else if (raw_t.dtype == DType::Q5_0 && (in_f % 32) == 0) {
                const int64_t n_groups = in_f / 32;
                const size_t  n_blocks = static_cast<size_t>(total_rows * n_groups);
                if (raw_t.bytes.size() >= n_blocks * 22u) {
                    std::vector<uint32_t>      w_u32(n_blocks * 8u);
                    std::vector<mx::float16_t> scales(n_blocks);
                    std::vector<mx::float16_t> biases(n_blocks);
                    const uint8_t* src = raw_t.bytes.data();
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const uint8_t* bp = src + b * 22u;
                        mx::float16_t d_f16;
                        std::memcpy(&d_f16, bp, 2);
                        uint32_t qh = 0;
                        std::memcpy(&qh, bp + 2, 4);
                        const uint8_t* qs = bp + 6;
                        scales[b] = d_f16;
                        biases[b] = mx::float16_t(-16.0f * static_cast<float>(d_f16));
                        uint8_t u8[32];
                        for (int j = 0; j < 16; ++j) {
                            u8[j]      = static_cast<uint8_t>((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
                            u8[16 + j] = static_cast<uint8_t>((qs[j] >> 4)    | (((qh >> (j + 16)) & 1u) << 4));
                        }
                        std::memcpy(w_u32.data() + b * 8u, u8, 32);
                    }
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(in_f / 4));
                    sb_shape.push_back(static_cast<int>(n_groups));
                    commit_quant(mx::array(w_u32.data(), w_shape, mx::uint32),
                                 mx::array(scales.data(), sb_shape, mx::float16),
                                 mx::array(biases.data(), sb_shape, mx::float16),
                                 32, 8, "affine", raw_t.bytes.size());
                    return true;
                }
            } else if (raw_t.dtype == DType::Q4_K && (in_f % 256) == 0) {
                const int64_t n_sb_row = in_f / 256;
                const int64_t n_groups = in_f / 32;
                const size_t  n_sb     = static_cast<size_t>(total_rows * n_sb_row);
                const size_t  n_blocks = n_sb * 8u;
                if (raw_t.bytes.size() >= n_sb * 144u) {
                    std::vector<uint32_t>      w_u32(n_blocks * 4u);
                    std::vector<mx::float16_t> scales(n_blocks);
                    std::vector<mx::float16_t> biases(n_blocks);
                    const uint8_t* src = raw_t.bytes.data();
                    for (size_t sb = 0; sb < n_sb; ++sb) {
                        const uint8_t* bp = src + sb * 144u;
                        mx::float16_t d_h, dm_h;
                        std::memcpy(&d_h, bp, 2);
                        std::memcpy(&dm_h, bp + 2, 2);
                        const float d    = static_cast<float>(d_h);
                        const float dmin = static_cast<float>(dm_h);
                        const uint8_t* sc_raw = bp + 4;
                        const uint8_t* qs     = bp + 16;
                        for (int chunk = 0; chunk < 4; ++chunk) {
                            const uint8_t* q64 = qs + chunk * 32;
                            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                            get_scale_min_k4_mlx(2 * chunk + 0, sc_raw, sc0, m0);
                            get_scale_min_k4_mlx(2 * chunk + 1, sc_raw, sc1, m1);
                            const size_t g0 = sb * 8u + static_cast<size_t>(2 * chunk + 0);
                            const size_t g1 = sb * 8u + static_cast<size_t>(2 * chunk + 1);
                            scales[g0] = mx::float16_t(d * static_cast<float>(sc0));
                            biases[g0] = mx::float16_t(-dmin * static_cast<float>(m0));
                            scales[g1] = mx::float16_t(d * static_cast<float>(sc1));
                            biases[g1] = mx::float16_t(-dmin * static_cast<float>(m1));
                            uint32_t* wp0 = w_u32.data() + g0 * 4u;
                            uint32_t* wp1 = w_u32.data() + g1 * 4u;
                            for (int w = 0; w < 4; ++w) {
                                uint32_t lo_w = 0, hi_w = 0;
                                for (int k = 0; k < 8; ++k) {
                                    const uint8_t q = q64[w * 8 + k];
                                    lo_w |= static_cast<uint32_t>(q & 0x0Fu) << (4 * k);
                                    hi_w |= static_cast<uint32_t>(q >> 4)    << (4 * k);
                                }
                                wp0[w] = lo_w;
                                wp1[w] = hi_w;
                            }
                        }
                    }
                    mx::Shape w_shape  = make_leading_shape();
                    mx::Shape sb_shape = w_shape;
                    w_shape.push_back(static_cast<int>(in_f / 8));
                    sb_shape.push_back(static_cast<int>(n_groups));
                    commit_quant(mx::array(w_u32.data(), w_shape, mx::uint32),
                                 mx::array(scales.data(), sb_shape, mx::float16),
                                 mx::array(biases.data(), sb_shape, mx::float16),
                                 32, 4, "affine", raw_t.bytes.size());
                    return true;
                }
            }
        }

        // 3. Dense / fallback path (F32/F16/BF16 direct; Q6_K or non-divisible quant -> F16 dense)
        mx::Shape mlx_shape;
        mlx_shape.reserve(nd);
        if (nd == 1) {
            mlx_shape.push_back(static_cast<int>(raw_t.dims[0]));
        } else if (nd == 4) {
            // [Cin_g, Kh, Kw, Cout] -> MLX conv2d OHWI [Cout, Kh, Kw, Cin_g]
            mlx_shape = {
                static_cast<int>(raw_t.dims[3]),
                static_cast<int>(raw_t.dims[1]),
                static_cast<int>(raw_t.dims[2]),
                static_cast<int>(raw_t.dims[0]),
            };
        } else {
            for (auto it = raw_t.dims.rbegin(); it != raw_t.dims.rend(); ++it) {
                mlx_shape.push_back(static_cast<int>(*it));
            }
        }

        mx::array arr = [&]() -> mx::array {
            if (raw_t.dtype == DType::F32) {
                return mx::array(reinterpret_cast<const float*>(raw_t.bytes.data()), mlx_shape, mx::float32);
            }
            if (raw_t.dtype == DType::F16) {
                return mx::array(reinterpret_cast<const mx::float16_t*>(raw_t.bytes.data()), mlx_shape, mx::float16);
            }
            if (raw_t.dtype == DType::BF16) {
                return mx::array(reinterpret_cast<const mx::bfloat16_t*>(raw_t.bytes.data()), mlx_shape, mx::bfloat16);
            }
            std::vector<float> f32;
            std::string dec_err;
            if (!io::decode_tensor_f32(raw_t, f32, &dec_err)) {
                std::fprintf(stderr, "[llmoo/mlx] Failed to decode tensor '%s': %s\n",
                             raw_t.name.c_str(), dec_err.c_str());
                return mx::zeros(mlx_shape, mx::float32);
            }
            mx::array a(f32.data(), mlx_shape, mx::float32);
            if (dtype_is_quantized(raw_t.dtype) && nd >= 2) {
                a = mx::astype(a, mx::float16);
            }
            return a;
        }();

        to_eval.push_back(arr);
        const DType stored_dt = (arr.dtype() == mx::bfloat16) ? DType::BF16
                              : (arr.dtype() == mx::float16 ? DType::F16 : DType::F32);
        const size_t nbytes = arr.nbytes();
        dense_weights_.emplace(raw_t.name, std::move(arr));
        param_order_.push_back(raw_t.name);
        out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, stored_dt, nbytes};
        return true;
    }

    void finalize_loaded_weights_mlx(std::vector<mx::array>& to_eval) {
        is_quantized_llm_ = !qweights_.empty();
        if (!to_eval.empty()) {
            mx::eval(to_eval);
            to_eval.clear();
        }
    }

    bool load_file_streaming_mlx(const char*     path,
                                 int             max_ctx,
                                 ModelConfig&    out_cfg,
                                 VocabData&      out_vocab,
                                 TensorShapeMap& out_weight_shapes) {
        reset_all();
        out_weight_shapes.clear();

        TensorShapeMap uploaded_shapes;
        std::vector<mx::array> to_eval;
        std::string err;
        auto on_tensor = [&](io::RawTensorData&& raw_t) -> bool {
            if (!upload_raw_tensor_mlx(raw_t, to_eval, uploaded_shapes)) return false;
            if (to_eval.size() >= 64) {
                mx::eval(to_eval);
                to_eval.clear();
            }
            return true;
        };

        if (!io::load_model_file_streaming(path ? std::string(path) : std::string(),
                                           max_ctx, out_cfg, out_vocab, out_weight_shapes,
                                           on_tensor, &err)) {
            std::fprintf(stderr, "[llmoo/mlx] Streaming load failed for '%s': %s\n",
                         path ? path : "", err.c_str());
            reset_all();
            return false;
        }

        cfg_ = out_cfg;
        for (auto& [k, v] : uploaded_shapes) {
            out_weight_shapes[k] = std::move(v);
        }
        finalize_loaded_weights_mlx(to_eval);
        return true;
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        reset_all();
        cfg_      = parsed.cfg;
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;
        out_weight_shapes.clear();

        std::vector<mx::array> to_eval;
        to_eval.reserve(parsed.tensors.size());

        for (const auto& raw_t : parsed.tensors) {
            if (!upload_raw_tensor_mlx(raw_t, to_eval, out_weight_shapes)) {
                reset_all();
                return false;
            }
        }

        finalize_loaded_weights_mlx(to_eval);
        return true;
    }

    bool load_gguf(const char*     path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        if (!path || path[0] == '\0') return false;
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            if (load_safetensors_dir(path, max_ctx, out_cfg, out_vocab, out_weight_shapes) &&
                (!qweights_.empty() || !dense_weights_.empty())) {
                return true;
            }
            return load_file_streaming_mlx(path, max_ctx, out_cfg, out_vocab, out_weight_shapes);
        }
        return load_file_streaming_mlx(path, max_ctx, out_cfg, out_vocab, out_weight_shapes);
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        reset_all();
        cfg_              = cfg;
        is_quantized_llm_ = false;
        out_weight_shapes.clear();

        std::mt19937_64 rng(seed);
        std::vector<mx::array> to_eval;

        for (const auto& p : params) {
            mx::Shape mlx_shape;
            size_t numel = 1;
            if (p.shape.size() == 1) {
                mlx_shape = {static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]);
            } else if (p.shape.size() == 2) {
                mlx_shape = {static_cast<int>(p.shape[1]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]);
            } else if (p.shape.size() == 3) {
                mlx_shape = {static_cast<int>(p.shape[2]), static_cast<int>(p.shape[1]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]) * static_cast<size_t>(p.shape[2]);
            } else if (p.shape.size() == 4) {
                // [Cin_g, Kh, Kw, Cout] -> MLX conv2d OHWI [Cout, Kh, Kw, Cin_g]
                mlx_shape = {static_cast<int>(p.shape[3]), static_cast<int>(p.shape[1]),
                             static_cast<int>(p.shape[2]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]) *
                            static_cast<size_t>(p.shape[2]) * static_cast<size_t>(p.shape[3]);
            } else {
                return false;
            }

            std::vector<float> host(numel);
            init_host_weights(host, p, rng);
            mx::array arr(host.data(), mlx_shape, mx::float32);
            if (p.dtype == DType::F16) arr = mx::astype(arr, mx::float16);
            to_eval.push_back(arr);
            dense_weights_.emplace(p.name, arr);
            param_order_.push_back(p.name);
            adam_m_.emplace(p.name, mx::zeros_like(arr));
            adam_v_.emplace(p.name, mx::zeros_like(arr));
            out_weight_shapes[p.name] = TensorShape{p.shape};
        }

        mx::eval(to_eval);
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        cache_banks_.clear();
        clear_plans();

        const int head_dim = resolve_head_dim();
        for (const auto& spec : compiled.caches) {
            CacheBank bank;
            bank.spec  = spec;
            const int n_head_kv = cfg_.get_int("n_head_kv", 0);
            bank.dtype = to_mlx_dtype(spec.dtype);
            bank.sdpa_layout = (spec.mode == CacheMode::Append &&
                                n_head_kv > 0 && head_dim > 0 &&
                                spec.feature_dim == n_head_kv * head_dim);
            bank.n_head_kv = n_head_kv;
            bank.head_dim  = head_dim;
            bank.layers.reserve(static_cast<size_t>(spec.n_layers));
            bank.layer_capacity.assign(static_cast<size_t>(spec.n_layers), 0);

            for (int l = 0; l < spec.n_layers; ++l) {
                if (bank.sdpa_layout) {
                    bank.layers.push_back(mx::zeros({1, bank.n_head_kv, 0, bank.head_dim}, bank.dtype));
                } else if (spec.mode == CacheMode::Append) {
                    // 动态 Append 非 SDPA 缓存（例如 QSA idx_k_cache）：按需增长
                    bank.layers.push_back(mx::zeros({1, 0, spec.feature_dim}, bank.dtype));
                } else {
                    bank.layers.push_back(mx::zeros({1, spec.length, spec.feature_dim}, bank.dtype));
                    bank.layer_capacity[static_cast<size_t>(l)] = spec.length;
                }
            }
            cache_banks_.emplace(spec.name, std::move(bank));
        }

        build_exec_plan(compiled);
        reset_caches();
        return true;
    }

    void reset_caches() override {
        std::vector<mx::array> to_eval;
        for (auto& [_, bank] : cache_banks_) {
            for (size_t l = 0; l < bank.layers.size(); ++l) {
                if (bank.sdpa_layout) {
                    bank.layers[l]         = mx::zeros({1, bank.n_head_kv, 0, bank.head_dim}, bank.dtype);
                    bank.layer_capacity[l] = 0;
                } else if (bank.spec.mode == CacheMode::Append) {
                    bank.layers[l]         = mx::zeros({1, 0, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = 0;
                } else {
                    bank.layers[l]         = mx::zeros({1, bank.spec.length, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = bank.spec.length;
                    to_eval.push_back(bank.layers[l]);
                }
            }
        }
        for (auto& tbl : ple_tables_) tbl.reset();
        for (auto& p : ple_plans_) {
            p.conv_state = mx::zeros({1, p.state_len, cfg_.get_int("n_embd", 0) * std::max(1, cfg_.get_int("hc_count", 1))}, mx::bfloat16);
            p.verify_conv_in.reset();
            to_eval.push_back(p.conv_state);
        }
        for (auto& g : gdn_plans_) {
            g.conv_state = mx::zeros({1, g.state_len, g.conv_dim}, mx::bfloat16);
            g.ssm_state  = mx::zeros({1, cfg_.get_int("linear_num_value_heads", 32), cfg_.get_int("linear_value_head_dim", 128), cfg_.get_int("linear_key_head_dim", 128)}, mx::float32);
            g.verify_conv_in.reset();
            g.verify_ssm_states.reset();
            to_eval.push_back(g.conv_state);
            to_eval.push_back(g.ssm_state);
        }
        for (auto& q : qsa_plans_) {
            q.cached_block_keys.reset();
        }
        if (mtp_.ready) {
            reset_mtp_state();
        }
        if (!to_eval.empty()) mx::eval(to_eval);
        mx::clear_cache();
    }

    void release_unused_cache() override {
        mx::clear_cache();
    }

    bool save_prefix_state(const std::string& path, const std::vector<int32_t>& tokens) override {
        if (tokens.empty()) return false;
        std::unordered_map<std::string, mx::array> tensors;
        std::unordered_map<std::string, std::string> meta;
        std::vector<mx::array> to_eval;

        mx::array tok_arr(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        tensors.emplace("meta:tokens", tok_arr);
        to_eval.push_back(tok_arr);

        for (const auto& [name, bank] : cache_banks_) {
            for (size_t l = 0; l < bank.layers.size(); ++l) {
                std::string k = "bank:" + name + ":" + std::to_string(l);
                tensors.emplace(k, bank.layers[l]);
                to_eval.push_back(bank.layers[l]);
            }
        }
        for (size_t i = 0; i < gdn_plans_.size(); ++i) {
            tensors.emplace("gdn:" + std::to_string(i) + ":conv", gdn_plans_[i].conv_state);
            tensors.emplace("gdn:" + std::to_string(i) + ":ssm", gdn_plans_[i].ssm_state);
            to_eval.push_back(gdn_plans_[i].conv_state);
            to_eval.push_back(gdn_plans_[i].ssm_state);
        }
        for (size_t i = 0; i < ple_plans_.size(); ++i) {
            tensors.emplace("ple:" + std::to_string(i) + ":conv", ple_plans_[i].conv_state);
            to_eval.push_back(ple_plans_[i].conv_state);
        }
        if (mtp_.ready) {
            meta["mtp_next_pos"] = std::to_string(mtp_.next_pos);
            meta["mtp_seeded"]   = mtp_.seeded ? "1" : "0";
            if (!mtp_.k_cache.layers.empty()) {
                tensors.emplace("mtp:k", mtp_.k_cache.layers[0]);
                to_eval.push_back(mtp_.k_cache.layers[0]);
            }
            if (!mtp_.v_cache.layers.empty()) {
                tensors.emplace("mtp:v", mtp_.v_cache.layers[0]);
                to_eval.push_back(mtp_.v_cache.layers[0]);
            }
            if (!mtp_.idx_k_cache.layers.empty()) {
                tensors.emplace("mtp:idx_k", mtp_.idx_k_cache.layers[0]);
                to_eval.push_back(mtp_.idx_k_cache.layers[0]);
            }
            if (mtp_.seed_tok.has_value()) {
                tensors.emplace("mtp:seed_tok", *mtp_.seed_tok);
                to_eval.push_back(*mtp_.seed_tok);
            }
            if (mtp_.seed_hidden.has_value()) {
                tensors.emplace("mtp:seed_hidden", *mtp_.seed_hidden);
                to_eval.push_back(*mtp_.seed_hidden);
            }
        }
        try {
            mx::eval(to_eval);
            std::filesystem::path p(path);
            if (!p.parent_path().empty()) {
                std::filesystem::create_directories(p.parent_path());
            }
            std::string tmp_path = path + ".tmp.safetensors";
            mx::save_safetensors(tmp_path, tensors, meta);
            std::filesystem::rename(tmp_path, path);
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/kv] save_prefix_state failed (%s): %s\n", path.c_str(), e.what());
            return false;
        }
    }

    bool load_prefix_state(const std::string& path, std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        try {
            auto [tensors, meta] = mx::load_safetensors(path);
            auto tok_it = tensors.find("meta:tokens");
            if (tok_it == tensors.end()) return false;
            mx::array tok_arr = tok_it->second;
            mx::eval(tok_arr);
            const int n_tok = tok_arr.shape(0);
            if (n_tok <= 0) return false;
            out_tokens.resize(static_cast<size_t>(n_tok));
            std::memcpy(out_tokens.data(), tok_arr.data<int32_t>(), static_cast<size_t>(n_tok) * sizeof(int32_t));

            std::vector<mx::array> to_eval;
            for (auto& [name, bank] : cache_banks_) {
                for (size_t l = 0; l < bank.layers.size(); ++l) {
                    auto it = tensors.find("bank:" + name + ":" + std::to_string(l));
                    if (it == tensors.end()) return false;
                    bank.layers[l] = it->second;
                    if (bank.sdpa_layout) {
                        bank.layer_capacity[l] = bank.layers[l].shape(2);
                    } else {
                        bank.layer_capacity[l] = bank.layers[l].shape(1);
                    }
                    to_eval.push_back(bank.layers[l]);
                }
            }
            for (size_t i = 0; i < gdn_plans_.size(); ++i) {
                auto cit = tensors.find("gdn:" + std::to_string(i) + ":conv");
                auto sit = tensors.find("gdn:" + std::to_string(i) + ":ssm");
                if (cit == tensors.end() || sit == tensors.end()) return false;
                gdn_plans_[i].conv_state = cit->second;
                gdn_plans_[i].ssm_state  = sit->second;
                gdn_plans_[i].verify_conv_in.reset();
                gdn_plans_[i].verify_ssm_states.reset();
                to_eval.push_back(gdn_plans_[i].conv_state);
                to_eval.push_back(gdn_plans_[i].ssm_state);
            }
            for (size_t i = 0; i < ple_plans_.size(); ++i) {
                auto cit = tensors.find("ple:" + std::to_string(i) + ":conv");
                if (cit == tensors.end()) return false;
                ple_plans_[i].conv_state = cit->second;
                ple_plans_[i].verify_conv_in.reset();
                to_eval.push_back(ple_plans_[i].conv_state);
            }
            for (auto& q : qsa_plans_) {
                q.cached_block_keys.reset();
            }
            if (mtp_.ready) {
                auto np_it = meta.find("mtp_next_pos");
                auto sd_it = meta.find("mtp_seeded");
                mtp_.next_pos       = (np_it != meta.end()) ? std::atoi(np_it->second.c_str()) : 0;
                mtp_.round_appended = 0;
                mtp_.seeded         = (sd_it != meta.end() && sd_it->second == "1");
                if (auto it = tensors.find("mtp:k"); it != tensors.end() && !mtp_.k_cache.layers.empty()) {
                    mtp_.k_cache.layers[0]         = it->second;
                    mtp_.k_cache.layer_capacity[0] = it->second.shape(2);
                    to_eval.push_back(mtp_.k_cache.layers[0]);
                }
                if (auto it = tensors.find("mtp:v"); it != tensors.end() && !mtp_.v_cache.layers.empty()) {
                    mtp_.v_cache.layers[0]         = it->second;
                    mtp_.v_cache.layer_capacity[0] = it->second.shape(2);
                    to_eval.push_back(mtp_.v_cache.layers[0]);
                }
                if (auto it = tensors.find("mtp:idx_k"); it != tensors.end() && !mtp_.idx_k_cache.layers.empty()) {
                    mtp_.idx_k_cache.layers[0]         = it->second;
                    mtp_.idx_k_cache.layer_capacity[0] = it->second.shape(1);
                    to_eval.push_back(mtp_.idx_k_cache.layers[0]);
                }
                if (auto it = tensors.find("mtp:seed_tok"); it != tensors.end()) {
                    mtp_.seed_tok = it->second;
                    to_eval.push_back(*mtp_.seed_tok);
                } else {
                    mtp_.seed_tok.reset();
                }
                if (auto it = tensors.find("mtp:seed_hidden"); it != tensors.end()) {
                    mtp_.seed_hidden = it->second;
                    to_eval.push_back(*mtp_.seed_hidden);
                } else {
                    mtp_.seed_hidden.reset();
                }
                if (mtp_.qsa.has_value()) mtp_.qsa->cached_block_keys.reset();
            }
            if (!to_eval.empty()) mx::eval(to_eval);
            mx::clear_cache();
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[llmoo/kv] load_prefix_state failed (%s): %s\n", path.c_str(), e.what());
            return false;
        }
    }

    bool supports_prefix_truncate() const override {
        return gdn_plans_.empty() && ple_plans_.empty();
    }

    void truncate_caches(int n_past) override {
        if (n_past <= 0) {
            reset_caches();
            return;
        }
        for (auto& qp : qsa_plans_) {
            trim_qsa_block_cache(qp, n_past);
        }
        if (mtp_.ready) {
            mtp_.seeded = false;
        }
    }

    bool verify_draft_tokens(const CompiledIR&           compiled,
                             int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits = nullptr) override {
        out_accepted   = 0;
        out_next_token = 0;
        if (!plan_built_) build_exec_plan(compiled);
        if (draft_tokens.empty()) {
            if (out_next_logits != nullptr) {
                if (!execute(compiled, {anchor_token}, n_past, *out_next_logits) || out_next_logits->empty()) {
                    return false;
                }
                int32_t best = 0;
                for (size_t i = 1; i < out_next_logits->size(); ++i) {
                    if ((*out_next_logits)[i] > (*out_next_logits)[static_cast<size_t>(best)]) {
                        best = static_cast<int32_t>(i);
                    }
                }
                out_next_token = best;
                return true;
            }
            return execute_greedy(compiled, {anchor_token}, n_past, out_next_token);
        }

        const int K = static_cast<int>(draft_tokens.size());
        const int L = K + 1;
        std::vector<int32_t> verify_host;
        verify_host.reserve(static_cast<size_t>(L));
        verify_host.push_back(anchor_token);
        verify_host.insert(verify_host.end(), draft_tokens.begin(), draft_tokens.end());

        std::vector<std::vector<int64_t>> saved_ple_hists;
        saved_ple_hists.reserve(ple_tables_.size());
        for (const auto& tbl : ple_tables_) saved_ple_hists.push_back(tbl.save_history());

        mx::array verify_ids_gpu(verify_host.data(), {L}, mx::int32);
        int nt = L;
        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = verify_ids_gpu;
        run_llm_plan_range(compiled, slots, 0, plan_.size(), &verify_host, n_past, nt,
                           /*can_slice_tail=*/false, /*save_verify=*/true);

        mx::array verify_logits = *slots[static_cast<size_t>(logits_slot_id_)]; // [1, L, V]
        mx::array target_toks   = mx::reshape(
            mx::astype(mx::argmax(verify_logits, -1), mx::int32), {L});
        mx::eval(target_toks);

        const int32_t* tptr = target_toks.data<int32_t>();
        int accepted = 0;
        while (accepted < K && tptr[accepted] == draft_tokens[static_cast<size_t>(accepted)]) {
            ++accepted;
        }
        out_accepted   = accepted;
        out_next_token = tptr[accepted];

        if (out_next_logits != nullptr) {
            const int n_vocab = cfg_.get_int("n_vocab", 0);
            mx::array row     = mx::slice(verify_logits, {0, accepted, 0}, {1, accepted + 1, n_vocab});
            mx::array row_f32 = mx::astype(mx::reshape(row, {n_vocab}), mx::float32);
            mx::eval(row_f32);
            out_next_logits->resize(static_cast<size_t>(n_vocab));
            std::memcpy(out_next_logits->data(), row_f32.data<float>(),
                        static_cast<size_t>(n_vocab) * sizeof(float));
        }

        // O(1) 精确状态回滚至 keep = accepted + 1（兼容 Qwen4 GDN/PLE/QSA 与标准 GQA）
        const int keep = accepted + 1;
        const int hv   = cfg_.get_int("linear_num_value_heads", 32);
        const int dv   = cfg_.get_int("linear_value_head_dim", 128);
        const int dk   = cfg_.get_int("linear_key_head_dim", 128);
        for (size_t pi = 0; pi < ple_tables_.size(); ++pi) {
            ple_tables_[pi].restore_history(saved_ple_hists[pi]);
            ple_tables_[pi].advance_history(verify_host.data(), static_cast<size_t>(keep));
        }
        for (auto& pp : ple_plans_) {
            if (pp.verify_conv_in.has_value()) {
                pp.conv_state = mx::slice(*pp.verify_conv_in,
                                          {0, keep, 0},
                                          {1, keep + pp.state_len, pp.verify_conv_in->shape(2)});
                pp.verify_conv_in.reset();
            }
        }
        for (auto& gp : gdn_plans_) {
            if (gp.verify_conv_in.has_value()) {
                gp.conv_state = mx::slice(*gp.verify_conv_in,
                                          {0, keep, 0},
                                          {1, keep + gp.state_len, gp.conv_dim});
                gp.verify_conv_in.reset();
            }
            if (gp.verify_ssm_states.has_value()) {
                gp.ssm_state = mx::squeeze(
                    mx::slice(*gp.verify_ssm_states,
                              {accepted, 0, 0, 0, 0},
                              {accepted + 1, 1, hv, dv, dk}),
                    0);
                gp.verify_ssm_states.reset();
            }
        }
        for (auto& qp : qsa_plans_) {
            trim_qsa_block_cache(qp, n_past + keep);
        }
        if (mtp_.ready) mtp_.seeded = false;
        return true;
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        mx::array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        mx::array logits = run_llm_plan(compiled, ids, &tokens, n_past);
        if (logits.ndim() == 3 && logits.shape(1) > 1) {
            const int lt = logits.shape(1);
            logits = mx::slice(logits, {0, lt - 1, 0}, {1, lt, logits.shape(2)});
        }
        mx::array logits_f32 = mx::astype(mx::reshape(logits, {-1}), mx::float32);
        mx::eval(logits_f32);

        out_logits.resize(static_cast<size_t>(logits_f32.size()));
        std::memcpy(out_logits.data(), logits_f32.data<float>(),
                    out_logits.size() * sizeof(float));
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        if (!plan_built_) build_exec_plan(compiled);

        int prefill_chunk = 512;
        if (const char* env = std::getenv("LLMOO_PREFILL_CHUNK")) {
            prefill_chunk = std::atoi(env);
        }
        const int n_total = static_cast<int>(tokens.size());
        const bool use_chunked = (prefill_chunk > 0 && n_total > prefill_chunk);

        if (use_chunked) {
            const bool do_mtp = (mtp_.ready && n_past == 0 && lm_head_step_idx_ >= 0 && final_hyper_slot_id_ >= 0);
            if (do_mtp) {
                reset_mtp_state();
            } else if (mtp_.ready) {
                mtp_.seeded = false;
            }
            const int hc_d = std::max(1, cfg_.get_int("hc_count", 1)) * cfg_.get_int("n_embd", 0);
            const int d    = cfg_.get_int("n_embd", 0);
            mx::array last_next_tok(0);
            for (int pos = 0; pos < n_total; pos += prefill_chunk) {
                const int end = std::min(pos + prefill_chunk, n_total);
                int len = end - pos;
                const bool is_last = (end == n_total);
                std::vector<int32_t> chunk_toks(tokens.begin() + pos, tokens.begin() + end);
                mx::array cids(chunk_toks.data(), {len}, mx::int32);
                std::vector<std::optional<mx::array>> slots(num_slots_);
                slots[static_cast<size_t>(tokens_slot_id_)] = cids;

                const size_t stop_step = (lm_head_step_idx_ >= 0) ? static_cast<size_t>(lm_head_step_idx_) : plan_.size();
                run_llm_plan_range(compiled, slots, 0, stop_step,
                                   &chunk_toks, n_past + pos, len,
                                   /*can_slice_tail=*/(!do_mtp), /*save_verify=*/false);

                std::vector<mx::array> eval_list;
                for (const auto& [_, bank] : cache_banks_) {
                    for (const auto& arr : bank.layers) eval_list.push_back(arr);
                }
                for (const auto& g : gdn_plans_) {
                    eval_list.push_back(g.conv_state);
                    eval_list.push_back(g.ssm_state);
                }
                for (const auto& p : ple_plans_) {
                    eval_list.push_back(p.conv_state);
                }

                if (do_mtp) {
                    mx::array hyper_final = *slots[static_cast<size_t>(final_hyper_slot_id_)];
                    if (!is_last) {
                        std::vector<int32_t> shifted_vec(tokens.begin() + pos + 1, tokens.begin() + end + 1);
                        mx::array shifted(shifted_vec.data(), {len}, mx::int32);
                        auto [lh, ph] = run_mtp_forward(shifted, hyper_final, mtp_.next_pos);
                        eval_list.push_back(lh);
                        eval_list.push_back(ph);
                        mx::eval(eval_list);
                    } else {
                        const CompiledStep& lm_st = plan_[static_cast<size_t>(lm_head_step_idx_)];
                        mx::array final_h = *slots[static_cast<size_t>(lm_st.in0)];
                        if (len > 1) {
                            final_h = mx::slice(final_h, {0, len - 1, 0}, {1, len, final_h.shape(2)});
                        }
                        mx::array logits   = apply_target_lm_head(final_h);
                        mx::array next_tok = mx::reshape(
                            mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                        mx::eval(next_tok);
                        mx::array shifted = (len > 1)
                                                ? mx::concatenate({mx::slice(cids, {1}, {len}), next_tok}, 0)
                                                : next_tok;
                        auto [lh, ph] = run_mtp_forward(shifted, hyper_final, mtp_.next_pos);
                        mx::array lh_last = (len > 1) ? mx::slice(lh, {0, len - 1, 0}, {1, len, d}) : lh;
                        mx::array ph_last = (len > 1) ? mx::slice(ph, {0, len - 1, 0}, {1, len, hc_d}) : ph;
                        mx::array slogits = apply_target_lm_head(lh_last);
                        mtp_.seed_tok = mx::reshape(
                            mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                        mtp_.seed_hidden = std::move(ph_last);
                        mtp_.seeded      = true;
                        mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
                        last_next_tok = next_tok;
                    }
                } else if (!is_last) {
                    mx::eval(eval_list);
                } else {
                    const CompiledStep& lm_st = plan_[static_cast<size_t>(lm_head_step_idx_)];
                    mx::array final_h = *slots[static_cast<size_t>(lm_st.in0)];
                    if (final_h.shape(1) > 1) {
                        final_h = mx::slice(final_h, {0, final_h.shape(1) - 1, 0}, {1, final_h.shape(1), final_h.shape(2)});
                    }
                    mx::array logits = apply_target_lm_head(final_h);
                    last_next_tok = mx::reshape(
                        mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                    mx::eval(last_next_tok);
                }
                mx::clear_cache();
            }
            out_next_token = last_next_tok.item<int32_t>();
            return true;
        }

        mx::array ids(tokens.data(), {n_total}, mx::int32);

        // 启用 MTP 时：在 Prefill (n_past==0) 同步保留全部 P 个位置的目标 hyper_final 并完成 MTP KV 预填充
        if (mtp_.ready && n_past == 0 && lm_head_step_idx_ >= 0 && final_hyper_slot_id_ >= 0) {
            int n_tokens = ids.shape(0);
            std::vector<std::optional<mx::array>> slots(num_slots_);
            slots[static_cast<size_t>(tokens_slot_id_)] = ids;

            run_llm_plan_range(compiled, slots, 0, static_cast<size_t>(lm_head_step_idx_),
                               &tokens, 0, n_tokens, /*can_slice_tail=*/false, /*save_verify=*/false);
            mx::array hyper_final = *slots[static_cast<size_t>(final_hyper_slot_id_)]; // [1, P, 8192]
            const CompiledStep& lm_st = plan_[static_cast<size_t>(lm_head_step_idx_)];
            mx::array final_h = *slots[static_cast<size_t>(lm_st.in0)]; // [1, P, D]
            if (n_tokens > 1) {
                final_h = mx::slice(final_h, {0, n_tokens - 1, 0}, {1, n_tokens, final_h.shape(2)});
            }
            mx::array logits   = apply_target_lm_head(final_h);
            mx::array next_tok = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});

            reset_mtp_state();
            mtp_prefill_from_target(ids, hyper_final, next_tok);
            mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
            mx::eval(next_tok);
            out_next_token = next_tok.item<int32_t>();
            return true;
        }

        if (mtp_.ready) mtp_.seeded = false;
        mx::array next_tok = run_llm_greedy_array(compiled, ids, &tokens, n_past);
        mx::eval(next_tok);
        out_next_token = next_tok.item<int32_t>();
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
        out_tokens.reserve(static_cast<size_t>(n_steps));
        return decode_greedy_impl(compiled, first_token, n_past, n_steps, eos_id, bos_id, stop_on_eos, &out_tokens, nullptr);
    }

    bool decode_greedy_steps_stream(const CompiledIR&                   compiled,
                                    int32_t                             first_token,
                                    int                                 n_past,
                                    int                                 n_steps,
                                    int                                 eos_id,
                                    int                                 bos_id,
                                    bool                                stop_on_eos,
                                    const std::function<bool(int32_t)>& on_token) override {
        if (n_steps <= 0) return true;
        return decode_greedy_impl(compiled, first_token, n_past, n_steps, eos_id, bos_id, stop_on_eos, nullptr, &on_token);
    }

    bool decode_greedy_impl(const CompiledIR&                   compiled,
                            int32_t                             first_token,
                            int                                 n_past,
                            int                                 n_steps,
                            int                                 eos_id,
                            int                                 bos_id,
                            bool                                stop_on_eos,
                            std::vector<int32_t>*               out_tokens,
                            const std::function<bool(int32_t)>* on_token) {
        std::vector<int32_t> merged_eos = compiled.eos_ids;
        for (int e : cfg_.get_int_vec("eos_ids")) {
            if (e >= 0 && std::find(merged_eos.begin(), merged_eos.end(), e) == merged_eos.end()) {
                merged_eos.push_back(static_cast<int32_t>(e));
            }
        }
        auto is_stop = [&](int32_t tid) {
            if (!stop_on_eos) return false;
            if (tid == eos_id || tid == bos_id) return true;
            return std::find(merged_eos.begin(), merged_eos.end(), tid) != merged_eos.end();
        };

        auto emit = [&](int32_t tid) -> bool {
            if (out_tokens) out_tokens->push_back(tid);
            if (is_stop(tid)) return false;
            if (on_token && *on_token && !(*on_token)(tid)) return false;
            return true;
        };

        if (!plan_built_) build_exec_plan(compiled);

        // MTP (Multi-Token Prediction) 投机解码主循环：
        // 自回归草案 K_draft 个 token -> 单次目标模型 L=K_draft+1 批量验证 -> O(1) 精确状态回滚 (GDN/PLE/QSA/MTP)
        if (mtp_.ready) {
            return decode_greedy_steps_mtp(compiled, first_token, n_past, n_steps, is_stop, out_tokens, on_token);
        }

        // 含 PLE N-gram CPU 查表的模型（如 Qwen4）：跨步 Layer-0 async_eval 流水线！
        if (!ple_tables_.empty()) {
            const bool can_pipe_l0 = can_pipe_l0_;
            std::vector<int32_t> one_tok(1);
            one_tok[0] = first_token;

            if (!can_pipe_l0) {
                int32_t cur_in = first_token;
                for (int s = 0; s < n_steps; ++s) {
                    one_tok[0] = cur_in;
                    mx::array ids(one_tok.data(), {1}, mx::int32);
                    mx::array nxt = run_llm_greedy_array(compiled, ids, &one_tok, n_past + s);
                    mx::eval(nxt);
                    const int32_t tid = nxt.item<int32_t>();
                    if (!emit(tid)) return true;
                    cur_in = tid;
                }
                return true;
            }

            mx::array cur_tok = run_llm_greedy_array(compiled, mx::array(one_tok.data(), {1}, mx::int32), &one_tok, n_past);
            mx::async_eval(cur_tok);

            for (int s = 1; s < n_steps; ++s) {
                mx::array saved_conv = gdn_plans_[0].conv_state;
                mx::array saved_ssm  = gdn_plans_[0].ssm_state;

                std::vector<std::optional<mx::array>> next_slots(num_slots_);
                next_slots[static_cast<size_t>(tokens_slot_id_)] = cur_tok;
                int nt_next = 1;
                run_llm_plan_range(compiled, next_slots, 0, static_cast<size_t>(ple_step_idx_),
                                   nullptr, n_past + s, nt_next, /*can_slice_tail=*/false);
                mx::async_eval(*next_slots[static_cast<size_t>(ple_input_slot_)]);

                const int32_t tid = cur_tok.item<int32_t>();
                if (!emit(tid)) {
                    mx::eval(*next_slots[static_cast<size_t>(ple_input_slot_)]);
                    gdn_plans_[0].conv_state = std::move(saved_conv);
                    gdn_plans_[0].ssm_state  = std::move(saved_ssm);
                    return true;
                }

                one_tok[0] = tid;
                run_llm_plan_range(compiled, next_slots, static_cast<size_t>(ple_step_idx_), plan_.size(),
                                   &one_tok, n_past + s, nt_next, /*can_slice_tail=*/false);
                mx::array logits = *next_slots[static_cast<size_t>(logits_slot_id_)];
                mx::array nxt_tok = mx::reshape(
                    mx::astype(mx::argmax(mx::reshape(logits, {-1}), -1), mx::int32), {1});
                mx::async_eval(nxt_tok);
                cur_tok = std::move(nxt_tok);
            }

            const int32_t last_tid = cur_tok.item<int32_t>();
            emit(last_tid);
            return true;
        }

        // 标准 LLM（如 Qwen2）：1-step async_eval GPU 流水线，彻底消除 CPU 构图与 GPU 计算空泡
        mx::array cur_tok = run_llm_greedy_array(compiled, mx::array(&first_token, {1}, mx::int32), nullptr, n_past);
        mx::async_eval(cur_tok);

        for (int s = 1; s < n_steps; ++s) {
            mx::array nxt_tok = run_llm_greedy_array(compiled, cur_tok, nullptr, n_past + s);
            mx::async_eval(nxt_tok);

            const int32_t tid = cur_tok.item<int32_t>();
            if (!emit(tid)) {
                mx::eval(nxt_tok);
                return true;
            }
            cur_tok = std::move(nxt_tok);
        }

        const int32_t last_tid = cur_tok.item<int32_t>();
        emit(last_tid);
        return true;
    }

    // 10. 同头多请求（Shared-Prefix Multi-Request）批执行：
    //     - 标准 GQA 架构 (Qwen2/Llama): Phase 1 单份前缀 KV [1, Hkv, P, D] + Phase 2 批量 Hydragen/Cascade Split Attention
    //     - 混合 SSM+QSA 架构 (Qwen4): Phase 1 单次前缀 + GDN/PLE 状态快照 + QSA 前缀 KV 零复制复用
    bool execute_shared_prefix_batch(const CompiledIR&                        base_compiled,
                                     const CompiledSharedPrefixIR&            sp_compiled,
                                     const std::vector<int32_t>&              prefix_tokens,
                                     const std::vector<std::vector<int32_t>>& suffixes,
                                     int                                      max_new_tokens,
                                     int                                      eos_id,
                                     int                                      bos_id,
                                     const std::vector<int>&                  eos_ids,
                                     SharedPrefixResult&                      out_result) override {
        out_result = SharedPrefixResult{};
        if (prefix_tokens.empty() || suffixes.empty()) return false;
        if (!plan_built_) build_exec_plan(base_compiled);

        const int B = static_cast<int>(suffixes.size());
        const int P_orig = static_cast<int>(prefix_tokens.size());
        out_result.token_ids.resize(static_cast<size_t>(B));
        out_result.finish_reasons.assign(static_cast<size_t>(B), "stop");
        out_result.prefix_tokens        = P_orig;
        out_result.shared_kv_bytes      = sp_compiled.total_shared_kv_bytes;
        out_result.independent_kv_bytes = sp_compiled.independent_kv_bytes;
        out_result.saved_kv_bytes       = sp_compiled.saved_kv_bytes;
        out_result.kv_savings_pct       = sp_compiled.kv_savings_pct;

        std::vector<int32_t> merged_eos = base_compiled.eos_ids;
        for (int e : eos_ids) {
            if (e >= 0 && std::find(merged_eos.begin(), merged_eos.end(), e) == merged_eos.end()) {
                merged_eos.push_back(static_cast<int32_t>(e));
            }
        }
        for (int e : cfg_.get_int_vec("eos_ids")) {
            if (e >= 0 && std::find(merged_eos.begin(), merged_eos.end(), e) == merged_eos.end()) {
                merged_eos.push_back(static_cast<int32_t>(e));
            }
        }
        auto is_stop = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            return std::find(merged_eos.begin(), merged_eos.end(), tid) != merged_eos.end();
        };

        // ---- 路径 B：混合架构（如 Qwen4 GDN+PLE+QSA）：单次前缀 Prefill + GDN/PLE 状态快照 + QSA KV 复用 ----
        if (!sp_compiled.uses_cascade_attention || !ple_tables_.empty() || !gdn_plans_.empty()) {
            out_result.used_cascade_batch = false;
            reset_caches();
            const bool saved_mtp_ready = mtp_.ready;
            mtp_.ready = false; // 保证快照与复用的确定性

            int32_t prefix_next = 0;
            auto t0 = std::chrono::steady_clock::now();
            if (!execute_greedy(base_compiled, prefix_tokens, 0, prefix_next)) {
                mtp_.ready = saved_mtp_ready;
                return false;
            }
            auto t1 = std::chrono::steady_clock::now();
            out_result.prefix_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // 快照前缀结束时的 GDN/PLE 状态（QSA KV[0..P) 保持单份原位共享）
            std::vector<mx::array> saved_gdn_conv, saved_gdn_ssm, saved_ple_conv;
            std::vector<std::vector<int64_t>> saved_ple_hist;
            saved_gdn_conv.reserve(gdn_plans_.size());
            saved_gdn_ssm.reserve(gdn_plans_.size());
            for (const auto& g : gdn_plans_) {
                saved_gdn_conv.push_back(g.conv_state);
                saved_gdn_ssm.push_back(g.ssm_state);
            }
            saved_ple_conv.reserve(ple_plans_.size());
            for (const auto& p : ple_plans_) saved_ple_conv.push_back(p.conv_state);
            saved_ple_hist.reserve(ple_tables_.size());
            for (const auto& tbl : ple_tables_) saved_ple_hist.push_back(tbl.save_history());

            double sum_suf_ms = 0.0, sum_dec_ms = 0.0;
            for (int b = 0; b < B; ++b) {
                for (size_t i = 0; i < gdn_plans_.size(); ++i) {
                    gdn_plans_[i].conv_state = saved_gdn_conv[i];
                    gdn_plans_[i].ssm_state  = saved_gdn_ssm[i];
                }
                for (size_t i = 0; i < ple_plans_.size(); ++i) ple_plans_[i].conv_state = saved_ple_conv[i];
                for (size_t i = 0; i < ple_tables_.size(); ++i) ple_tables_[i].restore_history(saved_ple_hist[i]);
                for (auto& q : qsa_plans_) trim_qsa_block_cache(q, P_orig);

                const auto& suf = suffixes[static_cast<size_t>(b)];
                out_result.suffix_tokens_total += static_cast<int>(suf.size());
                int32_t first_tok = prefix_next;
                int     n_past    = P_orig;
                if (!suf.empty()) {
                    auto ts0 = std::chrono::steady_clock::now();
                    if (!execute_greedy(base_compiled, suf, P_orig, first_tok)) {
                        mtp_.ready = saved_mtp_ready;
                        return false;
                    }
                    auto ts1 = std::chrono::steady_clock::now();
                    sum_suf_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                    n_past = P_orig + static_cast<int>(suf.size());
                }
                if (max_new_tokens <= 0 || is_stop(first_tok)) {
                    out_result.finish_reasons[static_cast<size_t>(b)] = (max_new_tokens <= 0) ? "length" : "stop";
                    continue;
                }
                out_result.token_ids[static_cast<size_t>(b)].push_back(first_tok);
                out_result.completion_tokens_total += 1;
                if (max_new_tokens > 1) {
                    std::vector<int32_t> rest;
                    auto td0 = std::chrono::steady_clock::now();
                    if (!decode_greedy_steps(base_compiled, first_tok, n_past, max_new_tokens - 1,
                                             eos_id, bos_id, true, rest)) {
                        mtp_.ready = saved_mtp_ready;
                        return false;
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    sum_dec_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
                    bool hit_stop = false;
                    for (int32_t tid : rest) {
                        if (is_stop(tid)) { hit_stop = true; break; }
                        out_result.token_ids[static_cast<size_t>(b)].push_back(tid);
                        out_result.completion_tokens_total += 1;
                    }
                    out_result.finish_reasons[static_cast<size_t>(b)] = hit_stop ? "stop" : "length";
                } else {
                    out_result.finish_reasons[static_cast<size_t>(b)] = "length";
                }
            }
            mtp_.ready = saved_mtp_ready;
            out_result.suffix_prefill_ms = sum_suf_ms;
            out_result.decode_ms         = sum_dec_ms;
            return true;
        }

        // ---- 路径 A：标准 GQA Transformer — 完整 Hydragen / Cascade Split Attention 批量执行 ----
        // 查找 CASCADE_GQA_ATTENTION 绑定的共享前缀 K/V 缓存名
        std::string k_cache_name, v_cache_name;
        for (const auto& op : sp_compiled.suffix_compiled.ir.ops) {
            if (op.op == OpType::CASCADE_GQA_ATTENTION && op.cache_refs.size() >= 2) {
                k_cache_name = op.cache_refs[0];
                v_cache_name = op.cache_refs[1];
                break;
            }
        }
        auto kit = cache_banks_.find(k_cache_name);
        auto vit = cache_banks_.find(v_cache_name);
        const int hdim = resolve_head_dim();
        if (kit == cache_banks_.end() || vit == cache_banks_.end() || (hdim % 32 != 0) || hdim > 256) {
            return Backend::execute_shared_prefix_batch(
                base_compiled, sp_compiled, prefix_tokens, suffixes,
                max_new_tokens, eos_id, bos_id, eos_ids, out_result);
        }

        // 若存在空后缀且前缀长度 >= 2，将前缀末 token 移入所有后缀头部，确保每个后缀长度 S_b >= 1
        std::vector<int32_t> eff_prefix = prefix_tokens;
        std::vector<std::vector<int32_t>> eff_suffixes = suffixes;
        bool has_empty_suf = false;
        for (const auto& s : eff_suffixes) {
            if (s.empty()) { has_empty_suf = true; break; }
        }
        if (has_empty_suf) {
            if (eff_prefix.size() < 2) {
                return Backend::execute_shared_prefix_batch(
                    base_compiled, sp_compiled, prefix_tokens, suffixes,
                    max_new_tokens, eos_id, bos_id, eos_ids, out_result);
            }
            int32_t pivot = eff_prefix.back();
            eff_prefix.pop_back();
            for (auto& s : eff_suffixes) {
                s.insert(s.begin(), pivot);
            }
        }

        const int P_eff = static_cast<int>(eff_prefix.size());
        int S_max = 0;
        std::vector<int32_t> suf_lens_host(static_cast<size_t>(B), 0);
        for (int b = 0; b < B; ++b) {
            int sb = static_cast<int>(eff_suffixes[static_cast<size_t>(b)].size());
            suf_lens_host[static_cast<size_t>(b)] = sb;
            S_max = std::max(S_max, sb);
            out_result.suffix_tokens_total += static_cast<int>(suffixes[static_cast<size_t>(b)].size());
        }

        CacheBank* k_bank = &kit->second;
        CacheBank* v_bank = &vit->second;
        const int  n_layers = cfg_.get_int("n_layer", 0);
        const int  n_kv     = cfg_.get_int("n_head_kv", 0);
        const mx::Dtype kv_dtype = k_bank->dtype;

        // 1. Phase 1 (B=1): 单次执行共同前缀图，仅在显存中生成 1 份共享 prefix_k / prefix_v [1, Hkv, P_eff, D]
        reset_caches();
        auto tp0 = std::chrono::steady_clock::now();
        {
            mx::array p_ids(eff_prefix.data(), {P_eff}, mx::int32);
            mx::array p_logits = run_llm_plan(base_compiled, p_ids, &eff_prefix, 0);
            std::vector<mx::array> eval_p;
            eval_p.reserve(static_cast<size_t>(n_layers) * 2 + 1);
            eval_p.push_back(p_logits);
            for (int l = 0; l < n_layers; ++l) {
                eval_p.push_back(k_bank->layers[static_cast<size_t>(l)]);
                eval_p.push_back(v_bank->layers[static_cast<size_t>(l)]);
            }
            mx::eval(eval_p);
        }
        auto tp1 = std::chrono::steady_clock::now();
        out_result.prefix_prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        std::vector<mx::array> prefix_k, prefix_v;
        prefix_k.reserve(static_cast<size_t>(n_layers));
        prefix_v.reserve(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            prefix_k.push_back(mx::slice(k_bank->layers[static_cast<size_t>(l)],
                                         {0, 0, 0, 0}, {1, n_kv, P_eff, hdim}));
            prefix_v.push_back(mx::slice(v_bank->layers[static_cast<size_t>(l)],
                                         {0, 0, 0, 0}, {1, n_kv, P_eff, hdim}));
        }

        // 2. Phase 2 私有后缀 KV 分配：每层仅分配 [B, Hkv, S_cap, D]，绝不复制 P_eff 前缀！
        const int S_cap = S_max + std::max(1, max_new_tokens);
        std::vector<mx::array> priv_k, priv_v;
        priv_k.reserve(static_cast<size_t>(n_layers));
        priv_v.reserve(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            priv_k.push_back(mx::zeros({B, n_kv, S_cap, hdim}, kv_dtype));
            priv_v.push_back(mx::zeros({B, n_kv, S_cap, hdim}, kv_dtype));
        }

        // 精确回填实际 GPU KV 内存占用
        const size_t el_bytes = mx::size_of(kv_dtype);
        const size_t kv_per_tok_all_layers =
            static_cast<size_t>(n_layers) * 2u * static_cast<size_t>(n_kv) * static_cast<size_t>(hdim) * el_bytes;
        out_result.shared_kv_bytes      = (static_cast<size_t>(P_eff) + static_cast<size_t>(B) * static_cast<size_t>(S_cap)) * kv_per_tok_all_layers;
        out_result.independent_kv_bytes = static_cast<size_t>(B) * (static_cast<size_t>(P_eff) + static_cast<size_t>(S_cap)) * kv_per_tok_all_layers;
        out_result.saved_kv_bytes       = (out_result.independent_kv_bytes > out_result.shared_kv_bytes)
                                              ? (out_result.independent_kv_bytes - out_result.shared_kv_bytes)
                                              : 0;
        out_result.kv_savings_pct       = (out_result.independent_kv_bytes > 0)
                                              ? (100.0 * static_cast<double>(out_result.saved_kv_bytes) /
                                                 static_cast<double>(out_result.independent_kv_bytes))
                                              : 0.0;
        out_result.used_cascade_batch   = true;

        // 3. Phase 2a: B 路并发后缀 Prefill ([B, S_max])，右填充并按 S_b-1 精准提取各自末 token logits
        std::vector<int32_t> suf_mat(static_cast<size_t>(B) * static_cast<size_t>(S_max), 0);
        std::vector<int32_t> last_idx_host(static_cast<size_t>(B), 0);
        for (int b = 0; b < B; ++b) {
            const auto& s = eff_suffixes[static_cast<size_t>(b)];
            for (size_t t = 0; t < s.size(); ++t) {
                suf_mat[static_cast<size_t>(b) * static_cast<size_t>(S_max) + t] = s[t];
            }
            last_idx_host[static_cast<size_t>(b)] = static_cast<int32_t>(s.size() - 1);
        }

        mx::array suf_ids_gpu(suf_mat.data(), {B, S_max}, mx::int32);
        mx::array suf_lens_gpu(suf_lens_host.data(), {B}, mx::int32);
        mx::array last_idx_gpu(last_idx_host.data(), {B, 1, 1}, mx::int32);
        mx::array prefill_pos_gpu = mx::full({B}, P_eff, mx::int32);

        auto ts0 = std::chrono::steady_clock::now();
        mx::array suf_logits = run_shared_prefix_phase2_step(
            suf_ids_gpu, B, S_max, /*write_pos=*/0, /*s_cur=*/S_max,
            S_max, S_cap, /*is_decode=*/false, prefill_pos_gpu, suf_lens_gpu,
            &last_idx_gpu, k_bank, v_bank, prefix_k, prefix_v, priv_k, priv_v);
        mx::array cur_toks = mx::reshape(
            mx::astype(mx::argmax(mx::reshape(suf_logits, {B, cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {B});
        mx::eval(cur_toks);
        auto ts1 = std::chrono::steady_clock::now();
        out_result.suffix_prefill_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        std::vector<bool> finished(static_cast<size_t>(B), false);
        int active_cnt = 0;
        {
            const int32_t* p = cur_toks.data<int32_t>();
            for (int b = 0; b < B; ++b) {
                if (max_new_tokens <= 0) {
                    finished[static_cast<size_t>(b)] = true;
                    out_result.finish_reasons[static_cast<size_t>(b)] = "length";
                } else if (is_stop(p[b])) {
                    finished[static_cast<size_t>(b)] = true;
                    out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
                } else {
                    out_result.token_ids[static_cast<size_t>(b)].push_back(p[b]);
                    out_result.completion_tokens_total += 1;
                    if (max_new_tokens == 1) {
                        finished[static_cast<size_t>(b)] = true;
                        out_result.finish_reasons[static_cast<size_t>(b)] = "length";
                    } else {
                        ++active_cnt;
                    }
                }
            }
        }
        if (active_cnt == 0 || max_new_tokens <= 1) {
            return true;
        }

        // 4. Phase 2b: B 路并发异步流水线 Decode（模型权重仅读 1 次 + 单份共享前缀 KV 经 Cascade 核读 1 次！）
        std::vector<int32_t> pos_host(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            pos_host[static_cast<size_t>(b)] = P_eff + suf_lens_host[static_cast<size_t>(b)];
        }

        auto submit_decode = [&](const mx::array& in_toks_1d, int step) -> mx::array {
            std::vector<int32_t> step_pos(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) step_pos[static_cast<size_t>(b)] = pos_host[static_cast<size_t>(b)] + step;
            mx::array pos_gpu(step_pos.data(), {B}, mx::int32);
            mx::array ids_2d = mx::reshape(in_toks_1d, {B, 1});
            mx::array logits = run_shared_prefix_phase2_step(
                ids_2d, B, 1, /*write_pos=*/S_max + step, /*s_cur=*/S_max + step + 1,
                S_max, S_cap, /*is_decode=*/true, pos_gpu, suf_lens_gpu,
                nullptr, k_bank, v_bank, prefix_k, prefix_v, priv_k, priv_v);
            return mx::reshape(mx::astype(mx::argmax(mx::reshape(logits, {B, cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {B});
        };

        auto td0 = std::chrono::steady_clock::now();
        const int dec_steps = max_new_tokens - 1;
        mx::array pending_toks = submit_decode(cur_toks, 0);
        mx::async_eval(pending_toks);

        for (int step = 1; step < dec_steps; ++step) {
            mx::array next_pending = submit_decode(pending_toks, step);
            mx::async_eval(next_pending);

            mx::eval(pending_toks);
            const int32_t* p = pending_toks.data<int32_t>();
            active_cnt = 0;
            for (int b = 0; b < B; ++b) {
                if (finished[static_cast<size_t>(b)]) continue;
                if (is_stop(p[b])) {
                    finished[static_cast<size_t>(b)] = true;
                    out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
                } else {
                    out_result.token_ids[static_cast<size_t>(b)].push_back(p[b]);
                    out_result.completion_tokens_total += 1;
                    ++active_cnt;
                }
            }
            if (active_cnt == 0) {
                mx::eval(next_pending);
                auto td1 = std::chrono::steady_clock::now();
                out_result.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                return true;
            }
            pending_toks = std::move(next_pending);
        }

        // 读回最后一步
        mx::eval(pending_toks);
        const int32_t* p = pending_toks.data<int32_t>();
        for (int b = 0; b < B; ++b) {
            if (finished[static_cast<size_t>(b)]) continue;
            if (is_stop(p[b])) {
                out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
            } else {
                out_result.token_ids[static_cast<size_t>(b)].push_back(p[b]);
                out_result.completion_tokens_total += 1;
                out_result.finish_reasons[static_cast<size_t>(b)] = "length";
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        out_result.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        return true;
    }

    // Phase 2 批量执行单步（Suffix Prefill [B, S_max] 或 Batched Decode [B, 1]）：
    // 复用扁平化融合计划 + Hydragen/Cascade Split Attention（单份只读 prefix_k/v + 私有 priv_k/v）
    mx::array run_shared_prefix_phase2_step(const mx::array&          ids_2d,
                                            int                       B,
                                            int                       L,
                                            int                       write_pos,
                                            int                       s_cur,
                                            int                       s_max,
                                            int                       s_cap,
                                            bool                      is_decode,
                                            const mx::array&          pos_offsets_1d,
                                            const mx::array&          suf_lens_gpu,
                                            const mx::array*          last_idx_gpu,
                                            const CacheBank*          k_bank,
                                            const CacheBank*          v_bank,
                                            const std::vector<mx::array>& prefix_k,
                                            const std::vector<mx::array>& prefix_v,
                                            std::vector<mx::array>&   priv_k,
                                            std::vector<mx::array>&   priv_v) {
        const int hdim     = cached_head_dim_;
        const int n_head   = cached_n_head_;
        const int n_kv     = cached_n_head_kv_;
        const int gqa      = n_head / std::max(1, n_kv);
        const int tile_p   = (hdim <= 128) ? 16 : 8;
        const int p_len    = prefix_k[0].shape(2);
        const int n_splits = (p_len >= 128) ? std::clamp((p_len + 63) / 64, 1, 16) : 1;
        const mx::Dtype kv_dtype = k_bank->dtype;

        // 提前在循环外构造一次共享维参缓冲（避免 24 层重复分配）
        const int32_t pre_dims_host[4] = {B, L, p_len, n_splits};
        mx::array pre_dims_gpu(pre_dims_host, {4}, mx::int32);
        const int32_t suf_dims_host[6] = {L, s_cur, s_max, s_cap, n_splits, B};
        mx::array suf_dims_gpu(suf_dims_host, {6}, mx::int32);

        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = ids_2d;
        int cur_L = L;

        for (size_t sidx = 0; sidx < plan_.size(); ++sidx) {
            if (last_idx_gpu && cur_L > 1 && static_cast<int>(sidx) == plan_slice_step_idx_) {
                for (int sid : slice_live_slot_ids_) {
                    auto& opt = slots[static_cast<size_t>(sid)];
                    if (opt.has_value() && opt->ndim() == 3 && opt->shape(1) == cur_L) {
                        opt = mx::take_along_axis(*opt, *last_idx_gpu, 1); // [B, 1, D]
                    }
                }
                cur_L = 1;
            }

            const CompiledStep& st = plan_[sidx];
            if (st.kind == StepKind::FusedLinear) {
                const auto& fl = fused_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::quantized_matmul(
                    x, fl.qw.w, fl.qw.scales, fl.qw.biases,
                    true, fl.qw.group_size, fl.qw.bits, fl.qw.mode);
                if (fl.bias.has_value()) merged = mx::add(merged, *fl.bias);
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedDenseLinear) {
                const auto& fl = fused_dense_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::matmul(x, mx::transpose(fl.w));
                if (fl.bias.has_value()) merged = mx::add(merged, *fl.bias);
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedResidualRmsNorm) {
                auto res = compiled_add_rmsnorm_({
                    *slots[static_cast<size_t>(st.in0)],
                    *slots[static_cast<size_t>(st.in1)],
                    *st.dw
                });
                slots[static_cast<size_t>(st.out)]  = std::move(res[0]);
                slots[static_cast<size_t>(st.out2)] = std::move(res[1]);
                continue;
            }

            switch (st.op) {
                case OpType::EMBEDDING: {
                    const mx::array& ids = *slots[static_cast<size_t>(st.in0)];
                    if (st.qw) {
                        slots[static_cast<size_t>(st.out)] = mx::dequantize(
                            mx::take(st.qw->w, ids, 0),
                            mx::take(st.qw->scales, ids, 0),
                            mx::take(st.qw->biases, ids, 0),
                            st.qw->group_size, st.qw->bits, st.qw->mode);
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::take(*st.dw, ids, 0);
                    }
                    break;
                }
                case OpType::RMS_NORM: {
                    const float eps = cached_rms_eps_;
                    std::optional<mx::array> w_opt = st.dw ? std::optional<mx::array>(*st.dw) : std::nullopt;
                    slots[static_cast<size_t>(st.out)] =
                        mx::fast::rms_norm(*slots[static_cast<size_t>(st.in0)], w_opt, eps);
                    break;
                }
                case OpType::LINEAR: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::array out = st.qw
                        ? mx::quantized_matmul(x, st.qw->w, st.qw->scales, st.qw->biases,
                                               true, st.qw->group_size, st.qw->bits, st.qw->mode)
                        : mx::matmul(x, mx::transpose(*st.dw));
                    if (st.dbias) out = mx::add(out, *st.dbias);
                    slots[static_cast<size_t>(st.out)] = std::move(out);
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const mx::array& in = *slots[static_cast<size_t>(st.in0)];
                    const int n_h = in.shape(2) / hdim;
                    mx::array x4  = mx::transpose(mx::reshape(in, {B, cur_L, n_h, hdim}), {0, 2, 1, 3});
                    slots[static_cast<size_t>(st.out)] =
                        mx::fast::rope(x4, hdim, false, cached_rope_base_, 1.0f, pos_offsets_1d);
                    break;
                }
                case OpType::CACHE_APPEND: {
                    mx::array src = *slots[static_cast<size_t>(st.in0)];
                    if (src.dtype() != kv_dtype) src = mx::astype(src, kv_dtype);
                    if (src.ndim() == 3) {
                        src = mx::transpose(mx::reshape(src, {B, cur_L, n_kv, hdim}), {0, 2, 1, 3});
                    }
                    const size_t l = static_cast<size_t>(st.layer_idx);
                    if (st.cache == k_bank) {
                        priv_k[l] = mx::slice_update(priv_k[l], src,
                                                     {0, 0, write_pos, 0},
                                                     {B, n_kv, write_pos + cur_L, hdim});
                        slots[static_cast<size_t>(st.out)] = priv_k[l];
                    } else if (st.cache == v_bank) {
                        priv_v[l] = mx::slice_update(priv_v[l], src,
                                                     {0, 0, write_pos, 0},
                                                     {B, n_kv, write_pos + cur_L, hdim});
                        slots[static_cast<size_t>(st.out)] = priv_v[l];
                    }
                    break;
                }
                case OpType::GQA_ATTENTION:
                case OpType::CASCADE_GQA_ATTENTION: {
                    const size_t l = static_cast<size_t>(st.layer_idx);
                    mx::array q = *slots[static_cast<size_t>(st.in0)];
                    if (q.dtype() != kv_dtype) q = mx::astype(q, kv_dtype);
                    const mx::array& kp = prefix_k[l]; // [1, Hkv, P_eff, D] — 全批次共享 1 份！
                    const mx::array& vp = prefix_v[l];
                    const int p_len = kp.shape(2);

                    // Stage 1: Split-P Hydragen 共享前缀注意力（满载 M5 Max 全 GPU 核心 + 8 SG/TG 共享 SRAM 加载）
                    const int total_q = B * gqa * cur_L;
                    const int z_grid  = (total_q + 7) / 8;
                    auto pre_out = kernel_cascade_prefix_attn_(
                        {q, kp, vp, pre_dims_gpu},
                        {{n_splits, B, n_head, cur_L, hdim}, {n_splits, B, n_head, cur_L}},
                        {mx::float32, mx::float32},
                        {256, n_kv * n_splits, z_grid},
                        {256, 1, 1},
                        {{"T", kv_dtype}, {"HQ", n_head}, {"HKV", n_kv},
                         {"HDIM", hdim}, {"TILE_P", tile_p}},
                        std::nullopt, false, {});

                    // Stage 2: Split-P LSE 归约 + 私有后缀注意力合并（直接输出 [B, cur_L, n_embd]，零动态重编译）
                    slots[static_cast<size_t>(st.out)] = kernel_cascade_suffix_merge_(
                        {q, priv_k[l], priv_v[l], pre_out[0], pre_out[1], suf_lens_gpu, suf_dims_gpu},
                        {{B, cur_L, n_head * hdim}},
                        {kv_dtype},
                        {32, n_head, B * cur_L},
                        {32, 1, 1},
                        {{"T", kv_dtype}, {"HQ", n_head}, {"HKV", n_kv},
                         {"HDIM", hdim}, {"IS_DECODE", is_decode}},
                        std::nullopt, false, {})[0];
                    break;
                }
                case OpType::SWIGLU: {
                    slots[static_cast<size_t>(st.out)] = compiled_swiglu_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)]
                    })[0];
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::add(*slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)]);
                    break;
                }
                default:
                    break;
            }
        }

        mx::array logits = *slots[static_cast<size_t>(logits_slot_id_)];
        if (logits.ndim() == 3 && logits.shape(1) > 1 && last_idx_gpu) {
            logits = mx::take_along_axis(logits, *last_idx_gpu, 1);
        }
        return logits;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        int in_dim = cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
        if (auto it = compiled.slot_feature_dims.find("inputs"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        int out_dim = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            out_dim = it->second;
        }
        if (batch_size <= 0 || in_dim <= 0 || out_dim <= 0) return false;
        mx::array x(inputs.data(), {batch_size, in_dim}, mx::float32);
        mx::array logits = mx::astype(run_dense_forward(compiled, x, nullptr), mx::float32);
        mx::eval(logits);

        const size_t n = static_cast<size_t>(logits.size());
        out_logits.resize(n);
        std::memcpy(out_logits.data(), logits.data<float>(), n * sizeof(float));
        return true;
    }

    static bool check_differentiable_ir(const CompiledIR& compiled) {
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto op = compiled.ir.ops[i].op;
            switch (op) {
                case OpType::WHERE:
                case OpType::TOPK:
                case OpType::MOE_DISPATCH:
                case OpType::SPARSE_MOE:
                case OpType::QSA_ATTENTION:
                case OpType::GATED_DELTANET:
                case OpType::PLE_LAYER:
                case OpType::HC_EXPAND:
                case OpType::HC_PRE_MIX:
                case OpType::HC_INJECT:
                case OpType::CASCADE_GQA_ATTENTION:
                    std::fprintf(stderr, "[llmoo/mlx] Backward error: operator '%s' (op #%zu) is non-differentiable or unsupported in autograd\n",
                                 op_type_name(op), i);
                    return false;
                default:
                    break;
            }
        }
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        if (!check_differentiable_ir(compiled)) return false;
        int in_dim = cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
        if (auto it = compiled.slot_feature_dims.find("inputs"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        if (batch_size <= 0 || in_dim <= 0 || param_order_.empty()) return false;

        mx::array x(inputs.data(), {batch_size, in_dim}, mx::float32);
        mx::array y(labels.data(), {batch_size}, mx::int32);

        std::vector<mx::array> pvals;
        std::vector<int> argnums;
        pvals.reserve(param_order_.size());
        argnums.reserve(param_order_.size());
        for (size_t i = 0; i < param_order_.size(); ++i) {
            pvals.push_back(dense_weights_.at(param_order_[i]));
            argnums.push_back(static_cast<int>(i));
        }

        auto loss_fn = [&](const std::vector<mx::array>& params) -> std::vector<mx::array> {
            std::unordered_map<std::string, mx::array> ov;
            ov.reserve(param_order_.size());
            for (size_t i = 0; i < param_order_.size(); ++i) {
                ov.emplace(param_order_[i], params[i]);
            }
            mx::array logits = run_dense_forward(compiled, x, &ov);
            mx::array loss   = mx::mean(mx::fast::cross_entropy(logits, y));
            return {loss, logits};
        };

        auto vg = mx::value_and_grad(loss_fn, argnums);
        auto [outputs, grads] = vg(pvals);
        mx::array loss   = outputs[0];
        mx::array logits = outputs[1];
        mx::array preds  = mx::argmax(logits, -1);
        mx::array corr   = mx::sum(mx::equal(preds, mx::astype(y, preds.dtype())));

        adam_step_ += 1;
        const float lr  = train_cfg.lr;
        const float wd  = train_cfg.weight_decay;
        const float b1  = train_cfg.beta1;
        const float b2  = train_cfg.beta2;
        const float eps = train_cfg.eps;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(adam_step_));

        std::vector<mx::array> eval_list;
        eval_list.reserve(param_order_.size() * 3 + 2);
        eval_list.push_back(loss);
        eval_list.push_back(corr);

        for (size_t i = 0; i < param_order_.size(); ++i) {
            const std::string& pname = param_order_[i];
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            mx::array& w = dense_weights_.at(pname);
            const mx::array& g = grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                auto [mit, _m] = adam_m_.try_emplace(pname, mx::zeros_like(w));
                auto [vit, _v] = adam_v_.try_emplace(pname, mx::zeros_like(w));
                mx::array& m = mit->second;
                mx::array& v = vit->second;
                m = mx::add(mx::multiply(mx::array(b1), m), mx::multiply(mx::array(1.0f - b1), g));
                v = mx::add(mx::multiply(mx::array(b2), v), mx::multiply(mx::array(1.0f - b2), mx::square(g)));
                mx::array mhat    = mx::divide(m, mx::array(bc1));
                mx::array vhat    = mx::divide(v, mx::array(bc2));
                mx::array decayed = mx::multiply(w, mx::array(1.0f - lr * wd));
                w = mx::subtract(decayed, mx::divide(mx::multiply(mx::array(lr), mhat),
                                                     mx::add(mx::sqrt(vhat), mx::array(eps))));
                eval_list.push_back(w);
                eval_list.push_back(m);
                eval_list.push_back(v);
            }
        }

        mx::eval(eval_list);
        plan_built_ = false;
        out_metrics.total    = batch_size;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = static_cast<int>(corr.item<uint32_t>());
        out_metrics.accuracy = static_cast<double>(out_metrics.correct) / static_cast<double>(batch_size);
        return true;
    }

    bool train_step_mse(const CompiledIR&         compiled,
                        const std::vector<float>& inputs,
                        const std::vector<float>& targets,
                        int                       batch_size,
                        const TrainConfig&        train_cfg,
                        TrainMetrics&             out_metrics,
                        float                     max_grad_norm = 0.0f) override {
        if (!check_differentiable_ir(compiled)) return false;
        int in_dim = cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
        if (auto it = compiled.slot_feature_dims.find("inputs"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            in_dim = it->second;
        }
        if (batch_size <= 0 || in_dim <= 0 || param_order_.empty() || targets.empty()) return false;

        mx::array x(inputs.data(), {batch_size, in_dim}, mx::float32);
        mx::array y_flat(targets.data(), {static_cast<int>(targets.size())}, mx::float32);

        std::vector<mx::array> pvals;
        std::vector<int> argnums;
        pvals.reserve(param_order_.size());
        argnums.reserve(param_order_.size());
        for (size_t i = 0; i < param_order_.size(); ++i) {
            pvals.push_back(dense_weights_.at(param_order_[i]));
            argnums.push_back(static_cast<int>(i));
        }

        auto loss_fn = [&](const std::vector<mx::array>& params) -> std::vector<mx::array> {
            std::unordered_map<std::string, mx::array> ov;
            ov.reserve(param_order_.size());
            for (size_t i = 0; i < param_order_.size(); ++i) {
                ov.emplace(param_order_[i], params[i]);
            }
            mx::array pred = mx::astype(run_dense_forward(compiled, x, &ov), mx::float32);
            mx::array y    = mx::reshape(y_flat, pred.shape());
            mx::array diff = mx::subtract(pred, y);
            mx::array loss = mx::mean(mx::multiply(diff, diff));
            return {loss};
        };

        auto vg = mx::value_and_grad(loss_fn, argnums);
        auto [outputs, grads] = vg(pvals);
        mx::array loss = outputs[0];

        mx::array grad_scale = mx::array(1.0f);
        if (max_grad_norm > 0.0f) {
            mx::array sum_sq = mx::array(0.0f);
            for (size_t i = 0; i < param_order_.size(); ++i) {
                if (is_weight_frozen(param_order_[i], train_cfg.frozen_weights)) continue;
                sum_sq = mx::add(sum_sq, mx::sum(mx::square(grads[i])));
            }
            mx::array gnorm = mx::sqrt(mx::add(sum_sq, mx::array(1e-12f)));
            grad_scale = mx::minimum(mx::array(1.0f), mx::divide(mx::array(max_grad_norm), gnorm));
        }

        adam_step_ += 1;
        const float lr  = train_cfg.lr;
        const float wd  = train_cfg.weight_decay;
        const float b1  = train_cfg.beta1;
        const float b2  = train_cfg.beta2;
        const float eps = train_cfg.eps;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(adam_step_));

        std::vector<mx::array> eval_list;
        eval_list.reserve(param_order_.size() * 3 + 1);
        eval_list.push_back(loss);

        for (size_t i = 0; i < param_order_.size(); ++i) {
            const std::string& pname = param_order_[i];
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            mx::array& w = dense_weights_.at(pname);
            mx::array g  = (max_grad_norm > 0.0f) ? mx::multiply(grads[i], grad_scale) : grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                auto [mit, _m] = adam_m_.try_emplace(pname, mx::zeros_like(w));
                auto [vit, _v] = adam_v_.try_emplace(pname, mx::zeros_like(w));
                mx::array& m = mit->second;
                mx::array& v = vit->second;
                m = mx::add(mx::multiply(mx::array(b1), m), mx::multiply(mx::array(1.0f - b1), g));
                v = mx::add(mx::multiply(mx::array(b2), v), mx::multiply(mx::array(1.0f - b2), mx::square(g)));
                mx::array mhat    = mx::divide(m, mx::array(bc1));
                mx::array vhat    = mx::divide(v, mx::array(bc2));
                mx::array decayed = mx::multiply(w, mx::array(1.0f - lr * wd));
                w = mx::subtract(decayed, mx::divide(mx::multiply(mx::array(lr), mhat),
                                                     mx::add(mx::sqrt(vhat), mx::array(eps))));
                eval_list.push_back(w);
                eval_list.push_back(m);
                eval_list.push_back(v);
            }
        }

        mx::eval(eval_list);
        plan_built_ = false;
        out_metrics.total    = batch_size;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = 0;
        out_metrics.accuracy = 0.0;
        return true;
    }

    bool train_step_tokens(const CompiledIR&           compiled,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f) override {
        if (!check_differentiable_ir(compiled)) return false;
        const int seq_len = static_cast<int>(tokens.size());
        if (seq_len <= 0 || targets.size() != tokens.size() || param_order_.empty()) return false;

        mx::array tok_arr(tokens.data(), {seq_len}, mx::int32);
        mx::array tgt_arr(targets.data(), {seq_len}, mx::int32);

        std::vector<mx::array> pvals;
        std::vector<int> argnums;
        pvals.reserve(param_order_.size());
        argnums.reserve(param_order_.size());
        for (size_t i = 0; i < param_order_.size(); ++i) {
            pvals.push_back(dense_weights_.at(param_order_[i]));
            argnums.push_back(static_cast<int>(i));
        }

        auto loss_fn = [&](const std::vector<mx::array>& params) -> std::vector<mx::array> {
            std::unordered_map<std::string, mx::array> ov;
            ov.reserve(param_order_.size());
            for (size_t i = 0; i < param_order_.size(); ++i) {
                ov.emplace(param_order_[i], params[i]);
            }
            ExecCtx ectx;
            ectx.n_tokens       = seq_len;
            ectx.n_past         = 0;
            ectx.head_dim       = resolve_head_dim();
            ectx.param_override = &ov;
            ectx.slots.emplace("tokens", tok_arr);
            for (const auto& node : compiled.ir.ops) {
                if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
                    mx::array src = ectx.slots.at(node.in0);
                    if (src.ndim() == 3 && ectx.head_dim > 0) {
                        auto cit = cache_banks_.find(node.weight);
                        if (cit != cache_banks_.end() && cit->second.sdpa_layout) {
                            src = mx::transpose(mx::reshape(src, {1, seq_len, cit->second.n_head_kv, cit->second.head_dim}), {0, 2, 1, 3});
                        } else if (node.op != OpType::CACHE_SET && src.shape(2) % ectx.head_dim == 0) {
                            const int n_kv = src.shape(2) / ectx.head_dim;
                            src = mx::transpose(mx::reshape(src, {1, seq_len, n_kv, ectx.head_dim}), {0, 2, 1, 3});
                        }
                    }
                    ectx.slots.insert_or_assign(node.out, std::move(src));
                    continue;
                }
                dispatch_op(*this, node, ectx);
            }
            mx::array logits_raw = mx::astype(ectx.slots.at("logits"), mx::float32);
            mx::array logits     = (logits_raw.ndim() != 2)
                                       ? mx::reshape(logits_raw, {seq_len, logits_raw.shape(-1)})
                                       : logits_raw;
            mx::array loss       = mx::mean(mx::fast::cross_entropy(logits, tgt_arr));
            return {loss, logits};
        };

        auto vg = mx::value_and_grad(loss_fn, argnums);
        auto [outputs, grads] = vg(pvals);
        mx::array loss   = outputs[0];
        mx::array logits = outputs[1];
        mx::array preds  = mx::argmax(logits, -1);
        mx::array corr   = mx::sum(mx::equal(preds, mx::astype(tgt_arr, preds.dtype())));

        mx::array grad_scale = mx::array(1.0f);
        if (max_grad_norm > 0.0f) {
            mx::array sum_sq = mx::array(0.0f);
            for (size_t i = 0; i < param_order_.size(); ++i) {
                if (is_weight_frozen(param_order_[i], train_cfg.frozen_weights)) continue;
                sum_sq = mx::add(sum_sq, mx::sum(mx::square(grads[i])));
            }
            mx::array gnorm = mx::sqrt(mx::add(sum_sq, mx::array(1e-12f)));
            grad_scale = mx::minimum(mx::array(1.0f), mx::divide(mx::array(max_grad_norm), gnorm));
        }

        adam_step_ += 1;
        const float lr  = train_cfg.lr;
        const float wd  = train_cfg.weight_decay;
        const float b1  = train_cfg.beta1;
        const float b2  = train_cfg.beta2;
        const float eps = train_cfg.eps;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(adam_step_));

        std::vector<mx::array> eval_list;
        eval_list.reserve(param_order_.size() * 3 + 2);
        eval_list.push_back(loss);
        eval_list.push_back(corr);

        for (size_t i = 0; i < param_order_.size(); ++i) {
            const std::string& pname = param_order_[i];
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            mx::array& w = dense_weights_.at(pname);
            mx::array g  = (max_grad_norm > 0.0f) ? mx::multiply(grads[i], grad_scale) : grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                auto [mit, _m] = adam_m_.try_emplace(pname, mx::zeros_like(w));
                auto [vit, _v] = adam_v_.try_emplace(pname, mx::zeros_like(w));
                mx::array& m = mit->second;
                mx::array& v = vit->second;
                m = mx::add(mx::multiply(mx::array(b1), m), mx::multiply(mx::array(1.0f - b1), g));
                v = mx::add(mx::multiply(mx::array(b2), v), mx::multiply(mx::array(1.0f - b2), mx::square(g)));
                mx::array mhat    = mx::divide(m, mx::array(bc1));
                mx::array vhat    = mx::divide(v, mx::array(bc2));
                mx::array decayed = mx::multiply(w, mx::array(1.0f - lr * wd));
                w = mx::subtract(decayed, mx::divide(mx::multiply(mx::array(lr), mhat),
                                                     mx::add(mx::sqrt(vhat), mx::array(eps))));
                eval_list.push_back(w);
                eval_list.push_back(m);
                eval_list.push_back(v);
            }
        }

        mx::eval(eval_list);
        plan_built_ = false;
        out_metrics.total    = seq_len;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = static_cast<int>(corr.item<uint32_t>());
        out_metrics.accuracy = static_cast<double>(out_metrics.correct) / static_cast<double>(seq_len);
        return true;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (dense_weights_.empty() && qweights_.empty()) return false;
        out_tensors.clear();
        out_tensors.reserve(dense_weights_.size() + qweights_.size());

        std::unordered_set<std::string> emitted;
        auto push_array = [&](const std::string& name, const mx::array& src) {
            if (!emitted.insert(name).second) return;
            mx::array a = mx::contiguous(mx::astype(src, mx::float32));
            mx::eval(a);
            std::vector<int64_t> llmoo_dims;
            llmoo_dims.reserve(static_cast<size_t>(a.ndim()));
            if (a.ndim() <= 1) {
                llmoo_dims.push_back(a.ndim() == 1 ? a.shape(0) : 1);
            } else if (a.ndim() == 4) {
                llmoo_dims = {a.shape(3), a.shape(1), a.shape(2), a.shape(0)};
            } else {
                for (int d = a.ndim() - 1; d >= 0; --d) {
                    llmoo_dims.push_back(a.shape(d));
                }
            }
            const size_t n = a.size();
            std::vector<float> host(n);
            if (n > 0) std::memcpy(host.data(), a.data<float>(), n * sizeof(float));
            out_tensors.push_back(io::ExportTensorF32{name, std::move(llmoo_dims), std::move(host)});
        };

        for (const auto& name : param_order_) {
            auto it = dense_weights_.find(name);
            if (it != dense_weights_.end()) push_array(name, it->second);
        }
        for (const auto& [name, arr] : dense_weights_) {
            push_array(name, arr);
        }
        for (const auto& [name, qw] : qweights_) {
            if (emitted.count(name)) continue;
            mx::array dq = mx::dequantize(qw.w, qw.scales, qw.biases, qw.group_size, qw.bits, qw.mode);
            push_array(name, dq);
        }
        return !out_tensors.empty();
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        if (dense_weights_.empty()) return false;
        std::unordered_map<std::string, mx::array> out_arrs;
        for (const auto& name : param_order_) {
            out_arrs.emplace(name, mx::contiguous(dense_weights_.at(name)));
        }
        std::unordered_map<std::string, mx::GGUFMetaData> meta;
        meta["general.architecture"] = cfg.arch;
        meta["llmoo.config_json"]    = cfg.to_json();
        for (const auto& [k, v] : cfg.raw().items()) {
            if (k == "n_ctx" || k == "llmoo.config_json") continue;
            const std::string full_key = (k.find('.') != std::string::npos) ? k : (cfg.arch + "." + k);
            if (v.is_boolean()) {
                meta[full_key] = mx::array(v.get<bool>());
            } else if (v.is_number_integer()) {
                meta[full_key] = mx::array(static_cast<int32_t>(v.get<int64_t>()));
            } else if (v.is_number_float()) {
                meta[full_key] = mx::array(static_cast<float>(v.get<double>()));
            } else if (v.is_string()) {
                meta[full_key] = v.get<std::string>();
            }
        }
        if (cfg.get_int("n_embd", 0) > 0)  meta[cfg.arch + ".embedding_length"]    = mx::array(static_cast<uint32_t>(cfg.get_int("n_embd")));
        if (cfg.get_int("n_ff", 0) > 0)    meta[cfg.arch + ".feed_forward_length"] = mx::array(static_cast<uint32_t>(cfg.get_int("n_ff")));
        if (cfg.get_int("n_layer", 0) > 0) meta[cfg.arch + ".block_count"]         = mx::array(static_cast<uint32_t>(cfg.get_int("n_layer")));
        if (cfg.get_int("n_vocab", 0) > 0) meta[cfg.arch + ".vocab_size"]          = mx::array(static_cast<uint32_t>(cfg.get_int("n_vocab")));
        try {
            mx::save_gguf(gguf_path, std::move(out_arrs), std::move(meta));
            return true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo/mlx] mx::save_gguf failed: %s\n", ex.what());
            return false;
        }
    }

    // ========================================================================
    // 编译期算子完备性分发接口（供密集训练图 / 通用路径使用）
    // ========================================================================
    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        const mx::array& ids = c.slots.at(node.in0);
        if (const QuantWeight* qw = lookup_quant(node.weight)) {
            mx::array emb = mx::dequantize(mx::take(qw->w, ids, 0),
                                           mx::take(qw->scales, ids, 0),
                                           mx::take(qw->biases, ids, 0),
                                           qw->group_size, qw->bits, qw->mode);
            c.slots.insert_or_assign(node.out, mx::expand_dims(emb, 0));
        } else {
            c.slots.insert_or_assign(node.out, mx::expand_dims(mx::take(lookup_dense(node.weight, c), ids, 0), 0));
        }
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array& in = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_.get_float("rms_eps", 1e-6f);
        std::optional<mx::array> w_opt;
        if (!node.weight.empty()) {
            mx::array w = lookup_dense(node.weight, c);
            if (node.attr.add_one_weight) w = mx::add(mx::array(1.0f, w.dtype()), w);
            w_opt = std::move(w);
        }
        const int last_d = in.shape(-1);
        const int ndim_w = w_opt ? w_opt->shape(0)
                                 : ((node.attr.head_dim > 0) ? node.attr.head_dim : last_d);
        if (ndim_w > 0 && last_d > ndim_w && (last_d % ndim_w) == 0) {
            mx::Shape rsh = in.shape();
            rsh.back() = last_d / ndim_w;
            rsh.push_back(ndim_w);
            mx::array y = mx::fast::rms_norm(mx::reshape(in, rsh), w_opt, eps);
            c.slots.insert_or_assign(node.out, mx::reshape(y, in.shape()));
        } else {
            c.slots.insert_or_assign(node.out, mx::fast::rms_norm(in, w_opt, eps));
        }
    }

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        const mx::array& x    = c.slots.at(node.in0);
        const QuantWeight* qw = lookup_quant(node.weight);
        mx::array out = qw
            ? mx::quantized_matmul(x, qw->w, qw->scales, qw->biases, true, qw->group_size, qw->bits, qw->mode)
            : mx::matmul(x, mx::transpose(lookup_dense(node.weight, c)));
        if (!node.bias.empty()) {
            if (const mx::array* b = try_lookup_dense(node.bias, c)) out = mx::add(out, *b);
        }
        c.slots.insert_or_assign(node.out, std::move(out));
    }

    // Shared MLX primitive helpers (used identically by dense/training op_* & LLM plan execution)
    static mx::array apply_pointwise_mlx(const mx::array& v, const OpNode& node, const mx::array* w) {
        auto cast_w = [&]() -> mx::array {
            return (w->dtype() == v.dtype()) ? *w : mx::astype(*w, v.dtype());
        };
        switch (node.op) {
            case OpType::RELU:
                return mx::maximum(v, mx::array(0.0f, v.dtype()));
            case OpType::GELU: {
                mx::array c = mx::multiply(mx::array(0.7978845608f, v.dtype()),
                                           mx::add(v, mx::multiply(mx::array(0.044715f, v.dtype()),
                                                                   mx::multiply(mx::multiply(v, v), v))));
                return mx::multiply(mx::multiply(mx::array(0.5f, v.dtype()), v),
                                    mx::add(mx::array(1.0f, v.dtype()), mx::tanh(mx::clip(c, mx::array(-15.0f, v.dtype()), mx::array(15.0f, v.dtype())))));
            }
            case OpType::SILU:
                return mx::multiply(v, mx::sigmoid(v));
            case OpType::SIGMOID:
                return mx::sigmoid(v);
            case OpType::TANH:
                return mx::tanh(mx::clip(v, mx::array(-15.0f, v.dtype()), mx::array(15.0f, v.dtype())));
            case OpType::EXP:
                return mx::exp(v);
            case OpType::LOG:
                return mx::log(mx::maximum(v, mx::array(1e-20f, v.dtype())));
            case OpType::SQRT:
                return mx::sqrt(mx::maximum(v, mx::array(0.0f, v.dtype())));
            case OpType::RSQRT:
                return mx::rsqrt(mx::maximum(v, mx::array(1e-20f, v.dtype())));
            case OpType::SQR:
                return mx::multiply(v, v);
            case OpType::ABS:
                return mx::abs(v);
            case OpType::NEG:
                return mx::negative(v);
            case OpType::COS:
                return mx::cos(v);
            case OpType::SIN:
                return mx::sin(v);
            case OpType::CLAMP:
                return mx::clip(v, mx::array(node.attr.clamp_min, v.dtype()), mx::array(node.attr.clamp_max, v.dtype()));
            case OpType::SOFTPLUS: {
                mx::array thr = mx::array(20.0f, v.dtype());
                mx::array sp  = mx::log1p(mx::exp(mx::minimum(v, thr)));
                return mx::where(mx::greater(v, thr), v, sp);
            }
            case OpType::ADD_SCALAR:
                return mx::add(v, mx::array(node.attr.scalar, v.dtype()));
            case OpType::SCALE:
                return w ? mx::multiply(v, cast_w()) : mx::multiply(v, mx::array(node.attr.scale, v.dtype()));
            case OpType::EW_ADD:
                return w ? mx::add(v, cast_w()) : v;
            case OpType::EW_SUB:
                return w ? mx::subtract(v, cast_w()) : v;
            case OpType::EW_MUL:
                return w ? mx::multiply(v, cast_w()) : v;
            case OpType::EW_DIV:
                return w ? mx::divide(v, cast_w()) : v;
            default:
                return v;
        }
    }

    static mx::array apply_binary_mlx(const mx::array& a, const mx::array& b_raw, OpType op, bool is_min) {
        mx::array b = (b_raw.dtype() == a.dtype()) ? b_raw : mx::astype(b_raw, a.dtype());
        switch (op) {
            case OpType::EW_ADD:    return mx::add(a, b);
            case OpType::EW_SUB:    return mx::subtract(a, b);
            case OpType::EW_MUL:    return mx::multiply(a, b);
            case OpType::EW_DIV:    return mx::divide(a, b);
            case OpType::EW_MINMAX: return is_min ? mx::minimum(a, b) : mx::maximum(a, b);
            default:                return mx::add(a, b);
        }
    }

    static mx::array apply_rope_2d_mlx(const mx::array& in,
                                       const OpNode&    node,
                                       int              hd,
                                       int              nh,
                                       float            rbase,
                                       const mx::array* freqs) {
        const bool was2d = (in.ndim() == 2);
        const int  L     = in.shape(in.ndim() - 2);
        const int  C     = in.shape(-1);
        const int  rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const int  quarter   = rope_dims / 4;
        const int  axis_dims = quarter * 2;
        if (quarter <= 0) return in;

        int H = node.attr.in_h;
        int W = node.attr.in_w;
        if (H <= 0 && W <= 0) {
            H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(L)))));
            W = std::max(1, L / H);
        } else if (H <= 0) {
            H = std::max(1, L / W);
        } else if (W <= 0) {
            W = std::max(1, L / H);
        }
        const int hw = std::max(1, H * W);

        std::vector<float> freq_h(static_cast<size_t>(quarter));
        for (int j = 0; j < quarter; ++j) {
            freq_h[static_cast<size_t>(j)] =
                static_cast<float>(std::pow(static_cast<double>(rbase), -2.0 * j / axis_dims));
        }
        mx::array freq_arr(freq_h.data(), {1, 1, quarter}, mx::float32);
        if (freqs) {
            mx::array f32 = mx::astype(*freqs, mx::float32);
            if (f32.size() >= static_cast<size_t>(quarter)) {
                mx::array fsub = mx::reshape(mx::slice(mx::reshape(f32, {-1}), {0}, {quarter}), {1, 1, quarter});
                freq_arr = mx::where(mx::not_equal(fsub, mx::array(0.0f, mx::float32)),
                                     mx::divide(freq_arr, fsub), freq_arr);
            }
        }

        std::vector<float> py_h(static_cast<size_t>(L)), px_h(static_cast<size_t>(L));
        for (int t = 0; t < L; ++t) {
            const int pf = t % hw;
            py_h[static_cast<size_t>(t)] = static_cast<float>(pf / W);
            px_h[static_cast<size_t>(t)] = static_cast<float>(pf % W);
        }
        mx::array ang_y = mx::multiply(mx::array(py_h.data(), {L, 1, 1}, mx::float32), freq_arr);
        mx::array ang_x = mx::multiply(mx::array(px_h.data(), {L, 1, 1}, mx::float32), freq_arr);
        mx::array cy = mx::astype(mx::cos(ang_y), in.dtype());
        mx::array sy = mx::astype(mx::sin(ang_y), in.dtype());
        mx::array cx = mx::astype(mx::cos(ang_x), in.dtype());
        mx::array sx = mx::astype(mx::sin(ang_x), in.dtype());

        mx::array x3 = mx::reshape(in, {L, nh, hd});
        auto rot_axis = [&](const mx::array& part, const mx::array& cs, const mx::array& sn) -> mx::array {
            if (node.attr.rope_interleaved) {
                mx::array p2 = mx::reshape(part, {L, nh, quarter, 2});
                mx::array a  = mx::squeeze(mx::slice(p2, {0, 0, 0, 0}, {L, nh, quarter, 1}), -1);
                mx::array b  = mx::squeeze(mx::slice(p2, {0, 0, 0, 1}, {L, nh, quarter, 2}), -1);
                mx::array o0 = mx::subtract(mx::multiply(a, cs), mx::multiply(b, sn));
                mx::array o1 = mx::add(mx::multiply(a, sn), mx::multiply(b, cs));
                return mx::reshape(mx::stack({o0, o1}, -1), {L, nh, axis_dims});
            }
            mx::array a  = mx::slice(part, {0, 0, 0}, {L, nh, quarter});
            mx::array b  = mx::slice(part, {0, 0, quarter}, {L, nh, axis_dims});
            mx::array o0 = mx::subtract(mx::multiply(a, cs), mx::multiply(b, sn));
            mx::array o1 = mx::add(mx::multiply(a, sn), mx::multiply(b, cs));
            return mx::concatenate({o0, o1}, -1);
        };

        mx::array y_part = rot_axis(mx::slice(x3, {0, 0, 0}, {L, nh, axis_dims}), cy, sy);
        mx::array x_part = rot_axis(mx::slice(x3, {0, 0, axis_dims}, {L, nh, 2 * axis_dims}), cx, sx);
        std::vector<mx::array> pieces = {y_part, x_part};
        if (2 * axis_dims < hd) {
            pieces.push_back(mx::slice(x3, {0, 0, 2 * axis_dims}, {L, nh, hd}));
        }
        mx::array out = mx::concatenate(pieces, -1);
        return was2d ? mx::reshape(out, {L, C}) : mx::reshape(out, {1, L, C});
    }

    static mx::array apply_reduce_mlx(const mx::array& x, OpType op, int axis) {
        const int ax = (axis == 0 || axis == -2) ? -2 : -1;
        if (op == OpType::REDUCE_MEAN) return mx::mean(x, ax, true);
        if (op == OpType::REDUCE_SUM)  return mx::sum(x, ax, true);
        return mx::max(x, ax, true);
    }

    static mx::array apply_softmax_mlx(const mx::array& x, int axis) {
        const int ax = (axis == 0 || axis == -2) ? -2 : -1;
        return mx::softmax(x, ax);
    }

    static mx::array apply_matmul_mlx(const mx::array& a, const mx::array& b_raw, bool transpose_b) {
        mx::array b = (b_raw.dtype() == a.dtype()) ? b_raw : mx::astype(b_raw, a.dtype());
        if (transpose_b) b = mx::swapaxes(b, -1, -2);
        return mx::matmul(a, b);
    }

    static mx::array apply_concat_mlx(const std::vector<mx::array>& ins, int axis) {
        const int ax = (axis == 0 || axis == -2) ? -2 : -1;
        return mx::concatenate(ins, ax);
    }

    static mx::array apply_repeat_mlx(const mx::array& x, const OpNode& node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  cols  = x.shape(-1);
        const int  rep   = node.attr.repeats;
        const int  rdim  = node.attr.reshape_dim;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);

        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != cols)) {
            return was2d ? mx::reshape(x, {-1, rdim}) : mx::reshape(x, {1, -1, rdim});
        }
        const int k = std::max(1, rep);
        if (axis0) {
            return was2d ? mx::tile(x, {k, 1}) : mx::tile(x, {1, k, 1});
        }
        if (rdim > 0 && k > 1 && (cols % rdim) == 0) {
            const int nb = cols / rdim;
            mx::array x4 = mx::reshape(x, {rows, nb, 1, rdim});
            mx::array y4 = mx::broadcast_to(x4, {rows, nb, k, rdim});
            return was2d ? mx::reshape(y4, {rows, cols * k}) : mx::reshape(y4, {1, rows, cols * k});
        }
        return was2d ? mx::tile(x, {1, k}) : mx::tile(x, {1, 1, k});
    }

    static mx::array apply_where_mlx(const mx::array& cond,
                                     const mx::array* tv,
                                     const mx::array* fv,
                                     float            scalar) {
        mx::Dtype dt = tv ? tv->dtype() : (fv ? fv->dtype() : cond.dtype());
        mx::array a  = tv ? (tv->dtype() == dt ? *tv : mx::astype(*tv, dt)) : mx::array(scalar, dt);
        mx::array b  = fv ? (fv->dtype() == dt ? *fv : mx::astype(*fv, dt)) : mx::array(scalar, dt);
        return mx::where(mx::greater(cond, mx::array(0.0f, cond.dtype())), a, b);
    }

    static mx::array apply_conv2d_mlx(const mx::array& x,
                                      const mx::array& w_raw,
                                      const mx::array* bias,
                                      const OpNode&    node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  C_in  = x.shape(-1);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
            W_in = std::max(1, rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, rows / H_in);
        }
        const int N      = std::max(1, rows / std::max(1, H_in * W_in));
        const int groups = std::max(1, node.attr.groups);
        const int cin_g  = std::max(1, C_in / groups);

        mx::array w = (w_raw.dtype() == x.dtype()) ? w_raw : mx::astype(w_raw, x.dtype());
        if (w.ndim() != 4) {
            const int C_out = w.shape(0);
            int KH = node.attr.kernel_h;
            int KW = node.attr.kernel_w;
            const int w_cin = (w.ndim() == 3) ? w.shape(2) : cin_g;
            const int kk = (w.ndim() == 3) ? w.shape(1) : std::max(1, w.shape(1) / std::max(1, w_cin));
            if (KH <= 0 && KW <= 0) {
                KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                 : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                KW = std::max(1, kk / KH);
            } else if (KH <= 0) KH = std::max(1, kk / KW);
            else if (KW <= 0) KW = std::max(1, kk / KH);
            w = mx::reshape(w, {C_out, KH, KW, w_cin});
        }
        const int st  = std::max(1, node.attr.stride);
        const int pad = std::max(0, node.attr.padding);
        const int dil = std::max(1, node.attr.dilation);
        mx::array x4  = mx::reshape(x, {N, H_in, W_in, C_in});
        mx::array y4  = mx::conv2d(x4, w, {st, st}, {pad, pad}, {dil, dil}, groups);
        if (bias) {
            mx::array b = (bias->dtype() == y4.dtype()) ? *bias : mx::astype(*bias, y4.dtype());
            y4 = mx::add(y4, b);
        }
        const int out_rows = y4.shape(0) * y4.shape(1) * y4.shape(2);
        const int C_out    = y4.shape(3);
        return was2d ? mx::reshape(y4, {out_rows, C_out}) : mx::reshape(y4, {1, out_rows, C_out});
    }

    static mx::array apply_group_norm_mlx(const mx::array& x,
                                          const mx::array* w,
                                          const mx::array* b,
                                          const OpNode&    node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  C     = x.shape(-1);
        const float eps  = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
        int G = (node.attr.groups > 0) ? node.attr.groups : 32;
        if (G > C || (C % G) != 0) {
            G = std::min(G, C);
            while (G > 1 && (C % G) != 0) --G;
        }
        const int cpg = std::max(1, C / G);
        int spatial = 1;
        if (node.attr.in_h > 0 || node.attr.in_w > 0) {
            const int H  = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, rows / node.attr.in_w);
            const int W  = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, rows / node.attr.in_h);
            const int sp = H * W;
            if (sp > 0 && (rows % sp) == 0) spatial = sp;
        }
        const int N = std::max(1, rows / spatial);

        mx::array xf   = mx::reshape(mx::astype(x, mx::float32), {N, spatial, G, cpg});
        mx::array mean = mx::mean(xf, {1, 3}, true);
        mx::array diff = mx::subtract(xf, mean);
        mx::array var  = mx::mean(mx::multiply(diff, diff), {1, 3}, true);
        mx::array yf   = mx::multiply(diff, mx::rsqrt(mx::add(var, mx::array(eps, mx::float32))));
        mx::array y    = mx::astype(was2d ? mx::reshape(yf, {rows, C}) : mx::reshape(yf, {1, rows, C}), x.dtype());
        if (w) y = mx::multiply(y, (w->dtype() == y.dtype()) ? *w : mx::astype(*w, y.dtype()));
        if (b) y = mx::add(y,      (b->dtype() == y.dtype()) ? *b : mx::astype(*b, y.dtype()));
        return y;
    }

    static mx::array apply_spatial_2d_mlx(const mx::array& x, const OpNode& node) {
        const bool was2d = (x.ndim() == 2);
        const int  rows  = x.shape(x.ndim() - 2);
        const int  C     = x.shape(-1);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
            W_in = std::max(1, rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, rows / H_in);
        }
        const int N = std::max(1, rows / std::max(1, H_in * W_in));

        if (node.attr.spatial_mode == 2) {
            const int sf = std::max(1, node.attr.scale_factor);
            mx::array x6 = mx::reshape(x, {N, H_in, 1, W_in, 1, C});
            mx::array y6 = mx::broadcast_to(x6, {N, H_in, sf, W_in, sf, C});
            const int out_rows = N * H_in * sf * W_in * sf;
            return was2d ? mx::reshape(y6, {out_rows, C}) : mx::reshape(y6, {1, out_rows, C});
        }

        const int kh  = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
        const int kw  = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
        const int st  = std::max(1, node.attr.stride);
        const int pad = std::max(0, node.attr.padding);
        const int H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
        const bool is_max = (node.attr.spatial_mode == 1);

        mx::array x4 = mx::reshape(x, {N, H_in, W_in, C});
        mx::array mask4 = mx::ones({1, H_in, W_in, 1}, x.dtype());
        if (pad > 0) {
            const float pval = is_max ? -1e30f : 0.0f;
            x4    = mx::pad(x4,    {{0, 0}, {pad, pad}, {pad, pad}, {0, 0}}, mx::array(pval, x.dtype()));
            mask4 = mx::pad(mask4, {{0, 0}, {pad, pad}, {pad, pad}, {0, 0}}, mx::array(0.0f, x.dtype()));
        }
        std::optional<mx::array> acc;
        std::optional<mx::array> cnt;
        for (int dy = 0; dy < kh; ++dy) {
            const int h_end = dy + H_out * st;
            for (int dx = 0; dx < kw; ++dx) {
                const int w_end = dx + W_out * st;
                mx::array sl = mx::slice(x4, {0, dy, dx, 0}, {N, h_end, w_end, C}, {1, st, st, 1});
                if (!acc.has_value()) {
                    acc = sl;
                } else {
                    acc = is_max ? mx::maximum(*acc, sl) : mx::add(*acc, sl);
                }
                if (!is_max && pad > 0) {
                    mx::array msl = mx::slice(mask4, {0, dy, dx, 0}, {1, h_end, w_end, 1}, {1, st, st, 1});
                    cnt = cnt.has_value() ? mx::add(*cnt, msl) : msl;
                }
            }
        }
        mx::array y4 = *acc;
        if (!is_max) {
            if (pad > 0) {
                y4 = mx::divide(y4, mx::maximum(*cnt, mx::array(1.0f, y4.dtype())));
            } else {
                y4 = mx::divide(y4, mx::array(static_cast<float>(kh * kw), y4.dtype()));
            }
        }
        const int out_rows = N * H_out * W_out;
        return was2d ? mx::reshape(y4, {out_rows, C}) : mx::reshape(y4, {1, out_rows, C});
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const mx::array& in = c.slots.at(node.in0);
        const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : c.head_dim;
        const int n_h = in.shape(-1) / std::max(1, hd);
        const float rbase = (node.attr.rope_base > 0.0f) ? node.attr.rope_base : cfg_.get_float("rope_base", 10000.0f);
        const mx::array* freqs = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, c);
        if (node.attr.rope_2d) {
            c.slots.insert_or_assign(node.out, apply_rope_2d_mlx(in, node, hd, n_h, rbase, freqs));
            return;
        }
        const bool was2d = (in.ndim() == 2);
        const int  L     = in.shape(in.ndim() - 2);
        const int  rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        mx::array x4 = mx::transpose(mx::reshape(in, {1, L, n_h, hd}), {0, 2, 1, 3});
        mx::array y4 = freqs
            ? mx::fast::rope(x4, rope_dims, node.attr.rope_interleaved, std::nullopt, 1.0f, c.n_past, *freqs)
            : mx::fast::rope(x4, rope_dims, node.attr.rope_interleaved, rbase, 1.0f, c.n_past);
        if (was2d) {
            c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(y4, {0, 2, 1, 3}), {L, n_h * hd}));
        } else {
            c.slots.insert_or_assign(node.out, std::move(y4));
        }
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, update_cache_append(cache_banks_.at(node.weight), node.layer_idx,
                                                               c.slots.at(node.in0), c.n_tokens, c.n_past));
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, update_cache_ring(cache_banks_.at(node.weight), node.layer_idx,
                                                             c.slots.at(node.in0), c.n_tokens, c.n_past));
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, update_cache_set(cache_banks_.at(node.weight), node.layer_idx,
                                                            c.slots.at(node.in0), c.n_tokens));
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
        mx::array attn = mx::fast::scaled_dot_product_attention(
            c.slots.at(node.in0), c.slots.at(node.in1), c.slots.at(node.in2),
            scale, -1, c.n_tokens > 1 ? "causal" : "");
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, c.n_tokens, cfg_.get_int("n_embd", 0)}));
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, compiled_swiglu_({c.slots.at(node.in0), c.slots.at(node.in1)})[0]);
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        const mx::array& g = c.slots.at(node.in0);
        const mx::array& u = c.slots.at(node.in1);
        mx::array half = mx::array(0.5f, g.dtype());
        mx::array inv_sqrt2 = mx::array(0.70710678f, g.dtype());
        mx::array ge = mx::multiply(mx::multiply(half, g), mx::add(mx::array(1.0f, g.dtype()), mx::erf(mx::multiply(g, inv_sqrt2))));
        c.slots.insert_or_assign(node.out, mx::multiply(ge, u));
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        const mx::array* w = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, c);
        const mx::array* b = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        mx::array out = mx::fast::layer_norm(x, w ? std::optional<mx::array>(*w) : std::nullopt,
                                             b ? std::optional<mx::array>(*b) : std::nullopt, eps);
        c.slots.insert_or_assign(node.out, std::move(out));
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        auto parts = mx::split(c.slots.at(node.in0), 3, -1);
        c.slots.insert_or_assign(node.out, std::move(parts[0]));
        if (node.extra_outs.size() >= 2) {
            c.slots.insert_or_assign(node.extra_outs[0], std::move(parts[1]));
            c.slots.insert_or_assign(node.extra_outs[1], std::move(parts[2]));
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const int d = x.shape(-1);
        const int l = x.shape(x.ndim() - 2);
        mx::Shape out_sh = (x.ndim() == 2)
                               ? mx::Shape{std::max(1, l / 4), d * 4}
                               : mx::Shape{1, std::max(1, l / 4), d * 4};
        c.slots.insert_or_assign(node.out, mx::reshape(x, out_sh));
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        const mx::array& q = c.slots.at(node.in0);
        const mx::array& k = c.slots.at(node.in1);
        const mx::array& v = c.slots.at(node.in2);
        const int nh = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : (q.shape(-1) / nh);
        const int lq = q.shape(q.ndim() - 2);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        auto to4 = [&](const mx::array& t) {
            if (t.ndim() == 4) return t;
            const int lt = t.shape(t.ndim() - 2);
            return mx::transpose(mx::reshape(t, {1, lt, nh, hd}), {0, 2, 1, 3});
        };
        mx::array attn = mx::fast::scaled_dot_product_attention(to4(q), to4(k), to4(v), sc, -1, "");
        mx::Shape out_sh = (q.ndim() == 2) ? mx::Shape{lq, nh * hd} : mx::Shape{1, lq, nh * hd};
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), out_sh));
    }

    void op_LOGIT_SOFTCAP(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
        mx::array ca = mx::array(cap, x.dtype());
        c.slots.insert_or_assign(node.out, mx::multiply(ca, mx::tanh(mx::divide(x, ca))));
    }

    void run_binary_op_mlx(const OpNode& node, ExecCtx& c) {
        const mx::array& a = c.slots.at(node.in0);
        const mx::array* b = !node.in1.empty()
                                 ? &c.slots.at(node.in1)
                                 : (!node.weight.empty() ? try_lookup_dense(node.weight, c) : nullptr);
        if (!b) return;
        c.slots.insert_or_assign(node.out, apply_binary_mlx(a, *b, node.op, node.attr.is_min));
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_ADD(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_SUB(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_DIV(const OpNode& node, ExecCtx& c)    { run_binary_op_mlx(node, c); }
    void op_EW_MINMAX(const OpNode& node, ExecCtx& c) { run_binary_op_mlx(node, c); }

    void op_SCALE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        if (!node.weight.empty()) {
            if (const mx::array* w = try_lookup_dense(node.weight, c)) {
                c.slots.insert_or_assign(node.out, mx::multiply(x, *w));
                return;
            }
        }
        c.slots.insert_or_assign(node.out, mx::multiply(x, mx::array(node.attr.scale, x.dtype())));
    }

    void op_SLICE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        mx::Shape st(x.ndim(), 0);
        mx::Shape ed = x.shape();
        st.back() = node.attr.slice_offset;
        ed.back() = node.attr.slice_offset + node.attr.slice_len;
        c.slots.insert_or_assign(node.out, mx::slice(x, st, ed));
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        c.slots.insert_or_assign(node.out, mx::maximum(x, mx::array(0.0f, x.dtype())));
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        mx::array half = mx::array(0.5f, x.dtype());
        mx::array inv_sqrt2 = mx::array(0.70710678f, x.dtype());
        c.slots.insert_or_assign(node.out, mx::multiply(mx::multiply(half, x),
                                                        mx::add(mx::array(1.0f, x.dtype()), mx::erf(mx::multiply(x, inv_sqrt2)))));
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        c.slots.insert_or_assign(node.out, mx::multiply(x, mx::sigmoid(x)));
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::sigmoid(c.slots.at(node.in0)));
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        const mx::array& xin = c.slots.at(node.in0);
        const bool was2d = (xin.ndim() == 2);
        mx::array x3 = was2d ? mx::expand_dims(xin, 0) : xin;
        mx::array w  = lookup_dense(node.weight, c);
        if (w.ndim() == 2) w = mx::reshape(w, {w.shape(0), 1, w.shape(1)});
        mx::array y = mx::conv1d(x3, w,
                                 std::max(1, node.attr.stride),
                                 std::max(0, node.attr.padding),
                                 std::max(1, node.attr.dilation),
                                 std::max(1, node.attr.groups));
        if (!node.bias.empty()) {
            if (const mx::array* b = try_lookup_dense(node.bias, c)) y = mx::add(y, *b);
        }
        c.slots.insert_or_assign(node.out, was2d ? mx::squeeze(y, 0) : std::move(y));
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        const mx::array& q = c.slots.at(node.in0);
        const mx::array& k = c.slots.at(node.in1);
        const mx::array& v = c.slots.at(node.in2);
        const int nh  = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd  = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, q.shape(-1) / nh);
        const int nkv = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.shape(-1) / hd);
        const int lq  = q.shape(q.ndim() - 2);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        auto to4 = [&](const mx::array& t, int heads) {
            if (t.ndim() == 4) return t;
            const int lt = t.shape(t.ndim() - 2);
            return mx::transpose(mx::reshape(t, {1, lt, heads, hd}), {0, 2, 1, 3});
        };
        mx::array attn = mx::fast::scaled_dot_product_attention(to4(q, nh), to4(k, nkv), to4(v, nkv), sc, -1, "");
        mx::Shape out_sh = (q.ndim() == 2) ? mx::Shape{lq, nh * hd} : mx::Shape{1, lq, nh * hd};
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), out_sh));
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        c.slots.insert_or_assign(node.out, mx::mean(x, -2, /*keepdims=*/true));
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        mx::array inv = mx::rsqrt(mx::add(mx::sum(mx::multiply(x, x), -1, true), mx::array(eps, x.dtype())));
        c.slots.insert_or_assign(node.out, mx::multiply(x, inv));
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        const mx::array& x = c.slots.at(node.in0);
        const int nd = x.ndim();
        std::vector<int> perm(static_cast<size_t>(nd));
        for (int i = 0; i < nd; ++i) perm[static_cast<size_t>(i)] = i;
        int a0 = node.attr.axis0 < 0 ? nd + node.attr.axis0 : node.attr.axis0;
        int a1 = node.attr.axis1 < 0 ? nd + node.attr.axis1 : node.attr.axis1;
        if (a0 >= 0 && a0 < nd && a1 >= 0 && a1 < nd) {
            std::swap(perm[static_cast<size_t>(a0)], perm[static_cast<size_t>(a1)]);
        }
        c.slots.insert_or_assign(node.out, mx::transpose(x, perm));
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::add(c.slots.at(node.in0), c.slots.at(node.in1)));
    }

    void op_HC_EXPAND(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::tile(c.slots.at(node.in0), {1, 1, std::max(1, cfg_.get_int("hc_count", 1))}));
    }

    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}
    void op_CASCADE_GQA_ATTENTION(const OpNode&, ExecCtx&) {}

    void op_TANH(const OpNode& node, ExecCtx& c)       { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_EXP(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_LOG(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SQRT(const OpNode& node, ExecCtx& c)       { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_RSQRT(const OpNode& node, ExecCtx& c)      { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SQR(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_ABS(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_NEG(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_COS(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SIN(const OpNode& node, ExecCtx& c)        { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_CLAMP(const OpNode& node, ExecCtx& c)      { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_SOFTPLUS(const OpNode& node, ExecCtx& c)   { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_ADD_SCALAR(const OpNode& node, ExecCtx& c) { c.slots.insert_or_assign(node.out, apply_pointwise_mlx(c.slots.at(node.in0), node, nullptr)); }
    void op_REDUCE_MEAN(const OpNode& node, ExecCtx& c){ c.slots.insert_or_assign(node.out, apply_reduce_mlx(c.slots.at(node.in0), node.op, node.attr.axis)); }
    void op_REDUCE_SUM(const OpNode& node, ExecCtx& c) { c.slots.insert_or_assign(node.out, apply_reduce_mlx(c.slots.at(node.in0), node.op, node.attr.axis)); }
    void op_REDUCE_MAX(const OpNode& node, ExecCtx& c) { c.slots.insert_or_assign(node.out, apply_reduce_mlx(c.slots.at(node.in0), node.op, node.attr.axis)); }
    void op_SOFTMAX(const OpNode& node, ExecCtx& c)    { c.slots.insert_or_assign(node.out, apply_softmax_mlx(c.slots.at(node.in0), node.attr.axis)); }
    void op_MATMUL(const OpNode& node, ExecCtx& c)     { c.slots.insert_or_assign(node.out, apply_matmul_mlx(c.slots.at(node.in0), c.slots.at(node.in1), node.attr.transpose_b)); }
    void op_CONCAT(const OpNode& node, ExecCtx& c) {
        std::vector<mx::array> ins;
        ins.push_back(c.slots.at(node.in0));
        if (!node.in1.empty()) ins.push_back(c.slots.at(node.in1));
        if (!node.in2.empty()) ins.push_back(c.slots.at(node.in2));
        c.slots.insert_or_assign(node.out, apply_concat_mlx(ins, node.attr.axis));
    }
    void op_REPEAT(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, apply_repeat_mlx(c.slots.at(node.in0), node));
    }
    void op_WHERE(const OpNode& node, ExecCtx& c) {
        const mx::array* tv = node.in1.empty() ? nullptr : &c.slots.at(node.in1);
        const mx::array* fv = node.in2.empty() ? nullptr : &c.slots.at(node.in2);
        c.slots.insert_or_assign(node.out, apply_where_mlx(c.slots.at(node.in0), tv, fv, node.attr.scalar));
    }
    void op_CONV2D(const OpNode& node, ExecCtx& c) {
        const mx::array* b = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        c.slots.insert_or_assign(node.out, apply_conv2d_mlx(c.slots.at(node.in0), lookup_dense(node.weight, c), b, node));
    }
    void op_GROUP_NORM(const OpNode& node, ExecCtx& c) {
        const mx::array* w = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, c);
        const mx::array* b = node.bias.empty() ? nullptr : try_lookup_dense(node.bias, c);
        c.slots.insert_or_assign(node.out, apply_group_norm_mlx(c.slots.at(node.in0), w, b, node));
    }
    void op_SPATIAL_2D(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, apply_spatial_2d_mlx(c.slots.at(node.in0), node));
    }

    static std::pair<mx::array, mx::array> apply_topk_mlx(const mx::array& scores, const OpNode& node) {
        const int E = scores.shape(-1);
        const int K = std::clamp(node.attr.top_k, 1, std::max(1, E));
        const int nd = scores.ndim();

        // Negate in F32 + argsort gives descending value order with deterministic smaller-index tie breaking
        mx::array scores_f32 = (scores.dtype() == mx::float32) ? scores : mx::astype(scores, mx::float32);
        mx::array order      = mx::argsort(mx::negative(scores_f32), -1);
        mx::Shape st(static_cast<size_t>(nd), 0);
        mx::Shape ed = order.shape();
        ed.back()    = K;
        mx::array top_idx = mx::slice(order, st, ed);
        mx::array top_val = mx::take_along_axis(scores_f32, top_idx, -1);

        if (node.attr.norm_topk) {
            mx::array sum_v    = mx::sum(top_val, -1, true);
            mx::array valid    = mx::greater(sum_v, mx::array(1e-12f, mx::float32));
            mx::array safe_den = mx::where(valid, sum_v, mx::array(1.0f, mx::float32));
            mx::array unif     = mx::full(top_val.shape(), 1.0f / static_cast<float>(K), mx::float32);
            top_val = mx::where(valid, mx::divide(top_val, safe_den), unif);
        }
        if (node.attr.routed_scale != 1.0f) {
            top_val = mx::multiply(top_val, mx::array(node.attr.routed_scale, mx::float32));
        }
        if (scores.dtype() != mx::float32) {
            top_val = mx::astype(top_val, scores.dtype());
        }
        mx::array idx_f32 = mx::astype(top_idx, mx::float32);
        return {std::move(top_val), std::move(idx_f32)};
    }

    static mx::array apply_router_step_mlx(const mx::array& v, const OpNode& nd, const mx::array* w) {
        if (nd.op == OpType::SOFTMAX) {
            return mx::softmax(v, -1, /*precise=*/true);
        }
        if (nd.op == OpType::LOGIT_SOFTCAP) {
            const float cap = (nd.attr.softcap > 0.0f) ? nd.attr.softcap : 30.0f;
            mx::array ca = mx::array(cap, v.dtype());
            return mx::multiply(ca, mx::tanh(mx::divide(v, ca)));
        }
        return apply_pointwise_mlx(v, nd, w);
    }

    static mx::array normalize_moe_gate_weight_mlx(const mx::array& w, int D, int attr_e, int& out_E, int& out_FF) {
        // MLX 3D shape is reversed from ParamSpec:
        //   GGUF [D, FF, E]      -> MLX [E, FF, D]  (s2 == D, s0 == E)
        //   Leading-E [E, D, FF] -> MLX [FF, D, E]  (s1 == D, s2 == E)
        const int s0 = w.shape(0);
        const int s1 = w.shape(1);
        const int s2 = w.shape(2);
        const bool match_gguf = (s2 == D) && (attr_e <= 0 || s0 == attr_e);
        const bool match_lead = (s1 == D) && (attr_e <= 0 || s2 == attr_e);
        if (match_gguf && (!match_lead || (s0 == attr_e && s1 != D) || (attr_e <= 0 && s1 != D))) {
            out_E  = s0;
            out_FF = s1;
            return w;
        }
        if (match_lead) {
            out_E  = s2;
            out_FF = s0;
            return mx::transpose(w, {2, 0, 1});
        }
        out_E  = s0;
        out_FF = s1;
        return w;
    }

    static mx::array normalize_moe_down_weight_mlx(const mx::array& w, int E, int FF, int D) {
        const int s0 = w.shape(0);
        const int s1 = w.shape(1);
        const int s2 = w.shape(2);
        if (s0 == E && s1 == D && s2 == FF) return w;
        if (s0 == D && s1 == FF && s2 == E) return mx::transpose(w, {2, 0, 1});
        return (s0 == E) ? w : mx::transpose(w, {2, 0, 1});
    }

    static mx::array apply_moe_act_mlx(const mx::array& g, const std::optional<mx::array>& u, int act_mode) {
        switch (act_mode) {
            case 0: { // swiglu
                mx::array silu = mx::multiply(g, mx::sigmoid(g));
                return u.has_value() ? mx::multiply(silu, *u) : silu;
            }
            case 1: { // geglu (tanh approx matching CPU/WGPU)
                mx::array half = mx::array(0.5f, g.dtype());
                mx::array c0   = mx::array(0.7978845608f, g.dtype());
                mx::array c1   = mx::array(0.044715f, g.dtype());
                mx::array g3   = mx::multiply(mx::multiply(g, g), g);
                mx::array gelu = mx::multiply(mx::multiply(half, g),
                                              mx::add(mx::array(1.0f, g.dtype()), mx::tanh(mx::multiply(c0, mx::add(g, mx::multiply(c1, g3))))));
                return u.has_value() ? mx::multiply(gelu, *u) : gelu;
            }
            case 2: { // gelu
                mx::array half = mx::array(0.5f, g.dtype());
                mx::array c0   = mx::array(0.7978845608f, g.dtype());
                mx::array c1   = mx::array(0.044715f, g.dtype());
                mx::array g3   = mx::multiply(mx::multiply(g, g), g);
                return mx::multiply(mx::multiply(half, g),
                                    mx::add(mx::array(1.0f, g.dtype()), mx::tanh(mx::multiply(c0, mx::add(g, mx::multiply(c1, g3))))));
            }
            case 3: // relu
                return mx::maximum(g, mx::array(0.0f, g.dtype()));
            default: {
                mx::array silu = mx::multiply(g, mx::sigmoid(g));
                return u.has_value() ? mx::multiply(silu, *u) : silu;
            }
        }
    }

    mx::array apply_moe_dispatch_mlx(const mx::array& x,
                                     const mx::array& probs,
                                     const mx::array& idx_f,
                                     const OpNode&    node,
                                     const ExecCtx*   ectx = nullptr) {
        const bool was2d = (x.ndim() == 2);
        const int  T     = x.shape(x.ndim() - 2);
        const int  D     = x.shape(-1);
        const int  K     = probs.shape(-1);
        const int  act   = node.attr.moe_act;
        const bool gated = (act == 0 || act == 1);

        auto lookup_w = [&](const std::string& wname) -> const mx::array* {
            if (wname.empty()) return nullptr;
            if (ectx) return try_lookup_dense(wname, *ectx);
            return try_lookup_dense_raw(wname);
        };

        int E = node.attr.n_experts;
        int FF = 0;
        std::optional<mx::array> w_gate, w_up, w_down;

        if (node.cache_refs.size() >= 2) {
            const mx::array* wg = lookup_w(node.weight);
            const mx::array* wu = lookup_w(node.cache_refs[0]);
            const mx::array* wd = lookup_w(node.cache_refs[1]);
            if (wg && wd) {
                w_gate = normalize_moe_gate_weight_mlx(*wg, D, E, E, FF);
                if (wu) {
                    int te = E, tff = FF;
                    w_up = normalize_moe_gate_weight_mlx(*wu, D, E, te, tff);
                }
                w_down = normalize_moe_down_weight_mlx(*wd, E, FF, D);
            }
        } else {
            const std::string& pfx = node.weight;
            auto try_packed3 = [&](const std::string& gk, const std::string& uk, const std::string& dk) -> bool {
                const mx::array* wg = lookup_w(gk);
                const mx::array* wd = lookup_w(dk);
                if (!wg || !wd) return false;
                const mx::array* wu = lookup_w(uk);
                w_gate = normalize_moe_gate_weight_mlx(*wg, D, E, E, FF);
                if (wu) {
                    int te = E, tff = FF;
                    w_up = normalize_moe_gate_weight_mlx(*wu, D, E, te, tff);
                }
                w_down = normalize_moe_down_weight_mlx(*wd, E, FF, D);
                return true;
            };
            if (!try_packed3(pfx + ".gate_proj.weight", pfx + ".up_proj.weight", pfx + ".down_proj.weight") &&
                !try_packed3(pfx + ".switch_mlp.gate_proj.weight", pfx + ".switch_mlp.up_proj.weight", pfx + ".switch_mlp.down_proj.weight")) {
                const mx::array* guw = lookup_w(pfx + ".gate_up_proj.weight");
                const mx::array* dnw = lookup_w(pfx + ".down_proj.weight");
                if (guw && dnw) {
                    int ff2 = 0;
                    mx::array gu = normalize_moe_gate_weight_mlx(*guw, D, E, E, ff2);
                    FF = ff2 / 2;
                    auto parts = mx::split(gu, 2, 1);
                    w_gate = std::move(parts[0]);
                    w_up   = std::move(parts[1]);
                    w_down = normalize_moe_down_weight_mlx(*dnw, E, FF, D);
                } else {
                    std::vector<mx::array> gs, us, ds;
                    const int max_probe = (E > 0) ? E : 1024;
                    for (int e = 0; e < max_probe; ++e) {
                        const std::string es = std::to_string(e);
                        const mx::array* wg = lookup_w(pfx + ".experts." + es + ".gate_proj.weight");
                        const mx::array* wu = lookup_w(pfx + ".experts." + es + ".up_proj.weight");
                        const mx::array* wd = lookup_w(pfx + ".experts." + es + ".down_proj.weight");
                        if (!wg) {
                            wg = lookup_w(pfx + ".ffn_gate." + es + ".weight");
                            wu = lookup_w(pfx + ".ffn_up." + es + ".weight");
                            wd = lookup_w(pfx + ".ffn_down." + es + ".weight");
                        }
                        if (!wg || !wd) break;
                        gs.push_back(*wg);
                        if (wu) us.push_back(*wu);
                        ds.push_back(*wd);
                    }
                    if (!gs.empty()) {
                        E      = static_cast<int>(gs.size());
                        FF     = gs[0].shape(0);
                        w_gate = mx::stack(gs, 0);
                        if (us.size() == gs.size()) w_up = mx::stack(us, 0);
                        w_down = mx::stack(ds, 0);
                    }
                }
            }
        }

        if (!w_gate.has_value() || !w_down.has_value() || E <= 0 || FF <= 0 || T <= 0 || K <= 0) {
            return mx::zeros_like(x);
        }

        mx::array x2d     = mx::reshape(x, {T, D});
        mx::array probs2d = mx::reshape(probs, {T, K});
        if (probs2d.dtype() != x2d.dtype()) probs2d = mx::astype(probs2d, x2d.dtype());
        mx::array inds2d  = mx::clip(mx::astype(mx::round(mx::reshape(idx_f, {T, K})), mx::uint32),
                                     mx::array(0u, mx::uint32), mx::array(static_cast<uint32_t>(E - 1), mx::uint32));

        mx::array wg = (w_gate->dtype() == x2d.dtype()) ? *w_gate : mx::astype(*w_gate, x2d.dtype());
        mx::array wd = (w_down->dtype() == x2d.dtype()) ? *w_down : mx::astype(*w_down, x2d.dtype());
        std::optional<mx::array> wu;
        if (gated && w_up.has_value()) {
            wu = (w_up->dtype() == x2d.dtype()) ? *w_up : mx::astype(*w_up, x2d.dtype());
        }

        mx::array y_tk = mx::array(0.0f);
        if (!node.attr.moe_grouped_gemm) {
            // Unscheduled Reference Path via unsorted gather_mm
            mx::array x_exp = mx::reshape(x2d, {T, 1, 1, D});
            mx::array g = mx::squeeze(mx::gather_mm(x_exp, mx::swapaxes(wg, -1, -2), std::nullopt, inds2d, false), -2);
            std::optional<mx::array> u;
            if (wu.has_value()) {
                u = mx::squeeze(mx::gather_mm(x_exp, mx::swapaxes(*wu, -1, -2), std::nullopt, inds2d, false), -2);
            }
            mx::array h = apply_moe_act_mlx(g, u, act);
            y_tk = mx::squeeze(mx::gather_mm(mx::expand_dims(h, -2), mx::swapaxes(wd, -1, -2), std::nullopt, inds2d, false), -2);
        } else {
            // @optimize(moe) Token-Bucketed Sorted Grouped GEMM + Fused Gate/Up + Weighted Combine
            mx::array flat_inds  = mx::reshape(inds2d, {T * K});
            mx::array order      = mx::argsort(flat_inds);
            mx::array inv_order  = mx::argsort(order);
            mx::array tok_order  = mx::floor_divide(order, mx::array(K, order.dtype()));
            mx::array idx_sorted = mx::take(flat_inds, order, 0);
            mx::array x_sorted   = mx::expand_dims(mx::take(x2d, tok_order, 0), 1); // [T*K, 1, D]

            // Note: on Apple M5 NAX, sorted_indices=true with M=1 & float32 truncates to TF32 (10-bit mantissa);
            // keep full IEEE FP32 precision for float32 while enabling NAX sorted path for F16/BF16 inference.
            const bool use_sorted_rhs = (x2d.dtype() != mx::float32);
            mx::array h_sorted = mx::array(0.0f);
            if (wu.has_value() && node.attr.moe_fuse_gate_up) {
                mx::array w_gu = mx::concatenate({wg, *wu}, 1); // [E, 2*FF, D]
                mx::array gu   = mx::gather_mm(x_sorted, mx::swapaxes(w_gu, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs);
                auto parts     = mx::split(gu, 2, -1);
                h_sorted       = apply_moe_act_mlx(parts[0], parts[1], act);
            } else {
                mx::array g = mx::gather_mm(x_sorted, mx::swapaxes(wg, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs);
                std::optional<mx::array> u;
                if (wu.has_value()) {
                    u = mx::gather_mm(x_sorted, mx::swapaxes(*wu, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs);
                }
                h_sorted = apply_moe_act_mlx(g, u, act);
            }
            mx::array y_sorted = mx::squeeze(mx::gather_mm(h_sorted, mx::swapaxes(wd, -1, -2), std::nullopt, idx_sorted, use_sorted_rhs), 1);
            y_tk = mx::reshape(mx::take(y_sorted, inv_order, 0), {T, K, D});
        }

        mx::array out2d = mx::sum(mx::multiply(y_tk, mx::expand_dims(probs2d, -1)), 1);
        return was2d ? out2d : mx::expand_dims(out2d, 0);
    }

    void op_TOPK(const OpNode& node, ExecCtx& c) {
        auto [probs, inds] = apply_topk_mlx(c.slots.at(node.in0), node);
        c.slots.insert_or_assign(node.out, std::move(probs));
        const std::string idx_out = !node.out2.empty()
                                        ? node.out2
                                        : (!node.extra_outs.empty() ? node.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots.insert_or_assign(idx_out, std::move(inds));
        }
    }

    void op_MOE_DISPATCH(const OpNode& node, ExecCtx& c) {
        mx::array out = apply_moe_dispatch_mlx(c.slots.at(node.in0), c.slots.at(node.in1), c.slots.at(node.in2), node, &c);
        c.slots.insert_or_assign(node.out, std::move(out));
    }

private:
    int resolve_head_dim() const noexcept {
        const int hd = cfg_.get_int("head_dim", 0);
        if (hd > 0) return hd;
        const int nh = cfg_.get_int("n_head", 0);
        return (nh > 0) ? (cfg_.get_int("n_embd", 0) / nh) : 64;
    }

    void ensure_compiled_add_rmsnorm(float eps) {
        if (compiled_add_rmsnorm_ && compiled_add_rmsnorm_eps_ == eps) return;
        compiled_add_rmsnorm_eps_ = eps;
        compiled_add_rmsnorm_ = mx::compile(
            [eps](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                mx::array x = mx::add(in[0], in[1]);
                mx::array h = mx::fast::rms_norm(x, in[2], eps);
                return {std::move(x), std::move(h)};
            },
            /*shapeless=*/true);
    }

    void ensure_compiled_model_kernels() {
        ensure_compiled_add_rmsnorm(cached_rms_eps_);
        if (!compiled_rmsnorm_gated_sigmoid_ || compiled_rmsnorm_gated_eps_ != cached_rms_eps_) {
            const float eps = cached_rms_eps_;
            compiled_rmsnorm_gated_eps_ = eps;
            compiled_rmsnorm_gated_sigmoid_ = mx::compile(
                [eps](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array yn = mx::astype(mx::fast::rms_norm(in[0], in[2], eps), mx::float32);
                    mx::array gn = mx::sigmoid(mx::astype(in[1], mx::float32));
                    return {mx::astype(mx::multiply(yn, gn), in[0].dtype())};
                },
                /*shapeless=*/true);
        }
        if (!compiled_hc_activate_ || compiled_hc_count_ != cached_hc_count_ || compiled_hc_n_embd_ != cached_n_embd_) {
            const int hc = std::max(1, cached_hc_count_);
            const int d  = cached_n_embd_;
            compiled_hc_count_  = hc;
            compiled_hc_n_embd_ = d;
            compiled_hc_activate_ = mx::compile(
                [hc](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array s = mx::multiply(in[0], mx::array(1.0f / static_cast<float>(hc), in[0].dtype()));
                    return {mx::multiply(s, mx::sigmoid(s))};
                },
                /*shapeless=*/true);
            compiled_hc_inject_gate_ = mx::compile(
                [hc](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array s = mx::multiply(in[0], mx::array(1.0f / static_cast<float>(hc), in[0].dtype()));
                    return {mx::multiply(mx::array(2.0f, in[0].dtype()), mx::sigmoid(s))};
                },
                /*shapeless=*/true);
            compiled_hc_inject_ = mx::compile(
                [hc, d](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array b4 = mx::expand_dims(in[1], -2); // [1,L,1,D]
                    mx::array w4 = mx::expand_dims(in[2], -1); // [1,L,hc,1]
                    mx::array inj = mx::reshape(mx::multiply(b4, w4), {1, -1, hc * d});
                    return {mx::add(in[0], inj)};
                },
                /*shapeless=*/true);
        }
    }

    void init_compiled_kernels() {
        compiled_swiglu_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                const mx::array& g = in[0];
                const mx::array& u = in[1];
                return {mx::multiply(mx::multiply(g, mx::sigmoid(g)), u)};
            },
            /*shapeless=*/true);

        ensure_compiled_add_rmsnorm(1e-6f);

        compiled_delta_g_beta_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                // in[0]=neg_exp_a_log [Hv] f32, in[1]=a [1,L,Hv], in[2]=b [1,L,Hv], in[3]=dt_bias_f32 [Hv]
                mx::array x_sp = mx::add(mx::astype(in[1], mx::float32), in[3]);
                mx::array sp   = mx::logaddexp(x_sp, mx::array(0.0f, mx::float32));
                mx::array g    = mx::exp(mx::multiply(in[0], sp));
                mx::array beta = mx::sigmoid(mx::astype(in[2], mx::float32));
                return {std::move(g), std::move(beta)};
            },
            /*shapeless=*/true);

        ensure_compiled_model_kernels();

        compiled_mul_sigmoid_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(in[0], mx::sigmoid(in[1]))};
            },
            /*shapeless=*/true);

        // ====================================================================
        // 手写 Metal 融合微内核（保持严格 FP32 精度同时消除大量 reduction/launch 开销）
        // ====================================================================
        // 1. 零中心 RMSNorm（支持分组 G=4、未分组 G=1 以及 QSA q_raw 跨步零拷贝读取）
        kernel_qwen4_rmsnorm_ = mx::fast::metal_kernel(
            "llmoo_qwen4_rmsnorm",
            {"x", "w1", "eps"},
            {"out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_READS = D / TG;
                constexpr int N_SG    = TG / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* xr = x + size_t(row) * ROW_STRIDE;
                const device float*      wr = w1 + size_t(row % G) * D;
                device bfloat16_t*       yr = out + size_t(row) * D;

                float vals[N_READS];
                float acc = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    float v = float(xr[c]);
                    vals[i] = v;
                    acc += v * v;
                }
                acc = simd_sum(acc);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv_rms = metal::precise::rsqrt(total / float(D) + eps[0]);
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    yr[c] = bfloat16_t(vals[i] * inv_rms * wr[c]);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 2. 融合 HC_INJECT + 下一步 HC 分组零中心 RMSNorm（79 次/token：消除 237 次核启动与 79 次 DRAM 往返）
        kernel_hc_inject_rmsnorm_ = mx::fast::metal_kernel(
            "llmoo_hc_inject_rmsnorm",
            {"hyper", "branch", "inj_w", "w1", "eps"},
            {"new_hyper", "normed"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint t    = row / G;
                uint g    = row % G;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_READS = D / TG;
                constexpr int N_SG    = TG / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* hr = hyper + size_t(row) * D;
                const device bfloat16_t* br = branch + size_t(t) * D;
                const float              iw = float(inj_w[row]);
                const device float*      wr = w1 + size_t(g) * D;
                device bfloat16_t*    out_h = new_hyper + size_t(row) * D;
                device bfloat16_t*    out_n = normed + size_t(row) * D;

                float vals[N_READS];
                float acc = 0.0f;
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    bfloat16_t hv = bfloat16_t(float(hr[c]) + float(br[c]) * iw);
                    out_h[c] = hv;
                    float v = float(hv);
                    vals[i] = v;
                    acc += v * v;
                }
                acc = simd_sum(acc);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv_rms = metal::precise::rsqrt(total / float(D) + eps[0]);
                for (int i = 0; i < N_READS; ++i) {
                    uint c = uint(i) * TG + lid;
                    out_n[c] = bfloat16_t(vals[i] * inv_rms * wr[c]);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 3. 融合超窄投影 + 门控激活（用于 HC block_inject_weight[4,8192] 与 MoE shared_expert_gate[1,2048]）
        kernel_small_proj_gate_ = mx::fast::metal_kernel(
            "llmoo_small_proj_gate",
            {"x", "w"},
            {"out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint t    = row / N_OUT;
                uint r    = row % N_OUT;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = TG / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* xr = x + size_t(t) * K;
                const device bfloat16_t* wr = w + size_t(r) * K;
                float acc = 0.0f;
                for (int c = int(lid); c < K; c += TG) {
                    acc += float(xr[c]) * float(wr[c]);
                }
                acc = simd_sum(acc);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                    total = simd_sum(total);
                    if (lane == 0) {
                        float s = IS_HC ? (total / float(N_OUT)) : total;
                        float g = 1.0f / (1.0f + metal::exp(-s));
                        out[row] = bfloat16_t(IS_HC ? (2.0f * g) : g);
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 4. 融合 DeltaNet Q/K L2 归一化 + Q*(1/sqrt(Dk))（单核同时从 conv_out 输出 Q 和 K，消除 150 核/token）
        kernel_delta_qk_norm_ = mx::fast::metal_kernel(
            "llmoo_delta_qk_norm",
            {"conv_out"},
            {"q_out", "k_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint is_k = threadgroup_position_in_grid.z;
                uint t    = row / HK;
                uint h    = row % HK;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DK / 32;
                threadgroup float sg_sums[N_SG];

                const device bfloat16_t* src =
                    conv_out + size_t(t) * CONV_DIM + size_t(is_k ? (HK * DK) : 0) + size_t(h) * DK;
                float v = float(src[lid]);
                float acc = simd_sum(v * v);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv = metal::precise::rsqrt(total + 1e-6f);
                if (is_k == 0) {
                    inv *= (1.0f / metal::sqrt(float(DK)));
                    q_out[size_t(row) * DK + lid] = bfloat16_t(v * inv);
                } else {
                    k_out[size_t(row) * DK + lid] = bfloat16_t(v * inv);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 5. 融合 HC 多流 sigmoid 加权平均（1 核替代 sigmoid + mul + mean reduction，零 split）
        kernel_hc_mix_ = mx::fast::metal_kernel(
            "llmoo_hc_mix",
            {"up_out", "normed"},
            {"out"},
            R"METAL(
                uint idx = thread_position_in_grid.x;
                uint t   = idx / D;
                uint c   = idx % D;
                const device bfloat16_t* u = up_out + size_t(t) * (HC * D) + c;
                const device bfloat16_t* n = normed + size_t(t) * (HC * D) + c;
                float acc = 0.0f;
                for (int h = 0; h < HC; ++h) {
                    float uv = float(u[size_t(h) * D]);
                    float g  = 1.0f / (1.0f + metal::exp(-uv));
                    acc += g * float(n[size_t(h) * D]);
                }
                out[idx] = bfloat16_t(acc * (1.0f / float(HC)));
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 6. 融合单步 Decode depthwise conv1d + SiLU（支持 dilation=1/3 跨步直读，零 reduction）
        kernel_decode_conv_silu_ = mx::fast::metal_kernel(
            "llmoo_decode_conv_silu",
            {"conv_in", "conv_w"},
            {"out"},
            R"METAL(
                uint c = thread_position_in_grid.x;
                float acc = 0.0f;
                for (int k = 0; k < KS; ++k) {
                    acc += float(conv_in[size_t(k * STRIDE) * C + c]) * conv_w[size_t(k) * C + c];
                }
                float y = float(bfloat16_t(acc));
                out[c] = bfloat16_t(y / (1.0f + metal::exp(-y)));
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 7. 融合 MoE Top-K 加权求和 + Shared Expert 门控叠加（1 核替代 4 核，零 reduction）
        kernel_moe_combine_ = mx::fast::metal_kernel(
            "llmoo_moe_combine",
            {"moe_out", "scores", "sh_scale", "sh_out"},
            {"out"},
            R"METAL(
                uint idx = thread_position_in_grid.x;
                uint t   = idx / D;
                uint c   = idx % D;
                size_t m_base = size_t(t) * (K * D) + c;
                size_t s_base = size_t(t) * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += float(moe_out[m_base + size_t(k) * D]) * float(scores[s_base + k]);
                }
                acc += float(sh_scale[t]) * float(sh_out[idx]);
                out[idx] = bfloat16_t(acc);
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 8. 融合 MoE Router: FP32 Softmax + Top-K 选择 + 归一化（1 核替代 6 核 × 40 层）
        kernel_moe_router_ = mx::fast::metal_kernel(
            "llmoo_moe_router",
            {"logits"},
            {"inds", "scores"},
            R"METAL(
                uint t    = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = E / 32;
                threadgroup float sg_max[N_SG];
                threadgroup float sg_sum[N_SG];
                threadgroup float sg_val[N_SG];
                threadgroup uint  sg_idx[N_SG];
                threadgroup float top_v[K];
                threadgroup uint  top_i[K];
                threadgroup uint  picked_global;

                float x  = float(logits[size_t(t) * E + lid]);
                float mv = simd_max(x);
                if (lane == 0) sg_max[sg] = mv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float max_v = (lane < N_SG) ? sg_max[lane] : -INFINITY;
                max_v = simd_max(max_v);

                float ex = metal::exp(x - max_v);
                float se = simd_sum(ex);
                if (lane == 0) sg_sum[sg] = se;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sum_e = (lane < N_SG) ? sg_sum[lane] : 0.0f;
                sum_e = simd_sum(sum_e);
                float cur_p = ex / sum_e;

                for (int k = 0; k < K; ++k) {
                    float s_max = simd_max(cur_p);
                    uint  cand  = (cur_p == s_max) ? lid : 0xFFFFFFFFu;
                    uint  s_idx = simd_min(cand);
                    if (lane == 0) {
                        sg_val[sg] = s_max;
                        sg_idx[sg] = s_idx;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float g_val   = (lane < N_SG) ? sg_val[lane] : -2.0f;
                        uint  g_idx   = (lane < N_SG) ? sg_idx[lane] : 0xFFFFFFFFu;
                        float g_max   = simd_max(g_val);
                        uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                        uint  win_idx = simd_min(w_cand);
                        if (lane == 0) {
                            picked_global = win_idx;
                            top_i[k] = win_idx;
                            top_v[k] = g_max;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lid == picked_global) {
                        cur_p = -2.0f;
                    }
                }

                if (lid < K) {
                    float w = top_v[lid];
                    if (NORM_TOPK) {
                        float s = 0.0f;
                        for (int k = 0; k < K; ++k) s += top_v[k];
                        w = w / s;
                    }
                    inds[size_t(t) * K + lid]   = top_i[lid];
                    scores[size_t(t) * K + lid] = bfloat16_t(w);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 9. 融合单步 GDN Decode Prework: conv_state 滚动 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta（6 核 -> 1 核）
        kernel_gdn_decode_prework_ = mx::fast::metal_kernel(
            "llmoo_gdn_decode_prework",
            {"mixed_qkv", "conv_state", "conv_w", "a_in", "b_in", "neg_exp_a", "dt_bias"},
            {"q_out", "k_out", "v_out", "new_conv_state", "g_out", "beta_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DK / 32;
                threadgroup float sg_sums[N_SG];

                if (h < uint(2 * HK + HV)) {
                    uint c = h * DK + lid;
                    bfloat16_t s0 = conv_state[c];
                    bfloat16_t s1 = conv_state[CONV_DIM + c];
                    bfloat16_t s2 = conv_state[2 * CONV_DIM + c];
                    bfloat16_t s3 = mixed_qkv[c];

                    new_conv_state[c]                = s1;
                    new_conv_state[CONV_DIM + c]     = s2;
                    new_conv_state[2 * CONV_DIM + c] = s3;

                    float acc = float(s0) * conv_w[c] +
                                float(s1) * conv_w[CONV_DIM + c] +
                                float(s2) * conv_w[2 * CONV_DIM + c] +
                                float(s3) * conv_w[3 * CONV_DIM + c];
                    float y = float(bfloat16_t(acc));
                    float v = float(bfloat16_t(y / (1.0f + metal::exp(-y))));

                    if (h >= uint(2 * HK)) {
                        v_out[(h - 2 * HK) * DK + lid] = bfloat16_t(v);
                    } else {
                        float ss = simd_sum(v * v);
                        if (lane == 0) sg_sums[sg] = ss;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                        total = simd_sum(total);
                        float inv = metal::precise::rsqrt(total + 1e-6f);
                        if (h < uint(HK)) {
                            q_out[h * DK + lid] = bfloat16_t(v * inv * (1.0f / metal::sqrt(float(DK))));
                        } else {
                            k_out[(h - HK) * DK + lid] = bfloat16_t(v * inv);
                        }
                    }
                } else if (lid < uint(HV)) {
                    float x_sp = float(a_in[lid]) + dt_bias[lid];
                    float sp   = (x_sp > 20.0f) ? x_sp : metal::log(1.0f + metal::exp(x_sp));
                    g_out[lid]    = metal::exp(neg_exp_a[lid] * sp);
                    beta_out[lid] = 1.0f / (1.0f + metal::exp(-float(b_in[lid])));
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 10. 融合 GDN 输出 RMSNormGated(sigmoid)（2 核 -> 1 核）
        kernel_rmsnorm_gated_sigmoid_ = mx::fast::metal_kernel(
            "llmoo_rmsnorm_gated_sigmoid",
            {"y", "z", "w", "eps"},
            {"out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DV / 32;
                threadgroup float sg_sums[N_SG];

                size_t off = size_t(row) * DV + lid;
                float yv   = float(y[off]);
                float acc  = simd_sum(yv * yv);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = (lane < N_SG) ? sg_sums[lane] : 0.0f;
                total = simd_sum(total);
                float inv_rms = metal::precise::rsqrt(total / float(DV) + eps[0]);
                float yn = float(bfloat16_t(yv * inv_rms * float(w[lid])));
                float gn = 1.0f / (1.0f + metal::exp(-float(z[off])));
                out[off] = bfloat16_t(yn * gn);
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 11. 融合 HC Decode (Split-K 8-SG/row): 8-bit down_proj + hc_activate + block_inject_weight + inject_gate
        // 260 TG × 8 SG = 2080 SG 满载 40 核 M5 Max（每 SG 仅 4 步替代 32 步）
        kernel_hc_down_act_inj_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj",
            {"x", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int STEPS_PER_SG = (K / 256) / 8;
                threadgroup float sg_sums[8];
                const device bfloat4* xv4 = (const device bfloat4*)x;

                if (row < uint(N_DOWN)) {
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 a0 = float4(xv4[v4i + 0]);
                        float4 a1 = float4(xv4[v4i + 1]);
                        float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                        float dot  = metal::dot(a0, float4(wr[v4i + 0])) + metal::dot(a1, float4(wr[v4i + 1]));
                        acc += float(sr[g]) * dot + float(br[g]) * xsum;
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) sg_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = float(bfloat16_t(total)) * (1.0f / float(HC));
                            mix_out[row] = bfloat16_t(s / (1.0f + metal::exp(-s)));
                        }
                    }
                } else if (HAS_INJ) {
                    uint r = row - uint(N_DOWN);
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(r) * K);
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        acc += metal::dot(float4(xv4[v4i + 0]), float4(wv4[v4i + 0])) +
                               metal::dot(float4(xv4[v4i + 1]), float4(wv4[v4i + 1]));
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) sg_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = total * (1.0f / float(HC));
                            inj_out[r] = bfloat16_t(2.0f / (1.0f + metal::exp(-s)));
                        }
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 11b. 零-RMSNorm-核 HC Decode Down (Split-K 8-SG/row + 在线从 part_sq 归约 inv_rms 并寄存器内做 RMSNorm)
        // 彻底消除 79 次 kernel_hc_inject_rmsnorm_ 核启动、79 次串行屏障与 79 次 normed[8192] DRAM 往返！
        kernel_hc_down_act_inj_otf_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj_otf",
            {"new_hyper", "part_sq", "w1", "eps", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out", "inv_rms_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int STEPS_PER_SG = (K / 256) / 8; // 4 steps
                threadgroup float sq_sums[8];
                threadgroup float dot_sums[8];

                // 1. 每 2 个 SG 并行归约一条 HC 流的 512 个 partial sum_sq（仅 2 次 float4 读，零原子操作）
                uint stream   = sg >> 1; // 0..3（与本 SG 后续访问的 K 区间 100% 一一对应！）
                uint sub_half = sg & 1;  // 0..1
                const device float4* psq4 = (const device float4*)(part_sq + size_t(stream) * 512 + size_t(sub_half) * 256);
                float4 q0 = psq4[lane * 2 + 0];
                float4 q1 = psq4[lane * 2 + 1];
                float sp  = simd_sum((q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w));
                if (lane == 0) sq_sums[sg] = sp;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float stream_sum = sq_sums[stream * 2] + sq_sums[stream * 2 + 1];
                float inv_rms    = metal::precise::rsqrt(stream_sum / float(D) + eps[0]);
                if (row == 0 && sub_half == 0 && lane == 0) {
                    inv_rms_out[stream] = inv_rms;
                }

                const device bfloat4* hv4 = (const device bfloat4*)new_hyper;
                const device float4*  w1v = (const device float4*)w1;

                if (row < uint(N_DOWN)) {
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 a0 = float4(bfloat4(float4(hv4[v4i + 0]) * inv_rms * w1v[v4i + 0]));
                        float4 a1 = float4(bfloat4(float4(hv4[v4i + 1]) * inv_rms * w1v[v4i + 1]));
                        float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                        float dot  = metal::dot(a0, float4(wr[v4i + 0])) + metal::dot(a1, float4(wr[v4i + 1]));
                        acc += float(sr[g]) * dot + float(br[g]) * xsum;
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) dot_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? dot_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = float(bfloat16_t(total)) * (1.0f / float(HC));
                            mix_out[row] = bfloat16_t(s / (1.0f + metal::exp(-s)));
                        }
                    }
                } else if (HAS_INJ) {
                    uint r = row - uint(N_DOWN);
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(r) * K);
                    float acc = 0.0f;
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        float4 a0 = float4(bfloat4(float4(hv4[v4i + 0]) * inv_rms * w1v[v4i + 0]));
                        float4 a1 = float4(bfloat4(float4(hv4[v4i + 1]) * inv_rms * w1v[v4i + 1]));
                        acc += metal::dot(a0, float4(wv4[v4i + 0])) + metal::dot(a1, float4(wv4[v4i + 1]));
                    }
                    float p = simd_sum(acc);
                    if (lane == 0) dot_sums[sg] = p;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float total = simd_sum((lane < 8) ? dot_sums[lane] : 0.0f);
                        if (lane == 0) {
                            float s = total * (1.0f / float(HC));
                            inj_out[r] = bfloat16_t(2.0f / (1.0f + metal::exp(-s)));
                        }
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12. 融合 HC Decode: 8-bit up_proj + sigmoid 多流混合
        kernel_hc_up_mix_ = mx::fast::metal_kernel(
            "llmoo_hc_up_mix",
            {"mix", "normed", "uw", "us", "ub"},
            {"out"},
            R"METAL(
                uint c    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                uint g    = (lane * 8) / GS;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;

                const device bfloat4* mv4 = (const device bfloat4*)mix;
                float4 a0 = float4(mv4[lane * 2 + 0]);
                float4 a1 = float4(mv4[lane * 2 + 1]);
                float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

                float mixed_acc = 0.0f;
                for (int h = 0; h < HC; ++h) {
                    size_t row = size_t(h) * D + c;
                    const device uchar4* wr = (const device uchar4*)(uw + row * N_PACK) + lane * 2;
                    float dot  = metal::dot(a0, float4(wr[0])) + metal::dot(a1, float4(wr[1]));
                    size_t soff = row * N_GRP + g;
                    float part = float(us[soff]) * dot + float(ub[soff]) * xsum;
                    float u = simd_sum(part);
                    if (lane == 0) {
                        float gate = 1.0f / (1.0f + metal::exp(-float(bfloat16_t(u))));
                        mixed_acc += gate * float(normed[row]);
                    }
                }
                if (lane == 0) {
                    out[c] = bfloat16_t(mixed_acc * (1.0f / float(HC)));
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12a. 零-RMSNorm-核 HC Decode Up: 在线 RMSNorm(new_hyper) + 8-bit up_proj + sigmoid 多流混合
        kernel_hc_up_mix_otf_ = mx::fast::metal_kernel(
            "llmoo_hc_up_mix_otf",
            {"mix", "new_hyper", "inv_rms_in", "w1", "uw", "us", "ub"},
            {"out"},
            R"METAL(
                uint c    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                uint g    = (lane * 8) / GS;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;

                const device bfloat4* mv4 = (const device bfloat4*)mix;
                float4 a0 = float4(mv4[lane * 2 + 0]);
                float4 a1 = float4(mv4[lane * 2 + 1]);
                float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

                float mixed_acc = 0.0f;
                for (int h = 0; h < HC; ++h) {
                    size_t row = size_t(h) * D + c;
                    const device uchar4* wr = (const device uchar4*)(uw + row * N_PACK) + lane * 2;
                    float dot  = metal::dot(a0, float4(wr[0])) + metal::dot(a1, float4(wr[1]));
                    size_t soff = row * N_GRP + g;
                    float part = float(us[soff]) * dot + float(ub[soff]) * xsum;
                    float u = simd_sum(part);
                    if (lane == 0) {
                        float nv   = float(bfloat16_t(float(new_hyper[row]) * inv_rms_in[h] * w1[row]));
                        float gate = 1.0f / (1.0f + metal::exp(-float(bfloat16_t(u))));
                        mixed_acc += gate * nv;
                    }
                }
                if (lane == 0) {
                    out[c] = bfloat16_t(mixed_acc * (1.0f / float(HC)));
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 15. 融合 GDN out_proj [2048, 4096] + HC_INJECT + partial sum_sq
        kernel_outproj_hc_inject_ = mx::fast::metal_kernel(
            "llmoo_outproj_hc_inject",
            {"x", "w", "s", "b", "hyper", "inj_w"},
            {"new_hyper", "part_sq"},
            R"METAL(
                uint tg_y   = threadgroup_position_in_grid.y; // 0..511
                uint sg     = simdgroup_index_in_threadgroup; // 0..1
                uint lane   = thread_index_in_simdgroup;
                uint r_base = tg_y * 4;
                uint row    = r_base + sg * 2;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int G_STEP = 256 / GS;
                threadgroup float tg_br[4];

                const device bfloat4*    xv4 = (const device bfloat4*)x + lane * 2;
                const device uchar4*     w0  = ((const device uchar4*)w) + size_t(row) * N_PACK + lane * 2;
                const device uchar4*     w1  = w0 + N_PACK;
                const device bfloat16_t* s0  = s + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* b0  = b + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* s1  = s0 + N_GRP;
                const device bfloat16_t* b1  = b0 + N_GRP;

                float acc0 = 0.0f, acc1 = 0.0f;
                for (int step = 0; step < K / 256; ++step) {
                    float4 a0 = float4(xv4[0]), a1 = float4(xv4[1]);
                    float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    float d0 = metal::dot(a0, float4(w0[0])) + metal::dot(a1, float4(w0[1]));
                    float d1 = metal::dot(a0, float4(w1[0])) + metal::dot(a1, float4(w1[1]));
                    acc0 += float(s0[0]) * d0 + float(b0[0]) * xsum;
                    acc1 += float(s1[0]) * d1 + float(b1[0]) * xsum;
                    xv4 += 64; w0 += 64; w1 += 64; s0 += G_STEP; b0 += G_STEP; s1 += G_STEP; b1 += G_STEP;
                }
                float t0 = float(bfloat16_t(simd_sum(acc0)));
                float t1 = float(bfloat16_t(simd_sum(acc1)));
                if (lane == 0) {
                    tg_br[sg * 2 + 0] = t0;
                    tg_br[sg * 2 + 1] = t1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < uint(HC)) {
                    float iw = float(inj_w[lane]);
                    size_t base = size_t(lane) * D + r_base;
                    float sq = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        bfloat16_t hv = bfloat16_t(float(hyper[base + j]) + tg_br[j] * iw);
                        new_hyper[base + j] = hv;
                        float vf = float(hv);
                        sq += vf * vf;
                    }
                    part_sq[size_t(lane) * 512 + tg_y] = sq;
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 16. 融合 QSA Decode / Batch Verify (L=1..4): Q/K RMSNorm + Partial NeoX RoPE（4 核 -> 1 核 × 10 层，零转置零拷贝）
        kernel_qsa_qk_norm_rope_ = mx::fast::metal_kernel(
            "llmoo_qsa_qk_norm_rope",
            {"q_raw", "k_raw", "q_w1", "k_w1", "eps", "inv_freq", "pos"},
            {"q_out", "k_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y; // 0..N_HEAD-1 -> Q, N_HEAD..N_HEAD+N_KV-1 -> K
                uint t    = threadgroup_position_in_grid.z; // 0..L_TOK-1
                uint lid  = thread_position_in_threadgroup.x; // 0..HDIM-1 (256)
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = HDIM / 32;
                constexpr int HALF = ROPE_DIM / 2;
                threadgroup float sg_sums[N_SG];
                threadgroup float tg_v[ROPE_DIM];

                const bool is_k = (h >= uint(N_HEAD));
                float v = is_k ? float(k_raw[(size_t(t) * N_KV + (h - N_HEAD)) * HDIM + lid])
                               : float(q_raw[(size_t(t) * N_HEAD + h) * (2 * HDIM) + lid]);
                float acc = simd_sum(v * v);
                if (lane == 0) sg_sums[sg] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = simd_sum((lane < N_SG) ? sg_sums[lane] : 0.0f);
                float inv_rms = metal::precise::rsqrt(total / float(HDIM) + eps[0]);
                float wv = is_k ? k_w1[lid] : q_w1[lid];
                float nv = float(bfloat16_t(v * inv_rms * wv));

                if (lid < uint(ROPE_DIM)) tg_v[lid] = nv;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                bfloat16_t out_v;
                if (lid < uint(ROPE_DIM)) {
                    uint  pair  = (lid < uint(HALF)) ? lid : (lid - uint(HALF));
                    float theta = float(pos[0] + int(t)) * inv_freq[pair];
                    float cs    = metal::cos(theta);
                    float sn    = metal::sin(theta);
                    float rot   = (lid < uint(HALF))
                                      ? (tg_v[pair] * cs - tg_v[pair + HALF] * sn)
                                      : (tg_v[pair + HALF] * cs + tg_v[pair] * sn);
                    out_v = bfloat16_t(rot);
                } else {
                    out_v = bfloat16_t(nv);
                }
                if (is_k) {
                    k_out[(size_t(h - N_HEAD) * L_TOK + t) * HDIM + lid] = out_v;
                } else {
                    q_out[(size_t(h) * L_TOK + t) * HDIM + lid] = out_v;
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 17. 融合 QSA Decode: attn * sigmoid(gate) + o_proj [2048, 4096] + HC_INJECT + partial sum_sq
        kernel_qsa_oproj_hc_inject_ = mx::fast::metal_kernel(
            "llmoo_qsa_oproj_hc_inject",
            {"attn", "q_raw", "w", "s", "b", "hyper", "inj_w"},
            {"new_hyper", "part_sq"},
            R"METAL(
                uint tg_y   = threadgroup_position_in_grid.y; // 0..511
                uint sg     = simdgroup_index_in_threadgroup; // 0..1
                uint lane   = thread_index_in_simdgroup;
                uint r_base = tg_y * 4;
                uint row    = r_base + sg * 2;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int G_STEP = 256 / GS;
                threadgroup float tg_br[4];

                const device bfloat4*    av4 = (const device bfloat4*)attn + lane * 2;
                const device bfloat4*    gv4 = (const device bfloat4*)q_raw + 64 + lane * 2;
                const device uchar4*     w0  = ((const device uchar4*)w) + size_t(row) * N_PACK + lane * 2;
                const device uchar4*     w1  = w0 + N_PACK;
                const device bfloat16_t* s0  = s + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* b0  = b + size_t(row) * N_GRP + (lane * 8) / GS;
                const device bfloat16_t* s1  = s0 + N_GRP;
                const device bfloat16_t* b1  = b0 + N_GRP;

                float acc0 = 0.0f, acc1 = 0.0f;
                for (int step = 0; step < K / 256; ++step) {
                    float4 g0 = float4(bfloat4(1.0f / (1.0f + metal::exp(-float4(gv4[0])))));
                    float4 g1 = float4(bfloat4(1.0f / (1.0f + metal::exp(-float4(gv4[1])))));
                    float4 a0 = float4(bfloat4(float4(av4[0]) * g0));
                    float4 a1 = float4(bfloat4(float4(av4[1]) * g1));
                    float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                    float d0 = metal::dot(a0, float4(w0[0])) + metal::dot(a1, float4(w0[1]));
                    float d1 = metal::dot(a0, float4(w1[0])) + metal::dot(a1, float4(w1[1]));
                    acc0 += float(s0[0]) * d0 + float(b0[0]) * xsum;
                    acc1 += float(s1[0]) * d1 + float(b1[0]) * xsum;
                    av4 += 64; gv4 += 128; w0 += 64; w1 += 64; s0 += G_STEP; b0 += G_STEP; s1 += G_STEP; b1 += G_STEP;
                }
                float t0 = float(bfloat16_t(simd_sum(acc0)));
                float t1 = float(bfloat16_t(simd_sum(acc1)));
                if (lane == 0) {
                    tg_br[sg * 2 + 0] = t0;
                    tg_br[sg * 2 + 1] = t1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < uint(HC)) {
                    float iw = float(inj_w[lane]);
                    size_t base = size_t(lane) * D + r_base;
                    float sq = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        bfloat16_t hv = bfloat16_t(float(hyper[base + j]) + tg_br[j] * iw);
                        new_hyper[base + j] = hv;
                        float vf = float(hv);
                        sq += vf * vf;
                    }
                    part_sq[size_t(lane) * 512 + tg_y] = sq;
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12b. MoE Router 高并行 BF16 GEMV（64 TG × 4 SG = 256 SG 满载 M5 Max）
        kernel_router_gemv_ = mx::fast::metal_kernel(
            "llmoo_router_gemv",
            {"x", "w"},
            {"logits"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                const device bfloat4* xv4 = (const device bfloat4*)x;
                const device bfloat4* wv4 = (const device bfloat4*)(w + size_t(row) * D);
                float acc = 0.0f;
                for (int step = 0; step < D / 256; ++step) {
                    uint v4i = uint(step) * 64 + lane * 2;
                    acc += metal::dot(float4(xv4[v4i + 0]), float4(wv4[v4i + 0])) +
                           metal::dot(float4(xv4[v4i + 1]), float4(wv4[v4i + 1]));
                }
                float total = simd_sum(acc);
                if (lane == 0) {
                    logits[row] = bfloat16_t(total);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 13. 融合 MoE Decode Stage 1: 内联 FP32 Softmax/Top-K + Routed(8) + Shared(1) gate+up+SwiGLU + shared_gate（2行/SG 复用 x）
        kernel_moe_qmv_gu_swiglu_ = mx::fast::metal_kernel(
            "llmoo_moe_qmv_gu_swiglu",
            {"x", "logits", "rw", "rs", "rb", "sw", "ss", "sb", "sh_gate_w"},
            {"act_out", "sh_scale_out", "inds_out", "scores_out"},
            R"METAL(
                uint z    = threadgroup_position_in_grid.z;
                uint tg_y = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint sg   = simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = D / 4;
                constexpr int R_GRP  = D / GS_R;
                constexpr int S_GRP  = D / GS_S;

                const bool is_shared = (z == uint(K_EXP));
                uint selected_e = 0;

                if (!is_shared) {
                    threadgroup float sg_max[4];
                    threadgroup float sg_sum[4];
                    threadgroup float sg_val[4];
                    threadgroup uint  sg_idx[4];
                    threadgroup float top_v[K_EXP];
                    threadgroup uint  top_i[K_EXP];
                    threadgroup uint  picked_global;

                    float l0 = float(logits[lid]);
                    float l1 = float(logits[lid + 128]);
                    if (tg_y == 0 && z == 0) {
                        float mv = simd_max(metal::max(l0, l1));
                        if (lane == 0) sg_max[sg] = mv;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float max_v = (lane < 4) ? sg_max[lane] : -INFINITY;
                        max_v = simd_max(max_v);

                        float e0 = metal::exp(l0 - max_v);
                        float e1 = metal::exp(l1 - max_v);
                        float se = simd_sum(e0 + e1);
                        if (lane == 0) sg_sum[sg] = se;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float sum_e = (lane < 4) ? sg_sum[lane] : 0.0f;
                        sum_e = simd_sum(sum_e);
                        float p0 = e0 / sum_e;
                        float p1 = e1 / sum_e;

                        for (int k = 0; k < K_EXP; ++k) {
                            float lp = (p0 >= p1) ? p0 : p1;
                            uint  li = (p0 >= p1) ? lid : (lid + 128);
                            float s_max = simd_max(lp);
                            uint  cand  = (lp == s_max) ? li : 0xFFFFFFFFu;
                            uint  s_idx = simd_min(cand);
                            if (lane == 0) {
                                sg_val[sg] = s_max;
                                sg_idx[sg] = s_idx;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0) {
                                float g_val   = (lane < 4) ? sg_val[lane] : -2.0f;
                                uint  g_idx   = (lane < 4) ? sg_idx[lane] : 0xFFFFFFFFu;
                                float g_max   = simd_max(g_val);
                                uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                                uint  win_idx = simd_min(w_cand);
                                if (lane == 0) {
                                    picked_global = win_idx;
                                    top_i[k] = win_idx;
                                    top_v[k] = g_max;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (lid == picked_global) {
                                p0 = -2.0f;
                            } else if ((lid + 128) == picked_global) {
                                p1 = -2.0f;
                            }
                        }
                        selected_e = top_i[0];
                        if (lid < uint(K_EXP)) {
                            float w = top_v[lid];
                            if (NORM_TOPK) {
                                float s = 0.0f;
                                for (int k = 0; k < K_EXP; ++k) s += top_v[k];
                                w = w / s;
                            }
                            inds_out[lid]   = top_i[lid];
                            scores_out[lid] = bfloat16_t(w);
                        }
                    } else {
                        float p0 = l0;
                        float p1 = l1;
                        for (uint k = 0; k <= z; ++k) {
                            float lp = (p0 >= p1) ? p0 : p1;
                            uint  li = (p0 >= p1) ? lid : (lid + 128);
                            float s_max = simd_max(lp);
                            uint  cand  = (lp == s_max) ? li : 0xFFFFFFFFu;
                            uint  s_idx = simd_min(cand);
                            if (lane == 0) {
                                sg_val[sg] = s_max;
                                sg_idx[sg] = s_idx;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0) {
                                float g_val   = (lane < 4) ? sg_val[lane] : -INFINITY;
                                uint  g_idx   = (lane < 4) ? sg_idx[lane] : 0xFFFFFFFFu;
                                float g_max   = simd_max(g_val);
                                uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                                uint  win_idx = simd_min(w_cand);
                                if (lane == 0) picked_global = win_idx;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (lid == picked_global) {
                                p0 = -INFINITY;
                            } else if ((lid + 128) == picked_global) {
                                p1 = -INFINITY;
                            }
                        }
                        selected_e = picked_global;
                    }
                }

                uint r0 = tg_y * 8 + sg * 2;
                uint r1 = r0 + 1;
                const bool do_sh_gate = (is_shared && r0 == 0);

                size_t rg0, ru0, rg1, ru1;
                const device uchar4*     w_base;
                const device bfloat16_t* s_base;
                const device bfloat16_t* b_base;
                int grp_cnt, gs;
                if (!is_shared) {
                    size_t eb = size_t(selected_e) * (2 * INTER);
                    rg0 = eb + r0; ru0 = rg0 + INTER;
                    rg1 = eb + r1; ru1 = rg1 + INTER;
                    w_base = (const device uchar4*)rw;
                    s_base = rs; b_base = rb;
                    grp_cnt = R_GRP; gs = GS_R;
                } else {
                    rg0 = size_t(r0); ru0 = size_t(INTER + r0);
                    rg1 = size_t(r1); ru1 = size_t(INTER + r1);
                    w_base = (const device uchar4*)sw;
                    s_base = ss; b_base = sb;
                    grp_cnt = S_GRP; gs = GS_S;
                }

                const device bfloat4*    xv4  = (const device bfloat4*)x;
                const device bfloat4*    sgv4 = (const device bfloat4*)sh_gate_w;
                const device uchar4*     wrg0 = w_base + rg0 * N_PACK;
                const device uchar4*     wru0 = w_base + ru0 * N_PACK;
                const device uchar4*     wrg1 = w_base + rg1 * N_PACK;
                const device uchar4*     wru1 = w_base + ru1 * N_PACK;
                const device bfloat16_t* srg0 = s_base + rg0 * grp_cnt;
                const device bfloat16_t* brg0 = b_base + rg0 * grp_cnt;
                const device bfloat16_t* sru0 = s_base + ru0 * grp_cnt;
                const device bfloat16_t* bru0 = b_base + ru0 * grp_cnt;
                const device bfloat16_t* srg1 = s_base + rg1 * grp_cnt;
                const device bfloat16_t* brg1 = b_base + rg1 * grp_cnt;
                const device bfloat16_t* sru1 = s_base + ru1 * grp_cnt;
                const device bfloat16_t* bru1 = b_base + ru1 * grp_cnt;

                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, acc_sg = 0.0f;
                for (int step = 0; step < D / 256; ++step) {
                    uint v4i = uint(step) * 64 + lane * 2;
                    uint g   = (v4i * 4) / uint(gs);
                    float4 a0 = float4(xv4[v4i + 0]);
                    float4 a1 = float4(xv4[v4i + 1]);
                    float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

                    ag0 += float(srg0[g]) * (metal::dot(a0, float4(wrg0[v4i])) + metal::dot(a1, float4(wrg0[v4i + 1]))) + float(brg0[g]) * xsum;
                    au0 += float(sru0[g]) * (metal::dot(a0, float4(wru0[v4i])) + metal::dot(a1, float4(wru0[v4i + 1]))) + float(bru0[g]) * xsum;
                    ag1 += float(srg1[g]) * (metal::dot(a0, float4(wrg1[v4i])) + metal::dot(a1, float4(wrg1[v4i + 1]))) + float(brg1[g]) * xsum;
                    au1 += float(sru1[g]) * (metal::dot(a0, float4(wru1[v4i])) + metal::dot(a1, float4(wru1[v4i + 1]))) + float(bru1[g]) * xsum;

                    if (do_sh_gate) {
                        acc_sg += metal::dot(a0, float4(sgv4[v4i])) + metal::dot(a1, float4(sgv4[v4i + 1]));
                    }
                }
                float gv0 = float(bfloat16_t(simd_sum(ag0)));
                float uv0 = float(bfloat16_t(simd_sum(au0)));
                float gv1 = float(bfloat16_t(simd_sum(ag1)));
                float uv1 = float(bfloat16_t(simd_sum(au1)));
                if (lane == 0) {
                    act_out[size_t(z) * INTER + r0] = bfloat16_t((gv0 / (1.0f + metal::exp(-gv0))) * uv0);
                    act_out[size_t(z) * INTER + r1] = bfloat16_t((gv1 / (1.0f + metal::exp(-gv1))) * uv1);
                }
                if (do_sh_gate) {
                    float sgv = simd_sum(acc_sg);
                    if (lane == 0) {
                        sh_scale_out[0] = bfloat16_t(1.0f / (1.0f + metal::exp(-sgv)));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 14. 融合 MoE Decode Stage 2: 9 并行 SG/TG 同时计算 8 路由专家 + 1 共享专家 down_proj（4行复用 act）并归约合并
        kernel_moe_qmv_down_combine_ = mx::fast::metal_kernel(
            "llmoo_moe_qmv_down_combine",
            {"act", "inds", "scores", "sh_scale", "rw", "rs", "rb", "sw", "ss", "sb"},
            {"out"},
            R"METAL(
                uint r_base = threadgroup_position_in_grid.y * 4;
                uint sg     = simdgroup_index_in_threadgroup; // 0..K_EXP-1 routed, K_EXP shared
                uint lane   = thread_index_in_simdgroup;
                constexpr int N_EXP  = K_EXP + 1;
                constexpr int N_PACK = INTER / 4;
                constexpr int R_GRP  = INTER / GS_R;
                constexpr int S_GRP  = INTER / GS_S;
                threadgroup float tg_part[4 * N_EXP];

                const bool is_shared = (sg == uint(K_EXP));
                const device bfloat4* akv4 = (const device bfloat4*)(act + size_t(sg) * INTER);
                // INTER=512 -> 仅 2 步 (256/step)，将整段 act 一次性装入寄存器供 4 行复用
                float4 a0 = float4(akv4[lane * 2 + 0]);
                float4 a1 = float4(akv4[lane * 2 + 1]);
                float  xs0 = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                float4 a2 = float4(akv4[64 + lane * 2 + 0]);
                float4 a3 = float4(akv4[64 + lane * 2 + 1]);
                float  xs1 = (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

                size_t row_base;
                const device uchar4*     w_base;
                const device bfloat16_t* s_base;
                const device bfloat16_t* b_base;
                int grp_cnt;
                uint g0, g1;
                float weight_sg;
                if (!is_shared) {
                    uint e = inds[sg];
                    row_base  = size_t(e) * D + r_base;
                    w_base    = (const device uchar4*)rw;
                    s_base    = rs; b_base = rb;
                    grp_cnt   = R_GRP;
                    g0        = (lane * 8) / GS_R;
                    g1        = (256 + lane * 8) / GS_R;
                    weight_sg = float(scores[sg]);
                } else {
                    row_base  = size_t(r_base);
                    w_base    = (const device uchar4*)sw;
                    s_base    = ss; b_base = sb;
                    grp_cnt   = S_GRP;
                    g0        = (lane * 8) / GS_S;
                    g1        = (256 + lane * 8) / GS_S;
                    weight_sg = float(sh_scale[0]);
                }

                for (int j = 0; j < 4; ++j) {
                    size_t row = row_base + uint(j);
                    const device uchar4*     wr = w_base + row * N_PACK;
                    const device bfloat16_t* sr = s_base + row * grp_cnt;
                    const device bfloat16_t* br = b_base + row * grp_cnt;
                    float dot0 = metal::dot(a0, float4(wr[lane * 2 + 0])) + metal::dot(a1, float4(wr[lane * 2 + 1]));
                    float dot1 = metal::dot(a2, float4(wr[64 + lane * 2 + 0])) + metal::dot(a3, float4(wr[64 + lane * 2 + 1]));
                    float acc  = (float(sr[g0]) * dot0 + float(br[g0]) * xs0) +
                                 (float(sr[g1]) * dot1 + float(br[g1]) * xs1);
                    float yj = float(bfloat16_t(simd_sum(acc)));
                    if (lane == 0) {
                        tg_part[j * N_EXP + sg] = yj * weight_sg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < 4) {
                    float sum = 0.0f;
                    for (int k = 0; k < N_EXP; ++k) {
                        sum += tg_part[lane * N_EXP + k];
                    }
                    out[r_base + lane] = bfloat16_t(sum);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 14b. 融合 MoE Decode Stage 2 + HC_INJECT + partial sum_sq（纯 simd_shuffle 零额外屏障，消除 39 次 HC_INJECT_RMSNORM）
        kernel_moe_qmv_down_combine_hc_ = mx::fast::metal_kernel(
            "llmoo_moe_qmv_down_combine_hc",
            {"act", "inds", "scores", "sh_scale", "rw", "rs", "rb", "sw", "ss", "sb", "hyper", "inj_w"},
            {"new_hyper", "part_sq"},
            R"METAL(
                uint tg_y   = threadgroup_position_in_grid.y; // 0..511
                uint r_base = tg_y * 4;
                uint sg     = simdgroup_index_in_threadgroup; // 0..K_EXP-1 routed, K_EXP shared
                uint lane   = thread_index_in_simdgroup;
                constexpr int N_EXP  = K_EXP + 1;
                constexpr int N_PACK = INTER / 4;
                constexpr int R_GRP  = INTER / GS_R;
                constexpr int S_GRP  = INTER / GS_S;
                threadgroup float tg_part[4 * N_EXP];

                const bool is_shared = (sg == uint(K_EXP));
                const device bfloat4* akv4 = (const device bfloat4*)(act + size_t(sg) * INTER);
                float4 a0 = float4(akv4[lane * 2 + 0]);
                float4 a1 = float4(akv4[lane * 2 + 1]);
                float  xs0 = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                float4 a2 = float4(akv4[64 + lane * 2 + 0]);
                float4 a3 = float4(akv4[64 + lane * 2 + 1]);
                float  xs1 = (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

                size_t row_base;
                const device uchar4*     w_base;
                const device bfloat16_t* s_base;
                const device bfloat16_t* b_base;
                int grp_cnt;
                uint g0, g1;
                float weight_sg;
                if (!is_shared) {
                    uint e = inds[sg];
                    row_base  = size_t(e) * D + r_base;
                    w_base    = (const device uchar4*)rw;
                    s_base    = rs; b_base = rb;
                    grp_cnt   = R_GRP;
                    g0        = (lane * 8) / GS_R;
                    g1        = (256 + lane * 8) / GS_R;
                    weight_sg = float(scores[sg]);
                } else {
                    row_base  = size_t(r_base);
                    w_base    = (const device uchar4*)sw;
                    s_base    = ss; b_base = sb;
                    grp_cnt   = S_GRP;
                    g0        = (lane * 8) / GS_S;
                    g1        = (256 + lane * 8) / GS_S;
                    weight_sg = float(sh_scale[0]);
                }

                for (int j = 0; j < 4; ++j) {
                    size_t row = row_base + uint(j);
                    const device uchar4*     wr = w_base + row * N_PACK;
                    const device bfloat16_t* sr = s_base + row * grp_cnt;
                    const device bfloat16_t* br = b_base + row * grp_cnt;
                    float dot0 = metal::dot(a0, float4(wr[lane * 2 + 0])) + metal::dot(a1, float4(wr[lane * 2 + 1]));
                    float dot1 = metal::dot(a2, float4(wr[64 + lane * 2 + 0])) + metal::dot(a3, float4(wr[64 + lane * 2 + 1]));
                    float acc  = (float(sr[g0]) * dot0 + float(br[g0]) * xs0) +
                                 (float(sr[g1]) * dot1 + float(br[g1]) * xs1);
                    float yj = float(bfloat16_t(simd_sum(acc)));
                    if (lane == 0) {
                        tg_part[j * N_EXP + sg] = yj * weight_sg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float my_br = 0.0f;
                    if (lane < 4) {
                        float sum = 0.0f;
                        for (int k = 0; k < N_EXP; ++k) sum += tg_part[lane * N_EXP + k];
                        my_br = float(bfloat16_t(sum));
                    }
                    float br0 = simd_shuffle(my_br, 0);
                    float br1 = simd_shuffle(my_br, 1);
                    float br2 = simd_shuffle(my_br, 2);
                    float br3 = simd_shuffle(my_br, 3);
                    if (lane < uint(HC)) {
                        float iw = float(inj_w[lane]);
                        size_t base = size_t(lane) * D + r_base;
                        bfloat16_t h0 = bfloat16_t(float(hyper[base + 0]) + br0 * iw);
                        bfloat16_t h1 = bfloat16_t(float(hyper[base + 1]) + br1 * iw);
                        bfloat16_t h2 = bfloat16_t(float(hyper[base + 2]) + br2 * iw);
                        bfloat16_t h3 = bfloat16_t(float(hyper[base + 3]) + br3 * iw);
                        new_hyper[base + 0] = h0; new_hyper[base + 1] = h1;
                        new_hyper[base + 2] = h2; new_hyper[base + 3] = h3;
                        float f0 = float(h0), f1 = float(h1), f2 = float(h2), f3 = float(h3);
                        part_sq[size_t(lane) * 512 + tg_y] = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // ====================================================================
        // MTP 批量验证 (L = 2..4) 专用融合微内核（权重单次读取跨 L token 复用 + MoE 专家去重！）
        // ====================================================================
        // 18. Batch HC Down + Activate + Inject Gate (L=2..4, 权重仅读 1 次，80 层 5.10ms -> 2.29ms)
        kernel_hc_down_act_inj_batch_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj_batch",
            {"x", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out"},
            R"METAL(
                uint row  = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                constexpr int STEPS_PER_SG = (K / 256) / 8;
                threadgroup float sg_sums[8 * 4];

                if (row < uint(N_DOWN)) {
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 wv0 = float4(wr[v4i + 0]);
                        float4 wv1 = float4(wr[v4i + 1]);
                        float sv = float(sr[g]);
                        float bv = float(br[g]);
                        for (int t = 0; t < L_TOK; ++t) {
                            const device bfloat4* xv4 = (const device bfloat4*)(x + size_t(t) * K);
                            float4 a0 = float4(xv4[v4i + 0]);
                            float4 a1 = float4(xv4[v4i + 1]);
                            float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                            float dot  = metal::dot(a0, wv0) + metal::dot(a1, wv1);
                            acc[t] += sv * dot + bv * xsum;
                        }
                    }
                    for (int t = 0; t < L_TOK; ++t) {
                        float p = simd_sum(acc[t]);
                        if (lane == 0) sg_sums[t * 8 + sg] = p;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        for (int t = 0; t < L_TOK; ++t) {
                            float total = simd_sum((lane < 8) ? sg_sums[t * 8 + lane] : 0.0f);
                            if (lane == 0) {
                                float sv = float(bfloat16_t(total)) * (1.0f / float(HC));
                                mix_out[size_t(t) * N_DOWN + row] = bfloat16_t(sv / (1.0f + metal::exp(-sv)));
                            }
                        }
                    }
                } else if (HAS_INJ) {
                    uint r = row - uint(N_DOWN);
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(r) * K);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint sb = sg * uint(STEPS_PER_SG);
                    for (int s = 0; s < STEPS_PER_SG; ++s) {
                        uint v4i = (sb + uint(s)) * 64 + lane * 2;
                        float4 w0 = float4(wv4[v4i + 0]);
                        float4 w1 = float4(wv4[v4i + 1]);
                        for (int t = 0; t < L_TOK; ++t) {
                            const device bfloat4* xv4 = (const device bfloat4*)(x + size_t(t) * K);
                            acc[t] += metal::dot(float4(xv4[v4i + 0]), w0) + metal::dot(float4(xv4[v4i + 1]), w1);
                        }
                    }
                    for (int t = 0; t < L_TOK; ++t) {
                        float p = simd_sum(acc[t]);
                        if (lane == 0) sg_sums[t * 8 + sg] = p;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        for (int t = 0; t < L_TOK; ++t) {
                            float total = simd_sum((lane < 8) ? sg_sums[t * 8 + lane] : 0.0f);
                            if (lane == 0) {
                                float sv = total * (1.0f / float(HC));
                                inj_out[size_t(t) * HC + r] = bfloat16_t(2.0f / (1.0f + metal::exp(-sv)));
                            }
                        }
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 19. Batch HC Up + Sigmoid Mix (L=2..4, 权重单次读取跨 L token 复用)
        kernel_hc_up_mix_batch_ = mx::fast::metal_kernel(
            "llmoo_hc_up_mix_batch",
            {"mix", "normed", "uw", "us", "ub"},
            {"out"},
            R"METAL(
                uint c    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                uint g    = (lane * 8) / GS;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;

                float4 ma0[4], ma1[4];
                float  mxs[4];
                float  mixed_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int t = 0; t < L_TOK; ++t) {
                    const device bfloat4* mv4 = (const device bfloat4*)(mix + size_t(t) * K);
                    ma0[t] = float4(mv4[lane * 2 + 0]);
                    ma1[t] = float4(mv4[lane * 2 + 1]);
                    mxs[t] = (ma0[t].x + ma0[t].y + ma0[t].z + ma0[t].w) + (ma1[t].x + ma1[t].y + ma1[t].z + ma1[t].w);
                }
                for (int h = 0; h < HC; ++h) {
                    size_t row = size_t(h) * D + c;
                    const device uchar4* wr = (const device uchar4*)(uw + row * N_PACK) + lane * 2;
                    float4 w0 = float4(wr[0]);
                    float4 w1 = float4(wr[1]);
                    size_t soff = row * N_GRP + g;
                    float sv = float(us[soff]);
                    float bv = float(ub[soff]);
                    for (int t = 0; t < L_TOK; ++t) {
                        float dot = metal::dot(ma0[t], w0) + metal::dot(ma1[t], w1);
                        float u   = simd_sum(sv * dot + bv * mxs[t]);
                        if (lane == 0) {
                            float gate = 1.0f / (1.0f + metal::exp(-float(bfloat16_t(u))));
                            mixed_acc[t] += gate * float(normed[size_t(t) * (HC * D) + row]);
                        }
                    }
                }
                if (lane == 0) {
                    for (int t = 0; t < L_TOK; ++t) {
                        out[size_t(t) * D + c] = bfloat16_t(mixed_acc[t] * (1.0f / float(HC)));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 20. Batch GDN Prework (L=2..4): conv_in 拼接 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta（7 核 -> 1 核）
        kernel_gdn_batch_prework_ = mx::fast::metal_kernel(
            "llmoo_gdn_batch_prework",
            {"mixed_qkv", "conv_state", "conv_w", "a_in", "b_in", "neg_exp_a", "dt_bias"},
            {"q_out", "k_out", "v_out", "conv_in_out", "g_out", "beta_out"},
            R"METAL(
                uint h    = threadgroup_position_in_grid.y;
                uint lid  = thread_position_in_threadgroup.x;
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = DK / 32;
                threadgroup float sg_sums[4 * N_SG]; // 每 token 独立槽位，零 WAR 竞争

                if (h < uint(2 * HK + HV)) {
                    uint c = h * DK + lid;
                    bfloat16_t buf[7]; // 3 state + up to 4 new tokens
                    for (int i = 0; i < 3; ++i) {
                        buf[i] = conv_state[size_t(i) * CONV_DIM + c];
                        conv_in_out[size_t(i) * CONV_DIM + c] = buf[i];
                    }
                    for (int t = 0; t < L_TOK; ++t) {
                        buf[3 + t] = mixed_qkv[size_t(t) * CONV_DIM + c];
                        conv_in_out[size_t(3 + t) * CONV_DIM + c] = buf[3 + t];
                    }
                    float w0 = conv_w[c];
                    float w1 = conv_w[CONV_DIM + c];
                    float w2 = conv_w[2 * CONV_DIM + c];
                    float w3 = conv_w[3 * CONV_DIM + c];

                    for (int t = 0; t < L_TOK; ++t) {
                        float acc = float(buf[t + 0]) * w0 + float(buf[t + 1]) * w1 +
                                    float(buf[t + 2]) * w2 + float(buf[t + 3]) * w3;
                        float y = float(bfloat16_t(acc));
                        float v = float(bfloat16_t(y / (1.0f + metal::exp(-y))));
                        if (h >= uint(2 * HK)) {
                            v_out[(size_t(t) * HV + (h - 2 * HK)) * DK + lid] = bfloat16_t(v);
                        } else {
                            float ss = simd_sum(v * v);
                            if (lane == 0) sg_sums[t * N_SG + sg] = ss;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            float total = simd_sum((lane < N_SG) ? sg_sums[t * N_SG + lane] : 0.0f);
                            float inv = metal::precise::rsqrt(total + 1e-6f);
                            if (h < uint(HK)) {
                                q_out[(size_t(t) * HK + h) * DK + lid] = bfloat16_t(v * inv * (1.0f / metal::sqrt(float(DK))));
                            } else {
                                k_out[(size_t(t) * HK + (h - HK)) * DK + lid] = bfloat16_t(v * inv);
                            }
                        }
                    }
                } else if (lid < uint(HV)) {
                    float neg_a = neg_exp_a[lid];
                    float dtb   = dt_bias[lid];
                    for (int t = 0; t < L_TOK; ++t) {
                        float x_sp = float(a_in[size_t(t) * HV + lid]) + dtb;
                        float sp   = (x_sp > 20.0f) ? x_sp : metal::log(1.0f + metal::exp(x_sp));
                        g_out[size_t(t) * HV + lid]    = metal::exp(neg_a * sp);
                        beta_out[size_t(t) * HV + lid] = 1.0f / (1.0f + metal::exp(-float(b_in[size_t(t) * HV + lid])));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 21. Batch MoE 专家去重路由器 (L=2..4): FP32 Softmax + Top-K + 跨 token 专家合并去重（将 ~32 次专家读降至 ~16-19 次！）
        kernel_moe_dedup_router_ = mx::fast::metal_kernel(
            "llmoo_moe_dedup_router",
            {"logits"},
            {"u_exp", "u_mask", "u_scores", "n_uniq"},
            R"METAL(
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                uint lane = thread_index_in_simdgroup;
                uint sg   = simdgroup_index_in_threadgroup;
                constexpr int N_SG = E / 32;
                threadgroup float sg_max[N_SG];
                threadgroup float sg_sum[N_SG];
                threadgroup float sg_val[N_SG];
                threadgroup uint  sg_idx[N_SG];
                threadgroup float top_v[K_EXP];
                threadgroup uint  top_i[K_EXP];
                threadgroup uint  picked_global;
                threadgroup uint  exp_mask[E];
                threadgroup float exp_score[E * 4];

                exp_mask[lid] = 0u;
                for (int t = 0; t < L_TOK; ++t) exp_score[lid * 4 + t] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int t = 0; t < L_TOK; ++t) {
                    float x  = float(logits[size_t(t) * E + lid]);
                    float mv = simd_max(x);
                    if (lane == 0) sg_max[sg] = mv;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float max_v = simd_max((lane < N_SG) ? sg_max[lane] : -INFINITY);
                    float ex = metal::exp(x - max_v);
                    float se = simd_sum(ex);
                    if (lane == 0) sg_sum[sg] = se;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum_e = simd_sum((lane < N_SG) ? sg_sum[lane] : 0.0f);
                    float cur_p = ex / sum_e;

                    for (int k = 0; k < K_EXP; ++k) {
                        float s_max = simd_max(cur_p);
                        uint  cand  = (cur_p == s_max) ? lid : 0xFFFFFFFFu;
                        uint  s_idx = simd_min(cand);
                        if (lane == 0) { sg_val[sg] = s_max; sg_idx[sg] = s_idx; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0) {
                            float g_val   = (lane < N_SG) ? sg_val[lane] : -2.0f;
                            uint  g_idx   = (lane < N_SG) ? sg_idx[lane] : 0xFFFFFFFFu;
                            float g_max   = simd_max(g_val);
                            uint  w_cand  = (g_val == g_max) ? g_idx : 0xFFFFFFFFu;
                            uint  win_idx = simd_min(w_cand);
                            if (lane == 0) { picked_global = win_idx; top_i[k] = win_idx; top_v[k] = g_max; }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (lid == picked_global) cur_p = -2.0f;
                    }
                    if (lid < uint(K_EXP)) {
                        float w = top_v[lid];
                        if (NORM_TOPK) {
                            float s = 0.0f;
                            for (int k = 0; k < K_EXP; ++k) s += top_v[k];
                            w = w / s;
                        }
                        w = float(bfloat16_t(w));
                        uint e = top_i[lid];
                        exp_mask[e] |= (1u << uint(t));
                        exp_score[e * 4 + t] = w;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (lid == 0) {
                    uint u = 0;
                    for (uint e = 0; e < uint(E); ++e) {
                        uint m = exp_mask[e];
                        if (m != 0u) {
                            u_exp[u]  = e;
                            u_mask[u] = m;
                            for (int t = 0; t < L_TOK; ++t) u_scores[u * 4 + t] = exp_score[e * 4 + t];
                            ++u;
                        }
                    }
                    n_uniq[0] = u;
                    for (; u < uint(MAX_U); ++u) {
                        u_exp[u]  = 0xFFFFFFFFu;
                        u_mask[u] = 0u;
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 22. Batch MoE Stage 1 (L=2..4): 唯一专家 gate+up+SwiGLU + Shared Expert（单次读权重跨 token 复用，1 行/SG 零溢出）
        kernel_moe_batch_gu_swiglu_ = mx::fast::metal_kernel(
            "llmoo_moe_batch_gu_swiglu",
            {"x", "u_exp", "u_mask", "rw", "rs", "rb", "sw", "ss", "sb", "sh_gate_w"},
            {"act_out", "sh_scale_out"},
            R"METAL(
                uint z    = threadgroup_position_in_grid.z;
                uint r    = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = D / 4;
                constexpr int R_GRP  = D / GS_R;
                constexpr int S_GRP  = D / GS_S;

                const bool is_shared = (z == uint(MAX_U));
                uint selected_e = 0;
                uint mask = (1u << uint(L_TOK)) - 1u;
                if (!is_shared) {
                    selected_e = u_exp[z];
                    if (selected_e == 0xFFFFFFFFu) return;
                    mask = u_mask[z];
                }
                const bool do_sh_gate = (is_shared && r == 0);
                size_t rg = is_shared ? size_t(r) : (size_t(selected_e) * (2 * INTER) + r);
                size_t ru = rg + INTER;
                const device uchar4*     w_base = (const device uchar4*)(is_shared ? sw : rw);
                const device bfloat16_t* s_base = is_shared ? ss : rs;
                const device bfloat16_t* b_base = is_shared ? sb : rb;
                int grp_cnt = is_shared ? S_GRP : R_GRP;
                int gs      = is_shared ? GS_S  : GS_R;

                const device uchar4*     wrg = w_base + rg * N_PACK;
                const device uchar4*     wru = w_base + ru * N_PACK;
                const device bfloat16_t *srg = s_base + rg * grp_cnt, *brg = b_base + rg * grp_cnt;
                const device bfloat16_t *sru = s_base + ru * grp_cnt, *bru = b_base + ru * grp_cnt;
                const device bfloat4*    sgv4 = (const device bfloat4*)sh_gate_w;

                float ag0=0.0f, ag1=0.0f, ag2=0.0f, ag3=0.0f;
                float au0=0.0f, au1=0.0f, au2=0.0f, au3=0.0f;
                float sg0=0.0f, sg1=0.0f, sg2=0.0f, sg3=0.0f;
                const device bfloat4* x0 = (const device bfloat4*)(x + 0 * D);
                const device bfloat4* x1 = (const device bfloat4*)(x + 1 * D);
                const device bfloat4* x2 = (const device bfloat4*)(x + 2 * D);
                const device bfloat4* x3 = (const device bfloat4*)(x + 3 * D);

                for (int step = 0; step < D / 256; ++step) {
                    uint v4i = uint(step) * 64 + lane * 2;
                    uint g   = (v4i * 4) / uint(gs);
                    float4 wga = float4(wrg[v4i]), wgb = float4(wrg[v4i + 1]);
                    float4 wua = float4(wru[v4i]), wub = float4(wru[v4i + 1]);
                    float sgs = float(srg[g]), bgs = float(brg[g]);
                    float sus = float(sru[g]), bus = float(bru[g]);
                    float4 sh0, sh1;
                    if (do_sh_gate) { sh0 = float4(sgv4[v4i]); sh1 = float4(sgv4[v4i + 1]); }
                    if (mask & 1u) {
                        float4 a0=float4(x0[v4i]), a1=float4(x0[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag0 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au0 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg0 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                    if ((L_TOK > 1) && (mask & 2u)) {
                        float4 a0=float4(x1[v4i]), a1=float4(x1[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag1 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au1 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg1 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                    if ((L_TOK > 2) && (mask & 4u)) {
                        float4 a0=float4(x2[v4i]), a1=float4(x2[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag2 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au2 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg2 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                    if ((L_TOK > 3) && (mask & 8u)) {
                        float4 a0=float4(x3[v4i]), a1=float4(x3[v4i + 1]);
                        float xs=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        ag3 += sgs*(metal::dot(a0,wga)+metal::dot(a1,wgb))+bgs*xs;
                        au3 += sus*(metal::dot(a0,wua)+metal::dot(a1,wub))+bus*xs;
                        if (do_sh_gate) sg3 += metal::dot(a0,sh0)+metal::dot(a1,sh1);
                    }
                }
                if (mask & 1u) {
                    float gv = float(bfloat16_t(simd_sum(ag0))), uv = float(bfloat16_t(simd_sum(au0)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 0) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg0); if (lane == 0) sh_scale_out[0] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
                if ((L_TOK > 1) && (mask & 2u)) {
                    float gv = float(bfloat16_t(simd_sum(ag1))), uv = float(bfloat16_t(simd_sum(au1)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 1) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg1); if (lane == 0) sh_scale_out[1] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
                if ((L_TOK > 2) && (mask & 4u)) {
                    float gv = float(bfloat16_t(simd_sum(ag2))), uv = float(bfloat16_t(simd_sum(au2)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 2) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg2); if (lane == 0) sh_scale_out[2] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
                if ((L_TOK > 3) && (mask & 8u)) {
                    float gv = float(bfloat16_t(simd_sum(ag3))), uv = float(bfloat16_t(simd_sum(au3)));
                    if (lane == 0) act_out[(size_t(z) * 4 + 3) * INTER + r] = bfloat16_t((gv / (1.0f + metal::exp(-gv))) * uv);
                    if (do_sh_gate) { float sv = simd_sum(sg3); if (lane == 0) sh_scale_out[3] = bfloat16_t(1.0f / (1.0f + metal::exp(-sv))); }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 23. Batch MoE Stage 2 (L=2..4): 8 并行 SG/TG 切分唯一专家 down_proj + Shared Expert 合并输出
        kernel_moe_batch_down_combine_ = mx::fast::metal_kernel(
            "llmoo_moe_batch_down_combine",
            {"act", "u_exp", "u_mask", "u_scores", "n_uniq", "sh_scale", "rw", "rs", "rb", "sw", "ss", "sb"},
            {"out"},
            R"METAL(
                uint r    = threadgroup_position_in_grid.y; // 0..2047
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = INTER / 4;
                constexpr int R_GRP  = INTER / GS_R;
                constexpr int S_GRP  = INTER / GS_S;
                uint g0_r = (lane * 8) / GS_R, g1_r = (256 + lane * 8) / GS_R;
                uint g0_s = (lane * 8) / GS_S, g1_s = (256 + lane * 8) / GS_S;
                threadgroup float tg_acc[4 * 8];

                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                uint nu = n_uniq[0];

                if (sg == (nu & 7u)) {
                    const device uchar4* wr = ((const device uchar4*)sw) + size_t(r) * N_PACK;
                    float4 w0 = float4(wr[lane*2+0]), w1 = float4(wr[lane*2+1]);
                    float4 w2 = float4(wr[64+lane*2+0]), w3 = float4(wr[64+lane*2+1]);
                    const device bfloat16_t* sr = ss + size_t(r) * S_GRP;
                    const device bfloat16_t* br = sb + size_t(r) * S_GRP;
                    float s0 = float(sr[g0_s]), b0 = float(br[g0_s]), s1 = float(sr[g1_s]), b1 = float(br[g1_s]);
                    for (int t = 0; t < L_TOK; ++t) {
                        const device bfloat4* av = (const device bfloat4*)(act + (size_t(MAX_U) * 4 + uint(t)) * INTER);
                        float4 a0=float4(av[lane*2+0]), a1=float4(av[lane*2+1]);
                        float4 a2=float4(av[64+lane*2+0]), a3=float4(av[64+lane*2+1]);
                        float xs0=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        float xs1=(a2.x+a2.y+a2.z+a2.w)+(a3.x+a3.y+a3.z+a3.w);
                        float acc=(s0*(metal::dot(a0,w0)+metal::dot(a1,w1))+b0*xs0)+
                                  (s1*(metal::dot(a2,w2)+metal::dot(a3,w3))+b1*xs1);
                        float yt = float(bfloat16_t(simd_sum(acc)));
                        if (lane == 0) {
                            float v = yt * float(sh_scale[t]);
                            if (t == 0) o0 += v; else if (t == 1) o1 += v; else if (t == 2) o2 += v; else o3 += v;
                        }
                    }
                }

                for (uint u = sg; u < nu; u += 8u) {
                    uint e = u_exp[u];
                    uint m = u_mask[u];
                    size_t row = size_t(e) * D + r;
                    const device uchar4* wr = ((const device uchar4*)rw) + row * N_PACK;
                    float4 w0 = float4(wr[lane*2+0]), w1 = float4(wr[lane*2+1]);
                    float4 w2 = float4(wr[64+lane*2+0]), w3 = float4(wr[64+lane*2+1]);
                    const device bfloat16_t* sr = rs + row * R_GRP;
                    const device bfloat16_t* br = rb + row * R_GRP;
                    float s0 = float(sr[g0_r]), b0 = float(br[g0_r]), s1 = float(sr[g1_r]), b1 = float(br[g1_r]);
                    for (int t = 0; t < L_TOK; ++t) {
                        if (!((m >> uint(t)) & 1u)) continue;
                        const device bfloat4* av = (const device bfloat4*)(act + (size_t(u) * 4 + uint(t)) * INTER);
                        float4 a0=float4(av[lane*2+0]), a1=float4(av[lane*2+1]);
                        float4 a2=float4(av[64+lane*2+0]), a3=float4(av[64+lane*2+1]);
                        float xs0=(a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w);
                        float xs1=(a2.x+a2.y+a2.z+a2.w)+(a3.x+a3.y+a3.z+a3.w);
                        float acc=(s0*(metal::dot(a0,w0)+metal::dot(a1,w1))+b0*xs0)+
                                  (s1*(metal::dot(a2,w2)+metal::dot(a3,w3))+b1*xs1);
                        float yt = float(bfloat16_t(simd_sum(acc)));
                        if (lane == 0) {
                            float v = yt * u_scores[u * 4 + t];
                            if (t == 0) o0 += v; else if (t == 1) o1 += v; else if (t == 2) o2 += v; else o3 += v;
                        }
                    }
                }
                if (lane == 0) {
                    tg_acc[0 * 8 + sg] = o0; tg_acc[1 * 8 + sg] = o1;
                    tg_acc[2 * 8 + sg] = o2; tg_acc[3 * 8 + sg] = o3;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0 && lane < uint(L_TOK)) {
                    float s = 0.0f;
                    for (int k = 0; k < 8; ++k) s += tg_acc[lane * 8 + k];
                    out[size_t(lane) * D + r] = bfloat16_t(s);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // ====================================================================
        // 同头多请求 (Shared-Prefix Multi-Request) Hydragen / Cascade Attention 融合微内核
        // ====================================================================
        // 24. Cascade Stage 1: 8-SG 协作分块加载单份共享 K_prefix/V_prefix [1, HKV, P_LEN, HDIM] 至 TG SRAM，
        //     跨批次 B 与 GQA 头共享单次 DRAM 读取，输出精确 FP32 (O_prefix, LSE_prefix)
        kernel_cascade_prefix_attn_ = mx::fast::metal_kernel(
            "llmoo_cascade_prefix_attn",
            {"q", "k_p", "v_p", "dims"},
            {"o_p", "lse_p"},
            R"METAL(
                uint sg   = simdgroup_index_in_threadgroup; // 0..7
                uint lane = thread_index_in_simdgroup;      // 0..31
                uint lid  = thread_position_in_threadgroup.x; // 0..255
                constexpr int GQA   = HQ / HKV;
                constexpr int ELEMS = HDIM / 32;

                const uint B_RT     = uint(dims[0]);
                const uint Q_LEN    = uint(dims[1]);
                const uint P_LEN    = uint(dims[2]);
                const uint N_SPLITS = uint(dims[3]);
                const uint TOTAL_Q  = B_RT * uint(GQA) * Q_LEN;

                uint kv_h = threadgroup_position_in_grid.y / N_SPLITS;
                uint sp   = threadgroup_position_in_grid.y % N_SPLITS;

                uint q_linear = threadgroup_position_in_grid.z * 8u + sg;
                const bool active_q = (q_linear < TOTAL_Q);

                uint qi   = q_linear % Q_LEN;
                uint qtmp = q_linear / Q_LEN;
                uint g    = qtmp % uint(GQA);
                uint b    = qtmp / uint(GQA);
                uint hq   = kv_h * uint(GQA) + g;

                float qr[ELEMS];
                float orv[ELEMS];
                for (int e = 0; e < ELEMS; ++e) { qr[e] = 0.0f; orv[e] = 0.0f; }
                if (active_q) {
                    size_t q_off = ((size_t(b) * uint(HQ) + hq) * Q_LEN + qi) * uint(HDIM) + lane * uint(ELEMS);
                    for (int e = 0; e < ELEMS; ++e) {
                        qr[e] = float(q[q_off + uint(e)]);
                    }
                }

                float m = -INFINITY;
                float l = 0.0f;
                const float scale = metal::rsqrt(float(HDIM));

                const uint chunk = (P_LEN + N_SPLITS - 1u) / N_SPLITS;
                const uint p_beg = sp * chunk;
                const uint p_end = (p_beg + chunk <= P_LEN) ? (p_beg + chunk) : P_LEN;

                threadgroup T tg_k[TILE_P * HDIM];
                threadgroup T tg_v[TILE_P * HDIM];

                for (uint p0 = p_beg; p0 < p_end; p0 += uint(TILE_P)) {
                    uint tlen = (p0 + uint(TILE_P) <= p_end) ? uint(TILE_P) : (p_end - p0);
                    const size_t kv_base = (size_t(kv_h) * P_LEN + p0) * uint(HDIM);
                    const uint total_el  = tlen * uint(HDIM);
                    for (uint idx = lid; idx < total_el; idx += 256u) {
                        tg_k[idx] = k_p[kv_base + idx];
                        tg_v[idx] = v_p[kv_base + idx];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (active_q) {
                        for (uint t = 0; t < tlen; ++t) {
                            uint row_off = t * uint(HDIM) + lane * uint(ELEMS);
                            float dot = 0.0f;
                            for (int e = 0; e < ELEMS; ++e) {
                                dot += qr[e] * float(tg_k[row_off + uint(e)]);
                            }
                            float score = simd_sum(dot) * scale;
                            float m_new = metal::max(m, score);
                            float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
                            float beta  = metal::exp(score - m_new);
                            l = l * alpha + beta;
                            for (int e = 0; e < ELEMS; ++e) {
                                orv[e] = orv[e] * alpha + beta * float(tg_v[row_off + uint(e)]);
                            }
                            m = m_new;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (active_q) {
                    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    const size_t lse_stride = size_t(B_RT) * uint(HQ) * Q_LEN;
                    const size_t q_flat     = (size_t(b) * uint(HQ) + hq) * Q_LEN + qi;
                    const size_t o_off      = (size_t(sp) * lse_stride + q_flat) * uint(HDIM) + lane * uint(ELEMS);
                    for (int e = 0; e < ELEMS; ++e) {
                        o_p[o_off + uint(e)] = orv[e] * inv_l;
                    }
                    if (lane == 0) {
                        lse_p[size_t(sp) * lse_stride + q_flat] = (l > 0.0f) ? (m + metal::log(l)) : -INFINITY;
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 25. Cascade Stage 2: 融合 Split-P 前缀 LSE 归约 + 私有后缀注意力合并（支持变长后缀精确掩码，直接输出 [B, Q_LEN, HQ*HDIM]）
        kernel_cascade_suffix_merge_ = mx::fast::metal_kernel(
            "llmoo_cascade_suffix_merge",
            {"q", "k_s", "v_s", "o_p", "lse_p", "suf_lens", "dims"},
            {"out"},
            R"METAL(
                uint lane = thread_index_in_simdgroup; // 0..31
                uint hq   = threadgroup_position_in_grid.y;
                uint bq   = threadgroup_position_in_grid.z;
                constexpr int GQA   = HQ / HKV;
                constexpr int ELEMS = HDIM / 32;

                const uint Q_LEN    = uint(dims[0]);
                const uint S_CUR    = uint(dims[1]);
                const int  S_MAX    = dims[2];
                const uint S_STRIDE = uint(dims[3]);
                const uint N_SPLITS = uint(dims[4]);
                const uint B_RT     = uint(dims[5]);

                uint b    = bq / Q_LEN;
                uint qi   = bq % Q_LEN;
                uint kv_h = hq / uint(GQA);

                const size_t lse_stride = size_t(B_RT) * uint(HQ) * Q_LEN;
                const size_t q_flat     = (size_t(b) * uint(HQ) + hq) * Q_LEN + qi;
                const size_t q_off      = q_flat * uint(HDIM) + lane * uint(ELEMS);

                float qr[ELEMS];
                float orv[ELEMS];
                for (int e = 0; e < ELEMS; ++e) {
                    qr[e]  = float(q[q_off + uint(e)]);
                    orv[e] = 0.0f;
                }
                float m = -INFINITY;
                float l = 0.0f;

                // 1. 精确在线 Softmax 合并 Split-P 共享前缀分块
                for (uint sp = 0; sp < N_SPLITS; ++sp) {
                    const size_t sp_idx = size_t(sp) * lse_stride + q_flat;
                    float lse_sp = lse_p[sp_idx];
                    if (lse_sp == -INFINITY) continue;
                    float m_new = metal::max(m, lse_sp);
                    float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
                    float beta  = metal::exp(lse_sp - m_new);
                    l = l * alpha + beta;
                    const size_t o_off = sp_idx * uint(HDIM) + lane * uint(ELEMS);
                    for (int e = 0; e < ELEMS; ++e) {
                        orv[e] = orv[e] * alpha + beta * o_p[o_off + uint(e)];
                    }
                    m = m_new;
                }

                // 2. 延续在线 Softmax 合并私有后缀 KV
                const float scale = metal::rsqrt(float(HDIM));
                const int  sb    = suf_lens[b];
                const uint s_end = IS_DECODE ? S_CUR : (qi + 1u);
                const size_t kv_head_off = (size_t(b) * uint(HKV) + kv_h) * S_STRIDE * uint(HDIM);

                for (uint j = 0; j < s_end; ++j) {
                    if (IS_DECODE && int(j) >= sb && int(j) < S_MAX) continue;
                    size_t row_off = kv_head_off + size_t(j) * uint(HDIM) + lane * uint(ELEMS);
                    float dot = 0.0f;
                    for (int e = 0; e < ELEMS; ++e) {
                        dot += qr[e] * float(k_s[row_off + uint(e)]);
                    }
                    float score = simd_sum(dot) * scale;
                    float m_new = metal::max(m, score);
                    float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
                    float beta  = metal::exp(score - m_new);
                    l = l * alpha + beta;
                    for (int e = 0; e < ELEMS; ++e) {
                        orv[e] = orv[e] * alpha + beta * float(v_s[row_off + uint(e)]);
                    }
                    m = m_new;
                }

                float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                size_t out_off = (size_t(b) * Q_LEN + qi) * uint(HQ * HDIM) + size_t(hq) * uint(HDIM) + lane * uint(ELEMS);
                for (int e = 0; e < ELEMS; ++e) {
                    out[out_off + uint(e)] = T(orv[e] * inv_l);
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);
    }

    // ========================================================================
    // Safetensors 目录加载器（直接兼容 oMLX / MLX-VLM 混合精度量化模型如 Qwen4-35B-A3B-oQ8e-mtp）
    // ========================================================================
    bool load_safetensors_dir(const char*     dir_path,
                              int             max_ctx,
                              ModelConfig&    out_cfg,
                              VocabData&      out_vocab,
                              TensorShapeMap& out_weight_shapes) {
        namespace fs = std::filesystem;
        reset_all();

        fs::path dir(dir_path);
        fs::path cfg_path   = dir / "config.json";
        fs::path index_path = dir / "model.safetensors.index.json";
        if (!fs::exists(cfg_path)) {
            std::fprintf(stderr, "[llmoo/mlx] Missing config.json in '%s'\n", dir_path);
            return false;
        }

        JsonValue root;
        try {
            root = JsonValue::parse_file(cfg_path.string());
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo/mlx] Failed to parse config.json: %s\n", ex.what());
            return false;
        }

        const JsonValue& tc = root.contains("text_config") ? root["text_config"] : root;
        cfg_ = ModelConfig{};
        cfg_.arch = root["model_type"].as_string();
        if (cfg_.arch.empty()) cfg_.arch = tc["model_type"].as_string();
        if (cfg_.arch == "qwen4_moe_text") cfg_.arch = "qwen4_moe";

        const int n_embd = static_cast<int>(
            tc.contains("hidden_size") ? tc["hidden_size"].as_int(2048)
                                       : (tc.contains("d_model") ? tc["d_model"].as_int(2048) : 2048));
        const int n_head = static_cast<int>(
            tc.contains("num_attention_heads") ? tc["num_attention_heads"].as_int(16)
                                               : (tc.contains("encoder_attention_heads") ? tc["encoder_attention_heads"].as_int(16)
                                                                                         : (tc.contains("num_heads") ? tc["num_heads"].as_int(16) : 16)));
        const int n_layer = static_cast<int>(
            tc.contains("num_hidden_layers") ? tc["num_hidden_layers"].as_int(40)
                                             : (tc.contains("encoder_layers") ? tc["encoder_layers"].as_int(40)
                                                                              : (tc.contains("depth") ? tc["depth"].as_int(40) : 40)));
        cfg_.set("n_embd", n_embd);
        cfg_.set("n_layer", n_layer);
        cfg_.set("n_head", n_head);
        cfg_.set("n_head_kv", static_cast<int>(tc["num_key_value_heads"].as_int(2)));
        cfg_.set("head_dim", static_cast<int>(tc["head_dim"].as_int(n_embd / std::max(1, n_head))));
        cfg_.set("n_vocab", static_cast<int>(tc["vocab_size"].as_int(248320)));
        cfg_.set("rms_eps", static_cast<float>(tc["rms_norm_eps"].as_double(1e-6)));
        cfg_.set("n_ctx", pad_up(std::max(32, max_ctx), 32));

        // Enriched standard HuggingFace keys (dense FFN, SWA/Gemma, softcap, DeepSeek MLA, Whisper, DiT)
        if (tc.contains("intermediate_size")) {
            cfg_.set("n_ff", static_cast<int>(tc["intermediate_size"].as_int()));
        } else if (tc.contains("encoder_ffn_dim")) {
            cfg_.set("n_ff", static_cast<int>(tc["encoder_ffn_dim"].as_int()));
        }
        if (tc.contains("sliding_window") && tc["sliding_window"].is_number()) {
            cfg_.set("sliding_window", static_cast<int>(tc["sliding_window"].as_int()));
        }
        if (tc.contains("rope_local_base_freq") && tc["rope_local_base_freq"].is_number()) {
            const float local_base = static_cast<float>(tc["rope_local_base_freq"].as_double());
            cfg_.set("rope_local_base_freq", local_base);
            cfg_.set("swa_rope_base", local_base);
        }
        if (tc.contains("attn_logit_softcapping") && tc["attn_logit_softcapping"].is_number()) {
            cfg_.set("attn_logit_softcapping", static_cast<float>(tc["attn_logit_softcapping"].as_double()));
        }
        if (tc.contains("final_logit_softcapping") && tc["final_logit_softcapping"].is_number()) {
            cfg_.set("final_logit_softcapping", static_cast<float>(tc["final_logit_softcapping"].as_double()));
        }
        if (tc.contains("q_lora_rank") && tc["q_lora_rank"].is_number()) {
            const int v = static_cast<int>(tc["q_lora_rank"].as_int());
            cfg_.set("q_lora_rank", v);
            cfg_.set("attention.q_lora_rank", v);
        }
        if (tc.contains("kv_lora_rank") && tc["kv_lora_rank"].is_number()) {
            const int v = static_cast<int>(tc["kv_lora_rank"].as_int());
            cfg_.set("kv_lora_rank", v);
            cfg_.set("attention.kv_lora_rank", v);
        }
        if (tc.contains("qk_nope_head_dim") && tc["qk_nope_head_dim"].is_number()) {
            const int v = static_cast<int>(tc["qk_nope_head_dim"].as_int());
            cfg_.set("qk_nope_head_dim", v);
            cfg_.set("attention.key_length_mla", v);
        }
        if (tc.contains("qk_rope_head_dim") && tc["qk_rope_head_dim"].is_number()) {
            const int v = static_cast<int>(tc["qk_rope_head_dim"].as_int());
            cfg_.set("qk_rope_head_dim", v);
            cfg_.set("rope.dimension_count", v);
        }
        if (tc.contains("v_head_dim") && tc["v_head_dim"].is_number()) {
            cfg_.set("v_head_dim", static_cast<int>(tc["v_head_dim"].as_int()));
        }
        if (tc.contains("num_mel_bins") && tc["num_mel_bins"].is_number()) {
            cfg_.set("n_mels", static_cast<int>(tc["num_mel_bins"].as_int()));
        } else if (tc.contains("n_mels") && tc["n_mels"].is_number()) {
            cfg_.set("n_mels", static_cast<int>(tc["n_mels"].as_int()));
        }
        if (tc.contains("input_dim") && tc["input_dim"].is_number()) {
            cfg_.set("input_dim", static_cast<int>(tc["input_dim"].as_int()));
        }
        if (tc.contains("patch_dim") && tc["patch_dim"].is_number()) {
            cfg_.set("patch_dim", static_cast<int>(tc["patch_dim"].as_int()));
        }
        if (tc.contains("patch_size") && tc["patch_size"].is_number()) {
            cfg_.set("patch_size", static_cast<int>(tc["patch_size"].as_int()));
        }
        if (tc.contains("in_channels") && tc["in_channels"].is_number()) {
            cfg_.set("in_channels", static_cast<int>(tc["in_channels"].as_int()));
        }
        if (tc.contains("n_routed_experts") && tc["n_routed_experts"].is_number()) {
            cfg_.set("n_experts", static_cast<int>(tc["n_routed_experts"].as_int()));
        } else if (tc.contains("num_experts") && tc["num_experts"].is_number()) {
            cfg_.set("n_experts", static_cast<int>(tc["num_experts"].as_int()));
        }
        if (tc.contains("num_experts_per_tok") && tc["num_experts_per_tok"].is_number()) {
            cfg_.set("n_experts_used", static_cast<int>(tc["num_experts_per_tok"].as_int()));
        }

        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            const float rb = static_cast<float>(rp["rope_theta"].as_double(10000000.0));
            cfg_.set("rope_base", rb);
            cfg_.set("global_rope_base", rb);
            cfg_.set("partial_rotary_factor", static_cast<float>(rp["partial_rotary_factor"].as_double(0.25)));
        } else {
            const float rb = static_cast<float>(tc["rope_theta"].as_double(10000000.0));
            cfg_.set("rope_base", rb);
            cfg_.set("global_rope_base", rb);
            cfg_.set("partial_rotary_factor", static_cast<float>(tc["partial_rotary_factor"].as_double(0.25)));
        }

        const int bos_id = static_cast<int>(tc["bos_token_id"].as_int(248044));
        const int eos_id = static_cast<int>(tc["eos_token_id"].as_int(248044));
        cfg_.set("bos_id", bos_id);
        cfg_.set("eos_id", eos_id);
        std::vector<int> eos_ids;
        if (root.contains("eos_token_id")) {
            if (root["eos_token_id"].is_array()) {
                for (const auto& v : root["eos_token_id"].as_array()) {
                    eos_ids.push_back(static_cast<int>(v.as_int()));
                }
            } else if (root["eos_token_id"].is_number()) {
                eos_ids.push_back(static_cast<int>(root["eos_token_id"].as_int()));
            }
        }
        if (eos_ids.empty()) eos_ids.push_back(eos_id);
        cfg_.set("eos_ids", eos_ids);

        cfg_.set("full_attention_interval", static_cast<int>(tc["full_attention_interval"].as_int(4)));
        if (tc["layer_types"].is_array()) {
            std::vector<std::string> ltypes;
            for (const auto& lt : tc["layer_types"].as_array()) {
                ltypes.push_back(lt.as_string());
            }
            cfg_.set("layer_types", ltypes);
        }
        cfg_.set("linear_conv_kernel_dim", static_cast<int>(tc["linear_conv_kernel_dim"].as_int(4)));
        cfg_.set("linear_num_key_heads", static_cast<int>(tc["linear_num_key_heads"].as_int(16)));
        cfg_.set("linear_key_head_dim", static_cast<int>(tc["linear_key_head_dim"].as_int(128)));
        cfg_.set("linear_num_value_heads", static_cast<int>(tc["linear_num_value_heads"].as_int(32)));
        cfg_.set("linear_value_head_dim", static_cast<int>(tc["linear_value_head_dim"].as_int(128)));

        cfg_.set("indexer_budget", static_cast<int>(tc["indexer_budget"].as_int(2048)));
        cfg_.set("indexer_compress_ratio", static_cast<int>(tc["indexer_compress_ratio"].as_int(4)));
        cfg_.set("indexer_head_dim", static_cast<int>(tc["indexer_head_dim"].as_int(128)));
        cfg_.set("indexer_n_heads", static_cast<int>(tc["indexer_n_heads"].as_int(4)));
        cfg_.set("indexer_kv_heads", static_cast<int>(tc["indexer_kv_heads"].as_int(1)));

        cfg_.set("hc_count", static_cast<int>(tc["hc_count"].as_int(4)));
        cfg_.set("hc_lowrank", static_cast<int>(tc["hc_lowrank"].as_int(256)));

        cfg_.set("num_experts", static_cast<int>(tc["num_experts"].as_int(256)));
        cfg_.set("num_experts_per_tok", static_cast<int>(tc["num_experts_per_tok"].as_int(8)));
        cfg_.set("moe_intermediate_size", static_cast<int>(tc["moe_intermediate_size"].as_int(512)));
        cfg_.set("shared_expert_intermediate_size", static_cast<int>(tc["shared_expert_intermediate_size"].as_int(512)));
        cfg_.set("norm_topk_prob", tc.contains("norm_topk_prob") ? tc["norm_topk_prob"].as_bool(true) : true);
        cfg_.set("tie_word_embeddings", tc.contains("tie_word_embeddings") ? tc["tie_word_embeddings"].as_bool(false) : false);
        cfg_.set("attn_output_gate", tc.contains("attn_output_gate") ? tc["attn_output_gate"].as_bool(true) : false);
        cfg_.set("output_gate_type", tc.contains("output_gate_type") ? tc["output_gate_type"].as_string() : std::string("sigmoid"));

        if (tc["ple_layer_ids"].is_array()) {
            std::vector<int> ple_ids;
            for (const auto& lid : tc["ple_layer_ids"].as_array()) {
                ple_ids.push_back(static_cast<int>(lid.as_int()));
            }
            cfg_.set("ple_layer_ids", ple_ids);
        }
        cfg_.set("ple_embed_dim", static_cast<int>(tc["ple_embed_dim"].as_int(n_embd)));
        cfg_.set("ple_conv_kernel_size", static_cast<int>(tc["ple_conv_kernel_size"].as_int(4)));
        cfg_.set("ngram_size", static_cast<int>(tc["ngram_size"].as_int(3)));
        cfg_.set("heads_per_ngram", static_cast<int>(tc["heads_per_ngram"].as_int(8)));
        cfg_.set("ngram_vocab_size_base", static_cast<int>(tc["ngram_vocab_size_base"].as_int(10000000)));
        cfg_.set("make_ngram_vocab_size_divisible_by", static_cast<int>(tc["make_ngram_vocab_size_divisible_by"].as_int(512)));
        cfg_.set("split_ngram_parts", static_cast<int>(tc["split_ngram_parts"].as_int(128)));
        cfg_.set("ple_seed", static_cast<int>(tc["seed"].as_int(1234)));

        out_cfg   = cfg_;
        out_vocab = VocabData{};
        out_vocab.bos_id = bos_id;
        out_vocab.eos_id = eos_id;

        const JsonValue& quant_cfg = root.contains("quantization")
                                         ? root["quantization"]
                                         : root["quantization_config"];
        const int         def_bits = static_cast<int>(quant_cfg["bits"].as_int(8));
        const int         def_gs   = static_cast<int>(quant_cfg["group_size"].as_int(64));
        const std::string def_mode = quant_cfg["mode"].is_string() ? quant_cfg["mode"].as_string() : "affine";

        // 收集 weight_map：支持 sharded index 与单文件 model.safetensors
        std::unordered_map<std::string, std::string> weight_map;
        std::vector<std::string> shard_order;
        std::unordered_set<std::string> seen_shards;

        if (fs::exists(index_path)) {
            JsonValue idx_json = JsonValue::parse_file(index_path.string());
            const auto& wm = idx_json["weight_map"].as_object();
            for (const auto& [k, v] : wm) {
                std::string sf = v.as_string();
                weight_map.emplace(k, sf);
            }
        } else if (fs::exists(dir / "model.safetensors")) {
            shard_order.push_back("model.safetensors");
        } else {
            std::fprintf(stderr, "[llmoo/mlx] No safetensors files found in '%s'\n", dir_path);
            return false;
        }

        // 初始化 PLE N-gram 查表引擎（默认开启 SSD/PageCache 按需 pread，节省 21.5 GiB GPU 显存）
        bool ple_ssd_offload = true;
        if (const char* env = std::getenv("LLMOO_PLE_SSD_OFFLOAD")) {
            ple_ssd_offload = (std::strcmp(env, "0") != 0);
        }
        const auto ple_layer_ids = cfg_.get_int_vec("ple_layer_ids");
        for (size_t pi = 0; pi < ple_layer_ids.size(); ++pi) {
            const int lidx = ple_layer_ids[pi] - 1;
            const std::string ple_prefix = "language_model.model.layers." + std::to_string(lidx) + ".ple";
            mlx_detail::Qwen4PleTable tbl;
            if (!tbl.init(dir_path, cfg_, ple_prefix, static_cast<int>(pi), weight_map, quant_cfg, ple_ssd_offload)) {
                std::fprintf(stderr, "[llmoo/mlx] Failed to initialize PLE N-gram table for layer %d\n", lidx);
                return false;
            }
            ple_prefix_to_table_[ple_prefix] = ple_tables_.size();
            ple_tables_.push_back(std::move(tbl));
        }

        // 过滤仅包含语言模型主干（以及启用 MTP 时的 mtp.* 草案头）权重的 shard，兼容 language_model.* 与 model.*
        const bool load_mtp = mtp_requested_;
        auto is_backbone_key = [load_mtp](const std::string& k) -> bool {
            if (load_mtp && starts_with(k, "mtp.")) return true;
            if (starts_with(k, "mtp.")) return false;
            if (starts_with(k, "vision_tower.") || starts_with(k, "visual.") ||
                starts_with(k, "multi_modal_projector.") || starts_with(k, "audio_tower.")) {
                return false;
            }
            if (k.find(".ngram_embedding.shards.") != std::string::npos) return false;
            return true;
        };

        if (!weight_map.empty()) {
            for (const auto& [k, sf] : weight_map) {
                if (is_backbone_key(k) && seen_shards.insert(sf).second) {
                    shard_order.push_back(sf);
                }
            }
            std::sort(shard_order.begin(), shard_order.end());
        }

        std::printf("[llmoo/mlx] Loading %s from %zu/%zu safetensors shards (PLE SSD offload=%s, MTP=%s)...\n",
                    cfg_.arch.c_str(), shard_order.size(),
                    std::max(shard_order.size(), seen_shards.size()),
                    ple_ssd_offload ? "ON" : "OFF",
                    load_mtp ? "ON" : "OFF");

        out_weight_shapes.clear();
        for (const auto& shard_file : shard_order) {
            std::string full_path = (dir / shard_file).string();
            mx::SafetensorsLoad loaded;
            try {
                loaded = mx::load_safetensors(full_path);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[llmoo/mlx] mx::load_safetensors failed on %s: %s\n",
                             full_path.c_str(), ex.what());
                return false;
            }

            auto& tensors = loaded.first;
            std::vector<mx::array> shard_eval;

            for (const auto& [tname, arr] : tensors) {
                if (!is_backbone_key(tname)) continue;
                if (ends_with(tname, ".scales") || ends_with(tname, ".biases")) continue;

                std::string base = strip_weight_suffix(tname);
                auto sit = tensors.find(base + ".scales");
                auto bit = tensors.find(base + ".biases");
                if (sit != tensors.end() && bit != tensors.end()) {
                    int bits = def_bits;
                    int gs   = def_gs;
                    std::string mode = def_mode;
                    if (quant_cfg.contains(base) && quant_cfg[base].is_object()) {
                        const auto& tq = quant_cfg[base];
                        bits = static_cast<int>(tq["bits"].as_int(bits));
                        gs   = static_cast<int>(tq["group_size"].as_int(gs));
                        if (tq["mode"].is_string()) mode = tq["mode"].as_string();
                    }
                    const int nd = arr.ndim();
                    const int out_f = static_cast<int>(arr.shape(nd - 2));
                    const int in_f  = static_cast<int>(sit->second.shape(nd - 1)) * gs;

                    mx::array qw_w = arr;
                    mx::array qw_s = sit->second;
                    mx::array qw_b = bit->second;
                    // Qwen3.5 attn_output_gate: q_proj stores [n_head, 2, head_dim] interleaved per head;
                    // de-interleave axis 0 -> [2, n_head, head_dim] so slice(0, q_dim)=q, slice(q_dim, q_dim)=gate.
                    if (nd == 2 && cfg_.get_bool("attn_output_gate", false) &&
                        ends_with(tname, "self_attn.q_proj.weight")) {
                        const int nh = cfg_.get_int("n_head", 0);
                        const int hd = cfg_.get_int("head_dim", 0);
                        if (nh > 0 && hd > 0 && out_f == 2 * nh * hd) {
                            auto deinterleave = [&](const mx::array& m) {
                                int cols = m.shape(1);
                                return mx::reshape(
                                    mx::transpose(mx::reshape(m, {nh, 2, hd, cols}), {1, 0, 2, 3}),
                                    {out_f, cols});
                            };
                            qw_w = deinterleave(qw_w);
                            qw_s = deinterleave(qw_s);
                            qw_b = deinterleave(qw_b);
                        }
                    }

                    QuantWeight qw{
                        std::move(qw_w),
                        std::move(qw_s),
                        std::move(qw_b),
                        gs,
                        bits,
                        out_f,
                        in_f,
                        mode
                    };
                    shard_eval.push_back(qw.w);
                    shard_eval.push_back(qw.scales);
                    shard_eval.push_back(qw.biases);
                    const DType qdt = (qw.bits <= 4) ? DType::Q4_0 : (qw.bits <= 6 ? DType::Q6_K : DType::Q8_0);
                    const size_t qbytes = qw.w.nbytes() + qw.scales.nbytes() + qw.biases.nbytes();
                    std::vector<int64_t> qdims = (nd == 3)
                        ? std::vector<int64_t>{in_f, out_f, static_cast<int64_t>(arr.shape(0))}
                        : std::vector<int64_t>{in_f, out_f};
                    out_weight_shapes[tname] = TensorShape{std::move(qdims), qdt, qbytes};
                    qweights_.emplace(tname, std::move(qw));
                } else {
                    dense_weights_.emplace(tname, arr);
                    shard_eval.push_back(arr);
                    const DType ddt = (arr.dtype() == mx::bfloat16) ? DType::BF16
                                    : (arr.dtype() == mx::float16 ? DType::F16 : DType::F32);
                    if (arr.ndim() == 2) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(1), arr.shape(0)}, ddt, arr.nbytes()};
                    } else if (arr.ndim() == 1) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(0)}, ddt, arr.nbytes()};
                    } else if (arr.ndim() == 3) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(2), arr.shape(1), arr.shape(0)}, ddt, arr.nbytes()};
                    }
                }
            }
            if (!shard_eval.empty()) mx::eval(shard_eval);
        }

        // 自动检测零中心 RMSNorm 权重（原生 HF Qwen3.5/Gemma 权重均值靠近 0 需 +1；mlx-community 已在 sanitize 中预加 1）
        if (const mx::array* ln0 = try_lookup_dense_raw("language_model.model.layers.0.input_layernorm.weight")) {
            mx::array m = mx::mean(mx::astype(*ln0, mx::float32));
            mx::eval(m);
            cfg_.set("rms_norm_add_one", m.item<float>() < 0.5f);
        } else if (const mx::array* ln0_m = try_lookup_dense_raw("model.layers.0.input_layernorm.weight")) {
            mx::array m = mx::mean(mx::astype(*ln0_m, mx::float32));
            mx::eval(m);
            cfg_.set("rms_norm_add_one", m.item<float>() < 0.5f);
        }
        out_cfg = cfg_;

        is_quantized_llm_ = !qweights_.empty();
        std::printf("[llmoo/mlx] Loaded %zu quantized + %zu dense backbone tensors.\n",
                    qweights_.size(), dense_weights_.size());
        return true;
    }

    const QuantWeight* lookup_quant(const std::string& name) const {
        auto it = qweights_.find(name);
        if (it != qweights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = qweights_.find("token_embd.weight");
            if (emb != qweights_.end()) return &emb->second;
        }
        return nullptr;
    }

    const mx::array* try_lookup_dense(const std::string& name, const ExecCtx& c) const {
        if (c.param_override) {
            auto oit = c.param_override->find(name);
            if (oit != c.param_override->end()) return &oit->second;
        }
        return try_lookup_dense_raw(name);
    }

    const mx::array* try_lookup_dense_raw(const std::string& name) const {
        auto it = dense_weights_.find(name);
        if (it != dense_weights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = dense_weights_.find("token_embd.weight");
            if (emb != dense_weights_.end()) return &emb->second;
        }
        return nullptr;
    }

    const mx::array& lookup_dense(const std::string& name, const ExecCtx& c) const {
        return *try_lookup_dense(name, c);
    }

    LinearRef make_linear_ref(const std::string& weight_name, const std::string& bias_name = "") const {
        LinearRef ref;
        ref.qw = lookup_quant(weight_name);
        if (!ref.qw) ref.dw = try_lookup_dense_raw(weight_name);
        if (!bias_name.empty()) ref.bias = try_lookup_dense_raw(bias_name);
        return ref;
    }

    // 尝试将多个共享同一输入的投影融合为单次 quantized_matmul（支持整除倍混合 group_size 无损 repeat 对齐，融合后立刻释放原分片避免显存翻倍）
    FusedProj build_fused_proj(const std::vector<std::string>& weight_names,
                               std::vector<mx::array>&         /*to_eval*/) {
        FusedProj fp;
        fp.fallback.reserve(weight_names.size());
        bool can_fuse = (weight_names.size() >= 2);
        const QuantWeight* first = nullptr;
        int min_gs = 0;
        for (const auto& wn : weight_names) {
            LinearRef ref = make_linear_ref(wn);
            fp.fallback.push_back(ref);
            if (!ref.qw || ref.qw->w.ndim() != 2 || ref.qw->group_size <= 0) {
                can_fuse = false;
            } else if (!first) {
                first  = ref.qw;
                min_gs = ref.qw->group_size;
            } else if (ref.qw->bits != first->bits ||
                       ref.qw->mode != first->mode ||
                       ref.qw->in_features != first->in_features) {
                can_fuse = false;
            } else {
                min_gs = std::min(min_gs, ref.qw->group_size);
            }
        }
        if (can_fuse && first) {
            for (const auto& ref : fp.fallback) {
                if (ref.qw->group_size % min_gs != 0) {
                    can_fuse = false;
                    break;
                }
            }
        }
        if (can_fuse && first) {
            std::vector<mx::array> ws, ss, bs;
            int offset = 0;
            for (size_t i = 0; i < fp.fallback.size(); ++i) {
                const QuantWeight* q = fp.fallback[i].qw;
                ws.push_back(q->w);
                if (q->group_size == min_gs) {
                    ss.push_back(q->scales);
                    bs.push_back(q->biases);
                } else {
                    const int rep = q->group_size / min_gs;
                    ss.push_back(mx::repeat(q->scales, rep, -1));
                    bs.push_back(mx::repeat(q->biases, rep, -1));
                }
                offset += q->out_features;
                if (i + 1 < fp.fallback.size()) fp.split_indices.push_back(offset);
            }
            mx::array fw = mx::concatenate(ws, 0);
            mx::array fs = mx::concatenate(ss, 0);
            mx::array fb = mx::concatenate(bs, 0);
            mx::eval({fw, fs, fb});
            const int gs = min_gs;
            const int bits = first->bits;
            const int in_f = first->in_features;
            const std::string mode = first->mode;
            fp.fused_qw.emplace(QuantWeight{
                std::move(fw), std::move(fs), std::move(fb),
                gs, bits, offset, in_f, mode
            });
            fp.fallback.clear();
            fp.fused = true;
            for (const auto& wn : weight_names) {
                qweights_.erase(wn);
            }
        }
        return fp;
    }

    mx::array update_cache_append(CacheBank& bank, int layer_idx, mx::array src, int n_tokens, int n_past) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        if (src.dtype() != bank.dtype) src = mx::astype(src, bank.dtype);

        const int new_len = n_past + n_tokens;
        if (bank.sdpa_layout) {
            if (src.ndim() == 3) {
                src = mx::transpose(mx::reshape(src, {1, n_tokens, bank.n_head_kv, bank.head_dim}), {0, 2, 1, 3});
            }
            if (n_past == 0) {
                if (bank.spec.length > new_len) {
                    const int target_cap = std::min(bank.spec.length, std::max(pad_up(new_len, 256), 256));
                    bank.layers[l] = mx::zeros({1, bank.n_head_kv, target_cap, bank.head_dim}, bank.dtype);
                    bank.layer_capacity[l] = target_cap;
                    bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                                      {0, 0, 0, 0},
                                                      {1, bank.n_head_kv, new_len, bank.head_dim});
                    return mx::slice(bank.layers[l], {0, 0, 0, 0}, {1, bank.n_head_kv, new_len, bank.head_dim});
                }
                bank.layers[l]         = src;
                bank.layer_capacity[l] = new_len;
                return bank.layers[l];
            }
            if (new_len > bank.layer_capacity[l]) {
                const int target_cap = std::min(bank.spec.length, pad_up(new_len, 256));
                const int grow       = target_cap - bank.layer_capacity[l];
                if (grow > 0) {
                    mx::array pad = mx::zeros({1, bank.n_head_kv, grow, bank.head_dim}, bank.dtype);
                    bank.layers[l] = (bank.layer_capacity[l] > 0)
                                         ? mx::concatenate({bank.layers[l], pad}, 2)
                                         : pad;
                    bank.layer_capacity[l] = target_cap;
                }
            }
            bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                              {0, 0, n_past, 0},
                                              {1, bank.n_head_kv, new_len, bank.head_dim});
            return mx::slice(bank.layers[l], {0, 0, 0, 0}, {1, bank.n_head_kv, new_len, bank.head_dim});
        } else {
            if (src.ndim() == 4) {
                src = mx::reshape(mx::transpose(src, {0, 2, 1, 3}), {1, n_tokens, bank.spec.feature_dim});
            }
            if (n_past == 0) {
                if (bank.spec.length > new_len) {
                    const int target_cap = std::min(bank.spec.length, std::max(pad_up(new_len, 256), 256));
                    bank.layers[l] = mx::zeros({1, target_cap, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = target_cap;
                    bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                                      {0, 0, 0},
                                                      {1, new_len, bank.spec.feature_dim});
                    return mx::slice(bank.layers[l], {0, 0, 0}, {1, new_len, bank.spec.feature_dim});
                }
                bank.layers[l]         = src;
                bank.layer_capacity[l] = new_len;
                return bank.layers[l];
            }
            if (new_len > bank.layer_capacity[l]) {
                const int target_cap = std::min(bank.spec.length, pad_up(new_len, 256));
                const int grow       = target_cap - bank.layer_capacity[l];
                if (grow > 0) {
                    mx::array pad = mx::zeros({1, grow, bank.spec.feature_dim}, bank.dtype);
                    bank.layers[l] = (bank.layer_capacity[l] > 0)
                                         ? mx::concatenate({bank.layers[l], pad}, 1)
                                         : pad;
                    bank.layer_capacity[l] = target_cap;
                }
            }
            bank.layers[l] = mx::slice_update(bank.layers[l], src,
                                              {0, n_past, 0},
                                              {1, new_len, bank.spec.feature_dim});
            return mx::slice(bank.layers[l], {0, 0, 0}, {1, new_len, bank.spec.feature_dim});
        }
    }

    mx::array update_cache_ring(CacheBank& bank, int layer_idx, mx::array src, int n_tokens, int n_past) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        if (src.dtype() != bank.dtype) src = mx::astype(src, bank.dtype);
        if (src.ndim() == 4) {
            src = mx::reshape(mx::transpose(src, {0, 2, 1, 3}), {1, n_tokens, bank.spec.feature_dim});
        }
        const int rlen = std::max(1, bank.spec.length);
        // Handle arbitrary wrap-around cleanly across ring boundary
        int written = 0;
        while (written < n_tokens) {
            const int pos   = (n_past + written) % rlen;
            const int chunk = std::min(n_tokens - written, rlen - pos);
            mx::array sub = mx::slice(src, {0, written, 0}, {1, written + chunk, bank.spec.feature_dim});
            bank.layers[l] = mx::slice_update(bank.layers[l], sub, {0, pos, 0}, {1, pos + chunk, bank.spec.feature_dim});
            written += chunk;
        }
        return bank.layers[l];
    }

    mx::array update_cache_set(CacheBank& bank, int layer_idx, mx::array src, int n_tokens) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        mx::array src_c = (src.dtype() == bank.dtype) ? src : mx::astype(src, bank.dtype);
        const int copy_rows = std::min(n_tokens, bank.spec.length);
        const int src_start = std::max(0, n_tokens - copy_rows);
        mx::array sub = mx::slice(src_c, {0, src_start, 0}, {1, src_start + copy_rows, bank.spec.feature_dim});
        bank.layers[l] = mx::slice_update(bank.layers[l], sub, {0, 0, 0},
                                          {1, copy_rows, bank.spec.feature_dim});
        return src;
    }

    // ========================================================================
    // 编译扁平执行计划（预解析指针 + 融合 QKV/Gate+Up/GDN/MoE 权重）
    // ========================================================================
    void build_exec_plan(const CompiledIR& compiled) {
        clear_plans();
        plan_built_ = true;

        // Cache scalar config fields once for hot decode paths
        cached_n_vocab_   = cfg_.get_int("n_vocab", 0);
        cached_n_head_    = cfg_.get_int("n_head", 0);
        cached_n_head_kv_ = cfg_.get_int("n_head_kv", 0);
        cached_head_dim_  = resolve_head_dim();
        cached_rms_eps_   = cfg_.get_float("rms_eps", 1e-6f);
        cached_rope_base_ = cfg_.get_float("rope_base", 10000.0f);
        cached_hc_count_  = std::max(1, cfg_.get_int("hc_count", 1));
        cached_n_embd_    = cfg_.get_int("n_embd", 0);
        ensure_compiled_model_kernels();

        // Determine inference compute dtype without mutating dense_weights_ (preserves F32 for training/export)
        if (!qweights_.empty()) {
            size_t bf16_q = 0, f16_q = 0;
            for (const auto& [k, qw] : qweights_) {
                if (starts_with(k, "mtp.")) continue;
                if (qw.scales.dtype() == mx::bfloat16) ++bf16_q;
                else if (qw.scales.dtype() == mx::float16) ++f16_q;
            }
            if (bf16_q == 0 && f16_q == 0) {
                for (const auto& [_, qw] : qweights_) {
                    if (qw.scales.dtype() == mx::bfloat16) ++bf16_q;
                    else if (qw.scales.dtype() == mx::float16) ++f16_q;
                }
            }
            plan_compute_dtype_ = (bf16_q > 0 && bf16_q >= f16_q) ? mx::bfloat16 : mx::float16;
        } else {
            size_t f16_d = 0, bf16_d = 0, f32_d = 0;
            for (const auto& [_, arr] : dense_weights_) {
                if (arr.ndim() < 2) continue;
                if (arr.dtype() == mx::bfloat16) ++bf16_d;
                else if (arr.dtype() == mx::float16) ++f16_d;
                else if (arr.dtype() == mx::float32) ++f32_d;
            }
            if (f16_d + bf16_d > f32_d) {
                plan_compute_dtype_ = (bf16_d > f16_d) ? mx::bfloat16 : mx::float16;
            } else {
                plan_compute_dtype_ = mx::float32;
            }
        }

        const bool allow_fuse_projections =
            !(compiled.compute_schedule.enabled &&
              compiled.compute_schedule.fuse_projections.has_value() &&
              !*compiled.compute_schedule.fuse_projections);
        const bool allow_fuse_epilogues =
            !(compiled.compute_schedule.enabled &&
              compiled.compute_schedule.fuse_epilogues.has_value() &&
              !*compiled.compute_schedule.fuse_epilogues);

        auto get_slot_id = [&](const std::string& name) -> int {
            if (name.empty()) return -1;
            auto it = slot_ids_.find(name);
            if (it != slot_ids_.end()) return it->second;
            int id = static_cast<int>(slot_ids_.size());
            slot_ids_.emplace(name, id);
            return id;
        };

        tokens_slot_id_  = get_slot_id("tokens");
        logits_slot_id_  = get_slot_id("logits");
        part_sq_slot_id_ = get_slot_id("__llmoo_hc_part_sq");
        for (const auto& s : compiled.slice_live_slots) {
            slice_live_slot_ids_.push_back(get_slot_id(s));
        }

        const auto& ops = compiled.ir.ops;
        std::vector<mx::array> to_eval;
        plan_slice_step_idx_ = -1;
        eps_arr_ = mx::array({cached_rms_eps_}, {1}, mx::float32);
        to_eval.push_back(eps_arr_);

        // Plan-owned pre-cast / pre-shifted array helpers (deque guarantees stable pointers!)
        auto own_plan_array = [&](mx::array arr) -> const mx::array* {
            to_eval.push_back(arr);
            plan_owned_arrays_.push_back(std::move(arr));
            return &plan_owned_arrays_.back();
        };

        std::unordered_map<std::string, const mx::array*> plan_cast_cache;
        auto bind_plan_dense = [&](const std::string& name, bool align_dtype) -> const mx::array* {
            if (name.empty()) return nullptr;
            const mx::array* raw = try_lookup_dense_raw(name);
            if (!raw) return nullptr;
            if (!align_dtype || plan_compute_dtype_ == mx::float32 || raw->dtype() == plan_compute_dtype_) {
                return raw;
            }
            if (raw->dtype() == mx::float32 || raw->dtype() == mx::float16 || raw->dtype() == mx::bfloat16) {
                auto it = plan_cast_cache.find(name);
                if (it != plan_cast_cache.end()) return it->second;
                const mx::array* p = own_plan_array(mx::astype(*raw, plan_compute_dtype_));
                plan_cast_cache.emplace(name, p);
                return p;
            }
            return raw;
        };

        std::unordered_map<std::string, const mx::array*> plan_add_one_cache;
        auto bind_plan_rmsnorm_weight = [&](const std::string& name, bool add_one) -> const mx::array* {
            if (name.empty()) return nullptr;
            if (!add_one) return bind_plan_dense(name, true);
            auto it = plan_add_one_cache.find(name);
            if (it != plan_add_one_cache.end()) return it->second;
            const mx::array* raw = try_lookup_dense_raw(name);
            if (!raw) return nullptr;
            mx::array w1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(*raw, mx::float32));
            if (plan_compute_dtype_ != mx::float32) {
                w1 = mx::astype(w1, plan_compute_dtype_);
            }
            const mx::array* p = own_plan_array(std::move(w1));
            plan_add_one_cache.emplace(name, p);
            return p;
        };

        float plan_add_rmsnorm_eps = -1.0f;

        const int hdim     = cached_head_dim_;
        const int rope_dim = std::max(2, static_cast<int>(std::lround(static_cast<float>(hdim) * cfg_.get_float("partial_rotary_factor", 1.0f))));
        const int half_r   = rope_dim / 2;
        std::vector<float> inv_freq_host(static_cast<size_t>(half_r));
        for (int k = 0; k < half_r; ++k) {
            inv_freq_host[static_cast<size_t>(k)] =
                static_cast<float>(1.0 / std::pow(static_cast<double>(cfg_.get_float("rope_base", 1000000.0f)),
                                                  (2.0 * static_cast<double>(k)) / static_cast<double>(rope_dim)));
        }
        rope_inv_freq_ = mx::array(inv_freq_host.data(), {half_r}, mx::float32);
        to_eval.push_back(rope_inv_freq_);

        auto dequant_small_bf16 = [&](const std::string& key) -> std::optional<mx::array> {
            if (const QuantWeight* qw = lookup_quant(key)) {
                mx::array w = mx::dequantize(qw->w, qw->scales, qw->biases,
                                             qw->group_size, qw->bits, qw->mode);
                if (w.dtype() != mx::bfloat16) w = mx::astype(w, mx::bfloat16);
                mx::eval(w);
                qweights_.erase(key);
                return w;
            }
            if (const mx::array* dw = try_lookup_dense_raw(key)) {
                mx::array w = (dw->dtype() == mx::bfloat16) ? *dw : mx::astype(*dw, mx::bfloat16);
                to_eval.push_back(w);
                return w;
            }
            return std::nullopt;
        };

        auto make_hc_plan = [&](const std::string& p, bool has_inject) -> size_t {
            const int hc = std::max(1, cfg_.get_int("hc_count", 1));
            mx::array nw = *try_lookup_dense_raw(p + ".hc_norm.weight");
            mx::array nw1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                        {hc, cfg_.get_int("n_embd", 0)});
            to_eval.push_back(nw1);
            std::optional<mx::array> inj_bf16;
            LinearRef inj_ref{};
            if (has_inject) {
                inj_bf16 = dequant_small_bf16(p + ".block_inject_weight.weight");
                if (!inj_bf16.has_value()) {
                    inj_ref = make_linear_ref(p + ".block_inject_weight.weight");
                }
            }
            HcPreMixPlan hp{
                std::move(nw1),
                make_linear_ref(p + ".input_mix_weight_down.weight"),
                make_linear_ref(p + ".input_mix_weight_up.weight"),
                std::move(inj_bf16),
                inj_ref
            };
            size_t idx = hc_plans_.size();
            hc_plans_.push_back(std::move(hp));
            return idx;
        };

        // Pre-index FusedElemChain & FusedMoeRouterTopK spans from compiled.exec_plan so LLM execution fuses them lazily too
        std::unordered_map<size_t, size_t> elem_chain_end;
        std::unordered_map<size_t, size_t> router_topk_end;
        for (const auto& es : compiled.exec_plan) {
            if (es.kind == FusedStepKind::FusedElemChain && es.op_end - es.op_begin >= 2) {
                elem_chain_end[static_cast<size_t>(es.op_begin)] = static_cast<size_t>(es.op_end);
            } else if (es.kind == FusedStepKind::FusedMoeRouterTopK && es.op_end - es.op_begin >= 2) {
                router_topk_end[static_cast<size_t>(es.op_begin)] = static_cast<size_t>(es.op_end);
            }
        }

        for (size_t i = 0; i < ops.size(); ) {
            if (compiled.prefill_last_token_slice_op >= 0 &&
                static_cast<int>(i) == compiled.prefill_last_token_slice_op) {
                plan_slice_step_idx_ = static_cast<int>(plan_.size());
            }

            if (auto rtit = router_topk_end.find(i); rtit != router_topk_end.end()) {
                const size_t end_i = rtit->second;
                const OpNode& topk_nd = ops[end_i - 1];
                const std::string idx_name = !topk_nd.out2.empty()
                                                 ? topk_nd.out2
                                                 : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
                FusedRouterTopKPlan rp;
                rp.op_begin   = static_cast<int>(i);
                rp.op_end     = static_cast<int>(end_i);
                rp.in_slot    = get_slot_id(ops[i].in0);
                rp.probs_slot = get_slot_id(topk_nd.out);
                rp.idx_slot   = get_slot_id(idx_name);
                rp.weights.reserve(end_i - i - 1);
                for (size_t k = i; k + 1 < end_i; ++k) {
                    rp.weights.push_back(ops[k].weight.empty() ? nullptr : try_lookup_dense_raw(ops[k].weight));
                }
                CompiledStep st;
                st.kind        = StepKind::FusedMoeRouterTopK;
                st.orig_op_idx = i;
                st.fused_idx   = router_topk_plans_.size();
                router_topk_plans_.push_back(std::move(rp));
                plan_.push_back(st);
                i = end_i;
                continue;
            }

            if (auto ecit = elem_chain_end.find(i); ecit != elem_chain_end.end()) {
                const size_t end_i = ecit->second;
                FusedElemChainPlan cp;
                cp.op_begin = static_cast<int>(i);
                cp.op_end   = static_cast<int>(end_i);
                cp.in_slot  = get_slot_id(ops[i].in0);
                cp.out_slot = get_slot_id(ops[end_i - 1].out);
                cp.weights.reserve(end_i - i);
                for (size_t k = i; k < end_i; ++k) {
                    cp.weights.push_back(ops[k].weight.empty() ? nullptr : try_lookup_dense_raw(ops[k].weight));
                }
                CompiledStep st;
                st.kind        = StepKind::FusedElemChain;
                st.orig_op_idx = i;
                st.fused_idx   = elem_chain_plans_.size();
                elem_chain_plans_.push_back(std::move(cp));
                plan_.push_back(st);
                i = end_i;
                continue;
            }

            // 1. 尝试融合共享输入的连续量化或密集 Linear（如 Q/K/V 与 Gate/Up）
            if (allow_fuse_projections && ops[i].op == OpType::LINEAR) {
                if (const QuantWeight* first_qw = lookup_quant(ops[i].weight)) {
                    size_t j = i + 1;
                    const std::string& shared_in = ops[i].in0;
                    const mx::array* first_b = bind_plan_dense(ops[i].bias, true);
                    bool all_bias  = (first_b != nullptr);
                    bool none_bias = ops[i].bias.empty();

                    while (j < ops.size() &&
                           ops[j].op == OpType::LINEAR &&
                           ops[j].in0 == shared_in &&
                           ops[j].out != shared_in &&
                           ops[j - 1].out != shared_in &&
                           static_cast<int>(j) != compiled.prefill_last_token_slice_op) {
                        const QuantWeight* qj = lookup_quant(ops[j].weight);
                        if (!qj || qj->bits != first_qw->bits || qj->group_size != first_qw->group_size ||
                            qj->mode != first_qw->mode || qj->in_features != first_qw->in_features ||
                            qj->scales.dtype() != first_qw->scales.dtype()) {
                            break;
                        }
                        const bool has_b = (bind_plan_dense(ops[j].bias, true) != nullptr);
                        if ((all_bias && !has_b) || (none_bias && has_b)) break;
                        ++j;
                    }

                    if (j - i >= 2) {
                        std::vector<mx::array> ws, ss, bs, biases;
                        std::vector<int> out_ids;
                        mx::Shape split_indices;
                        int offset     = 0;
                        bool all_equal = true;
                        for (size_t k = i; k < j; ++k) {
                            const QuantWeight* qk = lookup_quant(ops[k].weight);
                            if (qk->out_features != first_qw->out_features) all_equal = false;
                            ws.push_back(qk->w);
                            ss.push_back(qk->scales);
                            bs.push_back(qk->biases);
                            if (all_bias) biases.push_back(*bind_plan_dense(ops[k].bias, true));
                            out_ids.push_back(get_slot_id(ops[k].out));
                            offset += qk->out_features;
                            if (k + 1 < j) split_indices.push_back(offset);
                        }

                        mx::array fw = mx::concatenate(ws, 0);
                        mx::array fs = mx::concatenate(ss, 0);
                        mx::array fb = mx::concatenate(bs, 0);
                        to_eval.push_back(fw);
                        to_eval.push_back(fs);
                        to_eval.push_back(fb);

                        std::optional<mx::array> opt_bias;
                        if (all_bias) {
                            mx::array fbias = mx::concatenate(biases, 0);
                            to_eval.push_back(fbias);
                            opt_bias = std::move(fbias);
                        }

                        size_t fidx = fused_linears_.size();
                        fused_linears_.push_back(FusedLinear{
                            get_slot_id(shared_in),
                            std::move(out_ids),
                            std::move(split_indices),
                            all_equal ? static_cast<int>(j - i) : 0,
                            QuantWeight{std::move(fw), std::move(fs), std::move(fb),
                                        first_qw->group_size, first_qw->bits, offset, first_qw->in_features, first_qw->mode},
                            std::move(opt_bias)
                        });

                        CompiledStep st;
                        st.kind        = StepKind::FusedLinear;
                        st.orig_op_idx = i;
                        st.fused_idx   = fidx;
                        plan_.push_back(st);
                        i = j;
                        continue;
                    }
                } else if (const mx::array* first_dw = bind_plan_dense(ops[i].weight, true);
                           first_dw && first_dw->ndim() == 2) {
                    size_t j = i + 1;
                    const std::string& shared_in = ops[i].in0;
                    const mx::array* first_b = bind_plan_dense(ops[i].bias, true);
                    bool all_bias  = (first_b != nullptr);
                    bool none_bias = ops[i].bias.empty();

                    while (j < ops.size() &&
                           ops[j].op == OpType::LINEAR &&
                           ops[j].in0 == shared_in &&
                           ops[j].out != shared_in &&
                           ops[j - 1].out != shared_in &&
                           static_cast<int>(j) != compiled.prefill_last_token_slice_op &&
                           lookup_quant(ops[j].weight) == nullptr) {
                        const mx::array* dj = bind_plan_dense(ops[j].weight, true);
                        if (!dj || dj->ndim() != 2 || dj->dtype() != first_dw->dtype() ||
                            dj->shape(1) != first_dw->shape(1)) {
                            break;
                        }
                        const bool has_b = (bind_plan_dense(ops[j].bias, true) != nullptr);
                        if ((all_bias && !has_b) || (none_bias && has_b)) break;
                        ++j;
                    }

                    if (j - i >= 2) {
                        std::vector<mx::array> ws, biases;
                        std::vector<int> out_ids;
                        mx::Shape split_indices;
                        int offset     = 0;
                        bool all_equal = true;
                        for (size_t k = i; k < j; ++k) {
                            const mx::array* dk = bind_plan_dense(ops[k].weight, true);
                            if (dk->shape(0) != first_dw->shape(0)) all_equal = false;
                            ws.push_back(*dk);
                            if (all_bias) biases.push_back(*bind_plan_dense(ops[k].bias, true));
                            out_ids.push_back(get_slot_id(ops[k].out));
                            offset += dk->shape(0);
                            if (k + 1 < j) split_indices.push_back(offset);
                        }

                        mx::array fw = mx::concatenate(ws, 0);
                        to_eval.push_back(fw);

                        std::optional<mx::array> opt_bias;
                        if (all_bias) {
                            mx::array fbias = mx::concatenate(biases, 0);
                            to_eval.push_back(fbias);
                            opt_bias = std::move(fbias);
                        }

                        size_t fidx = fused_dense_linears_.size();
                        fused_dense_linears_.push_back(FusedDenseLinear{
                            get_slot_id(shared_in),
                            std::move(out_ids),
                            std::move(split_indices),
                            all_equal ? static_cast<int>(j - i) : 0,
                            std::move(fw),
                            std::move(opt_bias)
                        });

                        CompiledStep st;
                        st.kind        = StepKind::FusedDenseLinear;
                        st.orig_op_idx = i;
                        st.fused_idx   = fidx;
                        plan_.push_back(st);
                        i = j;
                        continue;
                    }
                }
            }

            // 2. 尝试融合 RESIDUAL_ADD(x, src) -> x + RMS_NORM(x, w) -> xb（量化与密集模型通用，支持 add_one_weight 预计算 1+w）
            if (allow_fuse_epilogues &&
                ops[i].op == OpType::RESIDUAL_ADD &&
                i + 1 < ops.size() &&
                ops[i + 1].op == OpType::RMS_NORM &&
                ops[i + 1].attr.head_dim == 0 &&
                !ops[i + 1].weight.empty() &&
                ops[i + 1].in0 == ops[i].out &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op) {
                const float norm_eps = (i + 1 < compiled.op_shapes.size() && compiled.op_shapes[i + 1].eps > 0.0f)
                                           ? compiled.op_shapes[i + 1].eps
                                           : ((ops[i + 1].attr.eps > 0.0f) ? ops[i + 1].attr.eps : cached_rms_eps_);
                if (plan_add_rmsnorm_eps < 0.0f) {
                    plan_add_rmsnorm_eps = norm_eps;
                    ensure_compiled_add_rmsnorm(norm_eps);
                }
                if (std::fabs(norm_eps - plan_add_rmsnorm_eps) <= 1e-12f) {
                    if (const mx::array* nw = bind_plan_rmsnorm_weight(ops[i + 1].weight, ops[i + 1].attr.add_one_weight)) {
                        CompiledStep st;
                        st.kind        = StepKind::FusedResidualRmsNorm;
                        st.orig_op_idx = i;
                        st.in0         = get_slot_id(ops[i].in0);
                        st.in1         = get_slot_id(ops[i].in1);
                        st.out         = get_slot_id(ops[i].out);
                        st.out2        = get_slot_id(ops[i + 1].out);
                        st.dw          = nw;
                        plan_.push_back(st);
                        i += 2;
                        continue;
                    }
                }
            }

            // 2b. 融合 HC_INJECT(hyper, branch, inj_w) -> hyper + HC_PRE_MIX(hyper) -> (mixed, next_inj_w)
            if (ops[i].op == OpType::HC_INJECT &&
                i + 1 < ops.size() &&
                ops[i + 1].op == OpType::HC_PRE_MIX &&
                ops[i + 1].in0 == ops[i].out &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op &&
                cfg_.get_int("n_embd", 0) >= 256 && (cfg_.get_int("n_embd", 0) % 256 == 0)) {
                const OpNode& inj_node = ops[i];
                const OpNode& pre_node = ops[i + 1];
                CompiledStep st;
                st.kind        = StepKind::FusedHcInjectPreMix;
                st.orig_op_idx = i;
                st.op          = OpType::HC_PRE_MIX;
                st.in0         = get_slot_id(inj_node.in0);
                st.in1         = get_slot_id(inj_node.in1);
                st.in2         = get_slot_id(inj_node.in2);
                st.out3        = get_slot_id(inj_node.out);
                st.out         = get_slot_id(pre_node.out);
                st.out2        = get_slot_id(pre_node.out2);
                st.fused_idx   = make_hc_plan(pre_node.weight, st.out2 >= 0);
                plan_.push_back(st);
                i += 2;
                continue;
            }

            // 3. 单算子与 Qwen4 复合模块计划预绑定
            const OpNode& node = ops[i];
            CompiledStep st;
            st.kind        = StepKind::Op;
            st.orig_op_idx = i;
            st.op          = node.op;
            st.layer_idx   = node.layer_idx;
            st.in0         = get_slot_id(node.in0);
            st.in1         = get_slot_id(node.in1);
            st.in2         = get_slot_id(node.in2);
            st.out         = get_slot_id(node.out);
            st.out2        = get_slot_id(node.out2);
            if (node.op == OpType::SLICE_QKV && node.extra_outs.size() >= 2) {
                st.out2 = get_slot_id(node.extra_outs[0]);
                st.out3 = get_slot_id(node.extra_outs[1]);
            } else if (node.op == OpType::TOPK && st.out2 < 0 && !node.extra_outs.empty()) {
                st.out2 = get_slot_id(node.extra_outs[0]);
            }

            if (node.op == OpType::HC_PRE_MIX) {
                st.fused_idx = make_hc_plan(node.weight, st.out2 >= 0);
            } else if (node.op == OpType::PLE_LAYER) {
                const std::string& p = node.weight;
                const int hc = std::max(1, cfg_.get_int("hc_count", 1));
                auto make_grp_w1 = [&](const std::string& key) {
                    mx::array nw = *try_lookup_dense_raw(key);
                    mx::array w1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                               {hc, cfg_.get_int("n_embd", 0)});
                    to_eval.push_back(w1);
                    return w1;
                };
                mx::array cw = *try_lookup_dense_raw(p + ".conv1d.weight");
                mx::array cw_dec = mx::transpose(mx::astype(mx::squeeze(cw, -1), mx::float32)); // [K, C]
                to_eval.push_back(cw_dec);
                const int dilation  = std::max(1, cfg_.get_int("ngram_size", 3));
                const int state_len = std::max(1, (cfg_.get_int("ple_conv_kernel_size", 4) - 1) * dilation);
                mx::array cstate = mx::zeros({1, state_len, cfg_.get_int("n_embd", 0) * hc}, mx::bfloat16);
                to_eval.push_back(cstate);

                PlePlan pp{
                    ple_prefix_to_table_.at(p),
                    build_fused_proj({p + ".key_proj.weight", p + ".value_proj.weight"}, to_eval),
                    make_grp_w1(p + ".norm_key.weight"),
                    make_grp_w1(p + ".norm_query.weight"),
                    make_grp_w1(p + ".norm_conv.weight"),
                    cw,
                    std::move(cw_dec),
                    dilation,
                    state_len,
                    std::move(cstate)
                };
                st.fused_idx = ple_plans_.size();
                ple_plans_.push_back(std::move(pp));
                if (ple_step_idx_ < 0) {
                    ple_step_idx_   = static_cast<int>(plan_.size());
                    ple_input_slot_ = st.in0;
                }
            } else if (node.op == OpType::GATED_DELTANET) {
                const std::string& p = node.weight;
                mx::array cw = *try_lookup_dense_raw(p + ".conv1d.weight");
                mx::array cw_dec = mx::transpose(mx::astype(mx::squeeze(cw, -1), mx::float32)); // [4, conv_dim]
                mx::array a_log = *try_lookup_dense_raw(p + ".A_log");
                mx::array neg_exp_a = mx::negative(mx::exp(mx::astype(a_log, mx::float32)));
                mx::array dt_b = mx::astype(*try_lookup_dense_raw(p + ".dt_bias"), mx::float32);
                mx::array nw   = *try_lookup_dense_raw(p + ".norm.weight");
                const int conv_dim  = cfg_.get_int("linear_num_key_heads", 16) * cfg_.get_int("linear_key_head_dim", 128) * 2 +
                                      cfg_.get_int("linear_num_value_heads", 32) * cfg_.get_int("linear_value_head_dim", 128);
                const int state_len = std::max(1, cfg_.get_int("linear_conv_kernel_dim", 4) - 1);
                mx::array cstate = mx::zeros({1, state_len, conv_dim}, mx::bfloat16);
                mx::array sstate = mx::zeros({1, cfg_.get_int("linear_num_value_heads", 32), cfg_.get_int("linear_value_head_dim", 128), cfg_.get_int("linear_key_head_dim", 128)}, mx::float32);
                to_eval.push_back(cw_dec);
                to_eval.push_back(neg_exp_a);
                to_eval.push_back(dt_b);
                to_eval.push_back(cstate);
                to_eval.push_back(sstate);

                GatedDeltaPlan gp{
                    build_fused_proj({p + ".in_proj_qkv.weight", p + ".in_proj_z.weight",
                                      p + ".in_proj_b.weight",   p + ".in_proj_a.weight"}, to_eval),
                    cw,
                    std::move(cw_dec),
                    std::move(neg_exp_a),
                    std::move(dt_b),
                    nw,
                    make_linear_ref(p + ".out_proj.weight"),
                    conv_dim,
                    state_len,
                    std::move(cstate),
                    std::move(sstate)
                };
                st.fused_idx = gdn_plans_.size();
                gdn_plans_.push_back(std::move(gp));
            } else if (node.op == OpType::QSA_ATTENTION) {
                const std::string& p = node.weight;
                auto make_w1_f32 = [&](const std::string& key) {
                    mx::array w = *try_lookup_dense_raw(key);
                    mx::array w1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(w, mx::float32));
                    to_eval.push_back(w1);
                    return w1;
                };
                QsaAttnPlan qp{
                    build_fused_proj({p + ".q_proj.weight", p + ".k_proj.weight",
                                      p + ".v_proj.weight", p + ".indexer.index_qk_proj.weight"}, to_eval),
                    make_w1_f32(p + ".q_norm.weight"),
                    make_w1_f32(p + ".k_norm.weight"),
                    make_w1_f32(p + ".indexer.q_layernorm.weight"),
                    make_w1_f32(p + ".indexer.k_layernorm.weight"),
                    make_linear_ref(p + ".o_proj.weight"),
                    node.layer_idx,
                    &cache_banks_.at(node.cache_refs[0]),
                    &cache_banks_.at(node.cache_refs[1]),
                    &cache_banks_.at(node.cache_refs[2]),
                    std::nullopt
                };
                st.fused_idx = qsa_plans_.size();
                qsa_plans_.push_back(std::move(qp));
            } else if (node.op == OpType::SPARSE_MOE) {
                const std::string& p = node.weight;
                const std::string sg_key = p + ".switch_mlp.gate_proj.weight";
                const std::string su_key = p + ".switch_mlp.up_proj.weight";
                const QuantWeight* sg = lookup_quant(sg_key);
                const QuantWeight* su = lookup_quant(su_key);
                const QuantWeight* sd = lookup_quant(p + ".switch_mlp.down_proj.weight");

                bool can_fuse_gu = (sg && su && sg->bits == su->bits &&
                                    sg->group_size == su->group_size && sg->mode == su->mode &&
                                    sg->w.ndim() == 3 && su->w.ndim() == 3);
                std::optional<QuantWeight> fused_gu;
                if (can_fuse_gu) {
                    mx::array fw = mx::concatenate({sg->w, su->w}, 1);
                    mx::array fs = mx::concatenate({sg->scales, su->scales}, 1);
                    mx::array fb = mx::concatenate({sg->biases, su->biases}, 1);
                    mx::eval({fw, fs, fb});
                    const int gs   = sg->group_size;
                    const int bits = sg->bits;
                    const int outf = sg->out_features + su->out_features;
                    const int inf  = sg->in_features;
                    const std::string mode = sg->mode;
                    fused_gu.emplace(QuantWeight{
                        std::move(fw), std::move(fs), std::move(fb),
                        gs, bits, outf, inf, mode
                    });
                    // 立即释放原未融合的 256-expert gate/up 权重，避免 40 层 MoE 显存翻倍（节省 ~20 GiB）
                    qweights_.erase(sg_key);
                    qweights_.erase(su_key);
                    sg = nullptr;
                    su = nullptr;
                }

                std::optional<mx::array> sh_gate_bf16 = dequant_small_bf16(p + ".shared_expert_gate.weight");
                LinearRef sh_gate_ref = sh_gate_bf16.has_value()
                                            ? LinearRef{}
                                            : make_linear_ref(p + ".shared_expert_gate.weight");

                SparseMoePlan mp{
                    make_linear_ref(p + ".gate.weight"),
                    can_fuse_gu,
                    std::move(fused_gu),
                    sg,
                    su,
                    sd,
                    // 仅融合 shared gate_proj (512) + up_proj (512) -> N=1024 (严格 64 对齐，完整命中 NAX/qmv_fast!)
                    build_fused_proj({p + ".shared_expert.gate_proj.weight",
                                      p + ".shared_expert.up_proj.weight"}, to_eval),
                    std::move(sh_gate_bf16),
                    sh_gate_ref,
                    make_linear_ref(p + ".shared_expert.down_proj.weight")
                };
                st.fused_idx = moe_plans_.size();
                moe_plans_.push_back(std::move(mp));
            } else {
                if (!node.weight.empty()) {
                    if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
                        auto cit = cache_banks_.find(node.weight);
                        if (cit != cache_banks_.end()) st.cache = &cit->second;
                    } else if (node.op == OpType::RMS_NORM) {
                        st.dw = bind_plan_rmsnorm_weight(node.weight, node.attr.add_one_weight);
                    } else if (node.op == OpType::ROPE_NEOX) {
                        st.dw = try_lookup_dense_raw(node.weight);
                    } else {
                        st.qw = lookup_quant(node.weight);
                        if (!st.qw) st.dw = bind_plan_dense(node.weight, true);
                    }
                }
                if (!node.bias.empty()) {
                    st.dbias = bind_plan_dense(node.bias, true);
                }
            }

            plan_.push_back(st);
            ++i;
        }

        // 后处理 Pass 1: 跨模块尾融合（L=1 Decode 将后继 HC_INJECT + partial sum_sq 融进 GDN/QSA/MoE 尾核，
        // 并将后继 FusedHcInjectPreMix 切换为 OTF-RMSNorm 路径，彻底消除 79 次 HC_INJECT_RMSNORM 核启动与屏障）
        const int hc_cfg = std::max(1, cfg_.get_int("hc_count", 1));
        const bool hc_otf_shape_ok = (hc_cfg == 4 && cfg_.get_int("n_embd", 0) == 2048);
        for (size_t k = 0; k + 1 < plan_.size(); ++k) {
            CompiledStep& cur = plan_[k];
            CompiledStep& nxt = plan_[k + 1];
            if (!hc_otf_shape_ok) break;
            if (cur.kind != StepKind::Op || nxt.kind != StepKind::FusedHcInjectPreMix) continue;
            if (cur.op != OpType::GATED_DELTANET && cur.op != OpType::QSA_ATTENTION && cur.op != OpType::SPARSE_MOE) {
                continue;
            }
            if (cur.out < 0 || nxt.in1 != cur.out) continue;
            const auto& hp = hc_plans_[nxt.fused_idx];
            if (!hp.down.qw || hp.down.qw->bits != 8 || hp.down.qw->mode != "affine" ||
                hp.down.qw->scales.dtype() != mx::bfloat16 ||
                !hp.up.qw || hp.up.qw->bits != 8 || hp.up.qw->mode != "affine" ||
                hp.up.qw->scales.dtype() != mx::bfloat16 ||
                hp.up.qw->in_features != 256 ||
                (nxt.out2 >= 0 && !hp.inject_w_bf16.has_value())) {
                continue;
            }
            cur.hc_inject_next  = true;
            cur.hc_hyper_in     = nxt.in0;
            cur.hc_inj_w_in     = nxt.in2;
            cur.hc_hyper_out    = nxt.out3;
            nxt.hc_from_part_sq = true;
        }

        // 后处理 Pass 2: 判定是否可启用跨步 Layer-0 async_eval 流水线（要求 PLE 前仅含至多 1 个 GDN、无 QSA）
        can_pipe_l0_ = false;
        if (ple_step_idx_ > 0 && ple_input_slot_ >= 0) {
            int gdn_before = 0;
            int qsa_before = 0;
            for (int k = 0; k < ple_step_idx_; ++k) {
                if (plan_[static_cast<size_t>(k)].kind == StepKind::Op) {
                    if (plan_[static_cast<size_t>(k)].op == OpType::GATED_DELTANET) ++gdn_before;
                    if (plan_[static_cast<size_t>(k)].op == OpType::QSA_ATTENTION)  ++qsa_before;
                }
            }
            can_pipe_l0_ = (qsa_before == 0 && gdn_before == 1 && !gdn_plans_.empty());
        }

        // 后处理 Pass 3: 记录 Embed / Final HC / LM Head 索引并构建 Qwen4 MTP 1-Layer 投机草案头
        embed_step_idx_      = -1;
        lm_head_step_idx_    = -1;
        final_hc_step_idx_   = -1;
        final_hyper_slot_id_ = -1;
        for (size_t k = 0; k < plan_.size(); ++k) {
            if (embed_step_idx_ < 0 && plan_[k].kind == StepKind::Op && plan_[k].op == OpType::EMBEDDING) {
                embed_step_idx_ = static_cast<int>(k);
            }
            if (plan_[k].kind == StepKind::Op && plan_[k].op == OpType::LINEAR && plan_[k].out == logits_slot_id_) {
                lm_head_step_idx_ = static_cast<int>(k);
            }
        }
        if (lm_head_step_idx_ > 0) {
            final_hc_step_idx_ = lm_head_step_idx_ - 1;
            const CompiledStep& fh = plan_[static_cast<size_t>(final_hc_step_idx_)];
            if (fh.kind == StepKind::FusedHcInjectPreMix) {
                final_hyper_slot_id_ = fh.out3;
            } else if (fh.kind == StepKind::Op && fh.op == OpType::HC_PRE_MIX) {
                final_hyper_slot_id_ = fh.in0;
            }
        }

        mtp_ = MtpPlan{};
        if (mtp_requested_ &&
            embed_step_idx_ >= 0 && lm_head_step_idx_ >= 0 && final_hyper_slot_id_ >= 0 &&
            try_lookup_dense_raw("mtp.pre_fc_norm_embedding.weight") != nullptr &&
            try_lookup_dense_raw("mtp.pre_fc_norm_hidden.weight") != nullptr) {
            auto make_w1_f32_flat = [&](const std::string& key) {
                mx::array w  = *try_lookup_dense_raw(key);
                mx::array w1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(w, mx::float32));
                to_eval.push_back(w1);
                return w1;
            };
            auto build_hc_obj = [&](const std::string& p, bool has_inject) -> HcPreMixPlan {
                const int hc = std::max(1, cfg_.get_int("hc_count", 1));
                mx::array nw = *try_lookup_dense_raw(p + ".hc_norm.weight");
                mx::array nw1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                            {hc, cfg_.get_int("n_embd", 0)});
                to_eval.push_back(nw1);
                std::optional<mx::array> inj_bf16;
                LinearRef inj_ref{};
                if (has_inject) {
                    inj_bf16 = dequant_small_bf16(p + ".block_inject_weight.weight");
                    if (!inj_bf16.has_value()) {
                        inj_ref = make_linear_ref(p + ".block_inject_weight.weight");
                    }
                }
                return HcPreMixPlan{
                    std::move(nw1),
                    make_linear_ref(p + ".input_mix_weight_down.weight"),
                    make_linear_ref(p + ".input_mix_weight_up.weight"),
                    std::move(inj_bf16),
                    inj_ref
                };
            };

            mtp_.pre_fc_norm_emb_w1    = make_w1_f32_flat("mtp.pre_fc_norm_embedding.weight");
            mtp_.pre_fc_norm_hidden_w1 = make_w1_f32_flat("mtp.pre_fc_norm_hidden.weight");
            mtp_.fc_embedding          = make_linear_ref("mtp.fc_embedding.weight");
            mtp_.fc_hidden             = make_linear_ref("mtp.fc_hidden.weight");

            mtp_.attn_hc.emplace(build_hc_obj("mtp.layers.0.attn_hyper_connection", true));
            mtp_.mlp_hc.emplace(build_hc_obj("mtp.layers.0.mlp_hyper_connection", true));
            mtp_.final_hc.emplace(build_hc_obj("mtp.hyper_connection_mixer", false));

            // MTP 独立 1 层 QSA KV / Indexer 缓存
            const int n_kv = cfg_.get_int("n_head_kv", 0);
            auto init_mtp_kv_bank = [&](CacheBank& bank, bool sdpa_layout, int feat_dim) {
                bank.spec.mode        = CacheMode::Append;
                bank.spec.per_layer   = false;
                bank.spec.n_layers    = 1;
                bank.spec.feature_dim = feat_dim;
                bank.spec.length      = cfg_.get_int("n_ctx", 0);
                bank.spec.dtype       = DType::BF16;
                bank.dtype            = mx::bfloat16;
                bank.sdpa_layout      = sdpa_layout;
                bank.n_head_kv        = n_kv;
                bank.head_dim         = hdim;
                bank.layers.clear();
                bank.layer_capacity.assign(1, 0);
                if (sdpa_layout) {
                    bank.layers.push_back(mx::zeros({1, n_kv, 0, hdim}, mx::bfloat16));
                } else {
                    bank.layers.push_back(mx::zeros({1, 0, feat_dim}, mx::bfloat16));
                }
            };
            init_mtp_kv_bank(mtp_.k_cache,     true,  n_kv * hdim);
            init_mtp_kv_bank(mtp_.v_cache,     true,  n_kv * hdim);
            init_mtp_kv_bank(mtp_.idx_k_cache, false, cfg_.get_int("indexer_head_dim", 128));

            const std::string ap = "mtp.layers.0.self_attn";
            mtp_.qsa.emplace(QsaAttnPlan{
                build_fused_proj({ap + ".q_proj.weight", ap + ".k_proj.weight",
                                  ap + ".v_proj.weight", ap + ".indexer.index_qk_proj.weight"}, to_eval),
                make_w1_f32_flat(ap + ".q_norm.weight"),
                make_w1_f32_flat(ap + ".k_norm.weight"),
                make_w1_f32_flat(ap + ".indexer.q_layernorm.weight"),
                make_w1_f32_flat(ap + ".indexer.k_layernorm.weight"),
                make_linear_ref(ap + ".o_proj.weight"),
                0,
                &mtp_.k_cache,
                &mtp_.v_cache,
                &mtp_.idx_k_cache,
                std::nullopt
            });

            const std::string mp_pfx = "mtp.layers.0.mlp";
            const std::string sg_key = mp_pfx + ".switch_mlp.gate_proj.weight";
            const std::string su_key = mp_pfx + ".switch_mlp.up_proj.weight";
            const QuantWeight* sg = lookup_quant(sg_key);
            const QuantWeight* su = lookup_quant(su_key);
            const QuantWeight* sd = lookup_quant(mp_pfx + ".switch_mlp.down_proj.weight");
            bool can_fuse_gu = (sg && su && sg->bits == su->bits &&
                                sg->group_size == su->group_size && sg->mode == su->mode &&
                                sg->w.ndim() == 3 && su->w.ndim() == 3);
            std::optional<QuantWeight> fused_gu;
            if (can_fuse_gu) {
                mx::array fw = mx::concatenate({sg->w, su->w}, 1);
                mx::array fs = mx::concatenate({sg->scales, su->scales}, 1);
                mx::array fb = mx::concatenate({sg->biases, su->biases}, 1);
                mx::eval({fw, fs, fb});
                const int gs = sg->group_size, bits = sg->bits;
                const int outf = sg->out_features + su->out_features, inf = sg->in_features;
                const std::string mode = sg->mode;
                fused_gu.emplace(QuantWeight{
                    std::move(fw), std::move(fs), std::move(fb),
                    gs, bits, outf, inf, mode
                });
                qweights_.erase(sg_key);
                qweights_.erase(su_key);
                sg = nullptr;
                su = nullptr;
            }
            std::optional<mx::array> sh_gate_bf16 = dequant_small_bf16(mp_pfx + ".shared_expert_gate.weight");
            LinearRef sh_gate_ref = sh_gate_bf16.has_value()
                                        ? LinearRef{}
                                        : make_linear_ref(mp_pfx + ".shared_expert_gate.weight");
            mtp_.moe.emplace(SparseMoePlan{
                make_linear_ref(mp_pfx + ".gate.weight"),
                can_fuse_gu,
                std::move(fused_gu),
                sg,
                su,
                sd,
                build_fused_proj({mp_pfx + ".shared_expert.gate_proj.weight",
                                  mp_pfx + ".shared_expert.up_proj.weight"}, to_eval),
                std::move(sh_gate_bf16),
                sh_gate_ref,
                make_linear_ref(mp_pfx + ".shared_expert.down_proj.weight")
            });

            mtp_.ready = true;
            if (mtp_n_drafts_ <= 0) {
                std::printf("[llmoo/mlx] MTP speculative drafter ready (1-layer QSA+MoE, K_draft=auto[1..3]).\n");
            } else {
                std::printf("[llmoo/mlx] MTP speculative drafter ready (1-layer QSA+MoE, K_draft=%d, block_size=%d).\n",
                            mtp_n_drafts_, mtp_n_drafts_ + 1);
            }
        }

        num_slots_ = slot_ids_.size();
        if (!to_eval.empty()) mx::eval(to_eval);
    }

    struct HcInjectFuseTarget {
        const mx::array*          hyper_in       = nullptr;
        const mx::array*          inj_w          = nullptr;
        std::optional<mx::array>* hyper_out_slot = nullptr;
        std::optional<mx::array>* part_sq_slot   = nullptr;
    };

    // ========================================================================
    // Qwen4 复合模块热路径执行
    // ========================================================================
    mx::array run_qwen4_rmsnorm(const mx::array& x,
                                const mx::array& w1_f32,
                                const mx::Shape& out_shape,
                                int              D,
                                int              G,
                                int              row_stride) {
        const int tg = (D >= 256) ? 256 : 128;
        int n_rows = 1;
        for (size_t i = 0; i + 1 < out_shape.size(); ++i) n_rows *= out_shape[i];
        if (G > 1 && out_shape.back() == G * D) {
            n_rows *= G;
        }
        return kernel_qwen4_rmsnorm_(
            {x, w1_f32, eps_arr_},
            {out_shape},
            {x.dtype()},
            {tg, n_rows, 1},
            {tg, 1, 1},
            {{"D", D}, {"G", G}, {"ROW_STRIDE", row_stride}, {"TG", tg}},
            std::nullopt, false, {})[0];
    }

    mx::array run_small_proj_gate(const mx::array& x,
                                  const mx::array& w_bf16,
                                  bool             is_hc) {
        const int L     = x.shape(1);
        const int K     = x.shape(2);
        const int n_out = w_bf16.shape(0);
        const int tg    = 256;
        return kernel_small_proj_gate_(
            {x, w_bf16},
            {{1, L, n_out}},
            {x.dtype()},
            {tg, L * n_out, 1},
            {tg, 1, 1},
            {{"K", K}, {"N_OUT", n_out}, {"TG", tg}, {"IS_HC", is_hc}},
            std::nullopt, false, {})[0];
    }

    mx::array run_ple_layer(PlePlan&                    pp,
                            const mx::array&            hyper,
                            const std::vector<int32_t>& host_tokens,
                            bool                        save_verify = false) {
        const int L  = hyper.shape(1);
        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        const int d  = cfg_.get_int("n_embd", 0);

        // 1. 零 GPU 同步 N-gram 查表（SSD pread / RAM 切片 -> [1, L, ple_embed_dim] BF16）
        mx::array emb = ple_tables_[pp.table_idx].lookup_and_update(host_tokens);

        // 2. key_proj + value_proj
        auto kv = pp.kv_proj.apply(emb);
        mx::array keys    = mx::reshape(run_qwen4_rmsnorm(kv[0], pp.norm_key_w1, {1, L, hc * d}, d, hc, d), {1, L, hc, d});
        mx::array values  = kv[1]; // [1, L, D]
        mx::array queries = mx::reshape(run_qwen4_rmsnorm(hyper, pp.norm_query_w1, {1, L, hc * d}, d, hc, d), {1, L, hc, d});

        // 3. signed-sqrt sigmoid gate
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        mx::array gate = mx::multiply(mx::sum(mx::multiply(keys, queries), -1, true), mx::array(inv_sqrt_d, keys.dtype()));
        gate = mx::multiply(mx::sign(gate), mx::sqrt(mx::maximum(mx::abs(gate), mx::array(1e-6f, gate.dtype()))));
        mx::array gated_values = mx::reshape(mx::multiply(mx::sigmoid(gate), mx::expand_dims(values, -2)), {1, L, hc * d});
        mx::array normed       = run_qwen4_rmsnorm(gated_values, pp.norm_conv_w1, {1, L, hc * d}, d, hc, d);

        // 4. dilated causal depthwise conv1d (kernel=4, dilation=3, rolling state_len=9) + silu
        mx::array conv_in = mx::concatenate({pp.conv_state, normed}, 1); // [1, 9 + L, 8192]
        if (save_verify) {
            pp.verify_conv_in = conv_in;
        }
        const int total_t = conv_in.shape(1);
        pp.conv_state = mx::slice(conv_in, {0, total_t - pp.state_len, 0}, {1, total_t, conv_in.shape(2)});

        mx::array conv_out = mx::array(0.0f);
        if (L == 1) {
            const int C = conv_in.shape(2);
            conv_out = kernel_decode_conv_silu_(
                {conv_in, pp.conv_w_decode},
                {{1, 1, C}},
                {conv_in.dtype()},
                {C, 1, 1},
                {256, 1, 1},
                {{"KS", cfg_.get_int("ple_conv_kernel_size", 4)}, {"STRIDE", pp.dilation}, {"C", C}},
                std::nullopt, false, {})[0];
        } else {
            mx::array c = mx::conv1d(conv_in, pp.conv1d_w, /*stride=*/1, /*padding=*/0,
                                     /*dilation=*/pp.dilation, /*groups=*/hc * d);
            conv_out = mx::multiply(c, mx::sigmoid(c));
        }
        return mx::add(hyper, mx::add(gated_values, conv_out));
    }

    mx::array run_gated_deltanet(GatedDeltaPlan&           gp,
                                 const mx::array&          mixed,
                                 const HcInjectFuseTarget* hc_fuse     = nullptr,
                                 bool                      save_verify = false) {
        const int L  = mixed.shape(1);
        const int hk = cfg_.get_int("linear_num_key_heads", 16);
        const int dk = cfg_.get_int("linear_key_head_dim", 128);
        const int hv = cfg_.get_int("linear_num_value_heads", 32);
        const int dv = cfg_.get_int("linear_value_head_dim", 128);
        const int key_dim = hk * dk;

        auto projs = gp.in_proj.apply(mixed);
        const mx::array& mixed_qkv = projs[0]; // [1, L, 8192]
        const mx::array& z_flat    = projs[1]; // [1, L, 4096]
        const mx::array& b         = projs[2]; // [1, L, 32]
        const mx::array& a         = projs[3]; // [1, L, 32]

        mx::array y = mx::array(0.0f);
        if (!save_verify && L == 1 && dk == dv && gp.state_len == 3 && mixed.dtype() == mx::bfloat16) {
            // Decode 极致融合路径：单 Metal 核同时完成 conv_state 滚动 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta
            auto pre = kernel_gdn_decode_prework_(
                {mixed_qkv, gp.conv_state, gp.conv_w_decode, a, b, gp.neg_exp_a_log, gp.dt_bias_f32},
                {{1, 1, hk, dk}, {1, 1, hk, dk}, {1, 1, hv, dv},
                 {1, gp.state_len, gp.conv_dim}, {1, 1, hv}, {1, 1, hv}},
                {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32, mx::float32},
                {dk, 2 * hk + hv + 1, 1},
                {dk, 1, 1},
                {{"HK", hk}, {"HV", hv}, {"DK", dk}, {"CONV_DIM", gp.conv_dim}},
                std::nullopt, false, {});
            gp.conv_state = std::move(pre[3]);
            auto gdu = mx::fast::gated_delta_update(pre[0], pre[1], pre[2], pre[4], pre[5], gp.ssm_state);
            y = std::move(gdu[0]);
            gp.ssm_state = std::move(gdu[1]);
        } else if (L >= 2 && L <= 4 && dk == dv && gp.state_len == 3 && mixed.dtype() == mx::bfloat16) {
            // MTP Verify (L=2..4) 极速融合路径：单核完成 conv_in 拼接 + 4-tap conv1d + SiLU + Q/K L2 Norm + g/beta
            auto pre = kernel_gdn_batch_prework_(
                {mixed_qkv, gp.conv_state, gp.conv_w_decode, a, b, gp.neg_exp_a_log, gp.dt_bias_f32},
                {{1, L, hk, dk}, {1, L, hk, dk}, {1, L, hv, dv},
                 {1, gp.state_len + L, gp.conv_dim}, {1, L, hv}, {1, L, hv}},
                {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32, mx::float32},
                {dk, 2 * hk + hv + 1, 1},
                {dk, 1, 1},
                {{"HK", hk}, {"HV", hv}, {"DK", dk}, {"CONV_DIM", gp.conv_dim}, {"L_TOK", L}},
                std::nullopt, false, {});
            if (save_verify) {
                gp.verify_conv_in = pre[3];
            }
            gp.conv_state = mx::slice(pre[3], {0, L, 0}, {1, gp.state_len + L, gp.conv_dim});
            auto gdu = mx::fast::gated_delta_update(
                pre[0], pre[1], pre[2], pre[4], pre[5], gp.ssm_state,
                /*mask=*/std::nullopt, /*state_at=*/std::nullopt, /*intermediate_states=*/save_verify);
            y = std::move(gdu[0]);
            if (save_verify) {
                gp.verify_ssm_states = std::move(gdu[1]);
                gp.ssm_state = mx::squeeze(
                    mx::slice(*gp.verify_ssm_states, {L - 1, 0, 0, 0, 0}, {L, 1, hv, dv, dk}), 0);
            } else {
                gp.ssm_state = std::move(gdu[1]);
            }
        } else {
            // Prefill 路径：原生 conv1d + 单核 Q/K L2 Norm + Metal 4 NAX 分块 gated_delta_update
            mx::array conv_in = mx::concatenate({gp.conv_state, mixed_qkv}, 1);
            if (save_verify) {
                gp.verify_conv_in = conv_in;
            }
            const int total_t = conv_in.shape(1);
            gp.conv_state = mx::slice(conv_in, {0, total_t - gp.state_len, 0}, {1, total_t, gp.conv_dim});

            mx::array c        = mx::conv1d(conv_in, gp.conv1d_w, 1, 0, 1, gp.conv_dim);
            mx::array conv_out = mx::multiply(c, mx::sigmoid(c));

            auto qk_norm = kernel_delta_qk_norm_(
                {conv_out},
                {{1, L, hk, dk}, {1, L, hk, dk}},
                {conv_out.dtype(), conv_out.dtype()},
                {dk, L * hk, 2},
                {dk, 1, 1},
                {{"HK", hk}, {"DK", dk}, {"CONV_DIM", gp.conv_dim}},
                std::nullopt, false, {});
            mx::array v  = mx::reshape(mx::slice(conv_out, {0, 0, 2 * key_dim}, {1, L, gp.conv_dim}), {1, L, hv, dv});
            auto      gb = compiled_delta_g_beta_({gp.neg_exp_a_log, a, b, gp.dt_bias_f32});
            auto gdu = mx::fast::gated_delta_update(
                qk_norm[0], qk_norm[1], v, gb[0], gb[1], gp.ssm_state,
                /*mask=*/std::nullopt, /*state_at=*/std::nullopt, /*intermediate_states=*/save_verify);
            y = std::move(gdu[0]);
            if (save_verify) {
                gp.verify_ssm_states = std::move(gdu[1]); // [L, 1, Hv, Dv, Dk]
                gp.ssm_state = mx::squeeze(
                    mx::slice(*gp.verify_ssm_states, {L - 1, 0, 0, 0, 0}, {L, 1, hv, dv, dk}), 0);
            } else {
                gp.ssm_state = std::move(gdu[1]);
            }
        }

        // 5. RMSNormGated + out_proj（Qwen3.5 使用 silu(z) 门控，Qwen4 使用 sigmoid(z) 融合核）
        const bool is_qwen3_5_gdn = (cfg_.arch.rfind("qwen3_5", 0) == 0);
        mx::array normed = is_qwen3_5_gdn
            ? [&]() {
                  mx::array yn = mx::astype(mx::fast::rms_norm(y, gp.norm_w, cfg_.get_float("rms_eps", 1e-6f)), mx::float32);
                  mx::array z4 = mx::astype(mx::reshape(z_flat, {1, L, hv, dv}), mx::float32);
                  mx::array g  = mx::multiply(z4, mx::sigmoid(z4));
                  return mx::astype(mx::reshape(mx::multiply(yn, g), {1, L, hv * dv}), y.dtype());
              }()
            : ((dv == 128 && y.dtype() == mx::bfloat16)
                   ? kernel_rmsnorm_gated_sigmoid_(
                         {y, z_flat, gp.norm_w, eps_arr_},
                         {{1, L, hv * dv}},
                         {y.dtype()},
                         {dv, L * hv, 1},
                         {dv, 1, 1},
                         {{"DV", dv}},
                         std::nullopt, false, {})[0]
                   : mx::reshape(compiled_rmsnorm_gated_sigmoid_({y, mx::reshape(z_flat, {1, L, hv, dv}), gp.norm_w})[0],
                                 {1, L, hv * dv}));

        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        const int d  = cfg_.get_int("n_embd", 0);
        const int k_in = hv * dv;
        if (L == 1 && hc_fuse && normed.dtype() == mx::bfloat16 && hc == 4 && d == 2048 &&
            gp.out_proj.qw && gp.out_proj.qw->bits == 8 && gp.out_proj.qw->mode == "affine" &&
            gp.out_proj.qw->scales.dtype() == mx::bfloat16 &&
            (k_in % 256 == 0) && gp.out_proj.qw->group_size >= 8 && (256 % gp.out_proj.qw->group_size == 0)) {
            auto res = kernel_outproj_hc_inject_(
                {normed, gp.out_proj.qw->w, gp.out_proj.qw->scales, gp.out_proj.qw->biases,
                 *hc_fuse->hyper_in, *hc_fuse->inj_w},
                {{1, 1, hc * d}, {hc, d / 4}},
                {mx::bfloat16, mx::float32},
                {64, d / 4, 1},
                {64, 1, 1},
                {{"K", k_in}, {"GS", gp.out_proj.qw->group_size}, {"D", d}, {"HC", hc}},
                std::nullopt, false, {});
            *hc_fuse->hyper_out_slot = std::move(res[0]);
            *hc_fuse->part_sq_slot   = std::move(res[1]);
            return mx::array(0.0f);
        }
        if (hc_fuse) hc_fuse->part_sq_slot->reset();
        return gp.out_proj.apply(normed);
    }

    mx::array run_qsa_attention(QsaAttnPlan&              qp,
                                const mx::array&          mixed,
                                int                       n_past,
                                const HcInjectFuseTarget* hc_fuse = nullptr) {
        const int L        = mixed.shape(1);
        const int n_head   = cfg_.get_int("n_head", 0);
        const int n_kv     = cfg_.get_int("n_head_kv", 0);
        const int hdim     = resolve_head_dim();
        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(hdim) * cfg_.get_float("partial_rotary_factor", 1.0f)));
        const int idx_nh   = cfg_.get_int("indexer_n_heads", 4);
        const int idx_hd   = cfg_.get_int("indexer_head_dim", 128);
        const int comp_r   = std::max(1, cfg_.get_int("indexer_compress_ratio", 4));
        const int blk_topk = std::max(1, cfg_.get_int("indexer_budget", 2048) / comp_r);

        auto projs = qp.qkv_idx_proj.apply(mixed);
        const mx::array& q_raw   = projs[0]; // [1, L, n_head * hdim * 2]
        const mx::array& k_raw   = projs[1]; // [1, L, n_kv * hdim]
        const mx::array& v_raw   = projs[2]; // [1, L, n_kv * hdim]
        const mx::array& idx_raw = projs[3]; // [1, L, (idx_nh + 1) * idx_hd]

        // 1 & 2. Q/K RMSNorm + Partial NeoX RoPE（Decode / MTP Verify L=1..4 单核 4->1 零转置零拷贝）
        mx::array queries = mx::array(0.0f);
        mx::array keys    = mx::array(0.0f);
        mx::array values  = mx::array(0.0f);
        if (L >= 1 && L <= 4 && q_raw.dtype() == mx::bfloat16 && k_raw.dtype() == mx::bfloat16 &&
            hdim == 256 && rope_dim > 0 && rope_dim <= hdim && (rope_dim % 2 == 0)) {
            mx::array pos_arr(&n_past, {1}, mx::int32);
            auto qk_r = kernel_qsa_qk_norm_rope_(
                {q_raw, k_raw, qp.q_norm_w1, qp.k_norm_w1, eps_arr_, rope_inv_freq_, pos_arr},
                {{1, n_head, L, hdim}, {1, n_kv, L, hdim}},
                {mx::bfloat16, mx::bfloat16},
                {hdim, n_head + n_kv, L},
                {hdim, 1, 1},
                {{"N_HEAD", n_head}, {"N_KV", n_kv}, {"HDIM", hdim}, {"ROPE_DIM", rope_dim}, {"L_TOK", L}},
                std::nullopt, false, {});
            queries = std::move(qk_r[0]);
            keys    = std::move(qk_r[1]);
            values  = (L == 1)
                          ? mx::reshape(v_raw, {1, n_kv, 1, hdim})
                          : mx::transpose(mx::reshape(v_raw, {1, L, n_kv, hdim}), {0, 2, 1, 3});
        } else {
            mx::array q_normed = run_qwen4_rmsnorm(q_raw, qp.q_norm_w1, {1, L, n_head, hdim}, hdim, 1, hdim * 2);
            queries = mx::transpose(q_normed, {0, 2, 1, 3});
            keys    = mx::transpose(run_qwen4_rmsnorm(k_raw, qp.k_norm_w1, {1, L, n_kv, hdim}, hdim, 1, hdim), {0, 2, 1, 3});
            values  = mx::transpose(mx::reshape(v_raw, {1, L, n_kv, hdim}), {0, 2, 1, 3});
            queries = mx::fast::rope(queries, rope_dim, false, cfg_.get_float("rope_base", 1000000.0f), 1.0f, n_past);
            keys    = mx::fast::rope(keys,    rope_dim, false, cfg_.get_float("rope_base", 1000000.0f), 1.0f, n_past);
        }

        // 3. 更新 KV Cache 与 QSA Indexer 原始 Key Cache
        keys   = update_cache_append(*qp.k_cache, qp.layer_idx, std::move(keys),   L, n_past);
        values = update_cache_append(*qp.v_cache, qp.layer_idx, std::move(values), L, n_past);

        mx::array idx_qk = mx::reshape(idx_raw, {1, L, idx_nh + 1, idx_hd});
        mx::array idx_k_new = mx::reshape(mx::slice(idx_qk, {0, 0, idx_nh, 0}, {1, L, idx_nh + 1, idx_hd}), {1, L, idx_hd});
        mx::array idx_k_all = update_cache_append(*qp.idx_k_cache, qp.layer_idx, std::move(idx_k_new), L, n_past);

        const int key_len = n_past + L;
        const int max_complete_blocks = key_len / comp_r;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hdim));

        mx::array attn_out = mx::array(0.0f);
        // 4. QSA 稀疏选择：当完整块数 <= block_topk (key_len <= 2048) 时等价于标准因果 Flash Attention！
        if (max_complete_blocks <= blk_topk) {
            attn_out = mx::fast::scaled_dot_product_attention(
                queries, keys, values, attn_scale, -1, L > 1 ? "causal" : "");
        } else {
            // 超长上下文 (> 2048)：完整 QSA Indexer 块池化 + ReLU 打分 + Top-K 稀疏掩码
            mx::array idx_q = mx::slice(idx_qk, {0, 0, 0, 0}, {1, L, idx_nh, idx_hd});
            idx_q = mx::transpose(run_qwen4_rmsnorm(idx_q, qp.idx_q_norm_w1, {1, L, idx_nh, idx_hd}, idx_hd, 1, idx_hd), {0, 2, 1, 3});
            idx_q = mx::fast::rope(idx_q, rope_dim, false, cfg_.get_float("rope_base", 1000000.0f), 1.0f, n_past);

            const int first_new_blk = qp.cached_block_keys.has_value() ? qp.cached_block_keys->shape(2) : 0;
            mx::array pooled = mx::array(0.0f);
            if (max_complete_blocks > first_new_blk) {
                const int new_blks = max_complete_blocks - first_new_blk;
                mx::array slice_k = mx::slice(idx_k_all, {0, first_new_blk * comp_r, 0},
                                              {1, max_complete_blocks * comp_r, idx_hd});
                mx::array blk_mean = mx::astype(
                    mx::mean(mx::astype(mx::reshape(slice_k, {1, new_blks, comp_r, idx_hd}), mx::float32), 2),
                    idx_k_all.dtype());
                mx::array blk_norm = mx::expand_dims(
                    run_qwen4_rmsnorm(blk_mean, qp.idx_k_norm_w1, {1, new_blks, idx_hd}, idx_hd, 1, idx_hd), 1);
                blk_norm = mx::fast::rope(blk_norm, rope_dim, false, cfg_.get_float("rope_base", 1000000.0f),
                                          static_cast<float>(comp_r), first_new_blk);
                pooled = (qp.cached_block_keys.has_value() && first_new_blk > 0)
                             ? mx::concatenate({*qp.cached_block_keys, blk_norm}, 2)
                             : blk_norm;
                qp.cached_block_keys = pooled;
            } else {
                pooled = *qp.cached_block_keys;
            }

            mx::array scores = mx::matmul(mx::astype(idx_q, mx::float32),
                                          mx::transpose(mx::astype(pooled, mx::float32), {0, 1, 3, 2}));
            scores = mx::multiply(mx::sum(mx::maximum(scores, mx::array(0.0f, mx::float32)), 1),
                                  mx::array(1.0f / std::sqrt(static_cast<float>(idx_hd)), mx::float32));

            mx::array q_ends = mx::add(mx::arange(L, mx::int32), mx::array(n_past + 1, mx::int32)); // [L]
            mx::array comp_counts = mx::floor_divide(q_ends, mx::array(comp_r, mx::int32));         // [L]
            mx::array blk_ids = mx::arange(max_complete_blocks, mx::int32);                         // [B]
            mx::array valid_b = mx::less(mx::reshape(blk_ids, {1, 1, max_complete_blocks}),
                                         mx::reshape(comp_counts, {1, L, 1}));
            scores = mx::where(valid_b, scores, mx::array(-INFINITY, mx::float32));

            mx::array sel_blks = mx::slice(
                mx::argpartition(scores, -blk_topk, -1),
                {0, 0, max_complete_blocks - blk_topk},
                {1, L, max_complete_blocks});
            sel_blks = mx::astype(sel_blks, mx::int32);
            sel_blks = mx::where(mx::less(sel_blks, mx::reshape(comp_counts, {1, L, 1})),
                                 sel_blks, mx::array(max_complete_blocks, mx::int32));

            mx::array offsets = mx::arange(comp_r, mx::int32);
            mx::array tok_idx = mx::reshape(
                mx::add(mx::multiply(mx::expand_dims(sel_blks, -1), mx::array(comp_r, mx::int32)),
                        mx::reshape(offsets, {1, 1, 1, comp_r})),
                {1, L, blk_topk * comp_r});
            mx::array valid_t = mx::less(tok_idx, mx::array(key_len, mx::int32));
            tok_idx = mx::where(valid_t, tok_idx, mx::array(key_len, mx::int32));

            mx::array mask_ext = mx::put_along_axis(
                mx::zeros({1, L, key_len + 1}, mx::bool_), tok_idx, valid_t, -1);
            mx::array sel_mask = mx::slice(mask_ext, {0, 0, 0}, {1, L, key_len});

            mx::array t_all = mx::reshape(mx::arange(key_len, mx::int32), {1, 1, key_len});
            mx::array tail_start = mx::reshape(mx::multiply(comp_counts, mx::array(comp_r, mx::int32)), {1, L, 1});
            mx::array q_end_3d   = mx::reshape(q_ends, {1, L, 1});
            mx::array tail_m     = mx::logical_and(mx::greater_equal(t_all, tail_start), mx::less(t_all, q_end_3d));
            mx::array causal_m   = mx::less(t_all, q_end_3d);
            mx::array use_sparse = mx::greater(mx::reshape(comp_counts, {1, L, 1}), mx::array(blk_topk, mx::int32));
            mx::array final_mask = mx::expand_dims(mx::where(use_sparse, mx::logical_or(sel_mask, tail_m), causal_m), 1);

            attn_out = mx::fast::scaled_dot_product_attention(
                queries, keys, values, attn_scale, -1, "", final_mask);
        }

        const int hc   = std::max(1, cfg_.get_int("hc_count", 1));
        const int d    = cfg_.get_int("n_embd", 0);
        const int k_in = n_head * hdim;
        if (L == 1 && hc_fuse && attn_out.dtype() == mx::bfloat16 && q_raw.dtype() == mx::bfloat16 &&
            hdim == 256 && hc == 4 && d == 2048 && (k_in % 256 == 0) &&
            qp.o_proj.qw && qp.o_proj.qw->bits == 8 && qp.o_proj.qw->mode == "affine" &&
            qp.o_proj.qw->scales.dtype() == mx::bfloat16 &&
            qp.o_proj.qw->group_size >= 8 && (256 % qp.o_proj.qw->group_size == 0)) {
            auto res = kernel_qsa_oproj_hc_inject_(
                {attn_out, q_raw, qp.o_proj.qw->w, qp.o_proj.qw->scales, qp.o_proj.qw->biases,
                 *hc_fuse->hyper_in, *hc_fuse->inj_w},
                {{1, 1, hc * d}, {hc, d / 4}},
                {mx::bfloat16, mx::float32},
                {64, d / 4, 1},
                {64, 1, 1},
                {{"K", k_in}, {"GS", qp.o_proj.qw->group_size}, {"D", d}, {"HC", hc}},
                std::nullopt, false, {});
            *hc_fuse->hyper_out_slot = std::move(res[0]);
            *hc_fuse->part_sq_slot   = std::move(res[1]);
            return mx::array(0.0f);
        }
        if (hc_fuse) hc_fuse->part_sq_slot->reset();

        mx::array gate   = mx::slice(mx::reshape(q_raw, {1, L, n_head, hdim * 2}),
                                     {0, 0, 0, hdim}, {1, L, n_head, hdim * 2});
        mx::array attn_t = mx::transpose(attn_out, {0, 2, 1, 3}); // [1, L, n_head, hdim]
        mx::array gated  = mx::reshape(compiled_mul_sigmoid_({attn_t, gate})[0], {1, L, n_head * hdim});
        return qp.o_proj.apply(gated);
    }

    mx::array run_sparse_moe(const SparseMoePlan&      mp,
                             const mx::array&          x,
                             const HcInjectFuseTarget* hc_fuse = nullptr) {
        const int L = x.shape(1);
        const int D = x.shape(2);
        const int K = cfg_.get_int("num_experts_per_tok", 8);

        // 1. Decode 极致 3-Stage 融合路径（router_gemv -> inline softmax+top-K+gate+up+SwiGLU -> 9-SG parallel down+combine[+HC_INJECT]）
        if (L == 1 && x.dtype() == mx::bfloat16 && cfg_.get_int("num_experts", 256) == 256 &&
            mp.gate.dw && mp.gate.dw->dtype() == mx::bfloat16 &&
            mp.fused_switch_gu && mp.switch_gu_fused.has_value() && mp.switch_down &&
            mp.shared_gu.fused && mp.shared_gu.fused_qw.has_value() &&
            mp.shared_down.qw && mp.shared_gate_bf16.has_value() &&
            mp.switch_gu_fused->bits == 8 && mp.switch_gu_fused->mode == "affine" &&
            mp.switch_gu_fused->scales.dtype() == mx::bfloat16 &&
            mp.switch_down->bits == 8 && mp.switch_down->mode == "affine" &&
            mp.switch_down->scales.dtype() == mx::bfloat16 &&
            mp.shared_gu.fused_qw->bits == 8 && mp.shared_gu.fused_qw->mode == "affine" &&
            mp.shared_gu.fused_qw->scales.dtype() == mx::bfloat16 &&
            mp.shared_down.qw->bits == 8 && mp.shared_down.qw->mode == "affine" &&
            mp.shared_down.qw->scales.dtype() == mx::bfloat16 &&
            (D % 256 == 0)) {
            const auto& qr_gu = *mp.switch_gu_fused;
            const auto& qs_gu = *mp.shared_gu.fused_qw;
            const auto& qr_dn = *mp.switch_down;
            const auto& qs_dn = *mp.shared_down.qw;
            const int inter = qr_gu.out_features / 2;
            if (qs_gu.out_features == 2 * inter && inter == 512) {
                mx::array logits = kernel_router_gemv_(
                    {x, *mp.gate.dw},
                    {{1, 1, cfg_.get_int("num_experts", 256)}},
                    {mx::bfloat16},
                    {128, cfg_.get_int("num_experts", 256) / 4, 1},
                    {128, 1, 1},
                    {{"D", D}},
                    std::nullopt, false, {})[0];
                auto st1 = kernel_moe_qmv_gu_swiglu_(
                    {x, logits, qr_gu.w, qr_gu.scales, qr_gu.biases,
                     qs_gu.w, qs_gu.scales, qs_gu.biases, *mp.shared_gate_bf16},
                    {{K + 1, inter}, {1, 1, 1}, {K}, {K}},
                    {mx::bfloat16, mx::bfloat16, mx::uint32, mx::bfloat16},
                    {128, inter / 8, K + 1},
                    {128, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"K_EXP", K},
                     {"GS_R", qr_gu.group_size}, {"GS_S", qs_gu.group_size},
                     {"NORM_TOPK", cfg_.get_bool("norm_topk_prob", true)}},
                    std::nullopt, false, {});
                const int tg2 = (K + 1) * 32;
                const int hc  = std::max(1, cfg_.get_int("hc_count", 1));
                if (hc_fuse && hc == 4 && D == 2048) {
                    auto res = kernel_moe_qmv_down_combine_hc_(
                        {st1[0], st1[2], st1[3], st1[1],
                         qr_dn.w, qr_dn.scales, qr_dn.biases,
                         qs_dn.w, qs_dn.scales, qs_dn.biases,
                         *hc_fuse->hyper_in, *hc_fuse->inj_w},
                        {{1, 1, hc * D}, {hc, D / 4}},
                        {mx::bfloat16, mx::float32},
                        {tg2, D / 4, 1},
                        {tg2, 1, 1},
                        {{"D", D}, {"INTER", inter}, {"K_EXP", K},
                         {"GS_R", qr_dn.group_size}, {"GS_S", qs_dn.group_size}, {"HC", hc}},
                        std::nullopt, false, {});
                    *hc_fuse->hyper_out_slot = std::move(res[0]);
                    *hc_fuse->part_sq_slot   = std::move(res[1]);
                    return mx::array(0.0f);
                }
                if (hc_fuse) hc_fuse->part_sq_slot->reset();
                return kernel_moe_qmv_down_combine_(
                    {st1[0], st1[2], st1[3], st1[1],
                     qr_dn.w, qr_dn.scales, qr_dn.biases,
                     qs_dn.w, qs_dn.scales, qs_dn.biases},
                    {{1, 1, D}},
                    {mx::bfloat16},
                    {tg2, D / 4, 1},
                    {tg2, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"K_EXP", K},
                     {"GS_R", qr_dn.group_size}, {"GS_S", qs_dn.group_size}},
                    std::nullopt, false, {})[0];
            }
        }
        if (hc_fuse) hc_fuse->part_sq_slot->reset();

        // 1b. MTP Verify (L=2..4) 专家去重融合路径：跨 token 合并重复专家，唯一专家权重仅从 DRAM 读 1 次！
        if (L >= 2 && L <= 4 && x.dtype() == mx::bfloat16 && cfg_.get_int("num_experts", 256) == 256 &&
            mp.gate.dw && mp.gate.dw->dtype() == mx::bfloat16 &&
            mp.fused_switch_gu && mp.switch_gu_fused.has_value() && mp.switch_down &&
            mp.shared_gu.fused && mp.shared_gu.fused_qw.has_value() &&
            mp.shared_down.qw && mp.shared_gate_bf16.has_value() &&
            mp.switch_gu_fused->bits == 8 && mp.switch_gu_fused->mode == "affine" &&
            mp.switch_gu_fused->scales.dtype() == mx::bfloat16 &&
            mp.switch_down->bits == 8 && mp.switch_down->mode == "affine" &&
            mp.switch_down->scales.dtype() == mx::bfloat16 &&
            mp.shared_gu.fused_qw->bits == 8 && mp.shared_gu.fused_qw->mode == "affine" &&
            mp.shared_gu.fused_qw->scales.dtype() == mx::bfloat16 &&
            mp.shared_down.qw->bits == 8 && mp.shared_down.qw->mode == "affine" &&
            mp.shared_down.qw->scales.dtype() == mx::bfloat16 &&
            (D % 256 == 0)) {
            const auto& qr_gu = *mp.switch_gu_fused;
            const auto& qs_gu = *mp.shared_gu.fused_qw;
            const auto& qr_dn = *mp.switch_down;
            const auto& qs_dn = *mp.shared_down.qw;
            const int inter = qr_gu.out_features / 2;
            if (qs_gu.out_features == 2 * inter && inter == 512) {
                const int max_u = L * K;
                mx::array logits = mp.gate.apply(x); // [1, L, 256]
                auto dd = kernel_moe_dedup_router_(
                    {logits},
                    {{max_u}, {max_u}, {max_u * 4}, {1}},
                    {mx::uint32, mx::uint32, mx::float32, mx::uint32},
                    {cfg_.get_int("num_experts", 256), 1, 1},
                    {cfg_.get_int("num_experts", 256), 1, 1},
                    {{"E", cfg_.get_int("num_experts", 256)}, {"K_EXP", K}, {"L_TOK", L},
                     {"MAX_U", max_u}, {"NORM_TOPK", cfg_.get_bool("norm_topk_prob", true)}},
                    std::nullopt, false, {});
                auto st1 = kernel_moe_batch_gu_swiglu_(
                    {x, dd[0], dd[1],
                     qr_gu.w, qr_gu.scales, qr_gu.biases,
                     qs_gu.w, qs_gu.scales, qs_gu.biases, *mp.shared_gate_bf16},
                    {{max_u + 1, 4, inter}, {L}},
                    {mx::bfloat16, mx::bfloat16},
                    {128, inter / 4, max_u + 1},
                    {128, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"GS_R", qr_gu.group_size},
                     {"GS_S", qs_gu.group_size}, {"L_TOK", L}, {"MAX_U", max_u}},
                    std::nullopt, false, {});
                if (hc_fuse) hc_fuse->part_sq_slot->reset();
                return kernel_moe_batch_down_combine_(
                    {st1[0], dd[0], dd[1], dd[2], dd[3], st1[1],
                     qr_dn.w, qr_dn.scales, qr_dn.biases,
                     qs_dn.w, qs_dn.scales, qs_dn.biases},
                    {{1, L, D}},
                    {mx::bfloat16},
                    {256, D, 1},
                    {256, 1, 1},
                    {{"D", D}, {"INTER", inter}, {"GS_R", qr_dn.group_size},
                     {"GS_S", qs_dn.group_size}, {"L_TOK", L}, {"MAX_U", max_u}},
                    std::nullopt, false, {})[0];
            }
        }

        // 2. Prefill / 通用 Router: 单核融合 FP32 softmax + top-K 选择 + 归一化
        mx::array logits = mp.gate.apply(x); // [1, L, E]
        mx::array inds   = mx::array(0);
        mx::array scores = mx::array(0.0f);
        if (cfg_.get_int("num_experts", 256) == 256 && logits.dtype() == mx::bfloat16) {
            auto routed_idx = kernel_moe_router_(
                {logits},
                {{1, L, K}, {1, L, K}},
                {mx::uint32, x.dtype()},
                {cfg_.get_int("num_experts", 256), L, 1},
                {cfg_.get_int("num_experts", 256), 1, 1},
                {{"E", cfg_.get_int("num_experts", 256)}, {"K", K}, {"NORM_TOPK", cfg_.get_bool("norm_topk_prob", true)}},
                std::nullopt, false, {});
            inds   = std::move(routed_idx[0]);
            scores = std::move(routed_idx[1]);
        } else {
            mx::array probs = mx::softmax(logits, -1, /*precise=*/true);
            inds   = mx::slice(mx::argpartition(probs, -K, -1), {0, 0, cfg_.get_int("num_experts", 256) - K}, {1, L, cfg_.get_int("num_experts", 256)});
            scores = mx::take_along_axis(probs, inds, -1);
            if (cfg_.get_bool("norm_topk_prob", true)) {
                scores = mx::divide(scores, mx::sum(scores, -1, true));
            }
        }

        // 3. Prefill / 通用 Routed SwitchGLU via mx::gather_qmm（Prefill >= 64 路由时先排序激活 NAX gather_qmm_rhs）
        mx::array moe_out = mx::array(0.0f);
        const bool do_sort = (L * K >= 64);

        auto run_sw_gu = [&](const mx::array& xin, const mx::array& ridx, bool sorted) -> std::pair<mx::array, mx::array> {
            if (mp.fused_switch_gu && mp.switch_gu_fused.has_value()) {
                const auto& q = *mp.switch_gu_fused;
                mx::array gu = mx::gather_qmm(xin, q.w, q.scales, q.biases,
                                              std::nullopt, ridx, true, q.group_size, q.bits, q.mode,
                                              std::nullopt, sorted);
                auto parts = mx::split(gu, 2, -1);
                return {std::move(parts[0]), std::move(parts[1])};
            }
            const auto& qg = *mp.switch_gate;
            const auto& qu = *mp.switch_up;
            mx::array g = mx::gather_qmm(xin, qg.w, qg.scales, qg.biases,
                                         std::nullopt, ridx, true, qg.group_size, qg.bits, qg.mode,
                                         std::nullopt, sorted);
            mx::array u = mx::gather_qmm(xin, qu.w, qu.scales, qu.biases,
                                         std::nullopt, ridx, true, qu.group_size, qu.bits, qu.mode,
                                         std::nullopt, sorted);
            return {std::move(g), std::move(u)};
        };

        const auto& qd = *mp.switch_down;
        if (do_sort) {
            mx::array flat_inds = mx::reshape(inds, {L * K});
            mx::array order     = mx::argsort(flat_inds);
            mx::array inv_order = mx::argsort(order);
            mx::array tok_order = mx::floor_divide(order, mx::array(K, order.dtype()));
            mx::array x_sorted  = mx::expand_dims(mx::take(mx::reshape(x, {L, D}), tok_order, 0), 1); // [L*K, 1, D]
            mx::array idx_sorted = mx::take(flat_inds, order, 0);

            auto [g, u] = run_sw_gu(x_sorted, idx_sorted, true);
            mx::array act = compiled_swiglu_({g, u})[0];
            mx::array y = mx::gather_qmm(act, qd.w, qd.scales, qd.biases,
                                         std::nullopt, idx_sorted, true, qd.group_size, qd.bits, qd.mode,
                                         std::nullopt, true);
            y = mx::take(y, inv_order, 0);
            moe_out = mx::reshape(y, {1, L, K, D});
        } else {
            mx::array x_exp = mx::reshape(x, {1, L, 1, 1, D});
            auto [g, u] = run_sw_gu(x_exp, inds, false);
            mx::array act = compiled_swiglu_({g, u})[0];
            mx::array y = mx::gather_qmm(act, qd.w, qd.scales, qd.biases,
                                         std::nullopt, inds, true, qd.group_size, qd.bits, qd.mode,
                                         std::nullopt, false);
            moe_out = mx::squeeze(y, -2); // [1, L, K, D]
        }

        // 3. Gated Shared Expert（gate+up 严格 N=1024 64 对齐 + 单核共享门控 + 单核 MoE 融合输出）
        auto sh_gu = mp.shared_gu.apply(x);
        mx::array sh_act   = compiled_swiglu_({sh_gu[0], sh_gu[1]})[0];
        mx::array sh_out   = mp.shared_down.apply(sh_act);
        mx::array sh_scale = mp.shared_gate_bf16.has_value()
                                 ? run_small_proj_gate(x, *mp.shared_gate_bf16, /*is_hc=*/false)
                                 : mx::sigmoid(mp.shared_gate_ref.apply(x));

        mx::array scores_bf16 = (scores.dtype() == x.dtype()) ? scores : mx::astype(scores, x.dtype());
        return kernel_moe_combine_(
            {moe_out, scores_bf16, sh_scale, sh_out},
            {{1, L, D}},
            {x.dtype()},
            {L * D, 1, 1},
            {256, 1, 1},
            {{"K", K}, {"D", D}},
            std::nullopt, false, {})[0];
    }

    void run_hc_pre_mix_body(const HcPreMixPlan& hp,
                             const mx::array&    normed,
                             int                 L,
                             int                 out_slot,
                             int                 out2_slot,
                             std::vector<std::optional<mx::array>>& slots) {
        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        const int d  = cfg_.get_int("n_embd", 0);
        const int hc_d = hc * d;

        if (L == 1 && normed.dtype() == mx::bfloat16 &&
            hp.down.qw && hp.down.qw->bits == 8 && hp.down.qw->mode == "affine" &&
            hp.down.qw->scales.dtype() == mx::bfloat16 && (hc_d % 2048 == 0) &&
            (hp.down.qw->out_features % 4 == 0) &&
            hp.up.qw && hp.up.qw->bits == 8 && hp.up.qw->mode == "affine" &&
            hp.up.qw->scales.dtype() == mx::bfloat16 &&
            hp.up.qw->in_features == 256 && (d % 4 == 0) &&
            (out2_slot < 0 || hp.inject_w_bf16.has_value())) {
            const bool has_inj = (out2_slot >= 0);
            const int  n_down  = hp.down.qw->out_features;
            const mx::array& inj_arg = has_inj ? *hp.inject_w_bf16 : normed;
            auto d_res = kernel_hc_down_act_inj_(
                {normed, hp.down.qw->w, hp.down.qw->scales, hp.down.qw->biases, inj_arg},
                {{1, 1, n_down}, {1, 1, hc}},
                {mx::bfloat16, mx::bfloat16},
                {256, n_down + (has_inj ? hc : 0), 1},
                {256, 1, 1},
                {{"K", hc_d}, {"N_DOWN", n_down}, {"GS", hp.down.qw->group_size},
                 {"HC", hc}, {"HAS_INJ", has_inj}},
                std::nullopt, false, {});
            if (has_inj) {
                slots[static_cast<size_t>(out2_slot)] = std::move(d_res[1]);
            }
            slots[static_cast<size_t>(out_slot)] = kernel_hc_up_mix_(
                {d_res[0], normed, hp.up.qw->w, hp.up.qw->scales, hp.up.qw->biases},
                {{1, 1, d}},
                {mx::bfloat16},
                {128, d / 4, 1},
                {128, 1, 1},
                {{"K", hp.up.qw->in_features}, {"D", d}, {"HC", hc}, {"GS", hp.up.qw->group_size}},
                std::nullopt, false, {})[0];
            return;
        }

        if (L >= 2 && L <= 4 && normed.dtype() == mx::bfloat16 &&
            hp.down.qw && hp.down.qw->bits == 8 && hp.down.qw->mode == "affine" &&
            hp.down.qw->scales.dtype() == mx::bfloat16 && (hc_d % 2048 == 0) &&
            (hp.down.qw->out_features % 4 == 0) &&
            hp.up.qw && hp.up.qw->bits == 8 && hp.up.qw->mode == "affine" &&
            hp.up.qw->scales.dtype() == mx::bfloat16 &&
            hp.up.qw->in_features == 256 && (d % 4 == 0) &&
            (out2_slot < 0 || hp.inject_w_bf16.has_value())) {
            const bool has_inj = (out2_slot >= 0);
            const int  n_down  = hp.down.qw->out_features;
            const mx::array& inj_arg = has_inj ? *hp.inject_w_bf16 : normed;
            auto d_res = kernel_hc_down_act_inj_batch_(
                {normed, hp.down.qw->w, hp.down.qw->scales, hp.down.qw->biases, inj_arg},
                {{1, L, n_down}, {1, L, hc}},
                {mx::bfloat16, mx::bfloat16},
                {256, n_down + (has_inj ? hc : 0), 1},
                {256, 1, 1},
                {{"K", hc_d}, {"N_DOWN", n_down}, {"GS", hp.down.qw->group_size},
                 {"HC", hc}, {"HAS_INJ", has_inj}, {"L_TOK", L}},
                std::nullopt, false, {});
            if (has_inj) {
                slots[static_cast<size_t>(out2_slot)] = std::move(d_res[1]);
            }
            slots[static_cast<size_t>(out_slot)] = kernel_hc_up_mix_batch_(
                {d_res[0], normed, hp.up.qw->w, hp.up.qw->scales, hp.up.qw->biases},
                {{1, L, d}},
                {mx::bfloat16},
                {128, d / 4, 1},
                {128, 1, 1},
                {{"K", hp.up.qw->in_features}, {"D", d}, {"HC", hc},
                 {"GS", hp.up.qw->group_size}, {"L_TOK", L}},
                std::nullopt, false, {})[0];
            return;
        }

        mx::array mix    = compiled_hc_activate_({hp.down.apply(normed)})[0];
        mx::array up_out = hp.up.apply(mix);
        slots[static_cast<size_t>(out_slot)] = kernel_hc_mix_(
            {up_out, normed},
            {{1, L, d}},
            {normed.dtype()},
            {L * d, 1, 1},
            {256, 1, 1},
            {{"HC", hc}, {"D", d}},
            std::nullopt, false, {})[0];
        if (out2_slot >= 0) {
            if (hp.inject_w_bf16.has_value()) {
                slots[static_cast<size_t>(out2_slot)] = run_small_proj_gate(normed, *hp.inject_w_bf16, /*is_hc=*/true);
            } else if (hp.inject.valid()) {
                slots[static_cast<size_t>(out2_slot)] = compiled_hc_inject_gate_({hp.inject.apply(normed)})[0];
            }
        }
    }

    void run_hc_pre_mix_otf(const HcPreMixPlan& hp,
                            const mx::array&    new_hyper,
                            const mx::array&    part_sq,
                            int                 out_slot,
                            int                 out2_slot,
                            std::vector<std::optional<mx::array>>& slots) {
        const int hc   = std::max(1, cfg_.get_int("hc_count", 1));
        const int d    = cfg_.get_int("n_embd", 0);
        const int hc_d = hc * d;
        const bool has_inj = (out2_slot >= 0);
        const int  n_down  = hp.down.qw->out_features;
        const mx::array& inj_arg = has_inj ? *hp.inject_w_bf16 : new_hyper;

        auto d_res = kernel_hc_down_act_inj_otf_(
            {new_hyper, part_sq, hp.norm_w1, eps_arr_,
             hp.down.qw->w, hp.down.qw->scales, hp.down.qw->biases, inj_arg},
            {{1, 1, n_down}, {1, 1, hc}, {hc}},
            {mx::bfloat16, mx::bfloat16, mx::float32},
            {256, n_down + (has_inj ? hc : 0), 1},
            {256, 1, 1},
            {{"K", hc_d}, {"D", d}, {"N_DOWN", n_down}, {"GS", hp.down.qw->group_size},
             {"HC", hc}, {"HAS_INJ", has_inj}},
            std::nullopt, false, {});
        if (has_inj) {
            slots[static_cast<size_t>(out2_slot)] = std::move(d_res[1]);
        }
        slots[static_cast<size_t>(out_slot)] = kernel_hc_up_mix_otf_(
            {d_res[0], new_hyper, d_res[2], hp.norm_w1,
             hp.up.qw->w, hp.up.qw->scales, hp.up.qw->biases},
            {{1, 1, d}},
            {mx::bfloat16},
            {128, d / 4, 1},
            {128, 1, 1},
            {{"K", hp.up.qw->in_features}, {"D", d}, {"HC", hc}, {"GS", hp.up.qw->group_size}},
            std::nullopt, false, {})[0];
    }

    void run_llm_plan_range(const CompiledIR&                      compiled,
                            std::vector<std::optional<mx::array>>& slots,
                            size_t                                 start_sidx,
                            size_t                                 end_sidx,
                            const std::vector<int32_t>*            host_tokens,
                            int                                    n_past,
                            int&                                   n_tokens,
                            bool                                   can_slice_tail,
                            bool                                   save_verify = false) {
        const int   head_dim      = cached_head_dim_;
        const float attn_scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int   total_end_all = n_past + n_tokens;

        for (size_t sidx = start_sidx; sidx < end_sidx; ++sidx) {
            if (can_slice_tail && static_cast<int>(sidx) == plan_slice_step_idx_) {
                for (int sid : slice_live_slot_ids_) {
                    auto& opt = slots[static_cast<size_t>(sid)];
                    if (!opt.has_value()) continue;
                    if (opt->ndim() == 3 && opt->shape(1) == n_tokens) {
                        opt = mx::slice(*opt, {0, n_tokens - 1, 0}, {1, n_tokens, opt->shape(2)});
                    } else if (opt->ndim() == 4 && opt->shape(2) == n_tokens) {
                        opt = mx::slice(*opt, {0, 0, n_tokens - 1, 0},
                                        {opt->shape(0), opt->shape(1), n_tokens, opt->shape(3)});
                    }
                }
                n_tokens = 1;
            }

            const CompiledStep& st = plan_[sidx];
            if (st.kind == StepKind::FusedLinear) {
                const auto& fl = fused_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::quantized_matmul(
                    x, fl.qw.w, fl.qw.scales, fl.qw.biases,
                    true, fl.qw.group_size, fl.qw.bits, fl.qw.mode);
                if (fl.bias.has_value()) {
                    merged = mx::add(merged, *fl.bias);
                }
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedDenseLinear) {
                const auto& fl = fused_dense_linears_[st.fused_idx];
                const mx::array& x = *slots[static_cast<size_t>(fl.in_slot)];
                mx::array merged = mx::matmul(x, mx::transpose(fl.w));
                if (fl.bias.has_value()) {
                    merged = mx::add(merged, *fl.bias);
                }
                auto parts = (fl.uniform_splits > 0)
                                 ? mx::split(merged, fl.uniform_splits, -1)
                                 : mx::split(merged, fl.split_indices, -1);
                for (size_t k = 0; k < fl.out_slots.size(); ++k) {
                    slots[static_cast<size_t>(fl.out_slots[k])] = std::move(parts[k]);
                }
                continue;
            }

            if (st.kind == StepKind::FusedResidualRmsNorm) {
                auto res = compiled_add_rmsnorm_({
                    *slots[static_cast<size_t>(st.in0)],
                    *slots[static_cast<size_t>(st.in1)],
                    *st.dw
                });
                slots[static_cast<size_t>(st.out)]  = std::move(res[0]);
                slots[static_cast<size_t>(st.out2)] = std::move(res[1]);
                continue;
            }

            if (st.kind == StepKind::FusedHcInjectPreMix) {
                const auto& hp = hc_plans_[st.fused_idx];
                if (n_tokens == 1 && st.hc_from_part_sq &&
                    part_sq_slot_id_ >= 0 && slots[static_cast<size_t>(part_sq_slot_id_)].has_value()) {
                    run_hc_pre_mix_otf(hp,
                                       *slots[static_cast<size_t>(st.out3)],
                                       *slots[static_cast<size_t>(part_sq_slot_id_)],
                                       st.out, st.out2, slots);
                    slots[static_cast<size_t>(part_sq_slot_id_)].reset();
                    continue;
                }
                const mx::array& hyper_in = *slots[static_cast<size_t>(st.in0)];
                const int L  = hyper_in.shape(1);
                const int hc = cached_hc_count_;
                const int d  = cached_n_embd_;
                auto res = kernel_hc_inject_rmsnorm_(
                    {hyper_in,
                     *slots[static_cast<size_t>(st.in1)],
                     *slots[static_cast<size_t>(st.in2)],
                     hp.norm_w1,
                     eps_arr_},
                    {{1, L, hc * d}, {1, L, hc * d}},
                    {hyper_in.dtype(), hyper_in.dtype()},
                    {256, L * hc, 1},
                    {256, 1, 1},
                    {{"D", d}, {"G", hc}, {"TG", 256}},
                    std::nullopt, false, {});
                slots[static_cast<size_t>(st.out3)] = std::move(res[0]);
                run_hc_pre_mix_body(hp, res[1], L, st.out, st.out2, slots);
                continue;
            }

            if (st.kind == StepKind::FusedElemChain) {
                const auto& cp = elem_chain_plans_[st.fused_idx];
                mx::array v = *slots[static_cast<size_t>(cp.in_slot)];
                for (int oi = cp.op_begin; oi < cp.op_end; ++oi) {
                    const mx::array* w = cp.weights[static_cast<size_t>(oi - cp.op_begin)];
                    v = apply_pointwise_mlx(v, compiled.ir.ops[static_cast<size_t>(oi)], w);
                }
                slots[static_cast<size_t>(cp.out_slot)] = std::move(v);
                continue;
            }

            if (st.kind == StepKind::FusedMoeRouterTopK) {
                const auto& rp = router_topk_plans_[st.fused_idx];
                mx::array v = *slots[static_cast<size_t>(rp.in_slot)];
                for (int oi = rp.op_begin; oi < rp.op_end - 1; ++oi) {
                    const mx::array* w = rp.weights[static_cast<size_t>(oi - rp.op_begin)];
                    v = apply_router_step_mlx(v, compiled.ir.ops[static_cast<size_t>(oi)], w);
                }
                auto [probs, inds] = apply_topk_mlx(v, compiled.ir.ops[static_cast<size_t>(rp.op_end - 1)]);
                slots[static_cast<size_t>(rp.probs_slot)] = std::move(probs);
                if (rp.idx_slot >= 0) slots[static_cast<size_t>(rp.idx_slot)] = std::move(inds);
                continue;
            }

            const OpNode&      orig = compiled.ir.ops[st.orig_op_idx];
            const OpShapeInfo& sh   = compiled.op_shapes[st.orig_op_idx];

            switch (st.op) {
                case OpType::EMBEDDING: {
                    const mx::array& ids = *slots[static_cast<size_t>(st.in0)];
                    if (st.qw) {
                        mx::array emb = mx::dequantize(mx::take(st.qw->w, ids, 0),
                                                       mx::take(st.qw->scales, ids, 0),
                                                       mx::take(st.qw->biases, ids, 0),
                                                       st.qw->group_size, st.qw->bits, st.qw->mode);
                        slots[static_cast<size_t>(st.out)] = mx::expand_dims(emb, 0);
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::expand_dims(mx::take(*st.dw, ids, 0), 0);
                    }
                    break;
                }
                case OpType::RMS_NORM: {
                    const mx::array& in = *slots[static_cast<size_t>(st.in0)];
                    const float eps = (sh.eps > 0.0f) ? sh.eps : cached_rms_eps_;
                    std::optional<mx::array> w_opt = st.dw ? std::optional<mx::array>(*st.dw) : std::nullopt;
                    const int last_d = in.shape(-1);
                    const int ndim_w = w_opt ? w_opt->shape(0)
                                             : ((orig.attr.head_dim > 0) ? orig.attr.head_dim : last_d);
                    if (ndim_w > 0 && last_d > ndim_w && (last_d % ndim_w) == 0 && in.ndim() == 3) {
                        const int ng = last_d / ndim_w;
                        mx::array x4 = mx::reshape(in, {1, in.shape(1), ng, ndim_w});
                        mx::array y4 = mx::fast::rms_norm(x4, w_opt, eps);
                        slots[static_cast<size_t>(st.out)] = mx::reshape(y4, {1, in.shape(1), last_d});
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::fast::rms_norm(in, w_opt, eps);
                    }
                    break;
                }
                case OpType::LINEAR: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::array out = st.qw
                        ? mx::quantized_matmul(x, st.qw->w, st.qw->scales, st.qw->biases,
                                               true, st.qw->group_size, st.qw->bits, st.qw->mode)
                        : mx::matmul(x, mx::transpose(*st.dw));
                    if (st.dbias) out = mx::add(out, *st.dbias);
                    slots[static_cast<size_t>(st.out)] = std::move(out);
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const mx::array& in = *slots[static_cast<size_t>(st.in0)];
                    const int hd = (sh.head_dim > 0) ? sh.head_dim : head_dim;
                    const int n_h = (sh.n_head > 0) ? sh.n_head : (in.shape(-1) / std::max(1, hd));
                    const float rbase = (sh.rope_base > 0.0f) ? sh.rope_base : cached_rope_base_;
                    if (orig.attr.rope_2d) {
                        slots[static_cast<size_t>(st.out)] = apply_rope_2d_mlx(in, orig, hd, n_h, rbase, st.dw);
                        break;
                    }
                    const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * orig.attr.rope_rotary)));
                    mx::array x4 = mx::transpose(mx::reshape(in, {1, n_tokens, n_h, hd}), {0, 2, 1, 3});
                    const bool traditional = orig.attr.rope_interleaved;
                    if (st.dw) {
                        slots[static_cast<size_t>(st.out)] =
                            mx::fast::rope(x4, rope_dims, traditional, std::nullopt, 1.0f, n_past, *st.dw);
                    } else {
                        slots[static_cast<size_t>(st.out)] =
                            mx::fast::rope(x4, rope_dims, traditional, rbase, 1.0f, n_past);
                    }
                    break;
                }
                case OpType::CACHE_APPEND: {
                    slots[static_cast<size_t>(st.out)] =
                        update_cache_append(*st.cache, st.layer_idx, *slots[static_cast<size_t>(st.in0)], n_tokens, n_past);
                    break;
                }
                case OpType::CACHE_RING: {
                    slots[static_cast<size_t>(st.out)] =
                        update_cache_ring(*st.cache, st.layer_idx, *slots[static_cast<size_t>(st.in0)], n_tokens, n_past);
                    break;
                }
                case OpType::CACHE_SET: {
                    slots[static_cast<size_t>(st.out)] =
                        update_cache_set(*st.cache, st.layer_idx, *slots[static_cast<size_t>(st.in0)], n_tokens);
                    break;
                }
                case OpType::GQA_ATTENTION: {
                    const int hd   = (sh.head_dim > 0) ? sh.head_dim : head_dim;
                    const int n_h  = (sh.n_head > 0) ? sh.n_head : std::max(1, cached_n_head_);
                    const int n_kv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, cached_n_head_kv_);
                    const int out_d = (sh.out_dim > 0) ? sh.out_dim : (n_h * hd);
                    const float sc = (sh.scale > 0.0f) ? sh.scale : attn_scale;
                    const int rlen = (orig.attr.ring_len > 0) ? orig.attr.ring_len : sh.ring_len;
                    const float cap = (sh.softcap > 0.0f) ? sh.softcap : orig.attr.softcap;
                    auto ensure4 = [&](const mx::array& t, int heads) {
                        if (t.ndim() == 4) return t;
                        return mx::transpose(mx::reshape(t, {1, t.shape(1), heads, hd}), {0, 2, 1, 3});
                    };
                    mx::array q4 = ensure4(*slots[static_cast<size_t>(st.in0)], n_h);
                    mx::array k4 = ensure4(*slots[static_cast<size_t>(st.in1)], n_kv);
                    mx::array v4 = ensure4(*slots[static_cast<size_t>(st.in2)], n_kv);
                    if (rlen > 0 && cap <= 0.0f && n_tokens == 1) {
                        mx::array k_use = k4;
                        mx::array v_use = v4;
                        const int k_dim2    = k4.shape(2);
                        const int total_end = total_end_all;
                        if (k_dim2 > rlen) {
                            const int s0 = k_dim2 - rlen;
                            k_use = mx::slice(k4, {0, 0, s0, 0}, {1, n_kv, k_dim2, hd});
                            v_use = mx::slice(v4, {0, 0, s0, 0}, {1, n_kv, k_dim2, hd});
                        } else if (total_end < k_dim2) {
                            k_use = mx::slice(k4, {0, 0, 0, 0}, {1, n_kv, total_end, hd});
                            v_use = mx::slice(v4, {0, 0, 0, 0}, {1, n_kv, total_end, hd});
                        }
                        mx::array attn = mx::fast::scaled_dot_product_attention(q4, k_use, v_use, sc, -1, "");
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, 1, out_d});
                    } else if (rlen > 0 || cap > 0.0f) {
                        mx::array k_use = k4;
                        mx::array v_use = v4;
                        const int eff_n_past = total_end_all - n_tokens;
                        int k_start = 0;
                        int k_len   = k4.shape(2);
                        if (rlen > 0) {
                            const int total_end = total_end_all;
                            k_start = std::max(0, eff_n_past + 1 - rlen);
                            k_len   = std::max(1, total_end - k_start);
                            std::vector<int32_t> take_idx(static_cast<size_t>(k_len));
                            for (int ji = 0; ji < k_len; ++ji) {
                                take_idx[static_cast<size_t>(ji)] = (k_start + ji) % rlen;
                            }
                            mx::array tidx(take_idx.data(), {k_len}, mx::int32);
                            k_use = mx::take(k4, tidx, 2);
                            v_use = mx::take(v4, tidx, 2);
                        }
                        if (n_h != n_kv) {
                            const int grp = std::max(1, n_h / std::max(1, n_kv));
                            k_use = mx::repeat(k_use, grp, 1);
                            v_use = mx::repeat(v_use, grp, 1);
                        }
                        mx::array scores = mx::multiply(mx::matmul(mx::astype(q4, mx::float32),
                                                                   mx::swapaxes(mx::astype(k_use, mx::float32), -1, -2)),
                                                        mx::array(sc, mx::float32));
                        if (cap > 0.0f) {
                            mx::array ca = mx::array(cap, mx::float32);
                            scores = mx::multiply(ca, mx::tanh(mx::divide(scores, ca)));
                        }
                        if (n_tokens > 1) {
                            std::vector<float> mask_h(static_cast<size_t>(n_tokens) * static_cast<size_t>(k_len), -1e9f);
                            for (int qi = 0; qi < n_tokens; ++qi) {
                                const int q_pos = eff_n_past + qi;
                                const int lo    = (rlen > 0) ? std::max(0, q_pos + 1 - rlen) : 0;
                                for (int ji = 0; ji < k_len; ++ji) {
                                    const int k_pos = k_start + ji;
                                    if (k_pos >= lo && k_pos <= q_pos) {
                                        mask_h[static_cast<size_t>(qi) * static_cast<size_t>(k_len) + static_cast<size_t>(ji)] = 0.0f;
                                    }
                                }
                            }
                            mx::array m_arr(mask_h.data(), {1, 1, n_tokens, k_len}, mx::float32);
                            scores = mx::add(scores, m_arr);
                        }
                        mx::array probs = mx::softmax(scores, -1, /*precise=*/true);
                        mx::array attn  = mx::astype(mx::matmul(probs, mx::astype(v_use, mx::float32)), q4.dtype());
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n_tokens, out_d});
                    } else {
                        mx::array attn = mx::fast::scaled_dot_product_attention(
                            q4, k4, v4, sc, -1, n_tokens > 1 ? "causal" : "");
                        slots[static_cast<size_t>(st.out)] =
                            mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n_tokens, out_d});
                    }
                    break;
                }
                case OpType::BIDIR_ATTENTION: {
                    const int hd  = (sh.head_dim > 0) ? sh.head_dim : head_dim;
                    const int n_h = (sh.n_head > 0) ? sh.n_head : std::max(1, cached_n_head_);
                    const float sc = (sh.scale > 0.0f) ? sh.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                    auto ensure4 = [&](const mx::array& t) {
                        if (t.ndim() == 4) return t;
                        return mx::transpose(mx::reshape(t, {1, t.shape(1), n_h, hd}), {0, 2, 1, 3});
                    };
                    mx::array q4 = ensure4(*slots[static_cast<size_t>(st.in0)]);
                    mx::array k4 = ensure4(*slots[static_cast<size_t>(st.in1)]);
                    mx::array v4 = ensure4(*slots[static_cast<size_t>(st.in2)]);
                    mx::array attn = mx::fast::scaled_dot_product_attention(q4, k4, v4, sc, -1, "");
                    slots[static_cast<size_t>(st.out)] =
                        mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, q4.shape(2), n_h * hd});
                    break;
                }
                case OpType::SWIGLU: {
                    slots[static_cast<size_t>(st.out)] = compiled_swiglu_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)]
                    })[0];
                    break;
                }
                case OpType::GEGLU: {
                    const mx::array& g = *slots[static_cast<size_t>(st.in0)];
                    const mx::array& u = *slots[static_cast<size_t>(st.in1)];
                    mx::array half = mx::array(0.5f, g.dtype());
                    mx::array inv_sqrt2 = mx::array(0.70710678f, g.dtype());
                    mx::array ge = mx::multiply(mx::multiply(half, g),
                                                mx::add(mx::array(1.0f, g.dtype()), mx::erf(mx::multiply(g, inv_sqrt2))));
                    slots[static_cast<size_t>(st.out)] = mx::multiply(ge, u);
                    break;
                }
                case OpType::LAYER_NORM: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const float eps = (sh.eps > 0.0f) ? sh.eps : 1e-6f;
                    slots[static_cast<size_t>(st.out)] = mx::fast::layer_norm(
                        x,
                        st.dw ? std::optional<mx::array>(*st.dw) : std::nullopt,
                        st.dbias ? std::optional<mx::array>(*st.dbias) : std::nullopt,
                        eps);
                    break;
                }
                case OpType::SLICE_QKV: {
                    auto parts = mx::split(*slots[static_cast<size_t>(st.in0)], 3, -1);
                    slots[static_cast<size_t>(st.out)] = std::move(parts[0]);
                    if (st.out2 >= 0) slots[static_cast<size_t>(st.out2)] = std::move(parts[1]);
                    if (st.out3 >= 0) slots[static_cast<size_t>(st.out3)] = std::move(parts[2]);
                    break;
                }
                case OpType::SPATIAL_MERGE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const int d = x.shape(-1);
                    const int l = x.shape(1);
                    slots[static_cast<size_t>(st.out)] = mx::reshape(x, {1, std::max(1, l / 4), d * 4});
                    break;
                }
                case OpType::LOGIT_SOFTCAP: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                    mx::array ca = mx::array(cap, x.dtype());
                    slots[static_cast<size_t>(st.out)] = mx::multiply(ca, mx::tanh(mx::divide(x, ca)));
                    break;
                }
                case OpType::EW_MUL:
                case OpType::EW_ADD:
                case OpType::EW_SUB:
                case OpType::EW_DIV:
                case OpType::EW_MINMAX: {
                    const mx::array& a = *slots[static_cast<size_t>(st.in0)];
                    const mx::array* b = (st.in1 >= 0) ? &(*slots[static_cast<size_t>(st.in1)]) : st.dw;
                    if (b) {
                        slots[static_cast<size_t>(st.out)] = apply_binary_mlx(a, *b, st.op, orig.attr.is_min);
                    }
                    break;
                }
                case OpType::TANH:
                case OpType::EXP:
                case OpType::LOG:
                case OpType::SQRT:
                case OpType::RSQRT:
                case OpType::SQR:
                case OpType::ABS:
                case OpType::NEG:
                case OpType::COS:
                case OpType::SIN:
                case OpType::CLAMP:
                case OpType::SOFTPLUS:
                case OpType::ADD_SCALAR: {
                    slots[static_cast<size_t>(st.out)] = apply_pointwise_mlx(*slots[static_cast<size_t>(st.in0)], orig, st.dw);
                    break;
                }
                case OpType::REDUCE_MEAN:
                case OpType::REDUCE_SUM:
                case OpType::REDUCE_MAX: {
                    slots[static_cast<size_t>(st.out)] = apply_reduce_mlx(*slots[static_cast<size_t>(st.in0)], st.op, orig.attr.axis);
                    break;
                }
                case OpType::SOFTMAX: {
                    slots[static_cast<size_t>(st.out)] = apply_softmax_mlx(*slots[static_cast<size_t>(st.in0)], orig.attr.axis);
                    break;
                }
                case OpType::MATMUL: {
                    slots[static_cast<size_t>(st.out)] = apply_matmul_mlx(
                        *slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)], orig.attr.transpose_b);
                    break;
                }
                case OpType::CONCAT: {
                    std::vector<mx::array> ins;
                    ins.push_back(*slots[static_cast<size_t>(st.in0)]);
                    if (st.in1 >= 0) ins.push_back(*slots[static_cast<size_t>(st.in1)]);
                    if (st.in2 >= 0) ins.push_back(*slots[static_cast<size_t>(st.in2)]);
                    slots[static_cast<size_t>(st.out)] = apply_concat_mlx(ins, orig.attr.axis);
                    break;
                }
                case OpType::REPEAT: {
                    slots[static_cast<size_t>(st.out)] = apply_repeat_mlx(*slots[static_cast<size_t>(st.in0)], orig);
                    break;
                }
                case OpType::WHERE: {
                    const mx::array* tv = (st.in1 >= 0) ? &(*slots[static_cast<size_t>(st.in1)]) : nullptr;
                    const mx::array* fv = (st.in2 >= 0) ? &(*slots[static_cast<size_t>(st.in2)]) : nullptr;
                    slots[static_cast<size_t>(st.out)] = apply_where_mlx(*slots[static_cast<size_t>(st.in0)], tv, fv, orig.attr.scalar);
                    break;
                }
                case OpType::CONV2D: {
                    slots[static_cast<size_t>(st.out)] = apply_conv2d_mlx(*slots[static_cast<size_t>(st.in0)], *st.dw, st.dbias, orig);
                    break;
                }
                case OpType::GROUP_NORM: {
                    slots[static_cast<size_t>(st.out)] = apply_group_norm_mlx(*slots[static_cast<size_t>(st.in0)], st.dw, st.dbias, orig);
                    break;
                }
                case OpType::SPATIAL_2D: {
                    slots[static_cast<size_t>(st.out)] = apply_spatial_2d_mlx(*slots[static_cast<size_t>(st.in0)], orig);
                    break;
                }
                case OpType::SCALE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    if (st.dw) {
                        slots[static_cast<size_t>(st.out)] = mx::multiply(x, *st.dw);
                    } else {
                        slots[static_cast<size_t>(st.out)] = mx::multiply(x, mx::array(orig.attr.scale, x.dtype()));
                    }
                    break;
                }
                case OpType::SLICE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::Shape s0(x.ndim(), 0);
                    mx::Shape s1 = x.shape();
                    s0.back() = orig.attr.slice_offset;
                    s1.back() = orig.attr.slice_offset + orig.attr.slice_len;
                    slots[static_cast<size_t>(st.out)] = mx::slice(x, s0, s1);
                    break;
                }
                case OpType::RELU: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    slots[static_cast<size_t>(st.out)] = mx::maximum(x, mx::array(0.0f, x.dtype()));
                    break;
                }
                case OpType::GELU: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    mx::array half = mx::array(0.5f, x.dtype());
                    mx::array inv_sqrt2 = mx::array(0.70710678f, x.dtype());
                    slots[static_cast<size_t>(st.out)] =
                        mx::multiply(mx::multiply(half, x),
                                     mx::add(mx::array(1.0f, x.dtype()), mx::erf(mx::multiply(x, inv_sqrt2))));
                    break;
                }
                case OpType::SILU: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    slots[static_cast<size_t>(st.out)] = mx::multiply(x, mx::sigmoid(x));
                    break;
                }
                case OpType::SIGMOID: {
                    slots[static_cast<size_t>(st.out)] = mx::sigmoid(*slots[static_cast<size_t>(st.in0)]);
                    break;
                }
                case OpType::CONV1D: {
                    const mx::array& xin = *slots[static_cast<size_t>(st.in0)];
                    mx::array w = *st.dw;
                    if (w.ndim() == 2) w = mx::reshape(w, {w.shape(0), 1, w.shape(1)});
                    mx::array y = mx::conv1d(xin, w,
                                             std::max(1, orig.attr.stride),
                                             std::max(0, orig.attr.padding),
                                             std::max(1, orig.attr.dilation),
                                             std::max(1, orig.attr.groups));
                    if (st.dbias) y = mx::add(y, *st.dbias);
                    slots[static_cast<size_t>(st.out)] = std::move(y);
                    break;
                }
                case OpType::CROSS_ATTENTION: {
                    const mx::array& q = *slots[static_cast<size_t>(st.in0)];
                    const mx::array& k = *slots[static_cast<size_t>(st.in1)];
                    const mx::array& v = *slots[static_cast<size_t>(st.in2)];
                    const int nh  = (sh.n_head > 0) ? sh.n_head : std::max(1, cached_n_head_);
                    const int hd  = (sh.head_dim > 0) ? sh.head_dim : std::max(1, q.shape(-1) / nh);
                    const int nkv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, k.shape(-1) / hd);
                    const int lq  = q.shape(1);
                    const float sc = (sh.scale > 0.0f) ? sh.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                    auto to4 = [&](const mx::array& t, int heads) {
                        if (t.ndim() == 4) return t;
                        return mx::transpose(mx::reshape(t, {1, t.shape(1), heads, hd}), {0, 2, 1, 3});
                    };
                    mx::array attn = mx::fast::scaled_dot_product_attention(to4(q, nh), to4(k, nkv), to4(v, nkv), sc, -1, "");
                    slots[static_cast<size_t>(st.out)] = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, lq, nh * hd});
                    break;
                }
                case OpType::MEAN_POOL: {
                    slots[static_cast<size_t>(st.out)] = mx::mean(*slots[static_cast<size_t>(st.in0)], -2, /*keepdims=*/true);
                    break;
                }
                case OpType::L2_NORM: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const float eps = (orig.attr.eps > 0.0f) ? orig.attr.eps : 1e-6f;
                    mx::array inv = mx::rsqrt(mx::add(mx::sum(mx::multiply(x, x), -1, true), mx::array(eps, x.dtype())));
                    slots[static_cast<size_t>(st.out)] = mx::multiply(x, inv);
                    break;
                }
                case OpType::TRANSPOSE: {
                    const mx::array& x = *slots[static_cast<size_t>(st.in0)];
                    const int nd = x.ndim();
                    std::vector<int> perm(static_cast<size_t>(nd));
                    for (int pi = 0; pi < nd; ++pi) perm[static_cast<size_t>(pi)] = pi;
                    int a0 = orig.attr.axis0 < 0 ? nd + orig.attr.axis0 : orig.attr.axis0;
                    int a1 = orig.attr.axis1 < 0 ? nd + orig.attr.axis1 : orig.attr.axis1;
                    if (a0 >= 0 && a0 < nd && a1 >= 0 && a1 < nd) {
                        std::swap(perm[static_cast<size_t>(a0)], perm[static_cast<size_t>(a1)]);
                    }
                    slots[static_cast<size_t>(st.out)] = mx::transpose(x, perm);
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::add(*slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)]);
                    break;
                }
                case OpType::HC_EXPAND: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::tile(*slots[static_cast<size_t>(st.in0)], {1, 1, cached_hc_count_});
                    break;
                }
                case OpType::HC_PRE_MIX: {
                    const auto& hp = hc_plans_[st.fused_idx];
                    const mx::array& hyper_in = *slots[static_cast<size_t>(st.in0)];
                    const int L  = hyper_in.shape(1);
                    const int hc = cached_hc_count_;
                    const int d  = cached_n_embd_;
                    mx::array normed = run_qwen4_rmsnorm(hyper_in, hp.norm_w1, {1, L, hc * d}, d, hc, d);
                    run_hc_pre_mix_body(hp, normed, L, st.out, st.out2, slots);
                    break;
                }
                case OpType::HC_INJECT: {
                    slots[static_cast<size_t>(st.out)] = compiled_hc_inject_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)],
                        *slots[static_cast<size_t>(st.in2)]
                    })[0];
                    break;
                }
                case OpType::PLE_LAYER: {
                    std::vector<int32_t> fallback_toks;
                    const std::vector<int32_t>* tptr = host_tokens;
                    if (!tptr) {
                        mx::array ids = *slots[static_cast<size_t>(st.in1)];
                        mx::eval(ids);
                        fallback_toks.assign(ids.data<int32_t>(), ids.data<int32_t>() + ids.size());
                        tptr = &fallback_toks;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_ple_layer(ple_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], *tptr, save_verify);
                    break;
                }
                case OpType::GATED_DELTANET: {
                    HcInjectFuseTarget tgt;
                    const HcInjectFuseTarget* tp = nullptr;
                    if (n_tokens == 1 && st.hc_inject_next) {
                        tgt = {&(*slots[static_cast<size_t>(st.hc_hyper_in)]),
                               &(*slots[static_cast<size_t>(st.hc_inj_w_in)]),
                               &slots[static_cast<size_t>(st.hc_hyper_out)],
                               &slots[static_cast<size_t>(part_sq_slot_id_)]};
                        tp = &tgt;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_gated_deltanet(gdn_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], tp, save_verify);
                    break;
                }
                case OpType::QSA_ATTENTION: {
                    HcInjectFuseTarget tgt;
                    const HcInjectFuseTarget* tp = nullptr;
                    if (n_tokens == 1 && st.hc_inject_next) {
                        tgt = {&(*slots[static_cast<size_t>(st.hc_hyper_in)]),
                               &(*slots[static_cast<size_t>(st.hc_inj_w_in)]),
                               &slots[static_cast<size_t>(st.hc_hyper_out)],
                               &slots[static_cast<size_t>(part_sq_slot_id_)]};
                        tp = &tgt;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_qsa_attention(qsa_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], n_past, tp);
                    break;
                }
                case OpType::SPARSE_MOE: {
                    HcInjectFuseTarget tgt;
                    const HcInjectFuseTarget* tp = nullptr;
                    if (n_tokens == 1 && st.hc_inject_next) {
                        tgt = {&(*slots[static_cast<size_t>(st.hc_hyper_in)]),
                               &(*slots[static_cast<size_t>(st.hc_inj_w_in)]),
                               &slots[static_cast<size_t>(st.hc_hyper_out)],
                               &slots[static_cast<size_t>(part_sq_slot_id_)]};
                        tp = &tgt;
                    }
                    slots[static_cast<size_t>(st.out)] =
                        run_sparse_moe(moe_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], tp);
                    if (n_tokens <= 4 && !ple_tables_.empty() && st.layer_idx == 4) {
                        // 提前异步提交前 5 层到 GPU，使剩余 35 层的 CPU 构图与 GPU 计算完全重叠（同时覆盖单步与 MTP 批量验证）
                        const bool fused_ok = (n_tokens == 1 && st.hc_inject_next && part_sq_slot_id_ >= 0 &&
                                               slots[static_cast<size_t>(part_sq_slot_id_)].has_value());
                        if (fused_ok) {
                            mx::async_eval({*slots[static_cast<size_t>(st.hc_hyper_out)],
                                            *slots[static_cast<size_t>(part_sq_slot_id_)]});
                        } else {
                            mx::async_eval(*slots[static_cast<size_t>(st.out)]);
                        }
                    }
                    break;
                }
                case OpType::CASCADE_GQA_ATTENTION: {
                    break;
                }
                case OpType::TOPK: {
                    auto [probs, inds] = apply_topk_mlx(*slots[static_cast<size_t>(st.in0)], orig);
                    slots[static_cast<size_t>(st.out)] = std::move(probs);
                    if (st.out2 >= 0) slots[static_cast<size_t>(st.out2)] = std::move(inds);
                    break;
                }
                case OpType::MOE_DISPATCH: {
                    slots[static_cast<size_t>(st.out)] = apply_moe_dispatch_mlx(
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)],
                        *slots[static_cast<size_t>(st.in2)],
                        orig, nullptr);
                    break;
                }
            }
        }
    }

    // ========================================================================
    // Qwen4 MTP (Multi-Token Prediction) 投机解码引擎
    // ========================================================================
    void reset_mtp_state() {
        if (!mtp_.ready) return;
        const int hdim = resolve_head_dim();
        mtp_.k_cache.layers[0]         = mx::zeros({1, cfg_.get_int("n_head_kv", 0), 0, hdim}, mx::bfloat16);
        mtp_.k_cache.layer_capacity[0] = 0;
        mtp_.v_cache.layers[0]         = mx::zeros({1, cfg_.get_int("n_head_kv", 0), 0, hdim}, mx::bfloat16);
        mtp_.v_cache.layer_capacity[0] = 0;
        mtp_.idx_k_cache.layers[0]         = mx::zeros({1, 0, cfg_.get_int("indexer_head_dim", 128)}, mx::bfloat16);
        mtp_.idx_k_cache.layer_capacity[0] = 0;
        if (mtp_.qsa.has_value()) mtp_.qsa->cached_block_keys.reset();
        mtp_.next_pos       = 0;
        mtp_.round_appended = 0;
        mtp_.seeded         = false;
        mtp_.seed_tok.reset();
        mtp_.seed_hidden.reset();
    }

    void trim_qsa_block_cache(QsaAttnPlan& qp, int valid_len) {
        if (!qp.cached_block_keys.has_value()) return;
        const int comp_r = std::max(1, cfg_.get_int("indexer_compress_ratio", 4));
        const int max_b  = valid_len / comp_r;
        if (max_b <= 0) {
            qp.cached_block_keys.reset();
        } else if (qp.cached_block_keys->shape(2) > max_b) {
            qp.cached_block_keys = mx::slice(*qp.cached_block_keys,
                                             {0, 0, 0, 0},
                                             {1, 1, max_b, qp.cached_block_keys->shape(3)});
        }
    }

    mx::array apply_target_embed(const mx::array& ids_1d) {
        const CompiledStep& st = plan_[static_cast<size_t>(embed_step_idx_)];
        if (st.qw) {
            mx::array emb = mx::dequantize(mx::take(st.qw->w, ids_1d, 0),
                                           mx::take(st.qw->scales, ids_1d, 0),
                                           mx::take(st.qw->biases, ids_1d, 0),
                                           st.qw->group_size, st.qw->bits, st.qw->mode);
            return mx::expand_dims(emb, 0);
        }
        return mx::expand_dims(mx::take(*st.dw, ids_1d, 0), 0);
    }

    mx::array apply_target_lm_head(const mx::array& hidden_3d) {
        const CompiledStep& st = plan_[static_cast<size_t>(lm_head_step_idx_)];
        mx::array out = st.qw
            ? mx::quantized_matmul(hidden_3d, st.qw->w, st.qw->scales, st.qw->biases,
                                   true, st.qw->group_size, st.qw->bits, st.qw->mode)
            : mx::matmul(hidden_3d, mx::transpose(*st.dw));
        if (st.dbias) out = mx::add(out, *st.dbias);
        return out;
    }

    // 执行 1 层 Qwen4 MTP 草案前向：返回 {logits_hidden [1, L, D], pre_hc_hidden [1, L, hc*D]}
    std::pair<mx::array, mx::array> run_mtp_forward(const mx::array& token_ids_1d,
                                                    const mx::array& hidden_in,
                                                    int&             mtp_pos) {
        const int L    = token_ids_1d.shape(0);
        const int hc   = std::max(1, cfg_.get_int("hc_count", 1));
        const int d    = cfg_.get_int("n_embd", 0);
        const int hc_d = hc * d;

        // 1. fuse_inputs: pre_fc_norm_embedding (D) + global pre_fc_norm_hidden (hc*D) -> fc_embedding + fc_hidden
        mx::array tok_emb  = apply_target_embed(token_ids_1d); // [1, L, D]
        mx::array emb_n    = run_qwen4_rmsnorm(tok_emb, mtp_.pre_fc_norm_emb_w1, {1, L, d}, d, 1, d);
        mx::array proj_emb = mtp_.fc_embedding.apply(emb_n);   // [1, L, D]

        mx::array hid_n    = run_qwen4_rmsnorm(hidden_in, mtp_.pre_fc_norm_hidden_w1, {1, L, hc_d}, hc_d, 1, hc_d);
        mx::array proj_hid = mx::reshape(
            mtp_.fc_hidden.apply(mx::reshape(hid_n, {1, L * hc, d})),
            {1, L, hc, d});
        mx::array hyper = mx::reshape(mx::add(mx::expand_dims(proj_emb, 2), proj_hid), {1, L, hc_d});

        // 2. mtp.layers.0: attn_hc -> QSA -> mlp_hc -> MoE -> final_hc（L==1 自动复用 OTF-RMSNorm 融合核！）
        std::vector<std::optional<mx::array>> mslots(2); // 0=mixed, 1=inj_w
        mx::array normed0 = run_qwen4_rmsnorm(hyper, mtp_.attn_hc->norm_w1, {1, L, hc_d}, d, hc, d);
        run_hc_pre_mix_body(*mtp_.attn_hc, normed0, L, 0, 1, mslots);

        std::optional<mx::array> hyper1_slot, part_sq1;
        HcInjectFuseTarget tgt1{&hyper, &(*mslots[1]), &hyper1_slot, &part_sq1};
        mx::array attn_br = run_qsa_attention(*mtp_.qsa, *mslots[0], mtp_pos, (L == 1) ? &tgt1 : nullptr);

        mx::array hyper1 = mx::array(0.0f);
        if (L == 1 && part_sq1.has_value()) {
            hyper1 = std::move(*hyper1_slot);
            run_hc_pre_mix_otf(*mtp_.mlp_hc, hyper1, *part_sq1, 0, 1, mslots);
        } else {
            auto r1 = kernel_hc_inject_rmsnorm_(
                {hyper, attn_br, *mslots[1], mtp_.mlp_hc->norm_w1, eps_arr_},
                {{1, L, hc_d}, {1, L, hc_d}},
                {hyper.dtype(), hyper.dtype()},
                {256, L * hc, 1},
                {256, 1, 1},
                {{"D", d}, {"G", hc}, {"TG", 256}},
                std::nullopt, false, {});
            hyper1 = std::move(r1[0]);
            run_hc_pre_mix_body(*mtp_.mlp_hc, r1[1], L, 0, 1, mslots);
        }

        std::optional<mx::array> hyper2_slot, part_sq2;
        HcInjectFuseTarget tgt2{&hyper1, &(*mslots[1]), &hyper2_slot, &part_sq2};
        mx::array moe_br = run_sparse_moe(*mtp_.moe, *mslots[0], (L == 1) ? &tgt2 : nullptr);

        mx::array pre_hc_hidden = mx::array(0.0f);
        if (L == 1 && part_sq2.has_value()) {
            pre_hc_hidden = std::move(*hyper2_slot);
            run_hc_pre_mix_otf(*mtp_.final_hc, pre_hc_hidden, *part_sq2, 0, -1, mslots);
        } else {
            auto r2 = kernel_hc_inject_rmsnorm_(
                {hyper1, moe_br, *mslots[1], mtp_.final_hc->norm_w1, eps_arr_},
                {{1, L, hc_d}, {1, L, hc_d}},
                {hyper1.dtype(), hyper1.dtype()},
                {256, L * hc, 1},
                {256, 1, 1},
                {{"D", d}, {"G", hc}, {"TG", 256}},
                std::nullopt, false, {});
            pre_hc_hidden = std::move(r2[0]);
            run_hc_pre_mix_body(*mtp_.final_hc, r2[1], L, 0, -1, mslots);
        }

        mtp_pos += L;
        return {std::move(*mslots[0]), std::move(pre_hc_hidden)};
    }

    void mtp_prefill_from_target(const mx::array& prompt_ids_1d,
                                 const mx::array& target_hyper_final,
                                 const mx::array& bonus_tok_1d) {
        const int P    = prompt_ids_1d.shape(0);
        const int hc_d = std::max(1, cfg_.get_int("hc_count", 1)) * cfg_.get_int("n_embd", 0);
        const int d    = cfg_.get_int("n_embd", 0);
        mx::array shifted = (P > 1)
                                ? mx::concatenate({mx::slice(prompt_ids_1d, {1}, {P}), bonus_tok_1d}, 0)
                                : bonus_tok_1d;
        mtp_.next_pos       = 0;
        mtp_.round_appended = 0;
        auto [lh, ph]       = run_mtp_forward(shifted, target_hyper_final, mtp_.next_pos);
        mx::array lh_last   = (P > 1) ? mx::slice(lh, {0, P - 1, 0}, {1, P, d}) : lh;
        mx::array ph_last   = (P > 1) ? mx::slice(ph, {0, P - 1, 0}, {1, P, hc_d}) : ph;
        mx::array slogits   = apply_target_lm_head(lh_last);
        mtp_.seed_tok       = mx::reshape(
            mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
        mtp_.seed_hidden    = std::move(ph_last);
        mtp_.seeded         = true;
    }

    template <typename StopFn>
    bool decode_greedy_steps_mtp(const CompiledIR&                   compiled,
                                 int32_t                             first_token,
                                 int                                 n_past,
                                 int                                 n_steps,
                                 const StopFn&                       is_stop,
                                 std::vector<int32_t>*               out_tokens,
                                 const std::function<bool(int32_t)>* on_token) {
        const int hc_d = std::max(1, cfg_.get_int("hc_count", 1)) * cfg_.get_int("n_embd", 0);
        const int d    = cfg_.get_int("n_embd", 0);
        const int hv   = cfg_.get_int("linear_num_value_heads", 32);
        const int dv   = cfg_.get_int("linear_value_head_dim", 128);
        const int dk   = cfg_.get_int("linear_key_head_dim", 128);

        int     cur_n_past = n_past;
        int32_t cur_tok_id = first_token;
        int     emitted_n  = 0;

        // 1. 若尚未用目标 Prefill 预填 MTP（例如 bench_llmoo 从 n_past=0 直接 decode），先走 1 步目标前向完成种子初始化
        if (!mtp_.seeded || mtp_.next_pos != cur_n_past) {
            reset_mtp_state();
            mtp_.next_pos = cur_n_past;
            std::vector<int32_t> one_tok{cur_tok_id};
            mx::array ids_gpu(one_tok.data(), {1}, mx::int32);
            int nt = 1;
            std::vector<std::optional<mx::array>> slots(num_slots_);
            slots[static_cast<size_t>(tokens_slot_id_)] = ids_gpu;
            run_llm_plan_range(compiled, slots, 0, plan_.size(), &one_tok, cur_n_past, nt, false, false);

            mx::array hyper_final = *slots[static_cast<size_t>(final_hyper_slot_id_)];
            mx::array logits      = *slots[static_cast<size_t>(logits_slot_id_)];
            mx::array t0_arr      = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(logits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
            auto [lh, ph]         = run_mtp_forward(t0_arr, hyper_final, mtp_.next_pos);
            mx::array slogits     = apply_target_lm_head(lh);
            mtp_.seed_tok         = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
            mtp_.seed_hidden      = std::move(ph);
            mtp_.seeded           = true;
            mtp_.round_appended   = 0;

            mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
            mx::eval(t0_arr);
            const int32_t t0 = t0_arr.item<int32_t>();
            if (out_tokens) out_tokens->push_back(t0);
            emitted_n += 1;
            cur_n_past += 1;
            cur_tok_id = t0;
            bool stop_now = (emitted_n >= n_steps || is_stop(t0));
            if (!stop_now && on_token && *on_token && !(*on_token)(t0)) stop_now = true;
            if (stop_now) {
                mx::eval({*mtp_.seed_tok, *mtp_.seed_hidden});
                return true;
            }
        }

        // 2. 投机循环：每轮草案 K_draft 个 token -> 单次目标模型 L=K_draft+1 批量验证 -> O(1) 状态回滚
        //    当 mtp_n_drafts_ == 0 时启用基于稀疏 MoE 带宽拐点的自适应草案深度 [1..3]
        const bool  adaptive_k    = (mtp_n_drafts_ <= 0);
        int         cur_k         = adaptive_k ? 1 : mtp_n_drafts_;
        float       ema_acc1      = 0.65f;
        float       ema_acc2      = 0.48f;
        float       ema_acc3      = 0.45f;
        int         probe_cd      = 0;

        const bool prof_mtp = (std::getenv("LLMOO_PROFILE_MTP") != nullptr);
        double prof_draft_ms = 0.0, prof_verify_ms = 0.0;
        int    prof_rounds   = 0;
        while (emitted_n < n_steps) {
            const int remaining = n_steps - emitted_n;
            const int k_draft   = std::min(cur_k, remaining - 1);
            if (k_draft <= 0) {
                std::vector<int32_t> one_tok{cur_tok_id};
                mx::array ids_gpu(one_tok.data(), {1}, mx::int32);
                mx::array nxt = run_llm_greedy_array(compiled, ids_gpu, &one_tok, cur_n_past);
                mx::eval(nxt);
                const int32_t tid = nxt.item<int32_t>();
                if (out_tokens) out_tokens->push_back(tid);
                emitted_n += 1;
                if (!is_stop(tid) && on_token && *on_token) (*on_token)(tid);
                mtp_.seeded = false;
                break;
            }

            // 2a. 自回归草案 d_1 .. d_{k_draft}（d_1 已由上一轮/Prefill 预计算为 seed_tok！）
            auto tp0 = std::chrono::steady_clock::now();
            std::vector<mx::array> draft_arrs;
            draft_arrs.reserve(static_cast<size_t>(k_draft));
            mx::array tok_d = *mtp_.seed_tok;
            mx::array hid_d = *mtp_.seed_hidden;
            draft_arrs.push_back(tok_d);
            mtp_.round_appended = 0;

            for (int di = 1; di < k_draft; ++di) {
                auto [lh, ph] = run_mtp_forward(tok_d, hid_d, mtp_.next_pos);
                mtp_.round_appended += 1;
                mx::array dlogits = apply_target_lm_head(lh);
                tok_d = mx::reshape(
                    mx::astype(mx::argmax(mx::reshape(dlogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
                hid_d = std::move(ph);
                draft_arrs.push_back(tok_d);
            }

            mx::array draft_vec = (draft_arrs.size() == 1) ? draft_arrs[0] : mx::concatenate(draft_arrs, 0);
            mx::eval(draft_vec);
            auto tp1 = std::chrono::steady_clock::now();
            const int32_t* dptr = draft_vec.data<int32_t>();
            std::vector<int32_t> draft_ids(dptr, dptr + k_draft);

            // 2b. 单次目标模型批量验证 L = k_draft + 1: [cur_tok_id, d_1, ..., d_{k_draft}]
            const int L = k_draft + 1;
            std::vector<int32_t> verify_host;
            verify_host.reserve(static_cast<size_t>(L));
            verify_host.push_back(cur_tok_id);
            verify_host.insert(verify_host.end(), draft_ids.begin(), draft_ids.end());

            std::vector<std::vector<int64_t>> saved_ple_hists;
            saved_ple_hists.reserve(ple_tables_.size());
            for (const auto& tbl : ple_tables_) saved_ple_hists.push_back(tbl.save_history());

            mx::array verify_ids_gpu(verify_host.data(), {L}, mx::int32);
            int nt = L;
            std::vector<std::optional<mx::array>> slots(num_slots_);
            slots[static_cast<size_t>(tokens_slot_id_)] = verify_ids_gpu;
            run_llm_plan_range(compiled, slots, 0, plan_.size(), &verify_host, cur_n_past, nt,
                               /*can_slice_tail=*/false, /*save_verify=*/true);

            mx::array verify_hyper  = *slots[static_cast<size_t>(final_hyper_slot_id_)]; // [1, L, 8192]
            mx::array verify_logits = *slots[static_cast<size_t>(logits_slot_id_)];      // [1, L, V]
            mx::array target_toks   = mx::reshape(
                mx::astype(mx::argmax(verify_logits, -1), mx::int32), {L});
            mx::eval(target_toks);
            auto tp2 = std::chrono::steady_clock::now();
            if (prof_mtp) {
                prof_draft_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                prof_verify_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                prof_rounds    += 1;
            }

            const int32_t* tptr = target_toks.data<int32_t>();
            int accepted = 0;
            while (accepted < k_draft && tptr[accepted] == draft_ids[static_cast<size_t>(accepted)]) {
                ++accepted;
            }
            if (adaptive_k) {
                ema_acc1 = 0.75f * ema_acc1 + 0.25f * (accepted >= 1 ? 1.0f : 0.0f);
                if (k_draft >= 2) {
                    ema_acc2 = 0.72f * ema_acc2 + 0.28f * (accepted >= 2 ? 1.0f : 0.0f);
                }
                if (k_draft >= 3) {
                    ema_acc3 = 0.72f * ema_acc3 + 0.28f * (accepted >= 3 ? 1.0f : 0.0f);
                }
                if (probe_cd > 0) --probe_cd;
                if (cur_k == 1) {
                    if (probe_cd == 0 && ema_acc1 >= 0.78f) {
                        cur_k    = 2;
                        ema_acc2 = 0.50f;
                    }
                } else if (cur_k == 2) {
                    if (ema_acc2 < 0.40f) {
                        cur_k    = 1;
                        probe_cd = 6;
                    } else if (probe_cd == 0 && ema_acc2 >= 0.62f) {
                        cur_k    = 3;
                        ema_acc3 = 0.50f;
                    }
                } else if (cur_k == 3) {
                    if (ema_acc3 < 0.40f) {
                        cur_k    = 2;
                        probe_cd = 5;
                    }
                }
            }
            const int     keep  = accepted + 1;
            const int32_t bonus = tptr[accepted];

            mtp_stats_.total_rounds   += 1;
            mtp_stats_.total_drafts   += k_draft;
            mtp_stats_.total_accepted += accepted;

            bool finished = false;
            for (int i = 0; i < keep; ++i) {
                const int32_t tok = (i < accepted) ? draft_ids[static_cast<size_t>(i)] : bonus;
                if (out_tokens) out_tokens->push_back(tok);
                emitted_n += 1;
                mtp_stats_.total_emitted += 1;
                if (is_stop(tok)) {
                    finished = true;
                    break;
                }
                if (on_token && *on_token && !(*on_token)(tok)) {
                    finished = true;
                    break;
                }
                if (emitted_n >= n_steps) {
                    finished = true;
                    break;
                }
            }

            // 2c. O(1) 精确目标状态回滚至 keep = accepted + 1（零重算！）
            for (size_t pi = 0; pi < ple_tables_.size(); ++pi) {
                ple_tables_[pi].restore_history(saved_ple_hists[pi]);
                ple_tables_[pi].advance_history(verify_host.data(), static_cast<size_t>(keep));
            }
            for (auto& pp : ple_plans_) {
                if (pp.verify_conv_in.has_value()) {
                    pp.conv_state = mx::slice(*pp.verify_conv_in,
                                              {0, keep, 0},
                                              {1, keep + pp.state_len, pp.verify_conv_in->shape(2)});
                    pp.verify_conv_in.reset();
                }
            }
            for (auto& gp : gdn_plans_) {
                if (gp.verify_conv_in.has_value()) {
                    gp.conv_state = mx::slice(*gp.verify_conv_in,
                                              {0, keep, 0},
                                              {1, keep + gp.state_len, gp.conv_dim});
                    gp.verify_conv_in.reset();
                }
                if (gp.verify_ssm_states.has_value()) {
                    gp.ssm_state = mx::squeeze(
                        mx::slice(*gp.verify_ssm_states,
                                  {accepted, 0, 0, 0, 0},
                                  {accepted + 1, 1, hv, dv, dk}),
                        0);
                    gp.verify_ssm_states.reset();
                }
            }
            cur_n_past += keep;
            for (auto& qp : qsa_plans_) {
                trim_qsa_block_cache(qp, cur_n_past);
            }

            if (finished) {
                if (prof_mtp && prof_rounds > 0) {
                    std::fprintf(stderr, "[mtp-prof] rounds=%d avg_draft=%.2fms avg_verify=%.2fms avg_total=%.2fms\n",
                                 prof_rounds, prof_draft_ms / prof_rounds, prof_verify_ms / prof_rounds,
                                 (prof_draft_ms + prof_verify_ms) / prof_rounds);
                }
                mtp_.seeded = false;
                return true;
            }

            // 2d. 同步 MTP KV 缓存并用目标 verify_hyper 播种下一轮 seed_tok（懒构建，与下一轮草案合并成单次 GPU 提交！）
            const int keep_appended = std::min(accepted, mtp_.round_appended);
            const int trim          = mtp_.round_appended - keep_appended;
            mtp_.next_pos -= trim;
            trim_qsa_block_cache(*mtp_.qsa, mtp_.next_pos);

            std::vector<int32_t> feed_toks;
            feed_toks.reserve(static_cast<size_t>((accepted - keep_appended) + 1));
            for (int di = keep_appended; di < accepted; ++di) {
                feed_toks.push_back(draft_ids[static_cast<size_t>(di)]);
            }
            feed_toks.push_back(bonus);
            const int n_feed = static_cast<int>(feed_toks.size());

            mx::array feed_ids(feed_toks.data(), {n_feed}, mx::int32);
            mx::array feed_hid = mx::slice(verify_hyper, {0, keep_appended, 0}, {1, accepted + 1, hc_d});
            auto [lh, ph]      = run_mtp_forward(feed_ids, feed_hid, mtp_.next_pos);
            mx::array lh_last  = (n_feed > 1) ? mx::slice(lh, {0, n_feed - 1, 0}, {1, n_feed, d}) : lh;
            mx::array ph_last  = (n_feed > 1) ? mx::slice(ph, {0, n_feed - 1, 0}, {1, n_feed, hc_d}) : ph;
            mx::array slogits  = apply_target_lm_head(lh_last);
            mtp_.seed_tok      = mx::reshape(
                mx::astype(mx::argmax(mx::reshape(slogits, {cfg_.get_int("n_vocab", 0)}), -1), mx::int32), {1});
            mtp_.seed_hidden   = std::move(ph_last);
            mtp_.round_appended = 0;
            mx::async_eval({*mtp_.seed_tok, *mtp_.seed_hidden});
            cur_tok_id         = bonus;
        }
        return true;
    }

    mx::array run_llm_plan(const CompiledIR&           compiled,
                           const mx::array&            token_ids,
                           const std::vector<int32_t>* host_tokens,
                           int                         n_past) {
        if (!plan_built_) build_exec_plan(compiled);

        int n_tokens = token_ids.shape(0);
        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = token_ids;

        const bool can_slice_tail = (n_tokens > 1 && plan_slice_step_idx_ >= 0);
        run_llm_plan_range(compiled, slots, 0, plan_.size(), host_tokens, n_past, n_tokens, can_slice_tail);

        mx::array logits = *slots[static_cast<size_t>(logits_slot_id_)];
        if (logits.ndim() == 3 && logits.shape(1) > 1) {
            const int last = logits.shape(1) - 1;
            logits = mx::slice(logits, {0, last, 0}, {1, last + 1, logits.shape(2)});
        }
        return logits;
    }

    mx::array run_llm_greedy_array(const CompiledIR&           compiled,
                                   const mx::array&            token_ids,
                                   const std::vector<int32_t>* host_tokens,
                                   int                         n_past) {
        mx::array logits = run_llm_plan(compiled, token_ids, host_tokens, n_past);
        return mx::reshape(mx::astype(mx::argmax(mx::reshape(logits, {-1}), -1), mx::int32), {1});
    }

    MlxPagedPoolState& ensure_mlx_paged_pool(const PagedKvPool& pool) {
        auto& st = paged_pools_[pool.pool_id()];
        if (st.reset_generation == pool.reset_generation() &&
            st.paged_banks.size() == pool.paged_banks().size() &&
            st.slot_banks.size() == pool.slot_banks().size()) {
            return st;
        }
        st.paged_banks.clear();
        st.slot_banks.clear();
        st.reset_generation = pool.reset_generation();

        std::vector<mx::array> to_eval;
        for (const auto& [name, pb] : pool.paged_banks()) {
            MlxPagedBank mb;
            mb.page_size   = pb.page_size;
            mb.num_pages   = pb.num_pages;
            mb.feature_dim = pb.feature_dim;
            mb.window      = pb.window;
            mb.layers.reserve(static_cast<size_t>(pb.n_layers));
            for (int l = 0; l < pb.n_layers; ++l) {
                mx::array arr = mx::zeros({pb.num_pages * pb.page_size, pb.feature_dim}, mx::float32);
                to_eval.push_back(arr);
                mb.layers.push_back(std::move(arr));
            }
            st.paged_banks.emplace(name, std::move(mb));
        }
        for (const auto& [name, sb] : pool.slot_banks()) {
            MlxSlotBank mb;
            mb.max_concurrent_seqs = sb.max_concurrent_seqs;
            mb.state_len           = sb.state_len;
            mb.feature_dim         = sb.feature_dim;
            mb.layers.reserve(static_cast<size_t>(sb.n_layers));
            for (int l = 0; l < sb.n_layers; ++l) {
                mx::array arr = mx::zeros({sb.max_concurrent_seqs, sb.state_len, sb.feature_dim}, mx::float32);
                to_eval.push_back(arr);
                mb.layers.push_back(std::move(arr));
            }
            st.slot_banks.emplace(name, std::move(mb));
        }
        if (!to_eval.empty()) mx::eval(to_eval);
        return st;
    }

    static mx::array apply_rope_ragged_mlx(const mx::array&            x2d,
                                           const std::vector<int32_t>& pos_ids,
                                           int                         hd,
                                           int                         nh,
                                           int                         rope_dims,
                                           float                       rbase,
                                           bool                        interleaved,
                                           const mx::array*            freqs) {
        const int T      = x2d.shape(0);
        const int half_r = rope_dims / 2;
        std::vector<float> inv_freq(static_cast<size_t>(half_r));
        std::vector<float> freqs_host;
        if (freqs) {
            mx::array ff = mx::astype(*freqs, mx::float32);
            mx::eval(ff);
            freqs_host.assign(ff.data<float>(), ff.data<float>() + ff.size());
        }
        for (int i = 0; i < half_r; ++i) {
            double f = std::pow(static_cast<double>(rbase), -2.0 * i / rope_dims);
            if (static_cast<size_t>(i) < freqs_host.size() && freqs_host[static_cast<size_t>(i)] != 0.0f) {
                f /= static_cast<double>(freqs_host[static_cast<size_t>(i)]);
            }
            inv_freq[static_cast<size_t>(i)] = static_cast<float>(f);
        }
        std::vector<float> cos_h(static_cast<size_t>(T) * static_cast<size_t>(half_r));
        std::vector<float> sin_h(static_cast<size_t>(T) * static_cast<size_t>(half_r));
        for (int t = 0; t < T; ++t) {
            const double p = static_cast<double>(pos_ids[static_cast<size_t>(t)]);
            for (int i = 0; i < half_r; ++i) {
                const double ang = p * static_cast<double>(inv_freq[static_cast<size_t>(i)]);
                cos_h[static_cast<size_t>(t) * static_cast<size_t>(half_r) + static_cast<size_t>(i)] = static_cast<float>(std::cos(ang));
                sin_h[static_cast<size_t>(t) * static_cast<size_t>(half_r) + static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
            }
        }
        mx::array cs = mx::astype(mx::array(cos_h.data(), {T, 1, half_r}, mx::float32), x2d.dtype());
        mx::array sn = mx::astype(mx::array(sin_h.data(), {T, 1, half_r}, mx::float32), x2d.dtype());
        mx::array x3 = mx::reshape(x2d, {T, nh, hd});
        mx::array rot_in = (rope_dims < hd) ? mx::slice(x3, {0, 0, 0}, {T, nh, rope_dims}) : x3;
        mx::array rot_out = mx::array(0.0f);
        if (interleaved) {
            mx::array pairs = mx::reshape(rot_in, {T, nh, half_r, 2});
            mx::array x0 = mx::squeeze(mx::slice(pairs, {0, 0, 0, 0}, {T, nh, half_r, 1}), -1);
            mx::array x1 = mx::squeeze(mx::slice(pairs, {0, 0, 0, 1}, {T, nh, half_r, 2}), -1);
            mx::array y0 = mx::subtract(mx::multiply(x0, cs), mx::multiply(x1, sn));
            mx::array y1 = mx::add(mx::multiply(x0, sn), mx::multiply(x1, cs));
            rot_out = mx::reshape(mx::stack({y0, y1}, -1), {T, nh, rope_dims});
        } else {
            mx::array x0 = mx::slice(rot_in, {0, 0, 0}, {T, nh, half_r});
            mx::array x1 = mx::slice(rot_in, {0, 0, half_r}, {T, nh, rope_dims});
            mx::array y0 = mx::subtract(mx::multiply(x0, cs), mx::multiply(x1, sn));
            mx::array y1 = mx::add(mx::multiply(x0, sn), mx::multiply(x1, cs));
            rot_out = mx::concatenate({y0, y1}, -1);
        }
        mx::array y3 = (rope_dims < hd)
                           ? mx::concatenate({rot_out, mx::slice(x3, {0, 0, rope_dims}, {T, nh, hd})}, -1)
                           : rot_out;
        return mx::reshape(y3, {T, nh * hd});
    }

    bool execute_ragged_paged(const CompiledIR&          compiled,
                              const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) override {
        const int B = static_cast<int>(env.cu_seqlens.size()) - 1;
        const int T = static_cast<int>(env.tokens_flat.size());
        if (B <= 0 || T <= 0) return false;
        if (static_cast<int>(env.pos_ids.size()) != T ||
            static_cast<int>(env.seq_ids.size()) != T ||
            static_cast<int>(env.context_lens.size()) != B ||
            env.cu_seqlens.back() != T) {
            return false;
        }

        auto& pstate = ensure_mlx_paged_pool(pool);
        const int default_hd = resolve_head_dim();

        ExecCtx ectx;
        ectx.n_tokens = T;
        ectx.n_past   = 0;
        ectx.head_dim = default_hd;

        mx::array tok_ids(env.tokens_flat.data(), {T}, mx::int32);
        ectx.slots.emplace("tokens", tok_ids);
        std::unordered_map<std::string, MlxPagedCacheRef> paged_refs;

        // Precompute flat scatter indices per page_size for PagedAppend / PagedRing caches
        auto make_flat_scatter_indices = [&](int ps) -> mx::array {
            std::vector<int32_t> dest(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                const int b    = env.seq_ids[static_cast<size_t>(t)];
                const int pos  = env.pos_ids[static_cast<size_t>(t)];
                const int phys = env.page_tables[static_cast<size_t>(b)][static_cast<size_t>(pos / ps)];
                dest[static_cast<size_t>(t)] = phys * ps + (pos % ps);
            }
            return mx::array(dest.data(), {T}, mx::int32);
        };

        auto exec_one_op = [&](size_t oi) {
            const OpNode&      node = compiled.ir.ops[oi];
            const OpShapeInfo& sh   = compiled.op_shapes[oi];

            if (node.op == OpType::EMBEDDING) {
                const QuantWeight* qw = lookup_quant(node.weight);
                if (qw) {
                    mx::array emb = mx::dequantize(mx::take(qw->w, tok_ids, 0),
                                                   mx::take(qw->scales, tok_ids, 0),
                                                   mx::take(qw->biases, tok_ids, 0),
                                                   qw->group_size, qw->bits, qw->mode);
                    ectx.slots.insert_or_assign(node.out, std::move(emb));
                } else {
                    ectx.slots.insert_or_assign(node.out, mx::take(lookup_dense(node.weight, ectx), tok_ids, 0));
                }
                return;
            }
            if (node.op == OpType::ROPE_NEOX && !node.attr.rope_2d) {
                const mx::array& in = ectx.slots.at(node.in0);
                const int hd = (sh.head_dim > 0) ? sh.head_dim
                             : ((node.attr.head_dim > 0) ? node.attr.head_dim : default_hd);
                const int nh = (sh.n_head > 0) ? sh.n_head : (in.shape(-1) / std::max(1, hd));
                const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
                const float rbase   = (sh.rope_base > 0.0f) ? sh.rope_base : cfg_.get_float("rope_base", 10000.0f);
                const mx::array* freqs = node.weight.empty() ? nullptr : try_lookup_dense(node.weight, ectx);
                mx::array x2d = (in.ndim() == 2) ? in : mx::reshape(in, {T, nh * hd});
                ectx.slots.insert_or_assign(
                    node.out,
                    apply_rope_ragged_mlx(x2d, env.pos_ids, hd, nh, rope_dims, rbase, node.attr.rope_interleaved, freqs));
                return;
            }
            if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING) {
                auto bit = pstate.paged_banks.find(node.weight);
                if (bit == pstate.paged_banks.end()) return;
                auto& mb = bit->second;
                const int l = std::clamp(node.layer_idx, 0, static_cast<int>(mb.layers.size()) - 1);
                mx::array src2d = ectx.slots.at(node.in0);
                if (src2d.ndim() != 2) src2d = mx::reshape(src2d, {T, mb.feature_dim});
                if (src2d.dtype() != mb.layers[static_cast<size_t>(l)].dtype()) {
                    src2d = mx::astype(src2d, mb.layers[static_cast<size_t>(l)].dtype());
                }
                mx::array flat_dest = make_flat_scatter_indices(mb.page_size);
                mb.layers[static_cast<size_t>(l)] =
                    mx::scatter(mb.layers[static_cast<size_t>(l)], flat_dest, mx::expand_dims(src2d, 1), 0);
                const int win = (node.op == OpType::CACHE_RING)
                                    ? ((mb.window > 0) ? mb.window : node.attr.ring_len)
                                    : 0;
                paged_refs[node.out] = MlxPagedCacheRef{node.weight, l, win};
                ectx.slots.insert_or_assign(node.out, std::move(src2d));
                return;
            }
            if (node.op == OpType::CACHE_SET) {
                mx::array src = ectx.slots.at(node.in0);
                auto sit = pstate.slot_banks.find(node.weight);
                if (sit != pstate.slot_banks.end()) {
                    auto& sb = sit->second;
                    const int l = std::clamp(node.layer_idx, 0, static_cast<int>(sb.layers.size()) - 1);
                    mx::array src2d = (src.ndim() == 2) ? src : mx::reshape(src, {T, sb.feature_dim});
                    mx::array src_f32 = (src2d.dtype() == mx::float32) ? src2d : mx::astype(src2d, mx::float32);
                    for (int b = 0; b < B; ++b) {
                        const int slot = (b < static_cast<int>(env.state_slots.size()))
                                             ? env.state_slots[static_cast<size_t>(b)] : b;
                        if (slot < 0 || slot >= sb.max_concurrent_seqs) continue;
                        const int t0 = env.cu_seqlens[static_cast<size_t>(b)];
                        const int t1 = env.cu_seqlens[static_cast<size_t>(b + 1)];
                        const int seq_len = t1 - t0;
                        if (seq_len <= 0) continue;
                        const int copy_rows = std::min(seq_len, sb.state_len);
                        const int src_start = t1 - copy_rows;
                        mx::array sub = mx::expand_dims(mx::slice(src_f32, {src_start, 0}, {t1, sb.feature_dim}), 0);
                        sb.layers[static_cast<size_t>(l)] =
                            mx::slice_update(sb.layers[static_cast<size_t>(l)], sub,
                                             {slot, 0, 0}, {slot + 1, copy_rows, sb.feature_dim});
                    }
                }
                ectx.slots.insert_or_assign(node.out, std::move(src));
                return;
            }
            if (node.op == OpType::GQA_ATTENTION &&
                paged_refs.count(node.in1) && paged_refs.count(node.in2)) {
                const auto& kref = paged_refs.at(node.in1);
                const auto& vref = paged_refs.at(node.in2);
                const auto& kb   = pstate.paged_banks.at(kref.cache_name);
                const auto& vb   = pstate.paged_banks.at(vref.cache_name);
                const mx::array& k_flat = kb.layers[static_cast<size_t>(kref.layer_idx)];
                const mx::array& v_flat = vb.layers[static_cast<size_t>(vref.layer_idx)];

                const mx::array& q_all = ectx.slots.at(node.in0);
                const int nh   = (sh.n_head > 0) ? sh.n_head : std::max(1, cfg_.get_int("n_head", 1));
                const int nkv  = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, cfg_.get_int("n_head_kv", 1));
                const int hd   = (sh.head_dim > 0) ? sh.head_dim : (q_all.shape(-1) / nh);
                const float sc = (sh.scale > 0.0f) ? sh.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                const float cap = (sh.softcap > 0.0f) ? sh.softcap : node.attr.softcap;
                const int ps   = kb.page_size;
                const int win  = (kref.window > 0) ? kref.window
                               : ((node.attr.ring_len > 0) ? node.attr.ring_len : sh.ring_len);
                const int grp  = std::max(1, nh / std::max(1, nkv));

                mx::array q2d = (q_all.ndim() == 2) ? q_all : mx::reshape(q_all, {T, nh * hd});
                std::vector<mx::array> seq_outs;
                seq_outs.reserve(static_cast<size_t>(B));

                for (int b = 0; b < B; ++b) {
                    const int t0   = env.cu_seqlens[static_cast<size_t>(b)];
                    const int t1   = env.cu_seqlens[static_cast<size_t>(b + 1)];
                    const int lq   = t1 - t0;
                    if (lq <= 0) continue;
                    const int ctx_len = env.context_lens[static_cast<size_t>(b)];
                    const int min_q_pos = env.pos_ids[static_cast<size_t>(t0)];
                    const int max_q_pos = env.pos_ids[static_cast<size_t>(t1 - 1)];
                    const int k_st  = (win > 0) ? std::max(0, min_q_pos + 1 - win) : 0;
                    const int k_end = std::min(ctx_len, max_q_pos + 1);
                    const int k_cnt = std::max(1, k_end - k_st);

                    std::vector<int32_t> kv_rows(static_cast<size_t>(k_cnt));
                    const auto& pt = env.page_tables[static_cast<size_t>(b)];
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const int j = k_st + ji;
                        kv_rows[static_cast<size_t>(ji)] = pt[static_cast<size_t>(j / ps)] * ps + (j % ps);
                    }
                    mx::array ridx(kv_rows.data(), {k_cnt}, mx::int32);
                    mx::array kb_s = mx::transpose(mx::reshape(mx::take(k_flat, ridx, 0), {1, k_cnt, nkv, hd}), {0, 2, 1, 3});
                    mx::array vb_s = mx::transpose(mx::reshape(mx::take(v_flat, ridx, 0), {1, k_cnt, nkv, hd}), {0, 2, 1, 3});
                    mx::array qb_s = mx::transpose(mx::reshape(mx::slice(q2d, {t0, 0}, {t1, nh * hd}), {1, lq, nh, hd}), {0, 2, 1, 3});
                    if (grp > 1) {
                        kb_s = mx::repeat(kb_s, grp, 1);
                        vb_s = mx::repeat(vb_s, grp, 1);
                    }
                    mx::array scores = mx::multiply(
                        mx::matmul(mx::astype(qb_s, mx::float32), mx::swapaxes(mx::astype(kb_s, mx::float32), -1, -2)),
                        mx::array(sc, mx::float32));
                    if (cap > 0.0f) {
                        mx::array ca = mx::array(cap, mx::float32);
                        scores = mx::multiply(ca, mx::tanh(mx::divide(scores, ca)));
                    }
                    std::vector<float> mask_h(static_cast<size_t>(lq) * static_cast<size_t>(k_cnt), -1e9f);
                    for (int qi = 0; qi < lq; ++qi) {
                        const int q_pos = env.pos_ids[static_cast<size_t>(t0 + qi)];
                        const int lo    = (win > 0) ? std::max(0, q_pos + 1 - win) : 0;
                        for (int ji = 0; ji < k_cnt; ++ji) {
                            const int k_pos = k_st + ji;
                            if (k_pos >= lo && k_pos <= q_pos) {
                                mask_h[static_cast<size_t>(qi) * static_cast<size_t>(k_cnt) + static_cast<size_t>(ji)] = 0.0f;
                            }
                        }
                    }
                    scores = mx::add(scores, mx::array(mask_h.data(), {1, 1, lq, k_cnt}, mx::float32));
                    mx::array probs = mx::softmax(scores, -1, /*precise=*/true);
                    mx::array attn  = mx::astype(mx::matmul(probs, mx::astype(vb_s, mx::float32)), q2d.dtype());
                    seq_outs.push_back(mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {lq, nh * hd}));
                }
                mx::array merged = (seq_outs.size() == 1u) ? std::move(seq_outs[0]) : mx::concatenate(seq_outs, 0);
                ectx.slots.insert_or_assign(node.out, std::move(merged));
                return;
            }
            // All remaining is_cross_token == false ops execute directly on flattened [T_total, D]!
            dispatch_op(*this, node, ectx);
        };

        if (!compiled.exec_plan.empty()) {
            for (const auto& step : compiled.exec_plan) {
                if (step.kind == FusedStepKind::FusedElemChain) {
                    const auto& first = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& last  = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_pointwise_mlx(v, nd, w);
                    }
                    ectx.slots.insert_or_assign(last.out, std::move(v));
                    continue;
                }
                if (step.kind == FusedStepKind::FusedMoeRouterTopK) {
                    const auto& first   = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& topk_nd = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_router_step_mlx(v, nd, w);
                    }
                    auto [probs, inds] = apply_topk_mlx(v, topk_nd);
                    ectx.slots.insert_or_assign(topk_nd.out, std::move(probs));
                    const std::string idx_out = !topk_nd.out2.empty()
                                                    ? topk_nd.out2
                                                    : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
                    if (!idx_out.empty()) ectx.slots.insert_or_assign(idx_out, std::move(inds));
                    continue;
                }
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    exec_one_op(static_cast<size_t>(oi));
                }
            }
        } else {
            for (size_t oi = 0; oi < compiled.ir.ops.size(); ++oi) {
                exec_one_op(oi);
            }
        }

        auto lit = ectx.slots.find("logits");
        if (lit == ectx.slots.end()) return false;
        mx::array logits_all = mx::astype(lit->second, mx::float32);
        if (logits_all.ndim() == 3) logits_all = mx::squeeze(logits_all, 0);

        std::vector<int32_t> last_indices(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            last_indices[static_cast<size_t>(b)] = env.cu_seqlens[static_cast<size_t>(b + 1)] - 1;
        }
        mx::array last_logits = mx::take(logits_all, mx::array(last_indices.data(), {B}, mx::int32), 0);

        // Evaluate last logits + updated paged/slot banks in ONE Metal batch
        std::vector<mx::array> eval_list;
        eval_list.push_back(last_logits);
        for (auto& [_, mb] : pstate.paged_banks) for (auto& a : mb.layers) eval_list.push_back(a);
        for (auto& [_, sb] : pstate.slot_banks)  for (auto& a : sb.layers) eval_list.push_back(a);
        mx::eval(eval_list);

        // Mirror SlotState buffers into PagedKvPool host view for inspection
        for (const auto& [name, sb] : pstate.slot_banks) {
            if (auto* host_sb = pool.find_slot_bank(name)) {
                for (int l = 0; l < static_cast<int>(sb.layers.size()) && l < host_sb->n_layers; ++l) {
                    const float* p = sb.layers[static_cast<size_t>(l)].data<float>();
                    const size_t n = sb.layers[static_cast<size_t>(l)].size();
                    if (host_sb->layers[static_cast<size_t>(l)].size() == n) {
                        std::copy_n(p, n, host_sb->layers[static_cast<size_t>(l)].data());
                    }
                }
            }
        }

        const int V = last_logits.shape(-1);
        out_seq_last_logits.assign(last_logits.data<float>(), last_logits.data<float>() + static_cast<size_t>(B * V));
        return true;
    }

    mx::array run_dense_forward(const CompiledIR& compiled,
                                const mx::array&  x,
                                const std::unordered_map<std::string, mx::array>* param_override) {
        ExecCtx ectx;
        ectx.n_tokens       = x.shape(0);
        ectx.head_dim       = resolve_head_dim();
        ectx.param_override = param_override;
        ectx.slots.emplace("inputs", x);
        if (!compiled.exec_plan.empty() && !param_override) {
            for (const auto& step : compiled.exec_plan) {
                if (step.kind == FusedStepKind::FusedElemChain) {
                    const auto& first = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& last  = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_pointwise_mlx(v, nd, w);
                    }
                    ectx.slots.insert_or_assign(last.out, std::move(v));
                    continue;
                }
                if (step.kind == FusedStepKind::FusedMoeRouterTopK) {
                    const auto& first   = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                    const auto& topk_nd = compiled.ir.ops[static_cast<size_t>(step.op_end - 1)];
                    mx::array v = ectx.slots.at(first.in0);
                    for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
                        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                        const mx::array* w = nd.weight.empty() ? nullptr : try_lookup_dense(nd.weight, ectx);
                        v = apply_router_step_mlx(v, nd, w);
                    }
                    auto [probs, inds] = apply_topk_mlx(v, topk_nd);
                    ectx.slots.insert_or_assign(topk_nd.out, std::move(probs));
                    const std::string idx_out = !topk_nd.out2.empty()
                                                    ? topk_nd.out2
                                                    : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
                    if (!idx_out.empty()) ectx.slots.insert_or_assign(idx_out, std::move(inds));
                    continue;
                }
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    dispatch_op(*this, compiled.ir.ops[static_cast<size_t>(oi)], ectx);
                }
            }
        } else {
            for (const auto& node : compiled.ir.ops) {
                dispatch_op(*this, node, ectx);
            }
        }
        return ectx.slots.at("logits");
    }

    void clear_plans() {
        plan_.clear();
        fused_linears_.clear();
        fused_dense_linears_.clear();
        plan_owned_arrays_.clear();
        elem_chain_plans_.clear();
        router_topk_plans_.clear();
        hc_plans_.clear();
        ple_plans_.clear();
        gdn_plans_.clear();
        qsa_plans_.clear();
        moe_plans_.clear();
        slot_ids_.clear();
        slice_live_slot_ids_.clear();
        ple_step_idx_        = -1;
        ple_input_slot_      = -1;
        part_sq_slot_id_     = -1;
        embed_step_idx_      = -1;
        lm_head_step_idx_    = -1;
        final_hc_step_idx_   = -1;
        final_hyper_slot_id_ = -1;
        can_pipe_l0_         = false;
        plan_slice_step_idx_ = -1;
        plan_compute_dtype_  = mx::float32;
        mtp_                 = MtpPlan{};
        plan_built_          = false;
    }

    void reset_all() {
        clear_plans();
        qweights_.clear();
        dense_weights_.clear();
        param_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        adam_step_ = 0;
        cache_banks_.clear();
        paged_pools_.clear();
        ple_tables_.clear();
        ple_prefix_to_table_.clear();
        is_quantized_llm_ = false;
    }

    std::string                                        device_name_;
    ModelConfig                                        cfg_;
    bool                                               is_quantized_llm_ = false;
    bool                                               plan_built_       = false;
    std::unordered_map<std::string, QuantWeight>       qweights_;
    std::unordered_map<std::string, mx::array>         dense_weights_;
    std::vector<std::string>                           param_order_;
    std::unordered_map<std::string, mx::array>         adam_m_;
    std::unordered_map<std::string, mx::array>         adam_v_;
    int                                                adam_step_ = 0;
    std::unordered_map<std::string, CacheBank>         cache_banks_;
    std::unordered_map<uint64_t, MlxPagedPoolState>    paged_pools_;

    // Qwen4 PLE 128-shard N-gram 查表实例
    std::vector<mlx_detail::Qwen4PleTable>             ple_tables_;
    std::unordered_map<std::string, size_t>            ple_prefix_to_table_;

    // 扁平化热路径执行计划
    mx::Dtype                                          plan_compute_dtype_  = mx::float32;
    std::deque<mx::array>                              plan_owned_arrays_;
    std::vector<CompiledStep>                          plan_;
    std::vector<FusedLinear>                           fused_linears_;
    std::vector<FusedDenseLinear>                      fused_dense_linears_;
    std::vector<FusedElemChainPlan>                    elem_chain_plans_;
    std::vector<FusedRouterTopKPlan>                   router_topk_plans_;
    std::vector<HcPreMixPlan>                          hc_plans_;
    std::vector<PlePlan>                               ple_plans_;
    std::vector<GatedDeltaPlan>                        gdn_plans_;
    std::vector<QsaAttnPlan>                           qsa_plans_;
    std::vector<SparseMoePlan>                         moe_plans_;
    std::unordered_map<std::string, int>               slot_ids_;
    std::vector<int>                                   slice_live_slot_ids_;
    size_t                                             num_slots_           = 0;
    int                                                tokens_slot_id_      = -1;
    int                                                logits_slot_id_      = -1;
    int                                                part_sq_slot_id_     = -1;
    int                                                ple_step_idx_        = -1;
    int                                                ple_input_slot_      = -1;
    int                                                embed_step_idx_      = -1;
    int                                                lm_head_step_idx_    = -1;
    int                                                final_hc_step_idx_   = -1;
    int                                                final_hyper_slot_id_ = -1;
    bool                                               can_pipe_l0_         = false;
    int                                                plan_slice_step_idx_ = -1;

    // 热路径缓存的标量超参数（在 build_exec_plan 一次性解析，消除逐 token JSON 查找）
    int                                                cached_n_vocab_      = 0;
    int                                                cached_n_head_       = 0;
    int                                                cached_n_head_kv_    = 0;
    int                                                cached_head_dim_     = 64;
    float                                              cached_rms_eps_      = 1e-6f;
    float                                              cached_rope_base_    = 10000.0f;
    int                                                cached_hc_count_     = 1;
    int                                                cached_n_embd_       = 0;
    float                                              compiled_add_rmsnorm_eps_   = -1.0f;
    float                                              compiled_rmsnorm_gated_eps_ = -1.0f;
    int                                                compiled_hc_count_          = -1;
    int                                                compiled_hc_n_embd_         = -1;

    // Qwen4 MTP 投机解码计划与统计
    bool                                               mtp_requested_       = false;
    int                                                mtp_n_drafts_        = 0; // 0 = 自适应 [1..3], 1..8 = 固定草案步数
    MtpPlan                                            mtp_;
    MtpStats                                           mtp_stats_{};

    // mx::compile 与自定义 Metal 融合微内核
    using CompiledFn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
    CompiledFn compiled_swiglu_;
    CompiledFn compiled_add_rmsnorm_;
    CompiledFn compiled_hc_activate_;
    CompiledFn compiled_hc_inject_gate_;
    CompiledFn compiled_hc_inject_;
    CompiledFn compiled_delta_g_beta_;
    CompiledFn compiled_rmsnorm_gated_sigmoid_;
    CompiledFn compiled_mul_sigmoid_;

    mx::array                       eps_arr_       = mx::array({1e-6f}, {1}, mx::float32);
    mx::array                       rope_inv_freq_ = mx::array({1.0f}, {1}, mx::float32);
    mx::fast::CustomKernelFunction  kernel_qwen4_rmsnorm_;
    mx::fast::CustomKernelFunction  kernel_hc_inject_rmsnorm_;
    mx::fast::CustomKernelFunction  kernel_small_proj_gate_;
    mx::fast::CustomKernelFunction  kernel_delta_qk_norm_;
    mx::fast::CustomKernelFunction  kernel_hc_mix_;
    mx::fast::CustomKernelFunction  kernel_decode_conv_silu_;
    mx::fast::CustomKernelFunction  kernel_moe_combine_;
    mx::fast::CustomKernelFunction  kernel_moe_router_;
    mx::fast::CustomKernelFunction  kernel_gdn_decode_prework_;
    mx::fast::CustomKernelFunction  kernel_rmsnorm_gated_sigmoid_;
    mx::fast::CustomKernelFunction  kernel_hc_down_act_inj_;
    mx::fast::CustomKernelFunction  kernel_hc_down_act_inj_otf_;
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_;
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_otf_;
    mx::fast::CustomKernelFunction  kernel_outproj_hc_inject_;
    mx::fast::CustomKernelFunction  kernel_qsa_qk_norm_rope_;
    mx::fast::CustomKernelFunction  kernel_qsa_oproj_hc_inject_;
    mx::fast::CustomKernelFunction  kernel_router_gemv_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_gu_swiglu_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_down_combine_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_down_combine_hc_;
    mx::fast::CustomKernelFunction  kernel_hc_down_act_inj_batch_;
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_batch_;
    mx::fast::CustomKernelFunction  kernel_gdn_batch_prework_;
    mx::fast::CustomKernelFunction  kernel_moe_dedup_router_;
    mx::fast::CustomKernelFunction  kernel_moe_batch_gu_swiglu_;
    mx::fast::CustomKernelFunction  kernel_moe_batch_down_combine_;
    mx::fast::CustomKernelFunction  kernel_cascade_prefix_attn_;
    mx::fast::CustomKernelFunction  kernel_cascade_suffix_merge_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<MlxBackend>();
}

} // namespace llmoo
