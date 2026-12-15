#include "llmoo/backend/backend.hpp"
#include "llmoo/core/json.hpp"
#include "qwen4_ple.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        case InitType::XavierUniform: {
            float lim = std::sqrt(6.0f / static_cast<float>(std::max<int64_t>(1, fan_in + fan_out)));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::Normal: {
            std::normal_distribution<float> dist(0.0f, 0.02f);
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

    enum class StepKind : uint8_t {
        Op,
        FusedLinear,
        FusedResidualRmsNorm,
        FusedHcInjectPreMix,
    };

    struct CompiledStep {
        StepKind           kind        = StepKind::Op;
        size_t             orig_op_idx = 0;
        OpType             op          = OpType::LINEAR;
        int                layer_idx   = -1;
        int                in0         = -1;
        int                in1         = -1;
        int                in2         = -1;
        int                out         = -1;
        int                out2        = -1;
        int                out3        = -1; // FusedHcInjectPreMix 写回更新后的 hyper 槽位
        const QuantWeight* qw          = nullptr;
        const mx::array*   dw          = nullptr;
        const mx::array*   dbias       = nullptr;
        CacheBank*         cache       = nullptr;
        size_t             fused_idx   = 0;
    };

    struct ExecCtx {
        int                                        n_tokens = 1;
        int                                        n_past   = 0;
        int                                        head_dim = 64;
        std::unordered_map<std::string, mx::array> slots;
        const std::unordered_map<std::string, mx::array>* param_override = nullptr;
    };

    MlxBackend() {
        // 避免大型 MoE 专家堆叠权重（268~536 MB）触发 MLX 默认 50 MB 命令缓冲强制切分，消除数十次多余 CB commit 气泡
        setenv("MLX_MAX_MB_PER_BUFFER", "4096", /*overwrite=*/0);
        mx::set_default_device(mx::Device::gpu);
        const auto& info = mx::device_info();
        if (auto it = info.find("max_recommended_working_set_size"); it != info.end()) {
            if (const auto* sz = std::get_if<size_t>(&it->second); sz && *sz > 0) {
                mx::set_wired_limit(*sz);
            }
        }
        if (auto it = info.find("device_name"); it != info.end()) {
            if (const auto* s = std::get_if<std::string>(&it->second)) {
                device_name_ = "MLX(" + *s + ")";
            }
        }
        if (device_name_.empty()) device_name_ = "MLX_GPU";

        init_compiled_kernels();
    }

    const char* name() const override { return device_name_.c_str(); }

    bool load_gguf(const char*     path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        if (std::filesystem::is_directory(path)) {
            return load_safetensors_dir(path, max_ctx, out_cfg, out_vocab, out_weight_shapes);
        }

        reset_all();

        mx::GGUFLoad loaded;
        try {
            loaded = mx::load_gguf(path);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo/mlx] mx::load_gguf failed for '%s': %s\n", path, ex.what());
            return false;
        }

        auto& [tensors, meta] = loaded;

        cfg_           = ModelConfig{};
        cfg_.arch      = get_meta_str(meta, "general.architecture", "qwen2");
        cfg_.input_dim = get_meta_int(meta, cfg_.arch + ".input_dim", 0);
        cfg_.n_embd    = get_meta_int(meta, cfg_.arch + ".embedding_length", 896);
        cfg_.n_ff      = get_meta_int(meta, cfg_.arch + ".feed_forward_length", 4864);
        cfg_.n_layer   = get_meta_int(meta, cfg_.arch + ".block_count", 24);
        cfg_.n_head    = get_meta_int(meta, cfg_.arch + ".attention.head_count", 14);
        cfg_.n_head_kv = get_meta_int(meta, cfg_.arch + ".attention.head_count_kv", 2);
        cfg_.n_vocab   = get_meta_int(meta, cfg_.arch + ".vocab_size", 0);
        cfg_.rms_eps   = get_meta_float(meta, cfg_.arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.rope_base = get_meta_float(meta, cfg_.arch + ".rope.freq_base", 1000000.0f);
        cfg_.bos_id    = get_meta_int(meta, "tokenizer.ggml.bos_token_id", 151643);
        cfg_.eos_id    = get_meta_int(meta, "tokenizer.ggml.eos_token_id", 151645);
        cfg_.n_ctx     = pad_up(std::max(32, max_ctx), 32);

        out_vocab = VocabData{};
        if (auto it = meta.find("tokenizer.ggml.tokens"); it != meta.end()) {
            if (const auto* toks = std::get_if<std::vector<std::string>>(&it->second)) {
                out_vocab.tokens = *toks;
                cfg_.n_vocab     = static_cast<int>(toks->size());
            }
        }
        if (auto it = meta.find("tokenizer.ggml.merges"); it != meta.end()) {
            if (const auto* merges = std::get_if<std::vector<std::string>>(&it->second)) {
                out_vocab.merges = *merges;
            }
        }
        out_vocab.bos_id = cfg_.bos_id;
        out_vocab.eos_id = cfg_.eos_id;
        out_cfg          = cfg_;

        out_weight_shapes.clear();
        std::vector<mx::array> to_eval;

        for (const auto& [tname, arr] : tensors) {
            if (ends_with(tname, ".scales") || ends_with(tname, ".biases")) continue;

            std::string base = strip_weight_suffix(tname);
            auto sit = tensors.find(base + ".scales");
            auto bit = tensors.find(base + ".biases");
            if (sit != tensors.end() && bit != tensors.end()) {
                QuantWeight qw{
                    arr,
                    sit->second,
                    bit->second,
                    32,
                    8,
                    static_cast<int>(arr.shape(0)),
                    static_cast<int>(sit->second.shape(1)) * 32,
                    "affine"
                };
                if (qw.in_features > 0) {
                    qw.bits = static_cast<int>((static_cast<int64_t>(arr.shape(1)) * 32) / qw.in_features);
                }
                to_eval.push_back(qw.w);
                to_eval.push_back(qw.scales);
                to_eval.push_back(qw.biases);
                out_weight_shapes[tname] = TensorShape{{qw.in_features, qw.out_features}};
                qweights_.emplace(tname, std::move(qw));
            } else {
                dense_weights_.emplace(tname, arr);
                param_order_.push_back(tname);
                if (arr.ndim() == 2) {
                    out_weight_shapes[tname] = TensorShape{{arr.shape(1), arr.shape(0)}};
                } else if (arr.ndim() == 1) {
                    out_weight_shapes[tname] = TensorShape{{arr.shape(0)}};
                }
            }
        }

        is_quantized_llm_ = !qweights_.empty();
        if (is_quantized_llm_) {
            for (auto& [k, a] : dense_weights_) {
                if (a.dtype() == mx::float32) a = mx::astype(a, mx::float16);
                to_eval.push_back(a);
            }
        } else {
            for (auto& [k, a] : dense_weights_) to_eval.push_back(a);
        }

        if (!to_eval.empty()) mx::eval(to_eval);
        return true;
    }

    bool init_empty(const ModelConfig& cfg,
                    const ModelIR&     ir,
                    uint64_t           seed,
                    TensorShapeMap&    out_weight_shapes) override {
        reset_all();
        cfg_              = cfg;
        is_quantized_llm_ = false;
        out_weight_shapes.clear();

        if (ir.params.empty()) {
            std::fprintf(stderr, "[llmoo/mlx] init_empty requires ModelIR::params\n");
            return false;
        }

        std::mt19937_64 rng(seed);
        std::vector<mx::array> to_eval;

        for (const auto& p : ir.params) {
            mx::Shape mlx_shape;
            size_t numel = 1;
            if (p.shape.size() == 1) {
                mlx_shape = {static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]);
            } else if (p.shape.size() == 2) {
                mlx_shape = {static_cast<int>(p.shape[1]), static_cast<int>(p.shape[0])};
                numel     = static_cast<size_t>(p.shape[0]) * static_cast<size_t>(p.shape[1]);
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
            bank.dtype = to_mlx_dtype(spec.dtype);
            bank.sdpa_layout = (spec.mode == CacheMode::Append &&
                                cfg_.n_head_kv > 0 && head_dim > 0 &&
                                spec.feature_dim == cfg_.n_head_kv * head_dim);
            bank.n_head_kv = cfg_.n_head_kv;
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
            p.conv_state = mx::zeros({1, p.state_len, cfg_.n_embd * std::max(1, cfg_.hc_count)}, mx::bfloat16);
            to_eval.push_back(p.conv_state);
        }
        for (auto& g : gdn_plans_) {
            g.conv_state = mx::zeros({1, g.state_len, g.conv_dim}, mx::bfloat16);
            g.ssm_state  = mx::zeros({1, cfg_.linear_num_value_heads, cfg_.linear_value_head_dim, cfg_.linear_key_head_dim}, mx::float32);
            to_eval.push_back(g.conv_state);
            to_eval.push_back(g.ssm_state);
        }
        for (auto& q : qsa_plans_) {
            q.cached_block_keys.reset();
        }
        if (!to_eval.empty()) mx::eval(to_eval);
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        mx::array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        mx::array logits     = run_llm_plan(compiled, ids, &tokens, n_past);
        mx::array logits_f32 = mx::astype(mx::reshape(logits, {cfg_.n_vocab}), mx::float32);
        mx::eval(logits_f32);

        out_logits.resize(static_cast<size_t>(cfg_.n_vocab));
        std::memcpy(out_logits.data(), logits_f32.data<float>(),
                    static_cast<size_t>(cfg_.n_vocab) * sizeof(float));
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        mx::array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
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

        auto is_stop = [&](int32_t tid) {
            if (!stop_on_eos) return false;
            if (tid == eos_id || tid == bos_id) return true;
            return std::find(cfg_.eos_ids.begin(), cfg_.eos_ids.end(), tid) != cfg_.eos_ids.end();
        };

        // 含 PLE N-gram CPU 查表的模型（如 Qwen4）：每步按 host token_id 查表（<20 us），避免图内同步
        if (!ple_tables_.empty()) {
            int32_t cur_in = first_token;
            std::vector<int32_t> one_tok(1);
            for (int s = 0; s < n_steps; ++s) {
                one_tok[0] = cur_in;
                mx::array ids(one_tok.data(), {1}, mx::int32);
                mx::array nxt = run_llm_greedy_array(compiled, ids, &one_tok, n_past + s);
                mx::eval(nxt);
                const int32_t tid = nxt.item<int32_t>();
                out_tokens.push_back(tid);
                if (is_stop(tid)) return true;
                cur_in = tid;
            }
            return true;
        }

        // 标准 LLM（如 Qwen2）：1-step async_eval GPU 流水线，彻底消除 CPU 构图与 GPU 计算空泡
        mx::array cur_tok = run_llm_greedy_array(compiled, mx::array(&first_token, {1}, mx::int32), nullptr, n_past);
        mx::async_eval(cur_tok);

        for (int s = 1; s < n_steps; ++s) {
            mx::array nxt_tok = run_llm_greedy_array(compiled, cur_tok, nullptr, n_past + s);
            mx::async_eval(nxt_tok);

            const int32_t tid = cur_tok.item<int32_t>();
            out_tokens.push_back(tid);
            if (is_stop(tid)) {
                mx::eval(nxt_tok);
                return true;
            }
            cur_tok = std::move(nxt_tok);
        }

        const int32_t last_tid = cur_tok.item<int32_t>();
        out_tokens.push_back(last_tid);
        return true;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        if (batch_size <= 0 || cfg_.input_dim <= 0) return false;
        mx::array x(inputs.data(), {batch_size, cfg_.input_dim}, mx::float32);
        mx::array logits = mx::astype(run_dense_forward(compiled, x, nullptr), mx::float32);
        mx::eval(logits);

        const size_t n = static_cast<size_t>(batch_size) * static_cast<size_t>(cfg_.n_vocab);
        out_logits.resize(n);
        std::memcpy(out_logits.data(), logits.data<float>(), n * sizeof(float));
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        if (batch_size <= 0 || cfg_.input_dim <= 0 || param_order_.empty()) return false;

        mx::array x(inputs.data(), {batch_size, cfg_.input_dim}, mx::float32);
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
            mx::array& w = dense_weights_.at(pname);
            const mx::array& g = grads[i];

            if (train_cfg.optimizer == OptimizerType::SGD) {
                w = mx::subtract(w, mx::multiply(mx::array(lr), mx::add(g, mx::multiply(mx::array(wd), w))));
                eval_list.push_back(w);
            } else {
                mx::array& m = adam_m_.at(pname);
                mx::array& v = adam_v_.at(pname);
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
        out_metrics.total    = batch_size;
        out_metrics.loss     = static_cast<double>(loss.item<float>());
        out_metrics.correct  = static_cast<int>(corr.item<uint32_t>());
        out_metrics.accuracy = static_cast<double>(out_metrics.correct) / static_cast<double>(batch_size);
        return true;
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        if (dense_weights_.empty()) return false;
        std::unordered_map<std::string, mx::array> out_arrs;
        for (const auto& name : param_order_) {
            out_arrs.emplace(name, mx::contiguous(dense_weights_.at(name)));
        }
        std::unordered_map<std::string, mx::GGUFMetaData> meta;
        meta["general.architecture"] = cfg.arch;
        if (cfg.input_dim > 0) meta[cfg.arch + ".input_dim"]           = mx::array(static_cast<uint32_t>(cfg.input_dim));
        if (cfg.n_embd > 0)    meta[cfg.arch + ".embedding_length"]    = mx::array(static_cast<uint32_t>(cfg.n_embd));
        if (cfg.n_ff > 0)      meta[cfg.arch + ".feed_forward_length"] = mx::array(static_cast<uint32_t>(cfg.n_ff));
        if (cfg.n_layer > 0)   meta[cfg.arch + ".block_count"]         = mx::array(static_cast<uint32_t>(cfg.n_layer));
        if (cfg.n_vocab > 0)   meta[cfg.arch + ".vocab_size"]          = mx::array(static_cast<uint32_t>(cfg.n_vocab));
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
        c.slots.insert_or_assign(node.out, mx::fast::rms_norm(c.slots.at(node.in0), lookup_dense(node.weight, c), cfg_.rms_eps));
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

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const mx::array& in = c.slots.at(node.in0);
        const int n_h       = in.shape(2) / c.head_dim;
        mx::array x4        = mx::transpose(mx::reshape(in, {1, c.n_tokens, n_h, c.head_dim}), {0, 2, 1, 3});
        c.slots.insert_or_assign(node.out, mx::fast::rope(x4, c.head_dim, false, cfg_.rope_base, 1.0f, c.n_past));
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
        c.slots.insert_or_assign(node.out, mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, c.n_tokens, cfg_.n_embd}));
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, compiled_swiglu_({c.slots.at(node.in0), c.slots.at(node.in1)})[0]);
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

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::add(c.slots.at(node.in0), c.slots.at(node.in1)));
    }

    void op_HC_EXPAND(const OpNode& node, ExecCtx& c) {
        c.slots.insert_or_assign(node.out, mx::tile(c.slots.at(node.in0), {1, 1, std::max(1, cfg_.hc_count)}));
    }

    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}

private:
    int resolve_head_dim() const noexcept {
        if (cfg_.head_dim > 0) return cfg_.head_dim;
        return (cfg_.n_head > 0) ? (cfg_.n_embd / cfg_.n_head) : 64;
    }

    void init_compiled_kernels() {
        compiled_swiglu_ = mx::compile(
            [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                const mx::array& g = in[0];
                const mx::array& u = in[1];
                return {mx::multiply(mx::multiply(g, mx::sigmoid(g)), u)};
            },
            /*shapeless=*/true);

        compiled_add_rmsnorm_ = mx::compile(
            [this](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                mx::array x = mx::add(in[0], in[1]);
                mx::array h = mx::fast::rms_norm(x, in[2], cfg_.rms_eps);
                return {std::move(x), std::move(h)};
            },
            /*shapeless=*/true);

        compiled_hc_activate_ = mx::compile(
            [this](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                mx::array s = mx::multiply(in[0], mx::array(1.0f / static_cast<float>(std::max(1, cfg_.hc_count)), in[0].dtype()));
                return {mx::multiply(s, mx::sigmoid(s))};
            },
            /*shapeless=*/true);

        compiled_hc_inject_gate_ = mx::compile(
            [this](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                mx::array s = mx::multiply(in[0], mx::array(1.0f / static_cast<float>(std::max(1, cfg_.hc_count)), in[0].dtype()));
                return {mx::multiply(mx::array(2.0f, in[0].dtype()), mx::sigmoid(s))};
            },
            /*shapeless=*/true);

        compiled_hc_inject_ = mx::compile(
            [this](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                // in[0]=hyper [1,L,hc*D], in[1]=branch [1,L,D], in[2]=w [1,L,hc]
                const int hc = std::max(1, cfg_.hc_count);
                const int d  = cfg_.n_embd;
                mx::array b4 = mx::expand_dims(in[1], -2); // [1,L,1,D]
                mx::array w4 = mx::expand_dims(in[2], -1); // [1,L,hc,1]
                mx::array inj = mx::reshape(mx::multiply(b4, w4), {1, -1, hc * d});
                return {mx::add(in[0], inj)};
            },
            /*shapeless=*/true);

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

        compiled_rmsnorm_gated_sigmoid_ = mx::compile(
            [this](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                // in[0]=y [1,L,Hv,Dv], in[1]=z [1,L,Hv,Dv], in[2]=weight [Dv]
                mx::array yn = mx::astype(mx::fast::rms_norm(in[0], in[2], cfg_.rms_eps), mx::float32);
                mx::array gn = mx::sigmoid(mx::astype(in[1], mx::float32));
                return {mx::astype(mx::multiply(yn, gn), in[0].dtype())};
            },
            /*shapeless=*/true);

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
                const device bfloat16_t* m = moe_out + size_t(t) * (K * D) + c;
                const device bfloat16_t* s = scores  + size_t(t) * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += float(m[size_t(k) * D]) * float(s[k]);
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
                threadgroup float sg_val[N_SG];
                threadgroup uint  sg_idx[N_SG];
                threadgroup float top_v[K];
                threadgroup uint  top_i[K];
                threadgroup uint  picked_global;

                float x  = float(logits[size_t(t) * E + lid]);
                float mv = simd_max(x);
                if (lane == 0) sg_val[sg] = mv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float max_v = (lane < N_SG) ? sg_val[lane] : -INFINITY;
                max_v = simd_max(max_v);

                float ex = metal::exp(x - max_v);
                float se = simd_sum(ex);
                if (lane == 0) sg_val[sg] = se;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sum_e = (lane < N_SG) ? sg_val[lane] : 0.0f;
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

        // 11. 融合 HC Decode: 8-bit down_proj + hc_activate + block_inject_weight + inject_gate（3 串行核 -> 1 核 × 81）
        kernel_hc_down_act_inj_ = mx::fast::metal_kernel(
            "llmoo_hc_down_act_inj",
            {"x", "dw", "ds", "db", "inj_w"},
            {"mix_out", "inj_out"},
            R"METAL(
                uint tg_y = threadgroup_position_in_grid.y;
                uint sg   = simdgroup_index_in_threadgroup;
                uint lane = thread_index_in_simdgroup;
                constexpr int N_PACK = K / 4;
                constexpr int N_GRP  = K / GS;
                const device bfloat4* xv4 = (const device bfloat4*)x;

                if (tg_y < uint(N_DOWN / 4)) {
                    uint row = tg_y * 4 + sg;
                    const device uchar4*     wr = (const device uchar4*)(dw + size_t(row) * N_PACK);
                    const device bfloat16_t* sr = ds + size_t(row) * N_GRP;
                    const device bfloat16_t* br = db + size_t(row) * N_GRP;
                    float acc = 0.0f;
                    for (int step = 0; step < K / 256; ++step) {
                        uint v4i = uint(step) * 64 + lane * 2;
                        uint g   = (v4i * 4) / GS;
                        float4 a0 = float4(xv4[v4i + 0]);
                        float4 a1 = float4(xv4[v4i + 1]);
                        float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                        float dot  = metal::dot(a0, float4(wr[v4i + 0])) + metal::dot(a1, float4(wr[v4i + 1]));
                        acc += float(sr[g]) * dot + float(br[g]) * xsum;
                    }
                    float total = simd_sum(acc);
                    if (lane == 0) {
                        float s = float(bfloat16_t(total)) * (1.0f / float(HC));
                        mix_out[row] = bfloat16_t(s / (1.0f + metal::exp(-s)));
                    }
                } else if (HAS_INJ && sg < uint(HC)) {
                    const device bfloat4* wv4 = (const device bfloat4*)(inj_w + size_t(sg) * K);
                    float acc = 0.0f;
                    for (int step = 0; step < K / 256; ++step) {
                        uint v4i = uint(step) * 64 + lane * 2;
                        acc += metal::dot(float4(xv4[v4i + 0]), float4(wv4[v4i + 0])) +
                               metal::dot(float4(xv4[v4i + 1]), float4(wv4[v4i + 1]));
                    }
                    float total = simd_sum(acc);
                    if (lane == 0) {
                        float s = total * (1.0f / float(HC));
                        inj_out[sg] = bfloat16_t(2.0f / (1.0f + metal::exp(-s)));
                    }
                }
            )METAL",
            "", /*ensure_row_contiguous=*/true);

        // 12. 融合 HC Decode: 8-bit up_proj + sigmoid 多流混合（2 串行核 -> 1 核 × 81，彻底消除 up_out 写 DRAM）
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
                    threadgroup float sg_val[4];
                    threadgroup uint  sg_idx[4];
                    threadgroup float top_v[K_EXP];
                    threadgroup uint  top_i[K_EXP];
                    threadgroup uint  picked_global;

                    float l0 = float(logits[lid]);
                    float l1 = float(logits[lid + 128]);
                    float mv = simd_max(metal::max(l0, l1));
                    if (lane == 0) sg_val[sg] = mv;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float max_v = (lane < 4) ? sg_val[lane] : -INFINITY;
                    max_v = simd_max(max_v);

                    float e0 = metal::exp(l0 - max_v);
                    float e1 = metal::exp(l1 - max_v);
                    float se = simd_sum(e0 + e1);
                    if (lane == 0) sg_val[sg] = se;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum_e = (lane < 4) ? sg_val[lane] : 0.0f;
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
                    selected_e = top_i[z];
                    if (tg_y == 0 && z == 0 && lid < uint(K_EXP)) {
                        float w = top_v[lid];
                        if (NORM_TOPK) {
                            float s = 0.0f;
                            for (int k = 0; k < K_EXP; ++k) s += top_v[k];
                            w = w / s;
                        }
                        inds_out[lid]   = top_i[lid];
                        scores_out[lid] = bfloat16_t(w);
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

        cfg_.n_embd    = static_cast<int>(tc["hidden_size"].as_int(2048));
        cfg_.n_layer   = static_cast<int>(tc["num_hidden_layers"].as_int(40));
        cfg_.n_head    = static_cast<int>(tc["num_attention_heads"].as_int(16));
        cfg_.n_head_kv = static_cast<int>(tc["num_key_value_heads"].as_int(2));
        cfg_.head_dim  = static_cast<int>(tc["head_dim"].as_int(cfg_.n_embd / std::max(1, cfg_.n_head)));
        cfg_.n_vocab   = static_cast<int>(tc["vocab_size"].as_int(248320));
        cfg_.rms_eps   = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
        cfg_.n_ctx     = pad_up(std::max(32, max_ctx), 32);

        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            cfg_.rope_base             = static_cast<float>(rp["rope_theta"].as_double(10000000.0));
            cfg_.partial_rotary_factor = static_cast<float>(rp["partial_rotary_factor"].as_double(0.25));
        } else {
            cfg_.rope_base             = static_cast<float>(tc["rope_theta"].as_double(10000000.0));
            cfg_.partial_rotary_factor = static_cast<float>(tc["partial_rotary_factor"].as_double(0.25));
        }

        cfg_.bos_id = static_cast<int>(tc["bos_token_id"].as_int(248044));
        cfg_.eos_id = static_cast<int>(tc["eos_token_id"].as_int(248044)); // PLE 使用 text_config.eos_token_id (248044)
        cfg_.eos_ids.clear();
        if (root.contains("eos_token_id")) {
            if (root["eos_token_id"].is_array()) {
                for (const auto& v : root["eos_token_id"].as_array()) {
                    cfg_.eos_ids.push_back(static_cast<int>(v.as_int()));
                }
            } else if (root["eos_token_id"].is_number()) {
                cfg_.eos_ids.push_back(static_cast<int>(root["eos_token_id"].as_int()));
            }
        }
        if (cfg_.eos_ids.empty()) cfg_.eos_ids.push_back(cfg_.eos_id);

        cfg_.full_attention_interval = static_cast<int>(tc["full_attention_interval"].as_int(4));
        if (tc["layer_types"].is_array()) {
            for (const auto& lt : tc["layer_types"].as_array()) {
                cfg_.layer_types.push_back(lt.as_string());
            }
        }
        cfg_.linear_conv_kernel_dim = static_cast<int>(tc["linear_conv_kernel_dim"].as_int(4));
        cfg_.linear_num_key_heads   = static_cast<int>(tc["linear_num_key_heads"].as_int(16));
        cfg_.linear_key_head_dim    = static_cast<int>(tc["linear_key_head_dim"].as_int(128));
        cfg_.linear_num_value_heads = static_cast<int>(tc["linear_num_value_heads"].as_int(32));
        cfg_.linear_value_head_dim  = static_cast<int>(tc["linear_value_head_dim"].as_int(128));

        cfg_.indexer_budget         = static_cast<int>(tc["indexer_budget"].as_int(2048));
        cfg_.indexer_compress_ratio = static_cast<int>(tc["indexer_compress_ratio"].as_int(4));
        cfg_.indexer_head_dim       = static_cast<int>(tc["indexer_head_dim"].as_int(128));
        cfg_.indexer_n_heads        = static_cast<int>(tc["indexer_n_heads"].as_int(4));
        cfg_.indexer_kv_heads       = static_cast<int>(tc["indexer_kv_heads"].as_int(1));

        cfg_.hc_count   = static_cast<int>(tc["hc_count"].as_int(4));
        cfg_.hc_lowrank = static_cast<int>(tc["hc_lowrank"].as_int(256));

        cfg_.num_experts                     = static_cast<int>(tc["num_experts"].as_int(256));
        cfg_.num_experts_per_tok             = static_cast<int>(tc["num_experts_per_tok"].as_int(8));
        cfg_.moe_intermediate_size           = static_cast<int>(tc["moe_intermediate_size"].as_int(512));
        cfg_.shared_expert_intermediate_size = static_cast<int>(tc["shared_expert_intermediate_size"].as_int(512));
        cfg_.norm_topk_prob                  = tc.contains("norm_topk_prob") ? tc["norm_topk_prob"].as_bool(true) : true;
        cfg_.tie_word_embeddings             = tc.contains("tie_word_embeddings") ? tc["tie_word_embeddings"].as_bool(false) : false;
        cfg_.output_gate_type                = tc.contains("output_gate_type") ? tc["output_gate_type"].as_string() : "sigmoid";

        if (tc["ple_layer_ids"].is_array()) {
            for (const auto& lid : tc["ple_layer_ids"].as_array()) {
                cfg_.ple_layer_ids.push_back(static_cast<int>(lid.as_int()));
            }
        }
        cfg_.ple_embed_dim                      = static_cast<int>(tc["ple_embed_dim"].as_int(cfg_.n_embd));
        cfg_.ple_conv_kernel_size               = static_cast<int>(tc["ple_conv_kernel_size"].as_int(4));
        cfg_.ngram_size                         = static_cast<int>(tc["ngram_size"].as_int(3));
        cfg_.heads_per_ngram                    = static_cast<int>(tc["heads_per_ngram"].as_int(8));
        cfg_.ngram_vocab_size_base              = static_cast<int>(tc["ngram_vocab_size_base"].as_int(10000000));
        cfg_.make_ngram_vocab_size_divisible_by = static_cast<int>(tc["make_ngram_vocab_size_divisible_by"].as_int(512));
        cfg_.split_ngram_parts                  = static_cast<int>(tc["split_ngram_parts"].as_int(128));
        cfg_.ple_seed                           = static_cast<int>(tc["seed"].as_int(1234));

        out_cfg   = cfg_;
        out_vocab = VocabData{};
        out_vocab.bos_id = cfg_.bos_id;
        out_vocab.eos_id = cfg_.eos_id;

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
        for (size_t pi = 0; pi < cfg_.ple_layer_ids.size(); ++pi) {
            const int lidx = cfg_.ple_layer_ids[pi] - 1;
            const std::string ple_prefix = "language_model.model.layers." + std::to_string(lidx) + ".ple";
            mlx_detail::Qwen4PleTable tbl;
            if (!tbl.init(dir_path, cfg_, ple_prefix, static_cast<int>(pi), weight_map, quant_cfg, ple_ssd_offload)) {
                std::fprintf(stderr, "[llmoo/mlx] Failed to initialize PLE N-gram table for layer %d\n", lidx);
                return false;
            }
            ple_prefix_to_table_[ple_prefix] = ple_tables_.size();
            ple_tables_.push_back(std::move(tbl));
        }

        // 过滤仅包含语言模型主干权重的 shard（完全跳过纯 vision / mtp / 已由 PLE 索引的 N-gram shard！）
        auto is_backbone_key = [](const std::string& k) -> bool {
            if (!starts_with(k, "language_model.")) return false;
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

        std::printf("[llmoo/mlx] Loading %s from %zu/%zu backbone safetensors shards (PLE SSD offload=%s)...\n",
                    cfg_.arch.c_str(), shard_order.size(),
                    std::max(shard_order.size(), seen_shards.size()),
                    ple_ssd_offload ? "ON" : "OFF");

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

                    QuantWeight qw{
                        arr,
                        sit->second,
                        bit->second,
                        gs,
                        bits,
                        out_f,
                        in_f,
                        mode
                    };
                    shard_eval.push_back(qw.w);
                    shard_eval.push_back(qw.scales);
                    shard_eval.push_back(qw.biases);
                    out_weight_shapes[tname] = TensorShape{{in_f, out_f}};
                    qweights_.emplace(tname, std::move(qw));
                } else {
                    dense_weights_.emplace(tname, arr);
                    shard_eval.push_back(arr);
                    if (arr.ndim() == 2) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(1), arr.shape(0)}};
                    } else if (arr.ndim() == 1) {
                        out_weight_shapes[tname] = TensorShape{{arr.shape(0)}};
                    }
                }
            }
            if (!shard_eval.empty()) mx::eval(shard_eval);
        }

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

    // 尝试将多个共享同一输入的投影融合为单次 quantized_matmul（自动校验 bits/group_size/mode 一致性，融合后立刻释放原分片避免显存翻倍）
    FusedProj build_fused_proj(const std::vector<std::string>& weight_names,
                               std::vector<mx::array>&         /*to_eval*/) {
        FusedProj fp;
        fp.fallback.reserve(weight_names.size());
        bool can_fuse = (weight_names.size() >= 2);
        const QuantWeight* first = nullptr;
        for (const auto& wn : weight_names) {
            LinearRef ref = make_linear_ref(wn);
            fp.fallback.push_back(ref);
            if (!ref.qw || ref.qw->w.ndim() != 2) {
                can_fuse = false;
            } else if (!first) {
                first = ref.qw;
            } else if (ref.qw->bits != first->bits ||
                       ref.qw->group_size != first->group_size ||
                       ref.qw->mode != first->mode ||
                       ref.qw->in_features != first->in_features) {
                can_fuse = false;
            }
        }
        if (can_fuse && first) {
            std::vector<mx::array> ws, ss, bs;
            int offset = 0;
            for (size_t i = 0; i < fp.fallback.size(); ++i) {
                const QuantWeight* q = fp.fallback[i].qw;
                ws.push_back(q->w);
                ss.push_back(q->scales);
                bs.push_back(q->biases);
                offset += q->out_features;
                if (i + 1 < fp.fallback.size()) fp.split_indices.push_back(offset);
            }
            mx::array fw = mx::concatenate(ws, 0);
            mx::array fs = mx::concatenate(ss, 0);
            mx::array fb = mx::concatenate(bs, 0);
            mx::eval({fw, fs, fb});
            const int gs = first->group_size;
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
        const int pos = n_past % bank.spec.length;
        const int end = std::min(bank.spec.length, pos + n_tokens);
        const int len = end - pos;
        mx::array chunk = mx::slice(src, {0, 0, 0}, {1, len, bank.spec.feature_dim});
        bank.layers[l]  = mx::slice_update(bank.layers[l], chunk, {0, pos, 0}, {1, end, bank.spec.feature_dim});
        return bank.layers[l];
    }

    mx::array update_cache_set(CacheBank& bank, int layer_idx, mx::array src, int n_tokens) {
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? layer_idx : 0);
        if (src.dtype() != bank.dtype) src = mx::astype(src, bank.dtype);
        bank.layers[l] = mx::slice_update(bank.layers[l], src, {0, 0, 0},
                                          {1, std::min(n_tokens, bank.spec.length), bank.spec.feature_dim});
        return bank.layers[l];
    }

    // ========================================================================
    // 编译扁平执行计划（预解析指针 + 融合 QKV/Gate+Up/GDN/MoE 权重）
    // ========================================================================
    void build_exec_plan(const CompiledIR& compiled) {
        clear_plans();
        plan_built_ = true;

        auto get_slot_id = [&](const std::string& name) -> int {
            if (name.empty()) return -1;
            auto it = slot_ids_.find(name);
            if (it != slot_ids_.end()) return it->second;
            int id = static_cast<int>(slot_ids_.size());
            slot_ids_.emplace(name, id);
            return id;
        };

        tokens_slot_id_ = get_slot_id("tokens");
        logits_slot_id_ = get_slot_id("logits");
        for (const auto& s : compiled.slice_live_slots) {
            slice_live_slot_ids_.push_back(get_slot_id(s));
        }

        const auto& ops = compiled.ir.ops;
        std::vector<mx::array> to_eval;
        plan_slice_step_idx_ = -1;
        eps_arr_ = mx::array({cfg_.rms_eps}, {1}, mx::float32);
        to_eval.push_back(eps_arr_);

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
            const int hc = std::max(1, cfg_.hc_count);
            mx::array nw = *try_lookup_dense_raw(p + ".hc_norm.weight");
            mx::array nw1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                        {hc, cfg_.n_embd});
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

        for (size_t i = 0; i < ops.size(); ) {
            if (compiled.prefill_last_token_slice_op >= 0 &&
                static_cast<int>(i) == compiled.prefill_last_token_slice_op) {
                plan_slice_step_idx_ = static_cast<int>(plan_.size());
            }

            // 1. 尝试融合共享输入的连续量化 Linear（如 Qwen2 Q/K/V 与 Gate/Up）
            if (is_quantized_llm_ && ops[i].op == OpType::LINEAR) {
                if (const QuantWeight* first_qw = lookup_quant(ops[i].weight)) {
                    size_t j = i + 1;
                    const std::string& shared_in = ops[i].in0;
                    bool all_bias  = !ops[i].bias.empty() && dense_weights_.count(ops[i].bias);
                    bool none_bias = ops[i].bias.empty();

                    while (j < ops.size() &&
                           ops[j].op == OpType::LINEAR &&
                           ops[j].in0 == shared_in &&
                           ops[j].out != shared_in &&
                           ops[j - 1].out != shared_in &&
                           static_cast<int>(j) != compiled.prefill_last_token_slice_op) {
                        const QuantWeight* qj = lookup_quant(ops[j].weight);
                        if (!qj || qj->bits != first_qw->bits || qj->group_size != first_qw->group_size ||
                            qj->mode != first_qw->mode || qj->in_features != first_qw->in_features) {
                            break;
                        }
                        bool has_b = !ops[j].bias.empty() && dense_weights_.count(ops[j].bias);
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
                            if (all_bias) biases.push_back(dense_weights_.at(ops[k].bias));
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
                }
            }

            // 2. 尝试融合 RESIDUAL_ADD(x, src) -> x + RMS_NORM(x, w) -> xb
            if (is_quantized_llm_ &&
                ops[i].op == OpType::RESIDUAL_ADD &&
                i + 1 < ops.size() &&
                ops[i + 1].op == OpType::RMS_NORM &&
                ops[i + 1].in0 == ops[i].out &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op) {
                if (const mx::array* nw = try_lookup_dense_raw(ops[i + 1].weight)) {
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

            // 2b. 融合 HC_INJECT(hyper, branch, inj_w) -> hyper + HC_PRE_MIX(hyper) -> (mixed, next_inj_w)
            if (ops[i].op == OpType::HC_INJECT &&
                i + 1 < ops.size() &&
                ops[i + 1].op == OpType::HC_PRE_MIX &&
                ops[i + 1].in0 == ops[i].out &&
                static_cast<int>(i + 1) != compiled.prefill_last_token_slice_op &&
                cfg_.n_embd >= 256 && (cfg_.n_embd % 256 == 0)) {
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

            if (node.op == OpType::HC_PRE_MIX) {
                st.fused_idx = make_hc_plan(node.weight, st.out2 >= 0);
            } else if (node.op == OpType::PLE_LAYER) {
                const std::string& p = node.weight;
                const int hc = std::max(1, cfg_.hc_count);
                auto make_grp_w1 = [&](const std::string& key) {
                    mx::array nw = *try_lookup_dense_raw(key);
                    mx::array w1 = mx::reshape(mx::add(mx::array(1.0f, mx::float32), mx::astype(nw, mx::float32)),
                                               {hc, cfg_.n_embd});
                    to_eval.push_back(w1);
                    return w1;
                };
                mx::array cw = *try_lookup_dense_raw(p + ".conv1d.weight");
                mx::array cw_dec = mx::transpose(mx::astype(mx::squeeze(cw, -1), mx::float32)); // [K, C]
                to_eval.push_back(cw_dec);
                const int dilation  = std::max(1, cfg_.ngram_size);
                const int state_len = std::max(1, (cfg_.ple_conv_kernel_size - 1) * dilation);
                mx::array cstate = mx::zeros({1, state_len, cfg_.n_embd * hc}, mx::bfloat16);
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
            } else if (node.op == OpType::GATED_DELTANET) {
                const std::string& p = node.weight;
                mx::array cw = *try_lookup_dense_raw(p + ".conv1d.weight");
                mx::array cw_dec = mx::transpose(mx::astype(mx::squeeze(cw, -1), mx::float32)); // [4, conv_dim]
                mx::array a_log = *try_lookup_dense_raw(p + ".A_log");
                mx::array neg_exp_a = mx::negative(mx::exp(mx::astype(a_log, mx::float32)));
                mx::array dt_b = mx::astype(*try_lookup_dense_raw(p + ".dt_bias"), mx::float32);
                mx::array nw   = *try_lookup_dense_raw(p + ".norm.weight");
                const int conv_dim  = cfg_.linear_num_key_heads * cfg_.linear_key_head_dim * 2 +
                                      cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
                const int state_len = std::max(1, cfg_.linear_conv_kernel_dim - 1);
                mx::array cstate = mx::zeros({1, state_len, conv_dim}, mx::bfloat16);
                mx::array sstate = mx::zeros({1, cfg_.linear_num_value_heads, cfg_.linear_value_head_dim, cfg_.linear_key_head_dim}, mx::float32);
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
                    } else {
                        st.qw = lookup_quant(node.weight);
                        if (!st.qw) st.dw = try_lookup_dense_raw(node.weight);
                    }
                }
                if (!node.bias.empty()) {
                    st.dbias = try_lookup_dense_raw(node.bias);
                }
            }

            plan_.push_back(st);
            ++i;
        }

        num_slots_ = slot_ids_.size();
        if (!to_eval.empty()) mx::eval(to_eval);
    }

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

    mx::array run_ple_layer(PlePlan& pp, const mx::array& hyper, const std::vector<int32_t>& host_tokens) {
        const int L  = hyper.shape(1);
        const int hc = std::max(1, cfg_.hc_count);
        const int d  = cfg_.n_embd;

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
                {{"KS", cfg_.ple_conv_kernel_size}, {"STRIDE", pp.dilation}, {"C", C}},
                std::nullopt, false, {})[0];
        } else {
            mx::array c = mx::conv1d(conv_in, pp.conv1d_w, /*stride=*/1, /*padding=*/0,
                                     /*dilation=*/pp.dilation, /*groups=*/hc * d);
            conv_out = mx::multiply(c, mx::sigmoid(c));
        }
        return mx::add(hyper, mx::add(gated_values, conv_out));
    }

    mx::array run_gated_deltanet(GatedDeltaPlan& gp, const mx::array& mixed) {
        const int L  = mixed.shape(1);
        const int hk = cfg_.linear_num_key_heads;
        const int dk = cfg_.linear_key_head_dim;
        const int hv = cfg_.linear_num_value_heads;
        const int dv = cfg_.linear_value_head_dim;
        const int key_dim = hk * dk;

        auto projs = gp.in_proj.apply(mixed);
        const mx::array& mixed_qkv = projs[0]; // [1, L, 8192]
        const mx::array& z_flat    = projs[1]; // [1, L, 4096]
        const mx::array& b         = projs[2]; // [1, L, 32]
        const mx::array& a         = projs[3]; // [1, L, 32]

        mx::array y = mx::array(0.0f);
        if (L == 1 && dk == dv && gp.state_len == 3 && mixed.dtype() == mx::bfloat16) {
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
        } else {
            // Prefill 路径：原生 conv1d + 单核 Q/K L2 Norm + Metal 4 NAX 分块 gated_delta_update
            mx::array conv_in = mx::concatenate({gp.conv_state, mixed_qkv}, 1);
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
            auto gdu = mx::fast::gated_delta_update(qk_norm[0], qk_norm[1], v, gb[0], gb[1], gp.ssm_state);
            y = std::move(gdu[0]);
            gp.ssm_state = std::move(gdu[1]);
        }

        // 5. 单核融合 RMSNormGated(sigmoid) + out_proj
        mx::array normed = (dv == 128 && y.dtype() == mx::bfloat16)
            ? kernel_rmsnorm_gated_sigmoid_(
                  {y, z_flat, gp.norm_w, eps_arr_},
                  {{1, L, hv * dv}},
                  {y.dtype()},
                  {dv, L * hv, 1},
                  {dv, 1, 1},
                  {{"DV", dv}},
                  std::nullopt, false, {})[0]
            : mx::reshape(compiled_rmsnorm_gated_sigmoid_({y, mx::reshape(z_flat, {1, L, hv, dv}), gp.norm_w})[0],
                          {1, L, hv * dv});
        return gp.out_proj.apply(normed);
    }

    mx::array run_qsa_attention(QsaAttnPlan& qp, const mx::array& mixed, int n_past) {
        const int L        = mixed.shape(1);
        const int n_head   = cfg_.n_head;
        const int n_kv     = cfg_.n_head_kv;
        const int hdim     = resolve_head_dim();
        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(hdim) * cfg_.partial_rotary_factor));
        const int idx_nh   = cfg_.indexer_n_heads;
        const int idx_hd   = cfg_.indexer_head_dim;
        const int comp_r   = std::max(1, cfg_.indexer_compress_ratio);
        const int blk_topk = std::max(1, cfg_.indexer_budget / comp_r);

        auto projs = qp.qkv_idx_proj.apply(mixed);
        const mx::array& q_raw   = projs[0]; // [1, L, n_head * hdim * 2]
        const mx::array& k_raw   = projs[1]; // [1, L, n_kv * hdim]
        const mx::array& v_raw   = projs[2]; // [1, L, n_kv * hdim]
        const mx::array& idx_raw = projs[3]; // [1, L, (idx_nh + 1) * idx_hd]

        // 1. 单 Metal 核直接从 q_raw 跨步归一化 Q（零拷贝），gate 保持视图待末尾融合
        mx::array q_normed = run_qwen4_rmsnorm(q_raw, qp.q_norm_w1, {1, L, n_head, hdim}, hdim, 1, hdim * 2);
        mx::array queries  = mx::transpose(q_normed, {0, 2, 1, 3});
        mx::array gate     = mx::slice(mx::reshape(q_raw, {1, L, n_head, hdim * 2}),
                                       {0, 0, 0, hdim}, {1, L, n_head, hdim * 2});

        mx::array keys   = mx::transpose(run_qwen4_rmsnorm(k_raw, qp.k_norm_w1, {1, L, n_kv, hdim}, hdim, 1, hdim), {0, 2, 1, 3});
        mx::array values = mx::transpose(mx::reshape(v_raw, {1, L, n_kv, hdim}), {0, 2, 1, 3});

        // 2. Partial NeoX RoPE（仅旋转前 rope_dim=64 维，1D 文本下与 MRoPE 完全等价）
        queries = mx::fast::rope(queries, rope_dim, false, cfg_.rope_base, 1.0f, n_past);
        keys    = mx::fast::rope(keys,    rope_dim, false, cfg_.rope_base, 1.0f, n_past);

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
            idx_q = mx::fast::rope(idx_q, rope_dim, false, cfg_.rope_base, 1.0f, n_past);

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
                blk_norm = mx::fast::rope(blk_norm, rope_dim, false, cfg_.rope_base,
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

        mx::array attn_t = mx::transpose(attn_out, {0, 2, 1, 3}); // [1, L, n_head, hdim]
        mx::array gated  = mx::reshape(compiled_mul_sigmoid_({attn_t, gate})[0], {1, L, n_head * hdim});
        return qp.o_proj.apply(gated);
    }

    mx::array run_sparse_moe(const SparseMoePlan& mp, const mx::array& x) {
        const int L = x.shape(1);
        const int D = x.shape(2);
        const int K = cfg_.num_experts_per_tok;

        // 1. Decode 极致 3-Stage 融合路径（router_gemv -> inline softmax+top-K+gate+up+SwiGLU -> 9-SG parallel down+combine）
        if (L == 1 && x.dtype() == mx::bfloat16 && cfg_.num_experts == 256 &&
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
                    {{1, 1, cfg_.num_experts}},
                    {mx::bfloat16},
                    {128, cfg_.num_experts / 4, 1},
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
                     {"NORM_TOPK", cfg_.norm_topk_prob}},
                    std::nullopt, false, {});
                const int tg2 = (K + 1) * 32;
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

        // 2. Prefill / 通用 Router: 单核融合 FP32 softmax + top-K 选择 + 归一化
        mx::array logits = mp.gate.apply(x); // [1, L, E]
        mx::array inds   = mx::array(0);
        mx::array scores = mx::array(0.0f);
        if (cfg_.num_experts == 256 && logits.dtype() == mx::bfloat16) {
            auto routed_idx = kernel_moe_router_(
                {logits},
                {{1, L, K}, {1, L, K}},
                {mx::uint32, x.dtype()},
                {cfg_.num_experts, L, 1},
                {cfg_.num_experts, 1, 1},
                {{"E", cfg_.num_experts}, {"K", K}, {"NORM_TOPK", cfg_.norm_topk_prob}},
                std::nullopt, false, {});
            inds   = std::move(routed_idx[0]);
            scores = std::move(routed_idx[1]);
        } else {
            mx::array probs = mx::softmax(logits, -1, /*precise=*/true);
            inds   = mx::slice(mx::argpartition(probs, -K, -1), {0, 0, cfg_.num_experts - K}, {1, L, cfg_.num_experts});
            scores = mx::take_along_axis(probs, inds, -1);
            if (cfg_.norm_topk_prob) {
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
        const int hc = std::max(1, cfg_.hc_count);
        const int d  = cfg_.n_embd;
        const int hc_d = hc * d;

        if (L == 1 && normed.dtype() == mx::bfloat16 &&
            hp.down.qw && hp.down.qw->bits == 8 && hp.down.qw->mode == "affine" &&
            hp.down.qw->scales.dtype() == mx::bfloat16 && (hc_d % 256 == 0) &&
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
                {128, n_down / 4 + (has_inj ? 1 : 0), 1},
                {128, 1, 1},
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

    mx::array run_llm_plan(const CompiledIR&           compiled,
                           const mx::array&            token_ids,
                           const std::vector<int32_t>* host_tokens,
                           int                         n_past) {
        if (!plan_built_) build_exec_plan(compiled);

        int       n_tokens = token_ids.shape(0);
        const int head_dim = resolve_head_dim();
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        std::vector<std::optional<mx::array>> slots(num_slots_);
        slots[static_cast<size_t>(tokens_slot_id_)] = token_ids;

        const bool can_slice_tail = (n_tokens > 1 && plan_slice_step_idx_ >= 0);

        for (size_t sidx = 0; sidx < plan_.size(); ++sidx) {
            if (can_slice_tail && static_cast<int>(sidx) == plan_slice_step_idx_) {
                for (int sid : slice_live_slot_ids_) {
                    auto& opt = slots[static_cast<size_t>(sid)];
                    if (opt.has_value() && opt->ndim() == 3 && opt->shape(1) == n_tokens) {
                        opt = mx::slice(*opt, {0, n_tokens - 1, 0}, {1, n_tokens, opt->shape(2)});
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
                const mx::array& hyper_in = *slots[static_cast<size_t>(st.in0)];
                const int L  = hyper_in.shape(1);
                const int hc = std::max(1, cfg_.hc_count);
                const int d  = cfg_.n_embd;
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
                    slots[static_cast<size_t>(st.out)] =
                        mx::fast::rms_norm(*slots[static_cast<size_t>(st.in0)], *st.dw, cfg_.rms_eps);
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
                    const int n_h = in.shape(2) / head_dim;
                    mx::array x4  = mx::transpose(mx::reshape(in, {1, n_tokens, n_h, head_dim}), {0, 2, 1, 3});
                    slots[static_cast<size_t>(st.out)] =
                        mx::fast::rope(x4, head_dim, false, cfg_.rope_base, 1.0f, n_past);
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
                    mx::array attn = mx::fast::scaled_dot_product_attention(
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)],
                        *slots[static_cast<size_t>(st.in2)],
                        attn_scale, -1, n_tokens > 1 ? "causal" : "");
                    slots[static_cast<size_t>(st.out)] =
                        mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n_tokens, cfg_.n_embd});
                    break;
                }
                case OpType::SWIGLU: {
                    slots[static_cast<size_t>(st.out)] = compiled_swiglu_({
                        *slots[static_cast<size_t>(st.in0)],
                        *slots[static_cast<size_t>(st.in1)]
                    })[0];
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
                case OpType::RESIDUAL_ADD: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::add(*slots[static_cast<size_t>(st.in0)], *slots[static_cast<size_t>(st.in1)]);
                    break;
                }
                case OpType::HC_EXPAND: {
                    slots[static_cast<size_t>(st.out)] =
                        mx::tile(*slots[static_cast<size_t>(st.in0)], {1, 1, std::max(1, cfg_.hc_count)});
                    break;
                }
                case OpType::HC_PRE_MIX: {
                    const auto& hp = hc_plans_[st.fused_idx];
                    const mx::array& hyper_in = *slots[static_cast<size_t>(st.in0)];
                    const int L  = hyper_in.shape(1);
                    const int hc = std::max(1, cfg_.hc_count);
                    const int d  = cfg_.n_embd;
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
                        run_ple_layer(ple_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], *tptr);
                    break;
                }
                case OpType::GATED_DELTANET: {
                    slots[static_cast<size_t>(st.out)] =
                        run_gated_deltanet(gdn_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)]);
                    break;
                }
                case OpType::QSA_ATTENTION: {
                    slots[static_cast<size_t>(st.out)] =
                        run_qsa_attention(qsa_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)], n_past);
                    break;
                }
                case OpType::SPARSE_MOE: {
                    slots[static_cast<size_t>(st.out)] =
                        run_sparse_moe(moe_plans_[st.fused_idx], *slots[static_cast<size_t>(st.in0)]);
                    if (n_tokens == 1 && !ple_tables_.empty() && st.layer_idx == 2) {
                        // 提前异步提交前 3 层（含 PLE）到 GPU，使剩余 37 层的 CPU 构图与 GPU 计算完全重叠
                        mx::async_eval(*slots[static_cast<size_t>(st.out)]);
                    }
                    break;
                }
            }
        }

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
        return mx::reshape(mx::astype(mx::argmax(mx::reshape(logits, {cfg_.n_vocab}), -1), mx::int32), {1});
    }

    mx::array run_dense_forward(const CompiledIR& compiled,
                                const mx::array&  x,
                                const std::unordered_map<std::string, mx::array>* param_override) {
        ExecCtx ectx;
        ectx.n_tokens       = x.shape(0);
        ectx.param_override = param_override;
        ectx.slots.emplace("inputs", x);
        for (const auto& node : compiled.ir.ops) {
            dispatch_op(*this, node, ectx);
        }
        return ectx.slots.at("logits");
    }

    void clear_plans() {
        plan_.clear();
        fused_linears_.clear();
        hc_plans_.clear();
        ple_plans_.clear();
        gdn_plans_.clear();
        qsa_plans_.clear();
        moe_plans_.clear();
        slot_ids_.clear();
        slice_live_slot_ids_.clear();
        plan_built_ = false;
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

    // Qwen4 PLE 128-shard N-gram 查表实例
    std::vector<mlx_detail::Qwen4PleTable>             ple_tables_;
    std::unordered_map<std::string, size_t>            ple_prefix_to_table_;

    // 扁平化热路径执行计划
    std::vector<CompiledStep>                          plan_;
    std::vector<FusedLinear>                           fused_linears_;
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
    int                                                plan_slice_step_idx_ = -1;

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

    mx::array                       eps_arr_ = mx::array({1e-6f}, {1}, mx::float32);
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
    mx::fast::CustomKernelFunction  kernel_hc_up_mix_;
    mx::fast::CustomKernelFunction  kernel_router_gemv_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_gu_swiglu_;
    mx::fast::CustomKernelFunction  kernel_moe_qmv_down_combine_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<MlxBackend>();
}

} // namespace llmoo
