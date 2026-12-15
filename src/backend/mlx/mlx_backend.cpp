#include "llmoo/backend/backend.hpp"
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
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

int pad_up(int value, int align) {
    return ((value + align - 1) / align) * align;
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
        mx::array w;      // [out_features, packed_in] (uint32)
        mx::array scales; // [out_features, n_groups]  (float16)
        mx::array biases; // [out_features, n_groups]  (float16)
        int       group_size   = 32;
        int       bits         = 8;
        int       out_features = 0;
        int       in_features  = 0;
    };

    struct FusedLinear {
        int                      in_slot  = -1;
        std::vector<int>         out_slots;
        mx::Shape                split_indices;
        int                      uniform_splits = 0; // > 0 时走 mx::split(arr, num_splits, -1)
        QuantWeight              qw;
        std::optional<mx::array> bias;
    };

    struct CacheBank {
        ResolvedCacheSpec      spec;
        bool                   sdpa_layout = false; // [1, n_head_kv, len, head_dim]
        int                    n_head_kv   = 0;
        int                    head_dim    = 0;
        mx::Dtype              dtype       = mx::float16;
        std::vector<mx::array> layers;
        std::vector<int>       layer_capacity;      // 按需动态扩容（256 步对齐），短序列零多余拷贝
    };

    // 热路径编译计划：全整数槽位索引 + 直接指针，推理时零字符串哈希
    enum class StepKind : uint8_t {
        Op,
        FusedLinear,
        FusedResidualRmsNorm,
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
        int                out2        = -1; // FusedResidualRmsNorm: out=residual, out2=normed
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

        // 编译融合 Metal kernel：SwiGLU 与 ResidualAdd + RMSNorm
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
    }

    const char* name() const override { return device_name_.c_str(); }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        reset_all();

        mx::GGUFLoad loaded;
        try {
            loaded = mx::load_gguf(gguf_path);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo/mlx] mx::load_gguf failed for '%s': %s\n", gguf_path, ex.what());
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
            if (tname.size() > 7 && tname.compare(tname.size() - 7, 7, ".scales") == 0) continue;
            if (tname.size() > 7 && tname.compare(tname.size() - 7, 7, ".biases") == 0) continue;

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
                    static_cast<int>(sit->second.shape(1)) * 32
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
        plan_.clear();
        fused_linears_.clear();
        plan_built_ = false;

        const int head_dim = (cfg_.n_head > 0) ? (cfg_.n_embd / cfg_.n_head) : 0;
        for (const auto& spec : compiled.caches) {
            CacheBank bank;
            bank.spec  = spec;
            bank.dtype = (spec.dtype == DType::F16) ? mx::float16 : mx::float32;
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
                } else {
                    bank.layers.push_back(mx::zeros({1, spec.length, spec.feature_dim}, bank.dtype));
                    bank.layer_capacity[static_cast<size_t>(l)] = spec.length;
                }
            }
            cache_banks_.emplace(spec.name, std::move(bank));
        }

        reset_caches();
        build_exec_plan(compiled);
        return true;
    }

    void reset_caches() override {
        std::vector<mx::array> to_eval;
        for (auto& [_, bank] : cache_banks_) {
            for (size_t l = 0; l < bank.layers.size(); ++l) {
                if (bank.sdpa_layout) {
                    bank.layers[l]         = mx::zeros({1, bank.n_head_kv, 0, bank.head_dim}, bank.dtype);
                    bank.layer_capacity[l] = 0;
                } else {
                    bank.layers[l]         = mx::zeros({1, bank.spec.length, bank.spec.feature_dim}, bank.dtype);
                    bank.layer_capacity[l] = bank.spec.length;
                    to_eval.push_back(bank.layers[l]);
                }
            }
        }
        if (!to_eval.empty()) mx::eval(to_eval);
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        mx::array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        mx::array logits     = run_llm_plan(compiled, ids, n_past);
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
        mx::array next_tok = run_llm_greedy_array(compiled, ids, n_past);
        mx::eval(next_tok);
        out_next_token = next_tok.item<int32_t>();
        return true;
    }

    // 核心优化：1-step async_eval GPU 流水线，彻底消除 CPU 构图与 GPU 计算间的空泡！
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

        mx::array cur_tok = run_llm_greedy_array(compiled, mx::array(&first_token, {1}, mx::int32), n_past);
        mx::async_eval(cur_tok);

        for (int s = 1; s < n_steps; ++s) {
            // 在读取上一步 token 结果之前先异步发射下一步 GPU 计算，实现 CPU/GPU 完美重叠
            mx::array nxt_tok = run_llm_greedy_array(compiled, cur_tok, n_past + s);
            mx::async_eval(nxt_tok);

            const int32_t tid = cur_tok.item<int32_t>();
            out_tokens.push_back(tid);
            if (stop_on_eos && (tid == eos_id || tid == bos_id)) {
                mx::eval(nxt_tok); // 确保异步任务落盘后再返回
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
    // 编译期算子完备性分发接口（供密集训练图/通用路径使用）
    // ========================================================================
    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        const mx::array& ids = c.slots.at(node.in0);
        if (const QuantWeight* qw = lookup_quant(node.weight)) {
            mx::array emb = mx::dequantize(mx::take(qw->w, ids, 0),
                                           mx::take(qw->scales, ids, 0),
                                           mx::take(qw->biases, ids, 0),
                                           qw->group_size, qw->bits);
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
            ? mx::quantized_matmul(x, qw->w, qw->scales, qw->biases, true, qw->group_size, qw->bits)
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

private:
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

    // 混合策略 KV Cache 更新：
    // - n_past == 0：直接保存，零多余拷贝；
    // - 短序列 (<= 256)：直接 concatenate（省去预分配未用区域复制，128 token 实测更快）；
    // - 长序列 (> 256)：按 256 步块预分配 + slice_update，避免长上下文 O(N^2) 拷贝。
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
            if (new_len <= 256 && bank.layer_capacity[l] == n_past) {
                bank.layers[l]         = mx::concatenate({bank.layers[l], src}, 2);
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

    // 编译扁平执行计划：
    // 1. 全部槽位名映射为连续整数 ID（热路径零哈希）
    // 2. 自动融合共享同一输入的连续量化 Linear（如 Q/K/V、Gate/Up）
    // 3. 自动融合 RESIDUAL_ADD + RMS_NORM（调用 mx::compile 的单 kernel）
    void build_exec_plan(const CompiledIR& compiled) {
        plan_.clear();
        fused_linears_.clear();
        slot_ids_.clear();
        slice_live_slot_ids_.clear();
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

        for (size_t i = 0; i < ops.size(); ) {
            if (compiled.prefill_last_token_slice_op >= 0 &&
                static_cast<int>(i) == compiled.prefill_last_token_slice_op) {
                plan_slice_step_idx_ = static_cast<int>(plan_.size());
            }

            // 1. 尝试融合共享输入的连续量化 Linear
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
                            qj->in_features != first_qw->in_features) {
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
                                        first_qw->group_size, first_qw->bits, offset, first_qw->in_features},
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

            // 3. 普通单算子步骤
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
            plan_.push_back(st);
            ++i;
        }

        num_slots_ = slot_ids_.size();
        if (!to_eval.empty()) mx::eval(to_eval);
    }

    mx::array run_llm_plan(const CompiledIR& compiled, const mx::array& token_ids, int n_past) {
        if (!plan_built_) build_exec_plan(compiled);

        int       n_tokens = token_ids.shape(0);
        const int head_dim = (cfg_.n_head > 0) ? (cfg_.n_embd / cfg_.n_head) : 64;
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
                    true, fl.qw.group_size, fl.qw.bits);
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

            switch (st.op) {
                case OpType::EMBEDDING: {
                    const mx::array& ids = *slots[static_cast<size_t>(st.in0)];
                    if (st.qw) {
                        mx::array emb = mx::dequantize(mx::take(st.qw->w, ids, 0),
                                                       mx::take(st.qw->scales, ids, 0),
                                                       mx::take(st.qw->biases, ids, 0),
                                                       st.qw->group_size, st.qw->bits);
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
                                               true, st.qw->group_size, st.qw->bits)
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
            }
        }

        mx::array logits = *slots[static_cast<size_t>(logits_slot_id_)];
        if (logits.ndim() == 3 && logits.shape(1) > 1) {
            const int last = logits.shape(1) - 1;
            logits = mx::slice(logits, {0, last, 0}, {1, last + 1, logits.shape(2)});
        }
        return logits;
    }

    mx::array run_llm_greedy_array(const CompiledIR& compiled, const mx::array& token_ids, int n_past) {
        mx::array logits = run_llm_plan(compiled, token_ids, n_past);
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

    void reset_all() {
        qweights_.clear();
        dense_weights_.clear();
        param_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        adam_step_ = 0;
        cache_banks_.clear();
        plan_.clear();
        fused_linears_.clear();
        slot_ids_.clear();
        slice_live_slot_ids_.clear();
        plan_built_       = false;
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

    // 扁平化热路径执行计划
    std::vector<CompiledStep>                          plan_;
    std::vector<FusedLinear>                           fused_linears_;
    std::unordered_map<std::string, int>               slot_ids_;
    std::vector<int>                                   slice_live_slot_ids_;
    size_t                                             num_slots_           = 0;
    int                                                tokens_slot_id_      = -1;
    int                                                logits_slot_id_      = -1;
    int                                                plan_slice_step_idx_ = -1;

    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_swiglu_;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_add_rmsnorm_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<MlxBackend>();
}

} // namespace llmoo
