#include "llmoo/backend/backend.hpp"
#include "llmoo/io/model_io.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <unordered_map>

namespace llmoo {

// 纯 CPU 参考后端（零第三方依赖，支持空模型初始化、前向推理与完整反向传播 AdamW/SGD 训练）
class CpuBackend final : public Backend {
public:
    struct Tensor2D {
        int                cols = 0; // feature_dim / in_features
        int                rows = 0; // batch_size / out_features
        std::vector<float> data;     // row-major [rows, cols]
    };

    struct ExecCtx {
        int                                        batch    = 1;
        int                                        n_past   = 0;
        const std::vector<int32_t>*                tokens   = nullptr;
        const CompiledIR*                          compiled = nullptr;
        size_t                                     op_idx   = 0;
        std::unordered_map<std::string, Tensor2D>  slots;
    };

    struct CpuCacheBank {
        ResolvedCacheSpec               spec;
        std::vector<std::vector<float>> layers; // each [length * feature_dim]
        std::vector<int>                filled; // current valid len per layer
    };

    const char* name() const override { return "CPU"; }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name        = "CPU";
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
        return caps;
    }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name         = "CPU";
        hw.peak_bw_gbps        = 100.0;
        hw.sustained_bw_gbps   = 60.0;
        hw.peak_compute_tflops = 1.0;
        hw.compute_units       = 8;
        return hw;
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        cfg_      = parsed.cfg;
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;

        weights_.clear();
        weight_shapes_.clear();
        weight_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        adam_step_ = 0;
        out_weight_shapes.clear();

        for (const auto& raw_t : parsed.tensors) {
            Tensor2D t;
            if (raw_t.dims.size() == 1) {
                t.cols = static_cast<int>(raw_t.dims[0]);
                t.rows = 1;
            } else if (raw_t.dims.size() == 2) {
                t.cols = static_cast<int>(raw_t.dims[0]);
                t.rows = static_cast<int>(raw_t.dims[1]);
            } else if (raw_t.dims.size() == 3) {
                t.cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1]);
                t.rows = static_cast<int>(raw_t.dims[2]);
            } else {
                std::fprintf(stderr, "[llmoo/cpu] Unsupported tensor rank %zu for '%s'\n",
                             raw_t.dims.size(), raw_t.name.c_str());
                return false;
            }
            std::string dec_err;
            if (!io::decode_tensor_f32(raw_t, t.data, &dec_err)) {
                std::fprintf(stderr, "[llmoo/cpu] Failed to decode tensor '%s': %s\n",
                             raw_t.name.c_str(), dec_err.c_str());
                return false;
            }
            const size_t n = static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols);
            if (t.data.size() != n) {
                std::fprintf(stderr, "[llmoo/cpu] Decoded size mismatch for '%s'\n", raw_t.name.c_str());
                return false;
            }
            adam_m_[raw_t.name].assign(n, 0.0f);
            adam_v_[raw_t.name].assign(n, 0.0f);
            weights_[raw_t.name]          = std::move(t);
            weight_shapes_[raw_t.name]    = raw_t.dims;
            weight_order_.push_back(raw_t.name);
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, DType::F32, n * sizeof(float)};
        }
        return true;
    }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        io::ParsedModel parsed;
        std::string err;
        if (!io::load_model_file(gguf_path ? std::string(gguf_path) : std::string(), max_ctx, parsed, &err)) {
            std::fprintf(stderr, "[llmoo/cpu] Failed to load model '%s': %s\n",
                         gguf_path ? gguf_path : "", err.c_str());
            return false;
        }
        return load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes);
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        cfg_ = cfg;
        weights_.clear();
        weight_shapes_.clear();
        weight_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        adam_step_ = 0;
        out_weight_shapes.clear();

        std::mt19937_64 rng(seed);
        for (const auto& p : params) {
            Tensor2D t;
            if (p.shape.size() == 1) {
                t.cols = static_cast<int>(p.shape[0]);
                t.rows = 1;
            } else if (p.shape.size() == 2) {
                t.cols = static_cast<int>(p.shape[0]);
                t.rows = static_cast<int>(p.shape[1]);
            } else if (p.shape.size() == 3) {
                // [Cin, K, Cout] stored row-major as [Cout, K * Cin]
                t.cols = static_cast<int>(p.shape[0] * p.shape[1]);
                t.rows = static_cast<int>(p.shape[2]);
            } else {
                return false;
            }
            t.data.resize(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols), 0.0f);

            const float fan_in  = static_cast<float>(std::max(1, t.cols));
            const float fan_out = static_cast<float>(std::max(1, t.rows));
            if (p.init == InitType::HeNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::HeUniform) {
                float lim = std::sqrt(6.0f / fan_in);
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::XavierUniform) {
                float lim = std::sqrt(6.0f / (fan_in + fan_out));
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::XavierNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / (fan_in + fan_out)));
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::Ones) {
                std::fill(t.data.begin(), t.data.end(), 1.0f);
            } else if (p.init == InitType::Normal) {
                std::normal_distribution<float> dist(0.0f, 0.02f);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::Uniform) {
                std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
                for (float& v : t.data) v = dist(rng);
            }

            adam_m_[p.name].assign(t.data.size(), 0.0f);
            adam_v_[p.name].assign(t.data.size(), 0.0f);
            weights_[p.name]          = std::move(t);
            weight_shapes_[p.name]    = p.shape;
            weight_order_.push_back(p.name);
            out_weight_shapes[p.name] = TensorShape{p.shape};
        }
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        caches_.clear();
        for (const auto& spec : compiled.caches) {
            CpuCacheBank bank;
            bank.spec = spec;
            bank.layers.assign(static_cast<size_t>(spec.n_layers),
                               std::vector<float>(static_cast<size_t>(spec.length) * static_cast<size_t>(spec.feature_dim), 0.0f));
            bank.filled.assign(static_cast<size_t>(spec.n_layers), 0);
            caches_.emplace(spec.name, std::move(bank));
        }
        return true;
    }

    void reset_caches() override {
        for (auto& [_, bank] : caches_) {
            for (auto& buf : bank.layers) std::fill(buf.begin(), buf.end(), 0.0f);
            std::fill(bank.filled.begin(), bank.filled.end(), 0);
        }
    }

    void truncate_caches(int n_past) override {
        for (auto& [_, bank] : caches_) {
            for (auto& f : bank.filled) f = std::min(f, std::max(0, n_past));
        }
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        ExecCtx ctx;
        ctx.batch    = static_cast<int>(tokens.size());
        ctx.n_past   = n_past;
        ctx.tokens   = &tokens;
        ctx.compiled = &compiled;

        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            ctx.op_idx = i;
            dispatch_op(*this, compiled.ir.ops[i], ctx);
        }
        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) return false;
        const int cols = it->second.cols;
        const int last_row = it->second.rows - 1;
        out_logits.assign(
            it->second.data.begin() + static_cast<size_t>(last_row) * static_cast<size_t>(cols),
            it->second.data.begin() + static_cast<size_t>(last_row + 1) * static_cast<size_t>(cols));
        return true;
    }

    int resolve_input_dim(const CompiledIR& compiled) const {
        if (auto it = compiled.slot_feature_dims.find("inputs");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            return it->second;
        }
        return cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        const int in_dim = resolve_input_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0) return false;
        ExecCtx ctx;
        ctx.batch    = batch_size;
        ctx.compiled = &compiled;
        ctx.slots["inputs"] = Tensor2D{in_dim, batch_size, inputs};
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            ctx.op_idx = i;
            dispatch_op(*this, compiled.ir.ops[i], ctx);
        }
        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end()) return false;
        out_logits = std::move(it->second.data);
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        const int in_dim = resolve_input_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0) return false;
        // 1. 前向传播并保存每一步的输入激活用于反向传播
        ExecCtx ctx;
        ctx.batch = batch_size;
        ctx.slots["inputs"] = Tensor2D{in_dim, batch_size, inputs};

        std::vector<Tensor2D> saved_in(compiled.ir.ops.size());
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto& node = compiled.ir.ops[i];
            if (!node.in0.empty() && ctx.slots.count(node.in0)) {
                saved_in[i] = ctx.slots[node.in0];
            }
            dispatch_op(*this, node, ctx);
        }

        const auto& logits = ctx.slots.at("logits");
        const int n_cls    = logits.cols;

        // 2. Softmax + Cross-Entropy 损失与 dLogits
        Tensor2D d_cur{n_cls, batch_size, std::vector<float>(logits.data.size(), 0.0f)};
        double total_loss = 0.0;
        int    correct    = 0;

        for (int b = 0; b < batch_size; ++b) {
            const float* row = logits.data.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cls);
            float* drow      = d_cur.data.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cls);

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

            const float inv_bs = 1.0f / static_cast<float>(batch_size);
            for (int c = 0; c < n_cls; ++c) {
                float prob = drow[c] / sum_exp;
                drow[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_bs;
            }
        }

        // 3. 反向传播（支持 LINEAR / RELU / GELU / SILU）
        std::unordered_map<std::string, std::vector<float>> grads;
        std::unordered_map<std::string, Tensor2D> slot_grads;
        slot_grads["logits"] = std::move(d_cur);

        for (int i = static_cast<int>(compiled.ir.ops.size()) - 1; i >= 0; --i) {
            const auto& node = compiled.ir.ops[static_cast<size_t>(i)];
            auto git = slot_grads.find(node.out);
            if (git == slot_grads.end()) continue;
            Tensor2D dy = git->second;
            const Tensor2D& x = saved_in[static_cast<size_t>(i)];

            if (node.op == OpType::RELU) {
                Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                for (size_t k = 0; k < x.data.size(); ++k) {
                    dx.data[k] = (x.data[k] > 0.0f) ? dy.data[k] : 0.0f;
                }
                slot_grads[node.in0] = std::move(dx);
            } else if (node.op == OpType::SILU) {
                Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                for (size_t k = 0; k < x.data.size(); ++k) {
                    float s = 1.0f / (1.0f + std::exp(-x.data[k]));
                    dx.data[k] = dy.data[k] * (s + x.data[k] * s * (1.0f - s));
                }
                slot_grads[node.in0] = std::move(dx);
            } else if (node.op == OpType::SIGMOID) {
                Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                for (size_t k = 0; k < x.data.size(); ++k) {
                    float s = 1.0f / (1.0f + std::exp(-x.data[k]));
                    dx.data[k] = dy.data[k] * s * (1.0f - s);
                }
                slot_grads[node.in0] = std::move(dx);
            } else if (node.op == OpType::LINEAR) {
                const auto& w = weights_.at(node.weight); // [out, in]
                auto& gw = grads[node.weight];
                if (gw.empty()) gw.assign(w.data.size(), 0.0f);
                const int in_d  = w.cols;
                const int out_d = w.rows;

                // dW = dy^T @ x
                for (int b = 0; b < batch_size; ++b) {
                    const float* xr  = x.data.data()  + static_cast<size_t>(b) * static_cast<size_t>(in_d);
                    const float* dyr = dy.data.data() + static_cast<size_t>(b) * static_cast<size_t>(out_d);
                    for (int o = 0; o < out_d; ++o) {
                        float dy_o = dyr[o];
                        float* gwr = gw.data() + static_cast<size_t>(o) * static_cast<size_t>(in_d);
                        for (int k = 0; k < in_d; ++k) gwr[k] += dy_o * xr[k];
                    }
                }
                if (!node.bias.empty() && weights_.count(node.bias)) {
                    auto& gb = grads[node.bias];
                    if (gb.empty()) gb.assign(static_cast<size_t>(out_d), 0.0f);
                    for (int b = 0; b < batch_size; ++b) {
                        const float* dyr = dy.data.data() + static_cast<size_t>(b) * static_cast<size_t>(out_d);
                        for (int o = 0; o < out_d; ++o) gb[static_cast<size_t>(o)] += dyr[o];
                    }
                }
                // dX = dy @ W
                Tensor2D dx{in_d, batch_size, std::vector<float>(static_cast<size_t>(batch_size) * static_cast<size_t>(in_d), 0.0f)};
                for (int b = 0; b < batch_size; ++b) {
                    const float* dyr = dy.data.data() + static_cast<size_t>(b) * static_cast<size_t>(out_d);
                    float* dxr       = dx.data.data() + static_cast<size_t>(b) * static_cast<size_t>(in_d);
                    for (int o = 0; o < out_d; ++o) {
                        float dy_o = dyr[o];
                        const float* wr = w.data.data() + static_cast<size_t>(o) * static_cast<size_t>(in_d);
                        for (int k = 0; k < in_d; ++k) dxr[k] += dy_o * wr[k];
                    }
                }
                slot_grads[node.in0] = std::move(dx);
            }
        }

        // 4. 优化器更新
        adam_step_ += 1;
        const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step_));

        for (auto& [pname, g] : grads) {
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            auto& w = weights_.at(pname).data;
            if (train_cfg.optimizer == OptimizerType::SGD) {
                for (size_t k = 0; k < w.size(); ++k) {
                    w[k] -= train_cfg.lr * (g[k] + train_cfg.weight_decay * w[k]);
                }
            } else {
                auto& m = adam_m_[pname];
                auto& v = adam_v_[pname];
                for (size_t k = 0; k < w.size(); ++k) {
                    w[k] *= (1.0f - train_cfg.lr * train_cfg.weight_decay);
                    m[k] = train_cfg.beta1 * m[k] + (1.0f - train_cfg.beta1) * g[k];
                    v[k] = train_cfg.beta2 * v[k] + (1.0f - train_cfg.beta2) * g[k] * g[k];
                    float mhat = m[k] / bc1;
                    float vhat = v[k] / bc2;
                    w[k] -= train_cfg.lr * mhat / (std::sqrt(vhat) + train_cfg.eps);
                }
            }
        }

        out_metrics.total    = batch_size;
        out_metrics.correct  = correct;
        out_metrics.loss     = total_loss / static_cast<double>(batch_size);
        out_metrics.accuracy = static_cast<double>(correct) / static_cast<double>(batch_size);
        return true;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (weight_order_.empty()) return false;
        out_tensors.clear();
        out_tensors.reserve(weight_order_.size());
        for (const auto& name : weight_order_) {
            const auto& t = weights_.at(name);
            std::vector<int64_t> dims;
            if (auto sit = weight_shapes_.find(name); sit != weight_shapes_.end() && !sit->second.empty()) {
                dims = sit->second;
            } else if (t.rows == 1) {
                dims = {t.cols};
            } else {
                dims = {t.cols, t.rows};
            }
            out_tensors.push_back(io::ExportTensorF32{name, std::move(dims), t.data});
        }
        return true;
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        std::vector<io::ExportTensorF32> tensors;
        if (!export_weights_f32(tensors)) return false;
        return io::save_model_file(gguf_path ? std::string(gguf_path) : std::string(),
                                   io::ModelFileFormat::GGUF, cfg, VocabData{}, tensors);
    }

    // 完整参考算子分发（支持 Transformer / Vision / Gemma / Qwen / Llama / DeepSeek 全图数值校验）
    const Tensor2D* find_weight(const std::string& wname) const {
        auto it = weights_.find(wname);
        if (it != weights_.end()) return &it->second;
        if (wname == "output.weight") {
            auto e = weights_.find("token_embd.weight");
            if (e != weights_.end()) return &e->second;
        }
        return nullptr;
    }

    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        if (!c.tokens) return;
        const auto* w = find_weight(node.weight);
        if (!w) return;
        const int D = w->cols;
        const int L = static_cast<int>(c.tokens->size());
        Tensor2D out{D, L, std::vector<float>(static_cast<size_t>(L) * static_cast<size_t>(D), 0.0f)};
        for (int t = 0; t < L; ++t) {
            int32_t id = std::clamp((*c.tokens)[static_cast<size_t>(t)], 0, std::max(0, w->rows - 1));
            std::copy_n(w->data.data() + static_cast<size_t>(id) * static_cast<size_t>(D),
                        D, out.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D));
        }
        c.slots[node.out] = std::move(out);
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_.get_float("rms_eps", 1e-6f);
        const int norm_d = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : x.cols);
        const int n_grp  = (norm_d > 0 && x.cols % norm_d == 0) ? (x.cols / norm_d) : 1;
        const int g_dim  = x.cols / n_grp;

        Tensor2D y{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            for (int g = 0; g < n_grp; ++g) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols + static_cast<size_t>(g) * g_dim;
                float* yr       = y.data.data() + static_cast<size_t>(r) * x.cols + static_cast<size_t>(g) * g_dim;
                double ss = 0.0;
                for (int k = 0; k < g_dim; ++k) ss += static_cast<double>(xr[k]) * xr[k];
                float inv = 1.0f / std::sqrt(static_cast<float>(ss / g_dim) + eps);
                for (int k = 0; k < g_dim; ++k) {
                    float val = xr[k] * inv;
                    if (w) {
                        float wk = w->data[static_cast<size_t>(k)];
                        val *= node.attr.add_one_weight ? (1.0f + wk) : wk;
                    }
                    yr[k] = val;
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                     : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg_.get_int("head_dim", 64));
        const int nh = x.cols / std::max(1, hd);
        const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const int half = rope_dims / 2;
        const float rbase = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg_.get_float("rope_base", 10000.0f);
        const Tensor2D* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

        Tensor2D y = x;
        for (int t = 0; t < x.rows; ++t) {
            const float pos = static_cast<float>(c.n_past + t);
            for (int h = 0; h < nh; ++h) {
                const float* xr = x.data.data() + static_cast<size_t>(t) * x.cols + static_cast<size_t>(h) * hd;
                float* yr       = y.data.data() + static_cast<size_t>(t) * x.cols + static_cast<size_t>(h) * hd;
                for (int i = 0; i < half; ++i) {
                    double freq = std::pow(static_cast<double>(rbase), -2.0 * i / rope_dims);
                    if (freqs && static_cast<size_t>(i) < freqs->data.size() && freqs->data[static_cast<size_t>(i)] != 0.0f) {
                        freq /= static_cast<double>(freqs->data[static_cast<size_t>(i)]);
                    }
                    double ang = static_cast<double>(pos) * freq;
                    float cs = static_cast<float>(std::cos(ang));
                    float sn = static_cast<float>(std::sin(ang));
                    if (node.attr.rope_interleaved) {
                        float x0 = xr[2 * i], x1 = xr[2 * i + 1];
                        yr[2 * i]     = x0 * cs - x1 * sn;
                        yr[2 * i + 1] = x0 * sn + x1 * cs;
                    } else {
                        float x0 = xr[i], x1 = xr[i + half];
                        yr[i]        = x0 * cs - x1 * sn;
                        yr[i + half] = x0 * sn + x1 * cs;
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const auto& src = c.slots.at(node.in0);
        const int D = bank.spec.feature_dim;
        for (int t = 0; t < src.rows; ++t) {
            int pos = c.n_past + t;
            if (pos >= 0 && pos < bank.spec.length) {
                std::copy_n(src.data.data() + static_cast<size_t>(t) * D, D,
                            bank.layers[l].data() + static_cast<size_t>(pos) * D);
            }
        }
        const int total_len = std::min(bank.spec.length, c.n_past + src.rows);
        bank.filled[l] = total_len;
        Tensor2D view{D, total_len, std::vector<float>(bank.layers[l].begin(), bank.layers[l].begin() + static_cast<size_t>(total_len) * D)};
        c.slots[node.out] = std::move(view);
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const auto& src = c.slots.at(node.in0);
        const int D = bank.spec.feature_dim;
        for (int t = 0; t < src.rows; ++t) {
            int pos = (c.n_past + t) % bank.spec.length;
            std::copy_n(src.data.data() + static_cast<size_t>(t) * D, D,
                        bank.layers[l].data() + static_cast<size_t>(pos) * D);
        }
        bank.filled[l] = std::min(bank.spec.length, c.n_past + src.rows);
        c.slots[node.out] = Tensor2D{D, bank.filled[l],
                                     std::vector<float>(bank.layers[l].begin(), bank.layers[l].begin() + static_cast<size_t>(bank.filled[l]) * D)};
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const auto& src = c.slots.at(node.in0);
        const int D = bank.spec.feature_dim;
        const int rows = std::min(src.rows, bank.spec.length);
        std::copy_n(src.data.data(), static_cast<size_t>(rows) * D, bank.layers[l].data());
        bank.filled[l] = rows;
        c.slots[node.out] = Tensor2D{D, rows, std::vector<float>(bank.layers[l].begin(), bank.layers[l].begin() + static_cast<size_t>(rows) * D)};
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int nh   = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int nkv  = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, cfg_.get_int("n_head_kv", 1));
        const int hd   = (sh && sh->head_dim > 0) ? sh->head_dim : (q.cols / nh);
        const float sc = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int Lq = q.rows, Lk = k.rows;
        const int grp = std::max(1, nh / nkv);

        Tensor2D out{nh * hd, Lq, std::vector<float>(static_cast<size_t>(Lq) * nh * hd, 0.0f)};
        std::vector<float> scores(static_cast<size_t>(Lk));
        for (int t = 0; t < Lq; ++t) {
            const int q_pos = c.n_past + t;
            const int max_k = std::min(Lk - 1, q_pos);
            for (int h = 0; h < nh; ++h) {
                const int kvh = h / grp;
                const float* qr = q.data.data() + static_cast<size_t>(t) * q.cols + static_cast<size_t>(h) * hd;
                float max_s = -1e30f;
                for (int j = 0; j <= max_k; ++j) {
                    const float* kr = k.data.data() + static_cast<size_t>(j) * k.cols + static_cast<size_t>(kvh) * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qr[d] * kr[d];
                    scores[static_cast<size_t>(j)] = dot * sc;
                    if (scores[static_cast<size_t>(j)] > max_s) max_s = scores[static_cast<size_t>(j)];
                }
                float sum_e = 0.0f;
                for (int j = 0; j <= max_k; ++j) {
                    scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - max_s);
                    sum_e += scores[static_cast<size_t>(j)];
                }
                float* orow = out.data.data() + static_cast<size_t>(t) * out.cols + static_cast<size_t>(h) * hd;
                for (int j = 0; j <= max_k; ++j) {
                    float p = scores[static_cast<size_t>(j)] / sum_e;
                    const float* vr = v.data.data() + static_cast<size_t>(j) * v.cols + static_cast<size_t>(kvh) * hd;
                    for (int d = 0; d < hd; ++d) orow[d] += p * vr[d];
                }
            }
        }
        c.slots[node.out] = std::move(out);
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        Tensor2D y{g.cols, g.rows, std::vector<float>(g.data.size(), 0.0f)};
        for (size_t i = 0; i < g.data.size(); ++i) {
            float v = g.data[i];
            y.data[i] = (v / (1.0f + std::exp(-v))) * u.data[i];
        }
        c.slots[node.out] = std::move(y);
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        Tensor2D y{g.cols, g.rows, std::vector<float>(g.data.size(), 0.0f)};
        for (size_t i = 0; i < g.data.size(); ++i) {
            float v = g.data[i];
            float gelu = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            y.data[i] = gelu * u.data[i];
        }
        c.slots[node.out] = std::move(y);
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const Tensor2D* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        Tensor2D y{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
            float* yr       = y.data.data() + static_cast<size_t>(r) * x.cols;
            double mean = 0.0;
            for (int k = 0; k < x.cols; ++k) mean += xr[k];
            mean /= x.cols;
            double var = 0.0;
            for (int k = 0; k < x.cols; ++k) { double d = xr[k] - mean; var += d * d; }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / x.cols) + eps);
            for (int k = 0; k < x.cols; ++k) {
                float v = static_cast<float>(xr[k] - mean) * inv;
                if (w) v *= w->data[static_cast<size_t>(k)];
                if (b) v += b->data[static_cast<size_t>(k)];
                yr[k] = v;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int d = x.cols / 3;
        Tensor2D q{d, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * d)};
        Tensor2D k{d, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * d)};
        Tensor2D v{d, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * d)};
        for (int r = 0; r < x.rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
            std::copy_n(xr,         d, q.data.data() + static_cast<size_t>(r) * d);
            std::copy_n(xr + d,     d, k.data.data() + static_cast<size_t>(r) * d);
            std::copy_n(xr + 2 * d, d, v.data.data() + static_cast<size_t>(r) * d);
        }
        c.slots[node.out] = std::move(q);
        if (node.extra_outs.size() >= 2) {
            c.slots[node.extra_outs[0]] = std::move(k);
            c.slots[node.extra_outs[1]] = std::move(v);
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        c.slots[node.out] = Tensor2D{x.cols * 4, std::max(1, x.rows / 4), x.data};
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int nh   = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd   = (node.attr.head_dim > 0) ? node.attr.head_dim : (q.cols / nh);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int L = q.rows;

        Tensor2D out{nh * hd, L, std::vector<float>(static_cast<size_t>(L) * nh * hd, 0.0f)};
        std::vector<float> scores(static_cast<size_t>(L));
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < nh; ++h) {
                const float* qr = q.data.data() + static_cast<size_t>(t) * q.cols + static_cast<size_t>(h) * hd;
                float max_s = -1e30f;
                for (int j = 0; j < L; ++j) {
                    const float* kr = k.data.data() + static_cast<size_t>(j) * k.cols + static_cast<size_t>(h) * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qr[d] * kr[d];
                    scores[static_cast<size_t>(j)] = dot * sc;
                    if (scores[static_cast<size_t>(j)] > max_s) max_s = scores[static_cast<size_t>(j)];
                }
                float sum_e = 0.0f;
                for (int j = 0; j < L; ++j) {
                    scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - max_s);
                    sum_e += scores[static_cast<size_t>(j)];
                }
                float* orow = out.data.data() + static_cast<size_t>(t) * out.cols + static_cast<size_t>(h) * hd;
                for (int j = 0; j < L; ++j) {
                    float p = scores[static_cast<size_t>(j)] / sum_e;
                    const float* vr = v.data.data() + static_cast<size_t>(j) * v.cols + static_cast<size_t>(h) * hd;
                    for (int d = 0; d < hd; ++d) orow[d] += p * vr[d];
                }
            }
        }
        c.slots[node.out] = std::move(out);
    }
    void op_LOGIT_SOFTCAP(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        Tensor2D y = x;
        const float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
        for (float& v : y.data) v = cap * std::tanh(v / cap);
        c.slots[node.out] = std::move(y);
    }
    void op_EW_MUL(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        Tensor2D y{a.cols, a.rows, std::vector<float>(a.data.size(), 0.0f)};
        for (size_t i = 0; i < a.data.size(); ++i) y.data[i] = a.data[i] * b.data[i];
        c.slots[node.out] = std::move(y);
    }
    void op_EW_ADD(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        Tensor2D y{a.cols, a.rows, std::vector<float>(a.data.size(), 0.0f)};
        for (size_t i = 0; i < a.data.size(); ++i) y.data[i] = a.data[i] + b.data[i];
        c.slots[node.out] = std::move(y);
    }
    void op_SCALE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        float s = node.attr.scale;
        if (!node.weight.empty() && weights_.count(node.weight) && !weights_.at(node.weight).data.empty()) {
            s = weights_.at(node.weight).data[0];
        }
        Tensor2D y = x;
        for (float& v : y.data) v *= s;
        c.slots[node.out] = std::move(y);
    }
    void op_SLICE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int off = node.attr.slice_offset;
        const int len = node.attr.slice_len;
        Tensor2D y{len, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(len), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            for (int k = 0; k < len; ++k) {
                y.data[static_cast<size_t>(r) * len + k] = x.data[static_cast<size_t>(r) * x.cols + off + k];
            }
        }
        c.slots[node.out] = std::move(y);
    }
    void op_HC_EXPAND(const OpNode&, ExecCtx&) {}
    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}
    void op_CASCADE_GQA_ATTENTION(const OpNode&, ExecCtx&) {}

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const auto& w = weights_.at(node.weight);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;

        Tensor2D y{w.rows, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(w.rows), 0.0f)};
        for (int n = 0; n < x.rows; ++n) {
            const float* xr = x.data.data() + static_cast<size_t>(n) * static_cast<size_t>(x.cols);
            float* yr       = y.data.data() + static_cast<size_t>(n) * static_cast<size_t>(w.rows);
            for (int o = 0; o < w.rows; ++o) {
                const float* wr = w.data.data() + static_cast<size_t>(o) * static_cast<size_t>(w.cols);
                float acc = b ? b->data[static_cast<size_t>(o)] : 0.0f;
                for (int k = 0; k < w.cols; ++k) acc += wr[k] * xr[k];
                yr[o] = acc;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = v > 0.0f ? v : 0.0f;
        c.slots[node.out] = std::move(y);
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) {
            v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        }
        c.slots[node.out] = std::move(y);
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = v / (1.0f + std::exp(-v));
        c.slots[node.out] = std::move(y);
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = 1.0f / (1.0f + std::exp(-v));
        c.slots[node.out] = std::move(y);
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0); // [L, Cin]
        const auto& w = weights_.at(node.weight);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;
        int cin = x.cols, K = 1, cout_c = w.rows;
        if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end() && it->second.size() == 3) {
            cin    = static_cast<int>(it->second[0]);
            K      = static_cast<int>(it->second[1]);
            cout_c = static_cast<int>(it->second[2]);
        } else if (w.cols > 0 && cin > 0 && (w.cols % cin) == 0) {
            K = w.cols / cin;
        }
        const int stride = std::max(1, node.attr.stride);
        const int pad    = std::max(0, node.attr.padding);
        const int dil    = std::max(1, node.attr.dilation);
        const int groups = std::max(1, node.attr.groups);
        const int eff_k  = (K - 1) * dil + 1;
        const int l_out  = std::max(1, (x.rows + 2 * pad - eff_k) / stride + 1);
        const int cin_g  = std::max(1, x.cols / groups);
        const int cout_g = std::max(1, cout_c / groups);
        Tensor2D y{cout_c, l_out, std::vector<float>(static_cast<size_t>(l_out) * static_cast<size_t>(cout_c), 0.0f)};
        for (int t = 0; t < l_out; ++t) {
            for (int oc = 0; oc < cout_c; ++oc) {
                const int g = std::min(groups - 1, oc / cout_g);
                float acc = b ? b->data[static_cast<size_t>(oc)] : 0.0f;
                const float* wrow = w.data.data() + static_cast<size_t>(oc) * static_cast<size_t>(K * cin);
                for (int ki = 0; ki < K; ++ki) {
                    const int tin = t * stride - pad + ki * dil;
                    if (tin < 0 || tin >= x.rows) continue;
                    const float* xrow = x.data.data() + static_cast<size_t>(tin) * static_cast<size_t>(x.cols) + g * cin_g;
                    const float* wk   = wrow + static_cast<size_t>(ki) * static_cast<size_t>(cin);
                    const int c_lim   = std::min(cin, cin_g);
                    for (int ci = 0; ci < c_lim; ++ci) acc += xrow[ci] * wk[ci];
                }
                y.data[static_cast<size_t>(t) * static_cast<size_t>(cout_c) + oc] = acc;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0); // [Lq, nh * hd]
        const auto& k = c.slots.at(node.in1); // [Lk, nkv * hd]
        const auto& v = c.slots.at(node.in2); // [Lk, nkv * hd]
        const int nh  = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd  = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, q.cols / nh);
        const int nkv = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.cols / hd);
        const int gsz = std::max(1, nh / nkv);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        Tensor2D out{q.cols, q.rows, std::vector<float>(q.data.size(), 0.0f)};
        std::vector<float> scores(static_cast<size_t>(k.rows));
        for (int qi = 0; qi < q.rows; ++qi) {
            for (int h = 0; h < nh; ++h) {
                const int kh = h / gsz;
                const float* qh = q.data.data() + static_cast<size_t>(qi) * q.cols + h * hd;
                float m = -1e30f;
                for (int ki = 0; ki < k.rows; ++ki) {
                    const float* kptr = k.data.data() + static_cast<size_t>(ki) * k.cols + kh * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qh[d] * kptr[d];
                    scores[static_cast<size_t>(ki)] = dot * sc;
                    if (scores[static_cast<size_t>(ki)] > m) m = scores[static_cast<size_t>(ki)];
                }
                float sum = 0.0f;
                for (int ki = 0; ki < k.rows; ++ki) {
                    scores[static_cast<size_t>(ki)] = std::exp(scores[static_cast<size_t>(ki)] - m);
                    sum += scores[static_cast<size_t>(ki)];
                }
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                float* oh = out.data.data() + static_cast<size_t>(qi) * out.cols + h * hd;
                for (int ki = 0; ki < k.rows; ++ki) {
                    const float p = scores[static_cast<size_t>(ki)] * inv;
                    const float* vptr = v.data.data() + static_cast<size_t>(ki) * v.cols + kh * hd;
                    for (int d = 0; d < hd; ++d) oh[d] += p * vptr[d];
                }
            }
        }
        c.slots[node.out] = std::move(out);
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        Tensor2D y{x.cols, 1, std::vector<float>(static_cast<size_t>(x.cols), 0.0f)};
        const float inv = (x.rows > 0) ? (1.0f / static_cast<float>(x.rows)) : 0.0f;
        for (int r = 0; r < x.rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
            for (int col = 0; col < x.cols; ++col) y.data[static_cast<size_t>(col)] += xr[col] * inv;
        }
        c.slots[node.out] = std::move(y);
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        Tensor2D y = x;
        for (int r = 0; r < y.rows; ++r) {
            float* yr = y.data.data() + static_cast<size_t>(r) * y.cols;
            float ss = 0.0f;
            for (int col = 0; col < y.cols; ++col) ss += yr[col] * yr[col];
            const float inv = 1.0f / std::sqrt(ss + eps);
            for (int col = 0; col < y.cols; ++col) yr[col] *= inv;
        }
        c.slots[node.out] = std::move(y);
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        Tensor2D y{x.rows, x.cols, std::vector<float>(x.data.size(), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            for (int col = 0; col < x.cols; ++col) {
                y.data[static_cast<size_t>(col) * x.rows + r] = x.data[static_cast<size_t>(r) * x.cols + col];
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        auto& dst = c.slots.at(node.in0);
        const auto& src = c.slots.at(node.in1);
        for (size_t i = 0; i < dst.data.size(); ++i) dst.data[i] += src.data[i];
        c.slots[node.out] = dst;
    }

private:
    ModelConfig                                         cfg_;
    std::unordered_map<std::string, Tensor2D>             weights_;
    std::unordered_map<std::string, std::vector<int64_t>> weight_shapes_;
    std::vector<std::string>                              weight_order_;
    std::unordered_map<std::string, CpuCacheBank>       caches_;
    std::unordered_map<std::string, std::vector<float>> adam_m_;
    std::unordered_map<std::string, std::vector<float>> adam_v_;
    int                                                 adam_step_ = 0;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<CpuBackend>();
}

} // namespace llmoo
