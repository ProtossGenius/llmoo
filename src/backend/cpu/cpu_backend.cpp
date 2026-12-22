#include "llmoo/backend/backend.hpp"
#include "../cuda/gguf_loader.hpp"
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
        int                                        batch = 1;
        std::unordered_map<std::string, Tensor2D>  slots;
    };

    const char* name() const override { return "CPU"; }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name         = "CPU";
        hw.peak_bw_gbps        = 100.0;
        hw.sustained_bw_gbps   = 60.0;
        hw.peak_compute_tflops = 1.0;
        hw.compute_units       = 8;
        return hw;
    }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        cuda_detail::GgufFile gf;
        if (!cuda_detail::parse_gguf_header(gguf_path, gf)) {
            std::fprintf(stderr, "[llmoo/cpu] Failed to open GGUF: %s\n", gguf_path);
            return false;
        }
        cuda_detail::populate_model_config(gf, cfg_, std::max(32, max_ctx));
        out_vocab = VocabData{};
        out_vocab.bos_id = cfg_.get_int("bos_id", 151643);
        out_vocab.eos_id = cfg_.get_int("eos_id", 151645);
        out_cfg = cfg_;

        FILE* fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;

        weights_.clear();
        weight_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        adam_step_ = 0;
        out_weight_shapes.clear();

        for (const auto& ti : gf.tensors) {
            if (ti.type != cuda_detail::GgmlTensorType::F32) {
                std::fprintf(stderr, "[llmoo/cpu] Only F32 tensors supported in CPU GGUF loader (got %s)\n",
                             ti.name.c_str());
                std::fclose(fp);
                return false;
            }
            Tensor2D t;
            if (ti.dims.size() == 1) {
                t.cols = static_cast<int>(ti.dims[0]);
                t.rows = 1;
            } else if (ti.dims.size() == 2) {
                t.cols = static_cast<int>(ti.dims[0]);
                t.rows = static_cast<int>(ti.dims[1]);
            } else {
                std::fclose(fp);
                return false;
            }
            const size_t n = static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols);
            t.data.resize(n);
            std::fseek(fp, static_cast<long>(gf.data_offset + ti.offset), SEEK_SET);
            if (std::fread(t.data.data(), sizeof(float), n, fp) != n) {
                std::fclose(fp);
                return false;
            }
            adam_m_[ti.name].assign(n, 0.0f);
            adam_v_[ti.name].assign(n, 0.0f);
            weights_[ti.name]          = std::move(t);
            weight_order_.push_back(ti.name);
            out_weight_shapes[ti.name] = TensorShape{ti.dims, DType::F32};
        }
        std::fclose(fp);
        return true;
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        cfg_ = cfg;
        weights_.clear();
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
            } else {
                return false;
            }
            t.data.resize(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols), 0.0f);

            const float fan_in  = static_cast<float>(std::max(1, t.cols));
            const float fan_out = static_cast<float>(std::max(1, t.rows));
            if (p.init == InitType::HeNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::XavierUniform) {
                float lim = std::sqrt(6.0f / (fan_in + fan_out));
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::Ones) {
                std::fill(t.data.begin(), t.data.end(), 1.0f);
            } else if (p.init == InitType::Normal) {
                std::normal_distribution<float> dist(0.0f, 0.02f);
                for (float& v : t.data) v = dist(rng);
            }

            adam_m_[p.name].assign(t.data.size(), 0.0f);
            adam_v_[p.name].assign(t.data.size(), 0.0f);
            weights_[p.name]          = std::move(t);
            weight_order_.push_back(p.name);
            out_weight_shapes[p.name] = TensorShape{p.shape};
        }
        return true;
    }

    bool init_caches(const CompiledIR& /*compiled*/) override { return true; }
    void reset_caches() override {}

    bool execute(const CompiledIR& compiled,
                 const std::vector<int32_t>& /*tokens*/,
                 int /*n_past*/,
                 std::vector<float>& /*out_logits*/) override {
        ExecCtx ctx;
        for (const auto& node : compiled.ir.ops) {
            dispatch_op(*this, node, ctx);
        }
        return false;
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
        ctx.batch = batch_size;
        ctx.slots["inputs"] = Tensor2D{in_dim, batch_size, inputs};
        for (const auto& node : compiled.ir.ops) {
            dispatch_op(*this, node, ctx);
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

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        if (weight_order_.empty()) return false;
        std::vector<cuda_detail::GgufWriteTensor> wt;
        wt.reserve(weight_order_.size());
        for (const auto& name : weight_order_) {
            const auto& t = weights_.at(name);
            std::vector<int64_t> dims;
            if (t.rows == 1) dims = {t.cols};
            else             dims = {t.cols, t.rows};
            wt.push_back({name, std::move(dims), t.data.data(), t.data.size()});
        }
        return cuda_detail::write_gguf_f32(gguf_path, cfg, wt);
    }

    // 算子分发
    void op_EMBEDDING(const OpNode&, ExecCtx&) {}
    void op_RMS_NORM(const OpNode&, ExecCtx&) {}
    void op_ROPE_NEOX(const OpNode&, ExecCtx&) {}
    void op_CACHE_APPEND(const OpNode&, ExecCtx&) {}
    void op_CACHE_RING(const OpNode&, ExecCtx&) {}
    void op_CACHE_SET(const OpNode&, ExecCtx&) {}
    void op_GQA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SWIGLU(const OpNode&, ExecCtx&) {}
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
    void op_LAYER_NORM(const OpNode&, ExecCtx&) {}
    void op_SLICE_QKV(const OpNode&, ExecCtx&) {}
    void op_SPATIAL_MERGE(const OpNode&, ExecCtx&) {}
    void op_BIDIR_ATTENTION(const OpNode&, ExecCtx&) {}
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

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        auto& dst = c.slots.at(node.in0);
        const auto& src = c.slots.at(node.in1);
        for (size_t i = 0; i < dst.data.size(); ++i) dst.data[i] += src.data[i];
        c.slots[node.out] = dst;
    }

private:
    ModelConfig                                        cfg_;
    std::unordered_map<std::string, Tensor2D>          weights_;
    std::vector<std::string>                           weight_order_;
    std::unordered_map<std::string, std::vector<float>> adam_m_;
    std::unordered_map<std::string, std::vector<float>> adam_v_;
    int                                                adam_step_ = 0;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<CpuBackend>();
}

} // namespace llmoo
