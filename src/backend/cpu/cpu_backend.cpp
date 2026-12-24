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
        int                cols        = 0; // feature_dim / in_features
        int                rows        = 0; // batch_size / out_features
        std::vector<float> data;            // row-major [rows, cols]
        int                ring_len    = 0; // non-zero for Ring cache view
        int                logical_len = 0; // total logical tokens written for Ring cache view
    };

    struct PagedCacheSlotRef {
        std::string cache_name;
        int         layer_idx = 0;
        int         window    = 0; // >0 for PagedRing
    };

    struct ExecCtx {
        int                                                  batch      = 1;
        int                                                  n_past     = 0;
        const std::vector<int32_t>*                          tokens     = nullptr;
        const CompiledIR*                                    compiled   = nullptr;
        size_t                                               op_idx     = 0;
        std::unordered_map<std::string, Tensor2D>            slots;
        // Phase 3B ragged/paged execution context (nullptr when running normal B=1 execute)
        const RaggedBatchEnvelope*                           ragged_env = nullptr;
        PagedKvPool*                                         paged_pool = nullptr;
        std::unordered_map<std::string, PagedCacheSlotRef>   paged_refs;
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
        caps.allow_op(OpType::TANH);
        caps.allow_op(OpType::EXP);
        caps.allow_op(OpType::LOG);
        caps.allow_op(OpType::SQRT);
        caps.allow_op(OpType::RSQRT);
        caps.allow_op(OpType::SQR);
        caps.allow_op(OpType::ABS);
        caps.allow_op(OpType::NEG);
        caps.allow_op(OpType::COS);
        caps.allow_op(OpType::SIN);
        caps.allow_op(OpType::CLAMP);
        caps.allow_op(OpType::SOFTPLUS);
        caps.allow_op(OpType::ADD_SCALAR);
        caps.allow_op(OpType::EW_SUB);
        caps.allow_op(OpType::EW_DIV);
        caps.allow_op(OpType::EW_MINMAX);
        caps.allow_op(OpType::REDUCE_MEAN);
        caps.allow_op(OpType::REDUCE_SUM);
        caps.allow_op(OpType::REDUCE_MAX);
        caps.allow_op(OpType::SOFTMAX);
        caps.allow_op(OpType::MATMUL);
        caps.allow_op(OpType::CONCAT);
        caps.allow_op(OpType::REPEAT);
        caps.allow_op(OpType::WHERE);
        caps.allow_op(OpType::CONV2D);
        caps.allow_op(OpType::GROUP_NORM);
        caps.allow_op(OpType::SPATIAL_2D);
        caps.allow_op(OpType::TOPK);
        caps.allow_op(OpType::MOE_DISPATCH);
        caps.fuse_elem_chain      = true;
        caps.fuse_moe_router_topk = true;
        caps.preferred_kv_dtype   = DType::F32;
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
            } else if (raw_t.dims.size() == 4) {
                // [Cin_g, Kh, Kw, Cout] stored row-major as [Cout, Kh * Kw * Cin_g]
                t.cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1] * raw_t.dims[2]);
                t.rows = static_cast<int>(raw_t.dims[3]);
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
            } else if (p.shape.size() == 4) {
                // [Cin_g, Kh, Kw, Cout] stored row-major as [Cout, Kh * Kw * Cin_g]
                t.cols = static_cast<int>(p.shape[0] * p.shape[1] * p.shape[2]);
                t.rows = static_cast<int>(p.shape[3]);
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

    void exec_fused_elem_chain(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops   = compiled.ir.ops;
        const auto& first = ops[static_cast<size_t>(step.op_begin)];
        const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
        const auto& x     = c.slots.at(first.in0);
        const int   rows  = x.rows;
        const int   cols  = x.cols;
        const int   klen  = step.op_end - step.op_begin;

        struct ChainOp {
            OpType          op;
            OpAttr          attr;
            const Tensor2D* w = nullptr;
        };
        std::vector<ChainOp> chain;
        chain.reserve(static_cast<size_t>(klen));
        for (int oi = step.op_begin; oi < step.op_end; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            const Tensor2D* w = nd.weight.empty() ? nullptr : find_weight(nd.weight);
            chain.push_back({nd.op, nd.attr, w});
        }

        Tensor2D y{cols, rows, std::vector<float>(x.data.size(), 0.0f)};
        for (int r = 0; r < rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            float*       yr = y.data.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (int col = 0; col < cols; ++col) {
                float v = xr[col];
                for (const auto& co : chain) {
                    auto w_val = [&]() -> float {
                        if (!co.w || co.w->data.empty()) return 0.0f;
                        return (co.w->data.size() == 1u)
                                   ? co.w->data[0]
                                   : co.w->data[static_cast<size_t>(col % static_cast<int>(co.w->data.size()))];
                    };
                    switch (co.op) {
                        case OpType::RELU:       v = v > 0.0f ? v : 0.0f; break;
                        case OpType::GELU:       v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))); break;
                        case OpType::SILU:       v = v / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::SIGMOID:    v = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::TANH:       v = std::tanh(std::clamp(v, -15.0f, 15.0f)); break;
                        case OpType::EXP:        v = std::exp(v); break;
                        case OpType::LOG:        v = std::log(std::max(v, 1e-20f)); break;
                        case OpType::SQRT:       v = std::sqrt(std::max(v, 0.0f)); break;
                        case OpType::RSQRT:      v = 1.0f / std::sqrt(std::max(v, 1e-20f)); break;
                        case OpType::SQR:        v = v * v; break;
                        case OpType::ABS:        v = std::fabs(v); break;
                        case OpType::NEG:        v = -v; break;
                        case OpType::COS:        v = std::cos(v); break;
                        case OpType::SIN:        v = std::sin(v); break;
                        case OpType::CLAMP:      v = std::clamp(v, co.attr.clamp_min, co.attr.clamp_max); break;
                        case OpType::SOFTPLUS:   v = (v > 20.0f) ? v : std::log(1.0f + std::exp(v)); break;
                        case OpType::ADD_SCALAR: v = v + co.attr.scalar; break;
                        case OpType::SCALE:      v = v * (co.w ? w_val() : co.attr.scale); break;
                        case OpType::EW_ADD:     v = v + w_val(); break;
                        case OpType::EW_SUB:     v = v - w_val(); break;
                        case OpType::EW_MUL:     v = v * w_val(); break;
                        case OpType::EW_DIV:     v = v / w_val(); break;
                        default: break;
                    }
                }
                yr[col] = v;
            }
        }
        c.slots[last.out] = std::move(y);
    }

    static void topk_select_row(const float* scores,
                                int          E,
                                int          K,
                                bool         norm_topk,
                                float        routed_scale,
                                float*       out_probs,
                                float*       out_idx) {
        std::vector<int> picked;
        picked.reserve(static_cast<size_t>(K));
        std::vector<float> vals;
        vals.reserve(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            int   best_e = -1;
            float best_v = -1e38f;
            for (int e = 0; e < E; ++e) {
                bool used = false;
                for (int p : picked) {
                    if (p == e) { used = true; break; }
                }
                if (used) continue;
                const float v = scores[e];
                if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            if (best_e < 0) { best_e = 0; best_v = 0.0f; }
            picked.push_back(best_e);
            vals.push_back(best_v);
        }
        float sum = 0.0f;
        for (float v : vals) sum += v;
        for (int k = 0; k < K; ++k) {
            float w = vals[static_cast<size_t>(k)];
            if (norm_topk) {
                w = (sum > 1e-12f) ? (w / sum) : (1.0f / static_cast<float>(K));
            }
            out_probs[k] = w * routed_scale;
            out_idx[k]   = static_cast<float>(picked[static_cast<size_t>(k)]);
        }
    }

    void exec_fused_moe_router_topk(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops     = compiled.ir.ops;
        const auto& first   = ops[static_cast<size_t>(step.op_begin)];
        const auto& topk_nd = ops[static_cast<size_t>(step.op_end - 1)];
        const auto& x       = c.slots.at(first.in0);
        const int   rows    = x.rows;
        const int   E       = x.cols;
        const int   K       = std::clamp(topk_nd.attr.top_k, 1, std::max(1, E));

        struct RouterOp {
            OpType          op;
            OpAttr          attr;
            const Tensor2D* w = nullptr;
        };
        std::vector<RouterOp> chain;
        chain.reserve(static_cast<size_t>(step.op_end - step.op_begin - 1));
        for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            chain.push_back({nd.op, nd.attr, nd.weight.empty() ? nullptr : find_weight(nd.weight)});
        }

        Tensor2D probs{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        Tensor2D inds{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        std::vector<float> row_buf(static_cast<size_t>(E), 0.0f);

        for (int r = 0; r < rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * static_cast<size_t>(E);
            std::copy_n(xr, E, row_buf.data());
            for (const auto& ro : chain) {
                if (ro.op == OpType::SOFTMAX) {
                    float mx = -1e30f;
                    for (int e = 0; e < E; ++e) mx = std::max(mx, row_buf[static_cast<size_t>(e)]);
                    double s = 0.0;
                    for (int e = 0; e < E; ++e) {
                        row_buf[static_cast<size_t>(e)] = std::exp(row_buf[static_cast<size_t>(e)] - mx);
                        s += static_cast<double>(row_buf[static_cast<size_t>(e)]);
                    }
                    const float inv = (s > 0.0) ? static_cast<float>(1.0 / s) : 0.0f;
                    for (int e = 0; e < E; ++e) row_buf[static_cast<size_t>(e)] *= inv;
                    continue;
                }
                for (int e = 0; e < E; ++e) {
                    float v = row_buf[static_cast<size_t>(e)];
                    auto w_val = [&]() -> float {
                        if (!ro.w || ro.w->data.empty()) return 0.0f;
                        return (ro.w->data.size() == 1u)
                                   ? ro.w->data[0]
                                   : ro.w->data[static_cast<size_t>(e % static_cast<int>(ro.w->data.size()))];
                    };
                    switch (ro.op) {
                        case OpType::RELU:          v = v > 0.0f ? v : 0.0f; break;
                        case OpType::GELU:          v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))); break;
                        case OpType::SILU:          v = v / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::SIGMOID:       v = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::TANH:          v = std::tanh(std::clamp(v, -15.0f, 15.0f)); break;
                        case OpType::EXP:           v = std::exp(v); break;
                        case OpType::LOG:           v = std::log(std::max(v, 1e-20f)); break;
                        case OpType::SQRT:          v = std::sqrt(std::max(v, 0.0f)); break;
                        case OpType::RSQRT:         v = 1.0f / std::sqrt(std::max(v, 1e-20f)); break;
                        case OpType::SQR:           v = v * v; break;
                        case OpType::ABS:           v = std::fabs(v); break;
                        case OpType::NEG:           v = -v; break;
                        case OpType::COS:           v = std::cos(v); break;
                        case OpType::SIN:           v = std::sin(v); break;
                        case OpType::CLAMP:         v = std::clamp(v, ro.attr.clamp_min, ro.attr.clamp_max); break;
                        case OpType::SOFTPLUS:      v = (v > 20.0f) ? v : std::log(1.0f + std::exp(v)); break;
                        case OpType::ADD_SCALAR:    v = v + ro.attr.scalar; break;
                        case OpType::SCALE:         v = v * (ro.w ? w_val() : ro.attr.scale); break;
                        case OpType::LOGIT_SOFTCAP: {
                            const float cap = (ro.attr.softcap > 0.0f) ? ro.attr.softcap : 30.0f;
                            v = cap * std::tanh(v / cap);
                            break;
                        }
                        case OpType::EW_ADD:        v = v + w_val(); break;
                        case OpType::EW_SUB:        v = v - w_val(); break;
                        case OpType::EW_MUL:        v = v * w_val(); break;
                        case OpType::EW_DIV:        v = v / w_val(); break;
                        default: break;
                    }
                    row_buf[static_cast<size_t>(e)] = v;
                }
            }
            topk_select_row(row_buf.data(), E, K,
                            topk_nd.attr.norm_topk, topk_nd.attr.routed_scale,
                            probs.data.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                            inds.data.data()  + static_cast<size_t>(r) * static_cast<size_t>(K));
        }

        c.slots[topk_nd.out] = std::move(probs);
        const std::string idx_out = !topk_nd.out2.empty()
                                        ? topk_nd.out2
                                        : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots[idx_out] = std::move(inds);
        }
    }

    void execute_compiled_plan(const CompiledIR& compiled, ExecCtx& ctx) {
        if (compiled.exec_plan.empty()) {
            for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
                ctx.op_idx = i;
                dispatch_op(*this, compiled.ir.ops[i], ctx);
            }
            return;
        }
        for (const auto& step : compiled.exec_plan) {
            if (step.kind == FusedStepKind::FusedElemChain) {
                ctx.op_idx = static_cast<size_t>(step.op_begin);
                exec_fused_elem_chain(compiled, step, ctx);
                continue;
            }
            if (step.kind == FusedStepKind::FusedMoeRouterTopK) {
                ctx.op_idx = static_cast<size_t>(step.op_begin);
                exec_fused_moe_router_topk(compiled, step, ctx);
                continue;
            }
            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                ctx.op_idx = static_cast<size_t>(oi);
                dispatch_op(*this, compiled.ir.ops[static_cast<size_t>(oi)], ctx);
            }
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

        execute_compiled_plan(compiled, ctx);
        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) return false;
        const int cols = it->second.cols;
        const int last_row = it->second.rows - 1;
        out_logits.assign(
            it->second.data.begin() + static_cast<size_t>(last_row) * static_cast<size_t>(cols),
            it->second.data.begin() + static_cast<size_t>(last_row + 1) * static_cast<size_t>(cols));
        return true;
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

        ExecCtx ctx;
        ctx.batch      = T;
        ctx.n_past     = 0;
        ctx.tokens     = &env.tokens_flat;
        ctx.compiled   = &compiled;
        ctx.ragged_env = &env;
        ctx.paged_pool = &pool;

        execute_compiled_plan(compiled, ctx);

        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows < T || it->second.cols <= 0) return false;
        const int V = it->second.cols;
        out_seq_last_logits.assign(static_cast<size_t>(B) * static_cast<size_t>(V), 0.0f);
        for (int b = 0; b < B; ++b) {
            const int last_t = env.cu_seqlens[static_cast<size_t>(b + 1)] - 1;
            if (last_t < 0 || last_t >= it->second.rows) return false;
            std::copy_n(it->second.data.data() + static_cast<size_t>(last_t) * static_cast<size_t>(V),
                        V, out_seq_last_logits.data() + static_cast<size_t>(b) * static_cast<size_t>(V));
        }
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
        execute_compiled_plan(compiled, ctx);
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
        if (node.attr.rope_2d && rope_dims >= 4) {
            int H = node.attr.in_h;
            int W = node.attr.in_w;
            if (H <= 0 && W <= 0) {
                H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
                W = std::max(1, x.rows / H);
            } else if (H <= 0) {
                H = std::max(1, x.rows / W);
            } else if (W <= 0) {
                W = std::max(1, x.rows / H);
            }
            const int hw        = std::max(1, H * W);
            const int quarter   = rope_dims / 4;
            const int axis_dims = quarter * 2;
            for (int t = 0; t < x.rows; ++t) {
                const int pos_f = t % hw;
                const float py  = static_cast<float>(pos_f / W);
                const float px  = static_cast<float>(pos_f % W);
                for (int h = 0; h < nh; ++h) {
                    const float* xr = x.data.data() + static_cast<size_t>(t) * x.cols + static_cast<size_t>(h) * hd;
                    float* yr       = y.data.data() + static_cast<size_t>(t) * x.cols + static_cast<size_t>(h) * hd;
                    for (int j = 0; j < quarter; ++j) {
                        double freq = std::pow(static_cast<double>(rbase), -2.0 * j / axis_dims);
                        if (freqs && static_cast<size_t>(j) < freqs->data.size() && freqs->data[static_cast<size_t>(j)] != 0.0f) {
                            freq /= static_cast<double>(freqs->data[static_cast<size_t>(j)]);
                        }
                        const float cy = static_cast<float>(std::cos(static_cast<double>(py) * freq));
                        const float sy = static_cast<float>(std::sin(static_cast<double>(py) * freq));
                        const float cx = static_cast<float>(std::cos(static_cast<double>(px) * freq));
                        const float sx = static_cast<float>(std::sin(static_cast<double>(px) * freq));
                        if (node.attr.rope_interleaved) {
                            float y0 = xr[2 * j], y1 = xr[2 * j + 1];
                            yr[2 * j]     = y0 * cy - y1 * sy;
                            yr[2 * j + 1] = y0 * sy + y1 * cy;
                            float x0 = xr[axis_dims + 2 * j], x1 = xr[axis_dims + 2 * j + 1];
                            yr[axis_dims + 2 * j]     = x0 * cx - x1 * sx;
                            yr[axis_dims + 2 * j + 1] = x0 * sx + x1 * cx;
                        } else {
                            float y0 = xr[j], y1 = xr[j + quarter];
                            yr[j]           = y0 * cy - y1 * sy;
                            yr[j + quarter] = y0 * sy + y1 * cy;
                            float x0 = xr[axis_dims + j], x1 = xr[axis_dims + j + quarter];
                            yr[axis_dims + j]           = x0 * cx - x1 * sx;
                            yr[axis_dims + j + quarter] = x0 * sx + x1 * cx;
                        }
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }

        for (int t = 0; t < x.rows; ++t) {
            const float pos = (c.ragged_env && t < static_cast<int>(c.ragged_env->pos_ids.size()))
                                  ? static_cast<float>(c.ragged_env->pos_ids[static_cast<size_t>(t)])
                                  : static_cast<float>(c.n_past + t);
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
        const auto& src = c.slots.at(node.in0);
        if (c.ragged_env && c.paged_pool) {
            auto* pb = c.paged_pool->find_paged_bank(node.weight);
            if (!pb) return;
            const int l  = std::clamp(node.layer_idx, 0, pb->n_layers - 1);
            const int D  = pb->feature_dim;
            const int ps = pb->page_size;
            auto& lbuf   = pb->layers[static_cast<size_t>(l)];
            for (int t = 0; t < src.rows; ++t) {
                const int b    = c.ragged_env->seq_ids[static_cast<size_t>(t)];
                const int pos  = c.ragged_env->pos_ids[static_cast<size_t>(t)];
                const int lp   = pos / ps;
                const int off  = pos % ps;
                const int phys = c.ragged_env->page_tables[static_cast<size_t>(b)][static_cast<size_t>(lp)];
                const size_t dst_row = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off);
                std::copy_n(src.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D),
                            D, lbuf.data() + dst_row * static_cast<size_t>(D));
            }
            c.paged_refs[node.out] = PagedCacheSlotRef{node.weight, l, 0};
            c.slots[node.out]      = src;
            return;
        }
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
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
        const auto& src = c.slots.at(node.in0);
        if (c.ragged_env && c.paged_pool) {
            auto* pb = c.paged_pool->find_paged_bank(node.weight);
            if (!pb) return;
            const int l  = std::clamp(node.layer_idx, 0, pb->n_layers - 1);
            const int D  = pb->feature_dim;
            const int ps = pb->page_size;
            auto& lbuf   = pb->layers[static_cast<size_t>(l)];
            for (int t = 0; t < src.rows; ++t) {
                const int b    = c.ragged_env->seq_ids[static_cast<size_t>(t)];
                const int pos  = c.ragged_env->pos_ids[static_cast<size_t>(t)];
                const int lp   = pos / ps;
                const int off  = pos % ps;
                const int phys = c.ragged_env->page_tables[static_cast<size_t>(b)][static_cast<size_t>(lp)];
                const size_t dst_row = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off);
                std::copy_n(src.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D),
                            D, lbuf.data() + dst_row * static_cast<size_t>(D));
            }
            const int win = (pb->window > 0) ? pb->window : node.attr.ring_len;
            c.paged_refs[node.out] = PagedCacheSlotRef{node.weight, l, win};
            c.slots[node.out]      = src;
            return;
        }
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len : bank.spec.length;
        const int D = bank.spec.feature_dim;
        for (int t = 0; t < src.rows; ++t) {
            int pos = (c.n_past + t) % rlen;
            std::copy_n(src.data.data() + static_cast<size_t>(t) * D, D,
                        bank.layers[l].data() + static_cast<size_t>(pos) * D);
        }
        const int logical_len = c.n_past + src.rows;
        bank.filled[l] = std::min(rlen, logical_len);
        Tensor2D view{D, bank.filled[l],
                      std::vector<float>(bank.layers[l].begin(), bank.layers[l].begin() + static_cast<size_t>(bank.filled[l]) * D),
                      rlen, logical_len};
        c.slots[node.out] = std::move(view);
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.ragged_env && c.paged_pool) {
            auto* sb = c.paged_pool->find_slot_bank(node.weight);
            if (sb) {
                const int l      = std::clamp(node.layer_idx, 0, sb->n_layers - 1);
                const int D      = sb->feature_dim;
                const int slen   = sb->state_len;
                const int B      = static_cast<int>(c.ragged_env->cu_seqlens.size()) - 1;
                const size_t str = static_cast<size_t>(slen) * static_cast<size_t>(D);
                auto& lbuf       = sb->layers[static_cast<size_t>(l)];
                for (int b = 0; b < B; ++b) {
                    const int slot = (b < static_cast<int>(c.ragged_env->state_slots.size()))
                                         ? c.ragged_env->state_slots[static_cast<size_t>(b)] : b;
                    if (slot < 0 || slot >= sb->max_concurrent_seqs) continue;
                    const int t0 = c.ragged_env->cu_seqlens[static_cast<size_t>(b)];
                    const int t1 = c.ragged_env->cu_seqlens[static_cast<size_t>(b + 1)];
                    const int seq_len = t1 - t0;
                    if (seq_len <= 0) continue;
                    const int copy_rows = std::min(seq_len, slen);
                    const int src_start = t1 - copy_rows;
                    std::copy_n(src.data.data() + static_cast<size_t>(src_start) * static_cast<size_t>(D),
                                static_cast<size_t>(copy_rows) * static_cast<size_t>(D),
                                lbuf.data() + static_cast<size_t>(slot) * str);
                }
            }
            c.slots[node.out] = src;
            return;
        }
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int D = bank.spec.feature_dim;
        const int rows = std::min(src.rows, bank.spec.length);
        const int src_start = std::max(0, src.rows - rows);
        std::copy_n(src.data.data() + static_cast<size_t>(src_start) * static_cast<size_t>(D),
                    static_cast<size_t>(rows) * static_cast<size_t>(D),
                    bank.layers[l].data());
        bank.filled[l] = rows;
        c.slots[node.out] = src;
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int nh   = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int nkv  = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, cfg_.get_int("n_head_kv", 1));
        const int hd   = (sh && sh->head_dim > 0) ? sh->head_dim : (q.cols / nh);
        const float sc = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float cap = (sh && sh->softcap > 0.0f) ? sh->softcap : node.attr.softcap;
        const int Lq = q.rows;
        const int grp = std::max(1, nh / nkv);

        if (c.ragged_env && c.paged_pool &&
            c.paged_refs.count(node.in1) && c.paged_refs.count(node.in2)) {
            const auto& kref = c.paged_refs.at(node.in1);
            const auto& vref = c.paged_refs.at(node.in2);
            const auto* kbank = c.paged_pool->find_paged_bank(kref.cache_name);
            const auto* vbank = c.paged_pool->find_paged_bank(vref.cache_name);
            if (!kbank || !vbank) return;
            const auto& kbuf = kbank->layers[static_cast<size_t>(kref.layer_idx)];
            const auto& vbuf = vbank->layers[static_cast<size_t>(vref.layer_idx)];
            const int ps     = kbank->page_size;
            const int kv_dim = kbank->feature_dim;
            const int win    = (kref.window > 0) ? kref.window
                             : ((node.attr.ring_len > 0) ? node.attr.ring_len
                                                         : ((sh && sh->ring_len > 0) ? sh->ring_len : 0));

            Tensor2D out{nh * hd, Lq, std::vector<float>(static_cast<size_t>(Lq) * nh * hd, 0.0f)};
            std::vector<float> scores;
            for (int t = 0; t < Lq; ++t) {
                const int b     = c.ragged_env->seq_ids[static_cast<size_t>(t)];
                const int q_pos = c.ragged_env->pos_ids[static_cast<size_t>(t)];
                const int k_end = std::min(c.ragged_env->context_lens[static_cast<size_t>(b)], q_pos + 1);
                const int k_st  = (win > 0 && k_end > win) ? (k_end - win) : 0;
                const int k_cnt = std::max(0, k_end - k_st);
                const auto& pt  = c.ragged_env->page_tables[static_cast<size_t>(b)];
                scores.resize(static_cast<size_t>(k_cnt));

                for (int h = 0; h < nh; ++h) {
                    const int kvh = h / grp;
                    const float* qr = q.data.data() + static_cast<size_t>(t) * q.cols + static_cast<size_t>(h) * hd;
                    float max_s = -1e30f;
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const int j = k_st + ji;
                        const int phys = pt[static_cast<size_t>(j / ps)];
                        const size_t row_idx = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(j % ps);
                        const float* kr = kbuf.data() + row_idx * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * hd;
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) dot += qr[d] * kr[d];
                        float s = dot * sc;
                        if (cap > 0.0f) s = cap * std::tanh(s / cap);
                        scores[static_cast<size_t>(ji)] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        scores[static_cast<size_t>(ji)] = std::exp(scores[static_cast<size_t>(ji)] - max_s);
                        sum_e += scores[static_cast<size_t>(ji)];
                    }
                    float* orow = out.data.data() + static_cast<size_t>(t) * out.cols + static_cast<size_t>(h) * hd;
                    const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const float p = scores[static_cast<size_t>(ji)] * inv_e;
                        const int j = k_st + ji;
                        const int phys = pt[static_cast<size_t>(j / ps)];
                        const size_t row_idx = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(j % ps);
                        const float* vr = vbuf.data() + row_idx * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * hd;
                        for (int d = 0; d < hd; ++d) orow[d] += p * vr[d];
                    }
                }
            }
            c.slots[node.out] = std::move(out);
            return;
        }

        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len
                       : ((sh && sh->ring_len > 0) ? sh->ring_len : k.ring_len);
        const int Lk = (rlen > 0 && k.logical_len > 0) ? k.logical_len : k.rows;

        Tensor2D out{nh * hd, Lq, std::vector<float>(static_cast<size_t>(Lq) * nh * hd, 0.0f)};
        std::vector<float> scores(static_cast<size_t>(std::max(1, Lk)));
        for (int t = 0; t < Lq; ++t) {
            const int q_pos = c.n_past + t;
            const int k_end = std::min(Lk, q_pos + 1);
            const int k_st  = (rlen > 0 && k_end > rlen) ? (k_end - rlen) : 0;
            const int k_cnt = std::max(0, k_end - k_st);
            for (int h = 0; h < nh; ++h) {
                const int kvh = h / grp;
                const float* qr = q.data.data() + static_cast<size_t>(t) * q.cols + static_cast<size_t>(h) * hd;
                float max_s = -1e30f;
                for (int ji = 0; ji < k_cnt; ++ji) {
                    const int j = k_st + ji;
                    const int slot_j = (rlen > 0) ? (j % rlen) : j;
                    const float* kr = k.data.data() + static_cast<size_t>(slot_j) * k.cols + static_cast<size_t>(kvh) * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qr[d] * kr[d];
                    float s = dot * sc;
                    if (cap > 0.0f) s = cap * std::tanh(s / cap);
                    scores[static_cast<size_t>(ji)] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int ji = 0; ji < k_cnt; ++ji) {
                    scores[static_cast<size_t>(ji)] = std::exp(scores[static_cast<size_t>(ji)] - max_s);
                    sum_e += scores[static_cast<size_t>(ji)];
                }
                float* orow = out.data.data() + static_cast<size_t>(t) * out.cols + static_cast<size_t>(h) * hd;
                const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                for (int ji = 0; ji < k_cnt; ++ji) {
                    const float p = scores[static_cast<size_t>(ji)] * inv_e;
                    const int j = k_st + ji;
                    const int slot_j = (rlen > 0) ? (j % rlen) : j;
                    const float* vr = v.data.data() + static_cast<size_t>(slot_j) * v.cols + static_cast<size_t>(kvh) * hd;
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
    void run_binary_broadcast(const OpNode& node, ExecCtx& c, int mode) {
        const auto& a = c.slots.at(node.in0);
        const Tensor2D* b = nullptr;
        if (!node.in1.empty()) {
            b = &c.slots.at(node.in1);
        } else if (!node.weight.empty()) {
            b = find_weight(node.weight);
        }
        if (!b) return;
        const int out_r = std::max(a.rows, b->rows);
        const int out_c = std::max(a.cols, b->cols);
        Tensor2D y{out_c, out_r, std::vector<float>(static_cast<size_t>(out_r) * static_cast<size_t>(out_c), 0.0f)};
        for (int r = 0; r < out_r; ++r) {
            const int ar = (a.rows == 1) ? 0 : r;
            const int br = (b->rows == 1) ? 0 : r;
            const float* arow = a.data.data() + static_cast<size_t>(ar) * static_cast<size_t>(a.cols);
            const float* brow = b->data.data() + static_cast<size_t>(br) * static_cast<size_t>(b->cols);
            float*       yrow = y.data.data() + static_cast<size_t>(r) * static_cast<size_t>(out_c);
            for (int col = 0; col < out_c; ++col) {
                const float av = arow[(a.cols == 1) ? 0 : col];
                const float bv = brow[(b->cols == 1) ? 0 : col];
                float res = 0.0f;
                switch (mode) {
                    case 0: res = av + bv; break;
                    case 1: res = av - bv; break;
                    case 2: res = av * bv; break;
                    case 3: res = av / bv; break;
                    case 4: res = std::max(av, bv); break;
                    case 5: res = std::min(av, bv); break;
                }
                yrow[col] = res;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 2); }
    void op_EW_ADD(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 0); }
    void op_EW_SUB(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 1); }
    void op_EW_DIV(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 3); }
    void op_EW_MINMAX(const OpNode& node, ExecCtx& c) { run_binary_broadcast(node, c, node.attr.is_min ? 5 : 4); }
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

    void op_TANH(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::tanh(std::clamp(v, -15.0f, 15.0f));
        c.slots[node.out] = std::move(y);
    }
    void op_EXP(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::exp(v);
        c.slots[node.out] = std::move(y);
    }
    void op_LOG(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::log(std::max(v, 1e-20f));
        c.slots[node.out] = std::move(y);
    }
    void op_SQRT(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::sqrt(std::max(v, 0.0f));
        c.slots[node.out] = std::move(y);
    }
    void op_RSQRT(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = 1.0f / std::sqrt(std::max(v, 1e-20f));
        c.slots[node.out] = std::move(y);
    }
    void op_SQR(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = v * v;
        c.slots[node.out] = std::move(y);
    }
    void op_ABS(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::fabs(v);
        c.slots[node.out] = std::move(y);
    }
    void op_NEG(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = -v;
        c.slots[node.out] = std::move(y);
    }
    void op_COS(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::cos(v);
        c.slots[node.out] = std::move(y);
    }
    void op_SIN(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::sin(v);
        c.slots[node.out] = std::move(y);
    }
    void op_CLAMP(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::clamp(v, node.attr.clamp_min, node.attr.clamp_max);
        c.slots[node.out] = std::move(y);
    }
    void op_SOFTPLUS(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = (v > 20.0f) ? v : std::log(1.0f + std::exp(v));
        c.slots[node.out] = std::move(y);
    }
    void op_ADD_SCALAR(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        const float sc = node.attr.scalar;
        for (float& v : y.data) v += sc;
        c.slots[node.out] = std::move(y);
    }

    void run_reduce(const OpNode& node, ExecCtx& c, int mode) {
        const auto& x = c.slots.at(node.in0);
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            Tensor2D y{x.cols, 1, std::vector<float>(static_cast<size_t>(x.cols), 0.0f)};
            for (int col = 0; col < x.cols; ++col) {
                double acc = (mode == 2) ? -1e30 : 0.0;
                for (int r = 0; r < x.rows; ++r) {
                    const float v = x.data[static_cast<size_t>(r) * x.cols + col];
                    if (mode == 2) acc = std::max(acc, static_cast<double>(v));
                    else           acc += static_cast<double>(v);
                }
                if (mode == 0 && x.rows > 0) acc /= static_cast<double>(x.rows);
                y.data[static_cast<size_t>(col)] = static_cast<float>(acc);
            }
            c.slots[node.out] = std::move(y);
        } else {
            Tensor2D y{1, x.rows, std::vector<float>(static_cast<size_t>(x.rows), 0.0f)};
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                double acc = (mode == 2) ? -1e30 : 0.0;
                for (int col = 0; col < x.cols; ++col) {
                    if (mode == 2) acc = std::max(acc, static_cast<double>(xr[col]));
                    else           acc += static_cast<double>(xr[col]);
                }
                if (mode == 0 && x.cols > 0) acc /= static_cast<double>(x.cols);
                y.data[static_cast<size_t>(r)] = static_cast<float>(acc);
            }
            c.slots[node.out] = std::move(y);
        }
    }
    void op_REDUCE_MEAN(const OpNode& node, ExecCtx& c) { run_reduce(node, c, 0); }
    void op_REDUCE_SUM(const OpNode& node, ExecCtx& c)  { run_reduce(node, c, 1); }
    void op_REDUCE_MAX(const OpNode& node, ExecCtx& c)  { run_reduce(node, c, 2); }

    void op_SOFTMAX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        Tensor2D y{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            for (int col = 0; col < x.cols; ++col) {
                float mx = -1e30f;
                for (int r = 0; r < x.rows; ++r) mx = std::max(mx, x.data[static_cast<size_t>(r) * x.cols + col]);
                double sum = 0.0;
                for (int r = 0; r < x.rows; ++r) {
                    float e = std::exp(x.data[static_cast<size_t>(r) * x.cols + col] - mx);
                    y.data[static_cast<size_t>(r) * x.cols + col] = e;
                    sum += static_cast<double>(e);
                }
                const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                for (int r = 0; r < x.rows; ++r) y.data[static_cast<size_t>(r) * x.cols + col] *= inv;
            }
        } else {
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                float* yr       = y.data.data() + static_cast<size_t>(r) * x.cols;
                float mx = -1e30f;
                for (int col = 0; col < x.cols; ++col) mx = std::max(mx, xr[col]);
                double sum = 0.0;
                for (int col = 0; col < x.cols; ++col) {
                    yr[col] = std::exp(xr[col] - mx);
                    sum += static_cast<double>(yr[col]);
                }
                const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                for (int col = 0; col < x.cols; ++col) yr[col] *= inv;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_MATMUL(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        const int M = a.rows;
        const int K = a.cols;
        const int N = node.attr.transpose_b ? b.rows : b.cols;
        Tensor2D y{N, M, std::vector<float>(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f)};
        for (int m = 0; m < M; ++m) {
            const float* ar = a.data.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
            float* yr       = y.data.data() + static_cast<size_t>(m) * static_cast<size_t>(N);
            if (node.attr.transpose_b) {
                for (int n = 0; n < N; ++n) {
                    const float* br = b.data.data() + static_cast<size_t>(n) * static_cast<size_t>(b.cols);
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc += ar[k] * br[k];
                    yr[n] = acc;
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    const float av = ar[k];
                    const float* br = b.data.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
                    for (int n = 0; n < N; ++n) yr[n] += av * br[n];
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CONCAT(const OpNode& node, ExecCtx& c) {
        std::vector<const Tensor2D*> ins;
        ins.push_back(&c.slots.at(node.in0));
        if (!node.in1.empty()) ins.push_back(&c.slots.at(node.in1));
        if (!node.in2.empty()) ins.push_back(&c.slots.at(node.in2));
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            int total_r = 0;
            const int cols = ins[0]->cols;
            for (const auto* t : ins) total_r += t->rows;
            Tensor2D y{cols, total_r, std::vector<float>(static_cast<size_t>(total_r) * static_cast<size_t>(cols), 0.0f)};
            size_t off = 0;
            for (const auto* t : ins) {
                std::copy(t->data.begin(), t->data.end(), y.data.begin() + static_cast<std::ptrdiff_t>(off));
                off += t->data.size();
            }
            c.slots[node.out] = std::move(y);
        } else {
            const int rows = ins[0]->rows;
            int total_c = 0;
            for (const auto* t : ins) total_c += t->cols;
            Tensor2D y{total_c, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(total_c), 0.0f)};
            for (int r = 0; r < rows; ++r) {
                float* yr = y.data.data() + static_cast<size_t>(r) * static_cast<size_t>(total_c);
                int coff = 0;
                for (const auto* t : ins) {
                    const float* tr = t->data.data() + static_cast<size_t>(r) * static_cast<size_t>(t->cols);
                    std::copy_n(tr, t->cols, yr + coff);
                    coff += t->cols;
                }
            }
            c.slots[node.out] = std::move(y);
        }
    }

    void op_REPEAT(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int rep  = node.attr.repeats;
        const int rdim = node.attr.reshape_dim;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);

        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != x.cols)) {
            const int tot = static_cast<int>(x.data.size());
            const int out_r = std::max(1, tot / rdim);
            c.slots[node.out] = Tensor2D{rdim, out_r, x.data};
            return;
        }
        const int k = std::max(1, rep);
        if (axis0) {
            Tensor2D y{x.cols, x.rows * k, std::vector<float>(x.data.size() * static_cast<size_t>(k), 0.0f)};
            for (int t = 0; t < k; ++t) {
                std::copy(x.data.begin(), x.data.end(), y.data.begin() + static_cast<std::ptrdiff_t>(t * x.data.size()));
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        if (rdim > 0 && k > 1 && (x.cols % rdim) == 0) {
            const int n_blk = x.cols / rdim;
            const int out_c = x.cols * k;
            Tensor2D y{out_c, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(out_c), 0.0f)};
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                float* yr       = y.data.data() + static_cast<size_t>(r) * out_c;
                for (int b = 0; b < n_blk; ++b) {
                    for (int t = 0; t < k; ++t) {
                        std::copy_n(xr + b * rdim, rdim, yr + (b * k + t) * rdim);
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        const int out_c = x.cols * k;
        Tensor2D y{out_c, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(out_c), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
            float* yr       = y.data.data() + static_cast<size_t>(r) * out_c;
            for (int t = 0; t < k; ++t) {
                std::copy_n(xr, x.cols, yr + t * x.cols);
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_WHERE(const OpNode& node, ExecCtx& c) {
        const auto& cond = c.slots.at(node.in0);
        const Tensor2D* tv = node.in1.empty() ? nullptr : &c.slots.at(node.in1);
        const Tensor2D* fv = node.in2.empty() ? nullptr : &c.slots.at(node.in2);
        const int out_r = std::max({cond.rows, tv ? tv->rows : 1, fv ? fv->rows : 1});
        const int out_c = std::max({cond.cols, tv ? tv->cols : 1, fv ? fv->cols : 1});
        Tensor2D y{out_c, out_r, std::vector<float>(static_cast<size_t>(out_r) * static_cast<size_t>(out_c), 0.0f)};
        for (int r = 0; r < out_r; ++r) {
            for (int col = 0; col < out_c; ++col) {
                const float cv = cond.data[static_cast<size_t>(cond.rows == 1 ? 0 : r) * cond.cols + (cond.cols == 1 ? 0 : col)];
                const float a  = tv ? tv->data[static_cast<size_t>(tv->rows == 1 ? 0 : r) * tv->cols + (tv->cols == 1 ? 0 : col)]
                                    : node.attr.scalar;
                const float b  = fv ? fv->data[static_cast<size_t>(fv->rows == 1 ? 0 : r) * fv->cols + (fv->cols == 1 ? 0 : col)]
                                    : node.attr.scalar;
                y.data[static_cast<size_t>(r) * out_c + col] = (cv > 0.0f) ? a : b;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CONV2D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0); // [N * H * W, C_in]
        const auto& w = weights_.at(node.weight);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;

        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
            W_in = std::max(1, x.rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / H_in);
        }
        const int N      = std::max(1, x.rows / std::max(1, H_in * W_in));
        const int C_in   = x.cols;
        const int groups = std::max(1, node.attr.groups);
        const int cin_g  = std::max(1, C_in / groups);
        int w_cin = cin_g, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = w.rows;

        if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end()) {
            const auto& d = it->second;
            if (d.size() == 4) {
                w_cin = static_cast<int>(d[0]);
                if (KH <= 0) KH = static_cast<int>(d[1]);
                if (KW <= 0) KW = static_cast<int>(d[2]);
                C_out = static_cast<int>(d[3]);
            } else if (d.size() == 3) {
                w_cin = static_cast<int>(d[0]);
                C_out = static_cast<int>(d[2]);
                const int kk = static_cast<int>(d[1]);
                if (KH <= 0 && KW <= 0) {
                    KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                     : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                    KW = std::max(1, kk / KH);
                } else if (KH <= 0) KH = std::max(1, kk / KW);
                else if (KW <= 0) KW = std::max(1, kk / KH);
            } else if (d.size() == 2) {
                C_out = static_cast<int>(d[1]);
                const int kk = std::max(1, static_cast<int>(d[0]) / std::max(1, cin_g));
                if (KH <= 0 && KW <= 0) {
                    KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                     : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                    KW = std::max(1, kk / KH);
                } else if (KH <= 0) KH = std::max(1, kk / KW);
                else if (KW <= 0) KW = std::max(1, kk / KH);
            }
        }
        if (KH <= 0) KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
        if (KW <= 0) KW = (node.attr.kernel_size > 0) ? node.attr.kernel_size : KH;

        const int st    = std::max(1, node.attr.stride);
        const int pad   = std::max(0, node.attr.padding);
        const int dil   = std::max(1, node.attr.dilation);
        const int eff_h = (KH - 1) * dil + 1;
        const int eff_w = (KW - 1) * dil + 1;
        const int H_out = std::max(1, (H_in + 2 * pad - eff_h) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - eff_w) / st + 1);
        const int cout_g = std::max(1, C_out / groups);
        const int c_lim  = std::min(w_cin, cin_g);

        Tensor2D y{C_out, N * H_out * W_out,
                   std::vector<float>(static_cast<size_t>(N) * H_out * W_out * C_out, 0.0f)};
        for (int n = 0; n < N; ++n) {
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    float* yrow = y.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C_out;
                    for (int oc = 0; oc < C_out; ++oc) {
                        const int g = std::min(groups - 1, oc / cout_g);
                        float acc = b ? b->data[static_cast<size_t>(oc)] : 0.0f;
                        const float* w_oc = w.data.data() + static_cast<size_t>(oc) * KH * KW * w_cin;
                        for (int kh = 0; kh < KH; ++kh) {
                            const int ih = oh * st - pad + kh * dil;
                            if (ih < 0 || ih >= H_in) continue;
                            for (int kw = 0; kw < KW; ++kw) {
                                const int iw = ow * st - pad + kw * dil;
                                if (iw < 0 || iw >= W_in) continue;
                                const float* xrow = x.data.data() +
                                                    (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C_in +
                                                    g * cin_g;
                                const float* wk = w_oc + (static_cast<size_t>(kh) * KW + kw) * w_cin;
                                for (int ci = 0; ci < c_lim; ++ci) acc += xrow[ci] * wk[ci];
                            }
                        }
                        yrow[oc] = acc;
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_GROUP_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const Tensor2D* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps   = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
        const int C       = x.cols;
        int G             = (node.attr.groups > 0) ? node.attr.groups : 32;
        if (G > C || (C % G) != 0) {
            G = std::min(G, C);
            while (G > 1 && (C % G) != 0) --G;
        }
        const int cpg = std::max(1, C / G);

        int spatial = 1;
        if (node.attr.in_h > 0 || node.attr.in_w > 0) {
            const int H = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, x.rows / node.attr.in_w);
            const int W = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, x.rows / node.attr.in_h);
            const int sp = H * W;
            if (sp > 0 && (x.rows % sp) == 0) spatial = sp;
        }
        const int N = std::max(1, x.rows / spatial);
        const int g_elems = spatial * cpg;

        Tensor2D y{C, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < G; ++g) {
                const int c_start = g * cpg;
                double mean = 0.0;
                for (int s = 0; s < spatial; ++s) {
                    const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    for (int ci = 0; ci < cpg; ++ci) mean += xr[ci];
                }
                mean /= static_cast<double>(g_elems);
                double var = 0.0;
                for (int s = 0; s < spatial; ++s) {
                    const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    for (int ci = 0; ci < cpg; ++ci) {
                        double d = xr[ci] - mean;
                        var += d * d;
                    }
                }
                const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(g_elems)) + eps);
                for (int s = 0; s < spatial; ++s) {
                    const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    float* yr       = y.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    for (int ci = 0; ci < cpg; ++ci) {
                        float v = static_cast<float>(xr[ci] - mean) * inv_std;
                        const int ch = c_start + ci;
                        if (w && static_cast<size_t>(ch) < w->data.size()) v *= w->data[static_cast<size_t>(ch)];
                        if (b && static_cast<size_t>(ch) < b->data.size()) v += b->data[static_cast<size_t>(ch)];
                        yr[ci] = v;
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_SPATIAL_2D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
            W_in = std::max(1, x.rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / H_in);
        }
        const int N = std::max(1, x.rows / std::max(1, H_in * W_in));
        const int C = x.cols;

        if (node.attr.spatial_mode == 2) {
            const int sf    = std::max(1, node.attr.scale_factor);
            const int H_out = H_in * sf;
            const int W_out = W_in * sf;
            Tensor2D y{C, N * H_out * W_out,
                       std::vector<float>(static_cast<size_t>(N) * H_out * W_out * C, 0.0f)};
            for (int n = 0; n < N; ++n) {
                for (int oh = 0; oh < H_out; ++oh) {
                    const int ih = oh / sf;
                    for (int ow = 0; ow < W_out; ++ow) {
                        const int iw = ow / sf;
                        const float* xr = x.data.data() + (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C;
                        float* yr       = y.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C;
                        std::copy_n(xr, C, yr);
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }

        const int kh    = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
        const int kw    = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
        const int st    = std::max(1, node.attr.stride);
        const int pad   = std::max(0, node.attr.padding);
        const int H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
        const bool is_max = (node.attr.spatial_mode == 1);

        Tensor2D y{C, N * H_out * W_out,
                   std::vector<float>(static_cast<size_t>(N) * H_out * W_out * C, 0.0f)};
        for (int n = 0; n < N; ++n) {
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    float* yr = y.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C;
                    for (int ch = 0; ch < C; ++ch) {
                        float acc = is_max ? -1e30f : 0.0f;
                        int   cnt = 0;
                        for (int dy = 0; dy < kh; ++dy) {
                            const int ih = oh * st - pad + dy;
                            if (ih < 0 || ih >= H_in) continue;
                            for (int dx = 0; dx < kw; ++dx) {
                                const int iw = ow * st - pad + dx;
                                if (iw < 0 || iw >= W_in) continue;
                                const float v = x.data[(static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C + ch];
                                if (is_max) acc = std::max(acc, v);
                                else        acc += v;
                                ++cnt;
                            }
                        }
                        yr[ch] = is_max ? (cnt > 0 ? acc : 0.0f) : (cnt > 0 ? acc / static_cast<float>(cnt) : 0.0f);
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_TOPK(const OpNode& node, ExecCtx& c) {
        const auto& scores = c.slots.at(node.in0);
        const int rows     = scores.rows;
        const int E        = scores.cols;
        const int K        = std::clamp(node.attr.top_k, 1, std::max(1, E));
        Tensor2D probs{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        Tensor2D inds{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        for (int r = 0; r < rows; ++r) {
            topk_select_row(scores.data.data() + static_cast<size_t>(r) * static_cast<size_t>(E),
                            E, K, node.attr.norm_topk, node.attr.routed_scale,
                            probs.data.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                            inds.data.data()  + static_cast<size_t>(r) * static_cast<size_t>(K));
        }
        c.slots[node.out] = std::move(probs);
        const std::string idx_out = !node.out2.empty()
                                        ? node.out2
                                        : (!node.extra_outs.empty() ? node.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots[idx_out] = std::move(inds);
        }
    }

    static bool resolve_moe_3d_gate_layout(const std::vector<int64_t>& dims,
                                           int                         D,
                                           int                         attr_e,
                                           int&                        out_E,
                                           int&                        out_FF,
                                           bool&                       out_is_gguf) {
        if (dims.size() != 3) return false;
        const int d0 = static_cast<int>(dims[0]);
        const int d1 = static_cast<int>(dims[1]);
        const int d2 = static_cast<int>(dims[2]);
        const bool match_gguf = (d0 == D) && (attr_e <= 0 || d2 == attr_e);
        const bool match_lead = (d1 == D) && (attr_e <= 0 || d0 == attr_e);
        if (match_gguf && (!match_lead || (d2 == attr_e && d1 != D) || (attr_e <= 0 && d1 != D))) {
            out_E       = d2;
            out_FF      = d1;
            out_is_gguf = true;
            return true;
        }
        if (match_lead) {
            out_E       = d0;
            out_FF      = d2;
            out_is_gguf = false;
            return true;
        }
        out_E       = d2;
        out_FF      = d1;
        out_is_gguf = true;
        return true;
    }

    static bool resolve_moe_3d_down_layout(const std::vector<int64_t>& dims,
                                           int                         E,
                                           int                         FF,
                                           int                         D) {
        if (dims.size() != 3) return true;
        if (dims[0] == FF && dims[1] == D && dims[2] == E) return true;
        if (dims[0] == E && dims[1] == FF && dims[2] == D) return false;
        return dims[2] == E;
    }

    static inline float moe_act_apply(float g, float u, int act_mode) noexcept {
        switch (act_mode) {
            case 0:
                return (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * u;
            case 1: {
                const float gelu = 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
                return gelu * u;
            }
            case 2:
                return 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
            case 3:
                return g > 0.0f ? g : 0.0f;
            default:
                return (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * u;
        }
    }

    void op_MOE_DISPATCH(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0);
        const auto& probs = c.slots.at(node.in1);
        const auto& inds  = c.slots.at(node.in2);
        const int T       = x.rows;
        const int D       = x.cols;
        const int K       = std::min(probs.cols, inds.cols);
        const int act     = node.attr.moe_act;
        const bool gated  = (act == 0 || act == 1);

        int E = node.attr.n_experts;
        int FF = 0;
        const Tensor2D* w_gate3 = nullptr;
        const Tensor2D* w_up3   = nullptr;
        const Tensor2D* w_down3 = nullptr;
        bool gate_gguf = true, up_gguf = true, down_gguf = true;
        bool packed_gu = false;
        std::vector<const Tensor2D*> exp_gate, exp_up, exp_down;

        if (node.cache_refs.size() >= 2) {
            w_gate3 = find_weight(node.weight);
            w_up3   = node.cache_refs[0].empty() ? nullptr : find_weight(node.cache_refs[0]);
            w_down3 = find_weight(node.cache_refs[1]);
            if (w_gate3 && weight_shapes_.count(node.weight)) {
                resolve_moe_3d_gate_layout(weight_shapes_.at(node.weight), D, E, E, FF, gate_gguf);
            }
            if (w_up3 && weight_shapes_.count(node.cache_refs[0])) {
                int tmp_e = E, tmp_ff = FF;
                resolve_moe_3d_gate_layout(weight_shapes_.at(node.cache_refs[0]), D, E, tmp_e, tmp_ff, up_gguf);
            }
            if (w_down3 && weight_shapes_.count(node.cache_refs[1])) {
                down_gguf = resolve_moe_3d_down_layout(weight_shapes_.at(node.cache_refs[1]), E, FF, D);
            }
        } else {
            const std::string& pfx = node.weight;
            auto try_packed3 = [&](const std::string& gk, const std::string& uk, const std::string& dk) -> bool {
                const Tensor2D* gw = find_weight(gk);
                const Tensor2D* dw = find_weight(dk);
                if (!gw || !dw) return false;
                w_gate3 = gw;
                w_up3   = find_weight(uk);
                w_down3 = dw;
                if (weight_shapes_.count(gk)) {
                    resolve_moe_3d_gate_layout(weight_shapes_.at(gk), D, E, E, FF, gate_gguf);
                }
                if (w_up3 && weight_shapes_.count(uk)) {
                    int tmp_e = E, tmp_ff = FF;
                    resolve_moe_3d_gate_layout(weight_shapes_.at(uk), D, E, tmp_e, tmp_ff, up_gguf);
                }
                if (weight_shapes_.count(dk)) {
                    down_gguf = resolve_moe_3d_down_layout(weight_shapes_.at(dk), E, FF, D);
                }
                return true;
            };
            if (!try_packed3(pfx + ".gate_proj.weight", pfx + ".up_proj.weight", pfx + ".down_proj.weight") &&
                !try_packed3(pfx + ".switch_mlp.gate_proj.weight", pfx + ".switch_mlp.up_proj.weight", pfx + ".switch_mlp.down_proj.weight")) {
                const std::string gu_k = pfx + ".gate_up_proj.weight";
                const std::string dn_k = pfx + ".down_proj.weight";
                if (const Tensor2D* guw = find_weight(gu_k); guw && find_weight(dn_k)) {
                    w_gate3   = guw;
                    w_up3     = guw;
                    w_down3   = find_weight(dn_k);
                    packed_gu = true;
                    int ff2   = 0;
                    if (weight_shapes_.count(gu_k)) {
                        resolve_moe_3d_gate_layout(weight_shapes_.at(gu_k), D, E, E, ff2, gate_gguf);
                        up_gguf = gate_gguf;
                        FF = ff2 / 2;
                    }
                    if (weight_shapes_.count(dn_k)) {
                        down_gguf = resolve_moe_3d_down_layout(weight_shapes_.at(dn_k), E, FF, D);
                    }
                } else {
                    const int max_probe = (E > 0) ? E : 1024;
                    for (int e = 0; e < max_probe; ++e) {
                        const std::string es = std::to_string(e);
                        const Tensor2D* gw = find_weight(pfx + ".experts." + es + ".gate_proj.weight");
                        const Tensor2D* uw = find_weight(pfx + ".experts." + es + ".up_proj.weight");
                        const Tensor2D* dw = find_weight(pfx + ".experts." + es + ".down_proj.weight");
                        if (!gw) {
                            gw = find_weight(pfx + ".ffn_gate." + es + ".weight");
                            uw = find_weight(pfx + ".ffn_up." + es + ".weight");
                            dw = find_weight(pfx + ".ffn_down." + es + ".weight");
                        }
                        if (!gw || !dw) break;
                        exp_gate.push_back(gw);
                        exp_up.push_back(uw);
                        exp_down.push_back(dw);
                        if (FF <= 0) FF = gw->rows;
                    }
                    E = static_cast<int>(exp_gate.size());
                }
            }
        }

        if (E <= 0 || FF <= 0 || T <= 0 || K <= 0) {
            c.slots[node.out] = Tensor2D{D, T, std::vector<float>(static_cast<size_t>(T) * static_cast<size_t>(D), 0.0f)};
            return;
        }

        auto dot_gate = [&](int e, int ff, const float* xr) -> float {
            float acc = 0.0f;
            if (!exp_gate.empty()) {
                const float* wr = exp_gate[static_cast<size_t>(e)]->data.data() + static_cast<size_t>(ff) * static_cast<size_t>(D);
                for (int i = 0; i < D; ++i) acc += xr[i] * wr[i];
            } else if (gate_gguf) {
                const int stride_ff = packed_gu ? (2 * FF) : FF;
                const float* wr = w_gate3->data.data() + (static_cast<size_t>(e) * static_cast<size_t>(stride_ff) + static_cast<size_t>(ff)) * static_cast<size_t>(D);
                for (int i = 0; i < D; ++i) acc += xr[i] * wr[i];
            } else {
                const size_t base = static_cast<size_t>(ff) * static_cast<size_t>(D) * static_cast<size_t>(E) + static_cast<size_t>(e);
                for (int i = 0; i < D; ++i) acc += xr[i] * w_gate3->data[base + static_cast<size_t>(i) * static_cast<size_t>(E)];
            }
            return acc;
        };
        auto dot_up = [&](int e, int ff, const float* xr) -> float {
            if (!gated) return 1.0f;
            float acc = 0.0f;
            if (!exp_up.empty() && exp_up[static_cast<size_t>(e)]) {
                const float* wr = exp_up[static_cast<size_t>(e)]->data.data() + static_cast<size_t>(ff) * static_cast<size_t>(D);
                for (int i = 0; i < D; ++i) acc += xr[i] * wr[i];
            } else if (w_up3) {
                const int off_ff    = packed_gu ? (FF + ff) : ff;
                const int stride_ff = packed_gu ? (2 * FF) : FF;
                if (up_gguf) {
                    const float* wr = w_up3->data.data() + (static_cast<size_t>(e) * static_cast<size_t>(stride_ff) + static_cast<size_t>(off_ff)) * static_cast<size_t>(D);
                    for (int i = 0; i < D; ++i) acc += xr[i] * wr[i];
                } else {
                    const size_t base = static_cast<size_t>(off_ff) * static_cast<size_t>(D) * static_cast<size_t>(E) + static_cast<size_t>(e);
                    for (int i = 0; i < D; ++i) acc += xr[i] * w_up3->data[base + static_cast<size_t>(i) * static_cast<size_t>(E)];
                }
            } else {
                return 1.0f;
            }
            return acc;
        };
        auto dot_down = [&](int e, int d_out, const float* hr) -> float {
            float acc = 0.0f;
            if (!exp_down.empty()) {
                const float* wr = exp_down[static_cast<size_t>(e)]->data.data() + static_cast<size_t>(d_out) * static_cast<size_t>(FF);
                for (int f = 0; f < FF; ++f) acc += hr[f] * wr[f];
            } else if (down_gguf) {
                const float* wr = w_down3->data.data() + (static_cast<size_t>(e) * static_cast<size_t>(D) + static_cast<size_t>(d_out)) * static_cast<size_t>(FF);
                for (int f = 0; f < FF; ++f) acc += hr[f] * wr[f];
            } else {
                const size_t base = static_cast<size_t>(d_out) * static_cast<size_t>(FF) * static_cast<size_t>(E) + static_cast<size_t>(e);
                for (int f = 0; f < FF; ++f) acc += hr[f] * w_down3->data[base + static_cast<size_t>(f) * static_cast<size_t>(E)];
            }
            return acc;
        };

        Tensor2D out{D, T, std::vector<float>(static_cast<size_t>(T) * static_cast<size_t>(D), 0.0f)};

        if (!node.attr.moe_grouped_gemm) {
            std::vector<float> h_tmp(static_cast<size_t>(FF), 0.0f);
            for (int t = 0; t < T; ++t) {
                const float* xr = x.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
                float*       yr = out.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
                for (int k = 0; k < K; ++k) {
                    const int   e = std::clamp(static_cast<int>(std::lround(inds.data[static_cast<size_t>(t) * static_cast<size_t>(inds.cols) + static_cast<size_t>(k)])), 0, E - 1);
                    const float w = probs.data[static_cast<size_t>(t) * static_cast<size_t>(probs.cols) + static_cast<size_t>(k)];
                    for (int f = 0; f < FF; ++f) {
                        const float gv = dot_gate(e, f, xr);
                        const float uv = dot_up(e, f, xr);
                        h_tmp[static_cast<size_t>(f)] = moe_act_apply(gv, uv, act);
                    }
                    for (int d = 0; d < D; ++d) {
                        yr[d] += w * dot_down(e, d, h_tmp.data());
                    }
                }
            }
            c.slots[node.out] = std::move(out);
            return;
        }

        const int block_m = std::max(1, node.attr.moe_block_m);
        std::vector<int> cnt(static_cast<size_t>(E), 0);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = std::clamp(static_cast<int>(std::lround(inds.data[static_cast<size_t>(t) * static_cast<size_t>(inds.cols) + static_cast<size_t>(k)])), 0, E - 1);
                cnt[static_cast<size_t>(e)] += 1;
            }
        }

        std::vector<int> bucket_start(static_cast<size_t>(E), 0);
        std::vector<int> tile_expert;
        int m_padded = 0;
        for (int e = 0; e < E; ++e) {
            bucket_start[static_cast<size_t>(e)] = m_padded;
            if (cnt[static_cast<size_t>(e)] > 0) {
                const int n_tiles = (cnt[static_cast<size_t>(e)] + block_m - 1) / block_m;
                for (int ti = 0; ti < n_tiles; ++ti) tile_expert.push_back(e);
                m_padded += n_tiles * block_m;
            }
        }

        std::vector<int>   write_cursor = bucket_start;
        std::vector<int>   bucket_tok(static_cast<size_t>(m_padded), -1);
        std::vector<int>   inv_pos(static_cast<size_t>(T) * static_cast<size_t>(K), 0);
        std::vector<float> x_bucket(static_cast<size_t>(m_padded) * static_cast<size_t>(D), 0.0f);

        for (int t = 0; t < T; ++t) {
            const float* xr = x.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
            for (int k = 0; k < K; ++k) {
                const int e   = std::clamp(static_cast<int>(std::lround(inds.data[static_cast<size_t>(t) * static_cast<size_t>(inds.cols) + static_cast<size_t>(k)])), 0, E - 1);
                const int pos = write_cursor[static_cast<size_t>(e)]++;
                bucket_tok[static_cast<size_t>(pos)] = t;
                inv_pos[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = pos;
                std::copy_n(xr, D, x_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D));
            }
        }

        std::vector<float> h_bucket(static_cast<size_t>(m_padded) * static_cast<size_t>(FF), 0.0f);
        const int num_tiles = static_cast<int>(tile_expert.size());
        for (int ti = 0; ti < num_tiles; ++ti) {
            const int e        = tile_expert[static_cast<size_t>(ti)];
            const int row_base = ti * block_m;
            for (int r = 0; r < block_m; ++r) {
                const int pos = row_base + r;
                if (bucket_tok[static_cast<size_t>(pos)] < 0) continue;
                const float* xr = x_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
                float*       hr = h_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
                for (int f = 0; f < FF; ++f) {
                    const float gv = dot_gate(e, f, xr);
                    const float uv = dot_up(e, f, xr);
                    hr[f] = moe_act_apply(gv, uv, act);
                }
            }
        }

        std::vector<float> y_bucket(static_cast<size_t>(m_padded) * static_cast<size_t>(D), 0.0f);
        for (int ti = 0; ti < num_tiles; ++ti) {
            const int e        = tile_expert[static_cast<size_t>(ti)];
            const int row_base = ti * block_m;
            for (int r = 0; r < block_m; ++r) {
                const int pos = row_base + r;
                if (bucket_tok[static_cast<size_t>(pos)] < 0) continue;
                const float* hr = h_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
                float*       yr = y_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) {
                    yr[d] = dot_down(e, d, hr);
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            float* yr = out.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
            for (int k = 0; k < K; ++k) {
                const float w   = probs.data[static_cast<size_t>(t) * static_cast<size_t>(probs.cols) + static_cast<size_t>(k)];
                const int   pos = inv_pos[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                const float* yb = y_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) yr[d] += w * yb[d];
            }
        }
        c.slots[node.out] = std::move(out);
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
