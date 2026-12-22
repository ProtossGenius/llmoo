#include "llmoo/backend/backend.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <unordered_map>

namespace llmoo {

namespace {

int get_kv_int(const gguf_context* ctx, const std::string& key, int def_val) {
    int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) return def_val;
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(ctx, idx));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, idx);
        case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(ctx, idx));
        case GGUF_TYPE_INT64:  return static_cast<int>(gguf_get_val_i64(ctx, idx));
        case GGUF_TYPE_ARRAY: {
            if (gguf_get_arr_n(ctx, idx) == 0) return def_val;
            const void* data = gguf_get_arr_data(ctx, idx);
            switch (gguf_get_arr_type(ctx, idx)) {
                case GGUF_TYPE_UINT32: return static_cast<int>(static_cast<const uint32_t*>(data)[0]);
                case GGUF_TYPE_INT32:  return static_cast<const int32_t*>(data)[0];
                case GGUF_TYPE_UINT64: return static_cast<int>(static_cast<const uint64_t*>(data)[0]);
                case GGUF_TYPE_INT64:  return static_cast<int>(static_cast<const int64_t*>(data)[0]);
                default:               return def_val;
            }
        }
        default:               return def_val;
    }
}

float get_kv_float(const gguf_context* ctx, const std::string& key, float def_val) {
    int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) return def_val;
    return gguf_get_val_f32(ctx, idx);
}

std::string get_kv_str(const gguf_context* ctx, const std::string& key, const std::string& def_val) {
    int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) return def_val;
    return gguf_get_val_str(ctx, idx);
}

int pad_up(int value, int align) {
    return ((value + align - 1) / align) * align;
}

void init_tensor_host_data(std::vector<float>& buf,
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
            const float stddev = std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, fan_in)));
            std::normal_distribution<float> dist(0.0f, stddev);
            for (float& v : buf) v = dist(rng);
            break;
        }
        case InitType::XavierUniform: {
            const float limit = std::sqrt(6.0f / static_cast<float>(std::max<int64_t>(1, fan_in + fan_out)));
            std::uniform_real_distribution<float> dist(-limit, limit);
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

ggml_opt_optimizer_params get_llmoo_opt_params(void* userdata) {
    return *static_cast<const ggml_opt_optimizer_params*>(userdata);
}

} // namespace

class GgmlBackend final : public Backend {
public:
    GgmlBackend() {
        backend_ = ggml_backend_init_best();
        // 为训练调度器准备 CPU 回退后端（支持 Metal 未覆盖的反向/Loss 算子）
        if (backend_ && std::strcmp(ggml_backend_name(backend_), "CPU") != 0) {
            cpu_backend_ = ggml_backend_cpu_init();
        }
    }

    ~GgmlBackend() override {
        release();
        if (cpu_backend_) ggml_backend_free(cpu_backend_);
        if (backend_)     ggml_backend_free(backend_);
    }

    const char* name() const override {
        return backend_ ? ggml_backend_name(backend_) : "GGML_NONE";
    }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name        = std::string("GGML(") + name() + ")";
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
        caps.preferred_kv_dtype = DType::F16;
        return caps;
    }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name = name();
#ifdef __APPLE__
        hw.peak_bw_gbps = 546.0; hw.sustained_bw_gbps = 490.0; hw.peak_compute_tflops = 56.0;
        if (FILE* p = popen("sysctl -n machdep.cpu.brand_string 2>/dev/null", "r")) {
            char buf[128] = {};
            if (std::fgets(buf, sizeof(buf), p)) {
                std::string s(buf);
                if (s.find("M5 Max") != std::string::npos) {
                    hw.peak_bw_gbps = 614.4; hw.sustained_bw_gbps = 553.6; hw.peak_compute_tflops = 128.0; hw.compute_units = 40;
                } else if (s.find("M5 Pro") != std::string::npos) {
                    hw.peak_bw_gbps = 307.2; hw.sustained_bw_gbps = 275.0; hw.peak_compute_tflops = 64.0; hw.compute_units = 20;
                } else if (s.find("M4 Max") != std::string::npos) {
                    hw.peak_bw_gbps = 546.0; hw.sustained_bw_gbps = 490.0; hw.peak_compute_tflops = 56.0; hw.compute_units = 40;
                }
            }
            pclose(p);
        }
#else
        hw.peak_bw_gbps = 100.0; hw.sustained_bw_gbps = 80.0; hw.peak_compute_tflops = 2.0;
#endif
        return hw;
    }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        release();

        ggml_context* meta_ctx = nullptr;
        gguf_init_params gparams = {
            /* .no_alloc = */ true,
            /* .ctx      = */ &meta_ctx,
        };
        gguf_context* gctx = gguf_init_from_file(gguf_path, gparams);
        if (!gctx || !meta_ctx) {
            std::fprintf(stderr, "[llmoo/ggml] Failed to open GGUF: %s\n", gguf_path);
            return false;
        }

        // 1. 动态解析全部 GGUF 超参数到 ModelConfig
        cfg_ = ModelConfig{};
        const int64_t n_kv = gguf_get_n_kv(gctx);
        for (int64_t i = 0; i < n_kv; ++i) {
            const char* kptr = gguf_get_key(gctx, i);
            if (!kptr) continue;
            const std::string k(kptr);
            if (k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.merges" ||
                k == "tokenizer.ggml.scores" || k == "tokenizer.ggml.token_type") {
                continue;
            }
            switch (gguf_get_kv_type(gctx, i)) {
                case GGUF_TYPE_UINT8:   cfg_.set(k, static_cast<int>(gguf_get_val_u8(gctx, i))); break;
                case GGUF_TYPE_INT8:    cfg_.set(k, static_cast<int>(gguf_get_val_i8(gctx, i))); break;
                case GGUF_TYPE_UINT16:  cfg_.set(k, static_cast<int>(gguf_get_val_u16(gctx, i))); break;
                case GGUF_TYPE_INT16:   cfg_.set(k, static_cast<int>(gguf_get_val_i16(gctx, i))); break;
                case GGUF_TYPE_UINT32:  cfg_.set(k, static_cast<int64_t>(gguf_get_val_u32(gctx, i))); break;
                case GGUF_TYPE_INT32:   cfg_.set(k, static_cast<int64_t>(gguf_get_val_i32(gctx, i))); break;
                case GGUF_TYPE_UINT64:  cfg_.set(k, static_cast<int64_t>(gguf_get_val_u64(gctx, i))); break;
                case GGUF_TYPE_INT64:   cfg_.set(k, gguf_get_val_i64(gctx, i)); break;
                case GGUF_TYPE_FLOAT32: cfg_.set(k, gguf_get_val_f32(gctx, i)); break;
                case GGUF_TYPE_FLOAT64: cfg_.set(k, gguf_get_val_f64(gctx, i)); break;
                case GGUF_TYPE_BOOL:    cfg_.set(k, gguf_get_val_bool(gctx, i)); break;
                case GGUF_TYPE_STRING:  cfg_.set(k, std::string(gguf_get_val_str(gctx, i))); break;
                case GGUF_TYPE_ARRAY: {
                    const size_t n = gguf_get_arr_n(gctx, i);
                    const auto at  = gguf_get_arr_type(gctx, i);
                    if (n > 0 && n <= 4096 &&
                        (at == GGUF_TYPE_UINT32 || at == GGUF_TYPE_INT32 ||
                         at == GGUF_TYPE_UINT64 || at == GGUF_TYPE_INT64)) {
                        const void* data = gguf_get_arr_data(gctx, i);
                        if (at == GGUF_TYPE_UINT32) {
                            cfg_.set(k, static_cast<int64_t>(static_cast<const uint32_t*>(data)[0]));
                        } else if (at == GGUF_TYPE_INT32) {
                            cfg_.set(k, static_cast<int64_t>(static_cast<const int32_t*>(data)[0]));
                        } else if (at == GGUF_TYPE_UINT64) {
                            cfg_.set(k, static_cast<int64_t>(static_cast<const uint64_t*>(data)[0]));
                        } else if (at == GGUF_TYPE_INT64) {
                            cfg_.set(k, static_cast<const int64_t*>(data)[0]);
                        }
                    }
                    break;
                }
                default: break;
            }
        }
        // 向上对齐到 32，便于 Flash Attention 与缓存行对齐
        normalize_gguf_config(cfg_, pad_up(std::max(32, max_ctx), 32));

        // 2. 解析词表与 BPE merges
        out_vocab = VocabData{};
        int64_t tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (tok_key >= 0) {
            size_t n_tok = gguf_get_arr_n(gctx, tok_key);
            cfg_.set("n_vocab", static_cast<int>(n_tok));
            out_vocab.tokens.resize(n_tok);
            for (size_t i = 0; i < n_tok; ++i) {
                out_vocab.tokens[i] = gguf_get_arr_str(gctx, tok_key, i);
            }
        }
        int64_t merge_key = gguf_find_key(gctx, "tokenizer.ggml.merges");
        if (merge_key >= 0) {
            size_t n_merges = gguf_get_arr_n(gctx, merge_key);
            out_vocab.merges.resize(n_merges);
            for (size_t i = 0; i < n_merges; ++i) {
                out_vocab.merges[i] = gguf_get_arr_str(gctx, merge_key, i);
            }
        }
        out_vocab.bos_id = cfg_.get_int("bos_id", 151643);
        out_vocab.eos_id = cfg_.get_int("eos_id", 151645);
        out_cfg          = cfg_;

        // 3. 在最优后端上分配权重显存并从文件加载
        weight_ctx_ = meta_ctx;
        weight_buf_ = ggml_backend_alloc_ctx_tensors(weight_ctx_, backend_);
        if (!weight_buf_) {
            std::fprintf(stderr, "[llmoo/ggml] Failed to allocate weight buffer on %s\n", name());
            gguf_free(gctx);
            return false;
        }
        ggml_backend_buffer_set_usage(weight_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        FILE* fp = std::fopen(gguf_path, "rb");
        if (!fp) {
            gguf_free(gctx);
            return false;
        }
        const size_t  data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors   = gguf_get_n_tensors(gctx);
        std::vector<uint8_t> staging;
        out_weight_shapes.clear();
        weight_order_.clear();
        weight_order_.reserve(static_cast<size_t>(n_tensors));

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char*  tname  = gguf_get_tensor_name(gctx, i);
            ggml_tensor* t      = ggml_get_tensor(weight_ctx_, tname);
            const size_t nbytes = ggml_nbytes(t);
            const size_t off    = data_offset + gguf_get_tensor_offset(gctx, i);

            staging.resize(nbytes);
            std::fseek(fp, static_cast<long>(off), SEEK_SET);
            if (std::fread(staging.data(), 1, nbytes, fp) != nbytes) {
                std::fprintf(stderr, "[llmoo/ggml] Short read for tensor %s\n", tname);
                std::fclose(fp);
                gguf_free(gctx);
                return false;
            }
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
            weights_[tname] = t;
            weight_order_.emplace_back(tname);

            TensorShape shape;
            const int nd = ggml_n_dims(t);
            for (int d = 0; d < nd; ++d) shape.dims.push_back(t->ne[d]);
            switch (t->type) {
                case GGML_TYPE_F32:    shape.dtype = DType::F32;    break;
                case GGML_TYPE_F16:    shape.dtype = DType::F16;    break;
                case GGML_TYPE_BF16:   shape.dtype = DType::BF16;   break;
                case GGML_TYPE_Q8_0:   shape.dtype = DType::Q8_0;   break;
                case GGML_TYPE_Q4_0:   shape.dtype = DType::Q4_0;   break;
                case GGML_TYPE_Q4_1:   shape.dtype = DType::Q4_1;   break;
                case GGML_TYPE_Q5_0:   shape.dtype = DType::Q5_0;   break;
                case GGML_TYPE_Q4_K:   shape.dtype = DType::Q4_K;   break;
                case GGML_TYPE_Q6_K:   shape.dtype = DType::Q6_K;   break;
                case GGML_TYPE_IQ4_XS: shape.dtype = DType::IQ4_XS; break;
                default:               shape.dtype = DType::UNKNOWN; break;
            }
            shape.storage_bytes = nbytes;
            out_weight_shapes[tname] = std::move(shape);
        }
        std::fclose(fp);
        gguf_free(gctx);

        return true;
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        release();
        cfg_ = cfg;
        if (params.empty()) {
            std::fprintf(stderr, "[llmoo/ggml] init_empty requires non-empty params\n");
            return false;
        }

        ggml_init_params wparams = {
            /* .mem_size   = */ ggml_tensor_overhead() * (params.size() + 8),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        weight_ctx_ = ggml_init(wparams);
        if (!weight_ctx_) return false;

        out_weight_shapes.clear();
        weight_order_.clear();
        weight_order_.reserve(params.size());

        for (const auto& p : params) {
            ggml_type gtype = (p.dtype == DType::F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
            ggml_tensor* t  = nullptr;
            if (p.shape.size() == 1) {
                t = ggml_new_tensor_1d(weight_ctx_, gtype, p.shape[0]);
            } else if (p.shape.size() == 2) {
                t = ggml_new_tensor_2d(weight_ctx_, gtype, p.shape[0], p.shape[1]);
            } else if (p.shape.size() == 3) {
                t = ggml_new_tensor_3d(weight_ctx_, gtype, p.shape[0], p.shape[1], p.shape[2]);
            } else if (p.shape.size() == 4) {
                t = ggml_new_tensor_4d(weight_ctx_, gtype, p.shape[0], p.shape[1], p.shape[2], p.shape[3]);
            } else {
                std::fprintf(stderr, "[llmoo/ggml] Unsupported param rank for %s\n", p.name.c_str());
                return false;
            }
            ggml_set_name(t, p.name.c_str());
            if (p.trainable) {
                ggml_set_param(t);
            }
            weights_[p.name] = t;
            weight_order_.push_back(p.name);
            out_weight_shapes[p.name] = TensorShape{p.shape};
        }

        weight_buf_ = ggml_backend_alloc_ctx_tensors(weight_ctx_, backend_);
        if (!weight_buf_) {
            std::fprintf(stderr, "[llmoo/ggml] Failed to allocate empty model weights\n");
            return false;
        }

        std::mt19937_64 rng(seed);
        std::vector<float> host_f32;
        std::vector<ggml_fp16_t> host_f16;

        for (const auto& p : params) {
            ggml_tensor* t = weights_.at(p.name);
            const size_t n = static_cast<size_t>(ggml_nelements(t));
            host_f32.resize(n);
            init_tensor_host_data(host_f32, p, rng);
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, host_f32.data(), 0, n * sizeof(float));
            } else if (t->type == GGML_TYPE_F16) {
                host_f16.resize(n);
                for (size_t i = 0; i < n; ++i) host_f16[i] = ggml_fp32_to_fp16(host_f32[i]);
                ggml_backend_tensor_set(t, host_f16.data(), 0, n * sizeof(ggml_fp16_t));
            }
        }
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        release_graphs();
        if (cache_buf_) { ggml_backend_buffer_free(cache_buf_); cache_buf_ = nullptr; }
        if (cache_ctx_) { ggml_free(cache_ctx_); cache_ctx_ = nullptr; }
        cache_banks_.clear();

        size_t total_tensors = 0;
        for (const auto& spec : compiled.caches) {
            total_tensors += static_cast<size_t>(spec.n_layers);
        }
        if (total_tensors == 0) return true;

        ggml_init_params cparams = {
            /* .mem_size   = */ ggml_tensor_overhead() * (total_tensors + 8),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        cache_ctx_ = ggml_init(cparams);
        if (!cache_ctx_) return false;

        for (const auto& spec : compiled.caches) {
            CacheBank bank;
            bank.spec  = spec;
            switch (spec.dtype) {
                case DType::F16:  bank.dtype = GGML_TYPE_F16;  break;
                case DType::BF16: bank.dtype = GGML_TYPE_BF16; break;
                case DType::I64:  bank.dtype = GGML_TYPE_I64;  break;
                default:          bank.dtype = GGML_TYPE_F32;  break;
            }
            bank.layers.resize(static_cast<size_t>(spec.n_layers));
            for (int l = 0; l < spec.n_layers; ++l) {
                bank.layers[static_cast<size_t>(l)] =
                    ggml_new_tensor_2d(cache_ctx_, bank.dtype, spec.feature_dim, spec.length);
            }
            cache_banks_[spec.name] = std::move(bank);
        }

        cache_buf_ = ggml_backend_alloc_ctx_tensors(cache_ctx_, backend_);
        if (cache_buf_) {
            ggml_backend_buffer_set_usage(cache_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        reset_caches();
        return cache_buf_ != nullptr;
    }

    void reset_caches() override {
        if (cache_buf_) ggml_backend_buffer_clear(cache_buf_, 0);
    }

    int resolve_input_dim(const CompiledIR& compiled) const {
        if (auto it = compiled.slot_feature_dims.find("inputs");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            return it->second;
        }
        return cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
    }

    int resolve_output_dim(const CompiledIR& compiled) const {
        if (auto it = compiled.slot_feature_dims.find("logits");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            return it->second;
        }
        return cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        CachedGraph* cg = run_llm_graph(compiled, tokens, n_past, /*with_argmax=*/false);
        if (!cg) return false;
        const int n_vocab = resolve_output_dim(compiled);
        out_logits.resize(static_cast<size_t>(n_vocab));
        ggml_backend_tensor_get(cg->out_logits, out_logits.data(), 0,
                                static_cast<size_t>(n_vocab) * sizeof(float));
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        CachedGraph* cg = run_llm_graph(compiled, tokens, n_past, /*with_argmax=*/true);
        if (!cg || !cg->out_argmax) return false;
        ggml_backend_tensor_get(cg->out_argmax, &out_next_token, 0, sizeof(int32_t));
        return true;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        const int in_dim  = resolve_input_dim(compiled);
        const int out_dim = resolve_output_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0 || out_dim <= 0) return false;
        const size_t expected = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim);
        if (inputs.size() < expected) return false;

        BatchGraph* bg = get_or_build_batch_graph(compiled, batch_size);
        if (!bg) return false;

        ggml_backend_tensor_set(bg->inp_features, inputs.data(), 0, expected * sizeof(float));
        ggml_backend_graph_compute(backend_, bg->gf);

        const size_t out_n = static_cast<size_t>(ggml_nelements(bg->out_logits));
        out_logits.resize(out_n);
        ggml_backend_tensor_get(bg->out_logits, out_logits.data(), 0, out_n * sizeof(float));
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        const int in_dim = resolve_input_dim(compiled);
        const int n_cls  = resolve_output_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0 || n_cls <= 0) return false;
        if (static_cast<int>(labels.size()) < batch_size) return false;

        // 标记可训练参数并应用正则权重冻结策略
        int trainable_count = 0;
        for (const auto& kv : weights_) {
            if (!kv.second || kv.second->type != GGML_TYPE_F32) continue;
            if (is_weight_frozen(kv.first, train_cfg.frozen_weights)) {
                kv.second->flags &= ~GGML_TENSOR_FLAG_PARAM;
            } else {
                ggml_set_param(kv.second);
                ++trainable_count;
            }
        }
        // 当全部权重均被冻结时，GGML 的 backward 会触发 any_params 断言，改为仅执行前向评估
        if (trainable_count == 0) {
            std::vector<float> logits;
            if (!forward_batch(compiled, inputs, batch_size, logits)) return false;
            double total_loss = 0.0;
            int    correct    = 0;
            for (int b = 0; b < batch_size; ++b) {
                const float* row = logits.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cls);
                float max_v = row[0];
                int   pred  = 0;
                for (int c = 1; c < n_cls; ++c) {
                    if (row[c] > max_v) { max_v = row[c]; pred = c; }
                }
                double sum_exp = 0.0;
                for (int c = 0; c < n_cls; ++c) {
                    sum_exp += std::exp(static_cast<double>(row[c] - max_v));
                }
                const int lbl = labels[static_cast<size_t>(b)];
                if (lbl >= 0 && lbl < n_cls) {
                    total_loss += -(static_cast<double>(row[lbl] - max_v) - std::log(sum_exp));
                    if (pred == lbl) ++correct;
                }
            }
            out_metrics.total    = batch_size;
            out_metrics.correct  = correct;
            out_metrics.loss     = total_loss / static_cast<double>(batch_size);
            out_metrics.accuracy = static_cast<double>(correct) / static_cast<double>(batch_size);
            return true;
        }

        if (!ensure_train_context(compiled, train_cfg)) {
            return false;
        }

        // 动态刷新当前优化器超参数（支持学习率衰减等）
        if (train_cfg.optimizer == OptimizerType::SGD) {
            train_opt_params_.sgd.alpha = train_cfg.lr;
            train_opt_params_.sgd.wd    = train_cfg.weight_decay;
        } else {
            train_opt_params_.adamw.alpha = train_cfg.lr;
            train_opt_params_.adamw.beta1 = train_cfg.beta1;
            train_opt_params_.adamw.beta2 = train_cfg.beta2;
            train_opt_params_.adamw.eps   = train_cfg.eps;
            train_opt_params_.adamw.wd    = train_cfg.weight_decay;
        }

        // 准备 one-hot 目标标签 [n_cls, batch_size]
        train_onehot_host_.assign(static_cast<size_t>(batch_size) * static_cast<size_t>(n_cls), 0.0f);
        for (int b = 0; b < batch_size; ++b) {
            const int cls = labels[static_cast<size_t>(b)];
            if (cls >= 0 && cls < n_cls) {
                train_onehot_host_[static_cast<size_t>(b) * static_cast<size_t>(n_cls) + static_cast<size_t>(cls)] = 1.0f;
            }
        }

        // 采用 ggml_opt 动态图模式（ggml_opt_prepare_alloc）：
        // 1) 参数梯度缓冲与 AdamW 一阶/二阶动量常驻 GPU（buf_static）
        // 2) loss_cross_entropy / count_equal 等 Metal 未实现的算子由 ggml_backend_sched 自动下沉 CPU，
        //    其余前向/反向 GEMM、ReLU、AdamW 更新全部运行在 GPU（MTL0）
        // 3) 复用预分配的 train_compute_mem_，避免每步频繁 malloc/free
        ggml_init_params cparams = {
            /* .mem_size   = */ train_compute_mem_.size(),
            /* .mem_buffer = */ train_compute_mem_.data(),
            /* .no_alloc   = */ true,
        };
        ggml_context* ctx_compute = ggml_init(cparams);
        if (!ctx_compute) return false;

        ggml_cgraph* gf = ggml_new_graph_custom(ctx_compute, train_max_nodes_, /*grads=*/true);
        ggml_tensor* inp_t = ggml_new_tensor_2d(ctx_compute, GGML_TYPE_F32, in_dim, batch_size);
        ggml_set_input(inp_t);

        ExecCtx ectx{ctx_compute, gf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     batch_size, 0, 1, {}, {}};
        ectx.slots["inputs"] = inp_t;
        for (const auto& node : compiled.ir.ops) {
            dispatch_op(*this, node, ectx);
        }
        ggml_tensor* out_t = ectx.slots.at("logits");
        ggml_set_output(out_t);
        ggml_build_forward_expand(gf, out_t);

        ggml_opt_prepare_alloc(train_opt_ctx_, ctx_compute, gf, inp_t, out_t);
        ggml_opt_alloc(train_opt_ctx_, /*backward=*/true);
        // 动态图模式会创建梯度累加槽，每步更新前清零参数梯度累加器（不触碰 AdamW 动量与迭代步数）
        ggml_opt_reset(train_opt_ctx_, /*optimizer=*/false);

        ggml_backend_tensor_set(ggml_opt_inputs(train_opt_ctx_), inputs.data(), 0,
                                static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float));
        ggml_backend_tensor_set(ggml_opt_labels(train_opt_ctx_), train_onehot_host_.data(), 0,
                                train_onehot_host_.size() * sizeof(float));

        ggml_opt_result_reset(train_opt_res_);
        ggml_opt_eval(train_opt_ctx_, train_opt_res_);
        ggml_free(ctx_compute);

        double loss = 0.0, acc = 0.0;
        int64_t ndata = 0;
        ggml_opt_result_ndata(train_opt_res_, &ndata);
        ggml_opt_result_loss(train_opt_res_, &loss, nullptr);
        ggml_opt_result_accuracy(train_opt_res_, &acc, nullptr);

        out_metrics.total    = static_cast<int>(ndata);
        out_metrics.loss     = loss;
        out_metrics.accuracy = acc;
        out_metrics.correct  = static_cast<int>(std::lround(acc * static_cast<double>(ndata)));
        return true;
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        if (!weight_ctx_ || weight_order_.empty()) return false;

        gguf_context* gctx = gguf_init_empty();
        if (!gctx) return false;

        const std::string arch = cfg.arch.empty() ? "mlp" : cfg.arch;
        const std::string arch_prefix = arch + ".";
        gguf_set_val_str(gctx, "general.architecture", arch.c_str());
        const std::string cfg_json = cfg.to_json();
        gguf_set_val_str(gctx, "llmoo.config_json", cfg_json.c_str());
        if (cfg.raw().is_object()) {
            for (auto it = cfg.raw().begin(); it != cfg.raw().end(); ++it) {
                const std::string& k = it.key();
                if (k == "arch" || k == "general.architecture" || k == "llmoo.config_json") continue;
                const std::string full_k = (k.find('.') != std::string::npos) ? k : (arch_prefix + k);
                const auto& v = it.value();
                if (v.is_boolean()) {
                    gguf_set_val_bool(gctx, full_k.c_str(), v.get<bool>());
                } else if (v.is_number_integer()) {
                    gguf_set_val_i64(gctx, full_k.c_str(), v.get<int64_t>());
                } else if (v.is_number_float()) {
                    gguf_set_val_f32(gctx, full_k.c_str(), v.get<float>());
                } else if (v.is_string()) {
                    gguf_set_val_str(gctx, full_k.c_str(), v.get<std::string>().c_str());
                }
            }
        }

        // 将所有权重拷贝回 CPU host context 以便 gguf_write_to_file 落盘
        size_t total_data_bytes = 0;
        for (const auto& tname : weight_order_) {
            total_data_bytes += ggml_nbytes(weights_.at(tname)) + 64;
        }
        ggml_init_params hparams = {
            /* .mem_size   = */ ggml_tensor_overhead() * (weight_order_.size() + 4) + total_data_bytes,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ false,
        };
        ggml_context* host_ctx = ggml_init(hparams);
        if (!host_ctx) {
            gguf_free(gctx);
            return false;
        }

        for (const auto& tname : weight_order_) {
            ggml_tensor* src = weights_.at(tname);
            const int nd     = ggml_n_dims(src);
            ggml_tensor* dst = ggml_new_tensor(host_ctx, src->type, nd, src->ne);
            ggml_set_name(dst, tname.c_str());
            ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
            gguf_add_tensor(gctx, dst);
        }

        const bool ok = gguf_write_to_file(gctx, gguf_path, /*only_meta=*/false);
        ggml_free(host_ctx);
        gguf_free(gctx);
        return ok;
    }

    // ========================================================================
    // 算子分发实现（编译期由 LLMOO_OP_LIST 强制检查完备性）
    // ========================================================================
    struct ExecCtx {
        ggml_context*                                 ctx;
        ggml_cgraph*                                  gf;
        ggml_tensor*                                  inp_pos;
        ggml_tensor*                                  inp_kv_idxs;
        ggml_tensor*                                  inp_ring_idxs;
        ggml_tensor*                                  inp_zero_idx;
        ggml_tensor*                                  kq_mask;
        ggml_tensor*                                  kq_mask_ring;
        int                                           n_tokens;
        int                                           n_kv_view;
        int                                           head_dim;
        std::unordered_map<std::string, ggml_tensor*> slots;
        std::unordered_map<std::string, ggml_tensor*> cache_tensors;
    };

    ggml_tensor* get_weight(const std::string& wname) const {
        auto it = weights_.find(wname);
        if (it != weights_.end()) return it->second;
        if (wname == "output.weight") {
            auto emb = weights_.find("token_embd.weight");
            if (emb != weights_.end()) return emb->second;
        }
        return nullptr;
    }

    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_get_rows(c.ctx, get_weight(node.weight), c.slots[node.in0]);
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in  = c.slots[node.in0];
        const float  eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_.get_float("rms_eps", 1e-6f);
        ggml_tensor* w   = node.weight.empty() ? nullptr : get_weight(node.weight);
        auto apply_w = [&](ggml_tensor* t) -> ggml_tensor* {
            if (!w) return t;
            ggml_tensor* tw = ggml_mul(c.ctx, t, w);
            return node.attr.add_one_weight ? ggml_add(c.ctx, t, tw) : tw;
        };
        const int64_t norm_dim = w ? w->ne[0]
                                   : ((node.attr.head_dim > 0) ? node.attr.head_dim : in->ne[0]);
        if (norm_dim > 0 && in->ne[0] > norm_dim && (in->ne[0] % norm_dim) == 0) {
            const int64_t n_groups = in->ne[0] / norm_dim;
            ggml_tensor* v3 = ggml_reshape_3d(c.ctx, in, norm_dim, n_groups, in->ne[1]);
            ggml_tensor* t  = apply_w(ggml_rms_norm(c.ctx, v3, eps));
            c.slots[node.out] = ggml_reshape_2d(c.ctx, t, in->ne[0], in->ne[1]);
        } else {
            ggml_tensor* t = apply_w(ggml_rms_norm(c.ctx, in, eps));
            c.slots[node.out] = t;
        }
    }

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in = c.slots[node.in0];
        ggml_tensor* t  = ggml_mul_mat(c.ctx, get_weight(node.weight), in);
        if (!node.bias.empty()) {
            if (ggml_tensor* b = get_weight(node.bias)) {
                t = ggml_add(c.ctx, t, b);
            }
        }
        c.slots[node.out] = t;
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in        = c.slots[node.in0];
        const int    hd        = (node.attr.head_dim > 0) ? node.attr.head_dim : c.head_dim;
        const int    n_h       = (node.attr.n_head > 0) ? node.attr.n_head : (static_cast<int>(in->ne[0]) / hd);
        const int    rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const float  rope_base = (node.attr.rope_base > 0.0f) ? node.attr.rope_base : cfg_.get_float("rope_base", 10000.0f);
        ggml_tensor* freqs     = node.weight.empty() ? nullptr : get_weight(node.weight);
        ggml_tensor* v3        = ggml_reshape_3d(c.ctx, in, hd, n_h, c.n_tokens);
        const int    rope_mode = node.attr.rope_interleaved ? GGML_ROPE_TYPE_NORMAL : GGML_ROPE_TYPE_NEOX;
        c.slots[node.out] = ggml_rope_ext(
            c.ctx, v3, c.inp_pos, freqs,
            rope_dims, rope_mode, 0,
            rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        auto& bank        = cache_banks_.at(node.weight);
        const int l       = bank.spec.per_layer ? node.layer_idx : 0;
        ggml_tensor* dst  = bank.layers[static_cast<size_t>(l)];
        ggml_tensor* src  = c.slots[node.in0];
        ggml_tensor* flat = (src->ne[0] == bank.spec.feature_dim && ggml_n_dims(src) <= 2)
                                ? src
                                : ggml_view_2d(c.ctx, src, bank.spec.feature_dim, c.n_tokens,
                                               src->nb[2], 0);
        ggml_build_forward_expand(c.gf, ggml_set_rows(c.ctx, dst, flat, c.inp_kv_idxs));

        const int view_len = std::min(c.n_kv_view, bank.spec.length);
        c.slots[node.out] = ggml_view_2d(c.ctx, dst, bank.spec.feature_dim, view_len, dst->nb[1], 0);
        c.cache_tensors[node.out] = dst;
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        auto& bank        = cache_banks_.at(node.weight);
        const int l       = bank.spec.per_layer ? node.layer_idx : 0;
        ggml_tensor* dst  = bank.layers[static_cast<size_t>(l)];
        ggml_tensor* src  = c.slots[node.in0];
        ggml_tensor* flat = (src->ne[0] == bank.spec.feature_dim && ggml_n_dims(src) <= 2)
                                ? src
                                : ggml_reshape_2d(c.ctx, src, bank.spec.feature_dim, c.n_tokens);
        ggml_build_forward_expand(c.gf, ggml_set_rows(c.ctx, dst, flat, c.inp_ring_idxs));

        c.slots[node.out] = dst;
        c.cache_tensors[node.out] = dst;
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        auto& bank        = cache_banks_.at(node.weight);
        const int l       = bank.spec.per_layer ? node.layer_idx : 0;
        ggml_tensor* dst  = bank.layers[static_cast<size_t>(l)];
        ggml_tensor* src  = c.slots[node.in0];
        ggml_tensor* flat = ggml_reshape_2d(c.ctx, src, bank.spec.feature_dim, c.n_tokens);
        ggml_build_forward_expand(c.gf, ggml_set_rows(c.ctx, dst, flat, c.inp_zero_idx));

        c.slots[node.out] = dst;
        c.cache_tensors[node.out] = dst;
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        ggml_tensor* q_cur = c.slots[node.in0]; // [head_dim, n_head, n_tokens]
        ggml_tensor* k_2d  = c.slots[node.in1]; // [kv_dim, n_kv_len]
        ggml_tensor* v_2d  = c.slots[node.in2]; // [kv_dim, n_kv_len]

        const int   hd    = (node.attr.head_dim > 0) ? node.attr.head_dim : c.head_dim;
        const int   n_h   = (node.attr.n_head > 0) ? node.attr.n_head : cfg_.get_int("n_head", 0);
        const int   n_kv  = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : cfg_.get_int("n_head_kv", 0);
        const float scale = (node.attr.scale > 0.0f)
                                ? node.attr.scale
                                : (1.0f / std::sqrt(static_cast<float>(hd)));

        if (ggml_n_dims(q_cur) <= 2) {
            q_cur = ggml_reshape_3d(c.ctx, q_cur, hd, n_h, c.n_tokens);
        }

        const int64_t n_kv_len      = k_2d->ne[1];
        const size_t  k_head_stride = ggml_row_size(k_2d->type, hd);
        const size_t  v_head_stride = ggml_row_size(v_2d->type, hd);

        ggml_tensor* k_all = ggml_view_3d(c.ctx, k_2d, hd, n_kv, n_kv_len,
                                          k_head_stride, k_2d->nb[1], 0);
        k_all = ggml_permute(c.ctx, k_all, 0, 2, 1, 3); // [head_dim, n_kv_len, n_head_kv]

        ggml_tensor* v_all = ggml_view_3d(c.ctx, v_2d, hd, n_kv, n_kv_len,
                                          v_head_stride, v_2d->nb[1], 0);
        v_all = ggml_permute(c.ctx, v_all, 0, 2, 1, 3); // [head_dim, n_kv_len, n_head_kv]

        ggml_tensor* mask = (node.attr.ring_len > 0 && c.kq_mask_ring) ? c.kq_mask_ring : c.kq_mask;

        ggml_tensor* q_perm = ggml_permute(c.ctx, q_cur, 0, 2, 1, 3); // [head_dim, n_tokens, n_head]
        ggml_tensor* kqv = ggml_flash_attn_ext(
            c.ctx, q_perm, k_all, v_all, mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(kqv, GGML_PREC_F32);

        if (ggml_backend_supports_op(backend_, kqv)) {
            // ggml_flash_attn_ext 输出形状已为 [head_dim, n_head, n_tokens]
            c.slots[node.out] = ggml_reshape_2d(c.ctx, kqv, static_cast<int64_t>(n_h) * hd, c.n_tokens);
        } else {
            // 当前加速后端不支持该规格的 FLASH_ATTN_EXT（如部分架构下的超大 head_dim），
            // 通用降级为纯 GPU 标准 Attention（Q@K^T -> soft_max_ext -> P@V），避免调度器回落 CPU 引发拷贝开销。
            ggml_tensor* kq = ggml_mul_mat(c.ctx, k_all, q_perm);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(c.ctx, kq, mask, scale, 0.0f);

            ggml_tensor* v_t = ggml_cont(c.ctx, ggml_permute(c.ctx, v_all, 1, 0, 2, 3));
            ggml_tensor* out = ggml_mul_mat(c.ctx, v_t, kq);
            out = ggml_cont(c.ctx, ggml_permute(c.ctx, out, 0, 2, 1, 3));
            c.slots[node.out] = ggml_reshape_2d(c.ctx, out, static_cast<int64_t>(n_h) * hd, c.n_tokens);
        }
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        // 与 llama.cpp 完全一致的融合 SwiGLU（修复数值漂移并消除中间激活写回）
        c.slots[node.out] = ggml_swiglu_split(c.ctx, c.slots[node.in0], c.slots[node.in1]);
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_mul(c.ctx, ggml_gelu(c.ctx, c.slots[node.in0]), c.slots[node.in1]);
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        ggml_tensor* cur = ggml_norm(c.ctx, c.slots[node.in0], 1e-6f);
        if (auto it = weights_.find(node.weight); it != weights_.end()) cur = ggml_mul(c.ctx, cur, it->second);
        if (!node.bias.empty()) {
            if (auto it = weights_.find(node.bias); it != weights_.end()) cur = ggml_add(c.ctx, cur, it->second);
        }
        c.slots[node.out] = cur;
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in = c.slots[node.in0];
        const int64_t d = in->ne[0] / 3;
        const int64_t L = in->ne[1];
        const size_t  e = ggml_element_size(in);
        c.slots[node.out] = ggml_cont(c.ctx, ggml_view_2d(c.ctx, in, d, L, in->nb[1], 0));
        if (node.extra_outs.size() >= 2) {
            c.slots[node.extra_outs[0]] = ggml_cont(c.ctx, ggml_view_2d(c.ctx, in, d, L, in->nb[1], static_cast<size_t>(d) * e));
            c.slots[node.extra_outs[1]] = ggml_cont(c.ctx, ggml_view_2d(c.ctx, in, d, L, in->nb[1], static_cast<size_t>(2 * d) * e));
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in = ggml_cont(c.ctx, c.slots[node.in0]);
        const int64_t d = in->ne[0];
        const int64_t L = in->ne[1];
        c.slots[node.out] = ggml_reshape_2d(c.ctx, in, d * 4, std::max<int64_t>(1, L / 4));
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        ggml_tensor* q_in = c.slots[node.in0];
        ggml_tensor* k_in = c.slots[node.in1];
        ggml_tensor* v_in = c.slots[node.in2];
        const int   nh    = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int   hd    = (node.attr.head_dim > 0) ? node.attr.head_dim : (static_cast<int>(q_in->ne[0]) / nh);
        const float scale = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int64_t L   = q_in->ne[1];

        auto to_h = [&](ggml_tensor* t) {
            if (ggml_n_dims(t) <= 2) t = ggml_reshape_3d(c.ctx, ggml_cont(c.ctx, t), hd, nh, L);
            return ggml_permute(c.ctx, t, 0, 2, 1, 3); // [hd, L, nh]
        };
        ggml_tensor* qp  = to_h(q_in);
        ggml_tensor* kp  = to_h(k_in);
        ggml_tensor* vp  = to_h(v_in);
        ggml_tensor* kq  = ggml_mul_mat(c.ctx, kp, qp);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(c.ctx, kq, nullptr, scale, 0.0f);
        ggml_tensor* vt  = ggml_cont(c.ctx, ggml_permute(c.ctx, vp, 1, 0, 2, 3));
        ggml_tensor* out = ggml_mul_mat(c.ctx, vt, kq);
        out = ggml_cont(c.ctx, ggml_permute(c.ctx, out, 0, 2, 1, 3));
        c.slots[node.out] = ggml_reshape_2d(c.ctx, out, static_cast<int64_t>(nh) * hd, L);
    }
    void op_LOGIT_SOFTCAP(const OpNode& node, ExecCtx& c) {
        ggml_tensor* x = c.slots[node.in0];
        if (node.attr.softcap > 0.0f) {
            x = ggml_scale(c.ctx, x, 1.0f / node.attr.softcap);
            x = ggml_tanh(c.ctx, x);
            x = ggml_scale(c.ctx, x, node.attr.softcap);
        }
        c.slots[node.out] = x;
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_mul(c.ctx, c.slots[node.in0], c.slots[node.in1]);
    }

    void op_EW_ADD(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_add(c.ctx, c.slots[node.in0], c.slots[node.in1]);
    }

    void op_SCALE(const OpNode& node, ExecCtx& c) {
        ggml_tensor* x = c.slots[node.in0];
        if (!node.weight.empty()) {
            if (ggml_tensor* w = get_weight(node.weight)) {
                x = ggml_mul(c.ctx, x, w);
            }
        } else if (node.attr.scale != 1.0f) {
            x = ggml_scale(c.ctx, x, node.attr.scale);
        }
        c.slots[node.out] = x;
    }

    void op_SLICE(const OpNode& node, ExecCtx& c) {
        ggml_tensor* x = c.slots[node.in0];
        ggml_tensor* v = ggml_view_2d(c.ctx, x, node.attr.slice_len, x->ne[1], x->nb[1],
                                      static_cast<size_t>(node.attr.slice_offset) * x->nb[0]);
        c.slots[node.out] = ggml_cont(c.ctx, v);
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_relu(c.ctx, c.slots[node.in0]);
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_gelu(c.ctx, c.slots[node.in0]);
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_silu(c.ctx, c.slots[node.in0]);
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_sigmoid(c.ctx, c.slots[node.in0]);
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        ggml_tensor* x = c.slots.at(node.in0); // [Cin, L]
        ggml_tensor* w = weights_.at(node.weight); // [Cin, K, Cout] or [Cin, Cout]
        ggml_tensor* w3 = (w->ne[2] == 1 && w->ne[1] > 0 && ggml_n_dims(w) <= 2)
                              ? ggml_reshape_3d(c.ctx, w, w->ne[0], 1, w->ne[1])
                              : w;
        // Permute [Cin, K, Cout] -> [K, Cin, Cout] and cast to F16 for ggml_conv_1d
        ggml_tensor* w_kco = ggml_cast(c.ctx, ggml_cont(c.ctx, ggml_permute(c.ctx, w3, 1, 0, 2, 3)), GGML_TYPE_F16);
        ggml_tensor* x_lc  = ggml_cont(c.ctx, ggml_transpose(c.ctx, x)); // [L, Cin]
        ggml_tensor* y_oc  = ggml_conv_1d(c.ctx, w_kco, x_lc,
                                          std::max(1, node.attr.stride),
                                          std::max(0, node.attr.padding),
                                          std::max(1, node.attr.dilation)); // [L_out, Cout, 1]
        ggml_tensor* y = ggml_cont(c.ctx, ggml_transpose(c.ctx, ggml_reshape_2d(c.ctx, y_oc, y_oc->ne[0], y_oc->ne[1])));
        if (!node.bias.empty()) {
            if (auto it = weights_.find(node.bias); it != weights_.end()) {
                y = ggml_add(c.ctx, y, it->second);
            }
        }
        c.slots[node.out] = y;
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        ggml_tensor* q = c.slots.at(node.in0); // [nh*hd, Lq]
        ggml_tensor* k = c.slots.at(node.in1); // [nkv*hd, Lk]
        ggml_tensor* v = c.slots.at(node.in2); // [nkv*hd, Lk]
        const int nh  = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd  = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, static_cast<int>(q->ne[0]) / nh);
        const int nkv = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, static_cast<int>(k->ne[0]) / hd);
        const int64_t lq = q->ne[1];
        const int64_t lk = k->ne[1];
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));

        ggml_tensor* q3 = ggml_permute(c.ctx, ggml_reshape_3d(c.ctx, q, hd, nh, lq), 0, 2, 1, 3);    // [hd, Lq, nh]
        ggml_tensor* k3 = ggml_permute(c.ctx, ggml_reshape_3d(c.ctx, k, hd, nkv, lk), 0, 2, 1, 3);   // [hd, Lk, nkv]
        ggml_tensor* v3 = ggml_cont(c.ctx, ggml_permute(c.ctx, ggml_reshape_3d(c.ctx, v, hd, nkv, lk), 1, 2, 0, 3)); // [Lk, hd, nkv]

        ggml_tensor* scores = ggml_mul_mat(c.ctx, k3, q3); // [Lk, Lq, nh]
        ggml_tensor* probs  = ggml_soft_max_ext(c.ctx, scores, nullptr, sc, 0.0f);
        ggml_tensor* attn   = ggml_mul_mat(c.ctx, v3, probs); // [hd, Lq, nh]
        ggml_tensor* merged = ggml_cont(c.ctx, ggml_permute(c.ctx, attn, 0, 2, 1, 3)); // [hd, nh, Lq]
        c.slots[node.out] = ggml_reshape_2d(c.ctx, merged, hd * nh, lq);
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        ggml_tensor* x = c.slots.at(node.in0); // [D, L]
        ggml_tensor* xt = ggml_cont(c.ctx, ggml_transpose(c.ctx, x)); // [L, D]
        ggml_tensor* m  = ggml_mean(c.ctx, xt);                       // [1, D]
        c.slots[node.out] = ggml_cont(c.ctx, ggml_transpose(c.ctx, m)); // [D, 1]
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        c.slots[node.out] = ggml_l2_norm(c.ctx, c.slots.at(node.in0), eps);
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_cont(c.ctx, ggml_transpose(c.ctx, c.slots.at(node.in0)));
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_add(c.ctx, c.slots[node.in0], c.slots[node.in1]);
    }

    void op_HC_EXPAND(const OpNode& node, ExecCtx& c) {
        // 将 [D, L] 沿特征维重复 hc_count 次为 [D * hc_count, L]
        ggml_tensor* x = c.slots.at(node.in0);
        const int hc = std::max(1, cfg_.get_int("hc_count", 1));
        ggml_tensor* cur = x;
        for (int i = 1; i < hc; ++i) {
            cur = ggml_concat(c.ctx, cur, x, 0);
        }
        c.slots[node.out] = cur;
    }

    void op_HC_PRE_MIX(const OpNode& node, ExecCtx& c) {
        std::fprintf(stderr, "[llmoo/ggml] HC_PRE_MIX (%s) is currently implemented on the MLX backend\n",
                     node.weight.c_str());
        c.slots[node.out] = c.slots.at(node.in0);
        if (!node.out2.empty()) c.slots[node.out2] = c.slots.at(node.in0);
    }

    void op_HC_INJECT(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = c.slots.at(node.in0);
    }

    void op_PLE_LAYER(const OpNode& node, ExecCtx& c) {
        std::fprintf(stderr, "[llmoo/ggml] PLE_LAYER (%s) is currently implemented on the MLX backend\n",
                     node.weight.c_str());
        c.slots[node.out] = c.slots.at(node.in0);
    }

    void op_GATED_DELTANET(const OpNode& node, ExecCtx& c) {
        std::fprintf(stderr, "[llmoo/ggml] GATED_DELTANET (%s) is currently implemented on the MLX backend\n",
                     node.weight.c_str());
        c.slots[node.out] = c.slots.at(node.in0);
    }

    void op_QSA_ATTENTION(const OpNode& node, ExecCtx& c) {
        std::fprintf(stderr, "[llmoo/ggml] QSA_ATTENTION (%s) is currently implemented on the MLX backend\n",
                     node.weight.c_str());
        c.slots[node.out] = c.slots.at(node.in0);
    }

    void op_SPARSE_MOE(const OpNode& node, ExecCtx& c) {
        std::fprintf(stderr, "[llmoo/ggml] SPARSE_MOE (%s) is currently implemented on the MLX backend\n",
                     node.weight.c_str());
        c.slots[node.out] = c.slots.at(node.in0);
    }

    void op_CASCADE_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        std::fprintf(stderr, "[llmoo/ggml] CASCADE_GQA_ATTENTION is executed via MLX Hydragen kernel or Backend::execute_shared_prefix_batch\n");
        c.slots[node.out] = c.slots.at(node.in0);
    }

private:
    struct CacheBank {
        ResolvedCacheSpec         spec;
        ggml_type                 dtype = GGML_TYPE_F16;
        std::vector<ggml_tensor*> layers;
    };

    struct CachedGraph {
        ggml_context*            ctx           = nullptr;
        ggml_cgraph*             gf            = nullptr;
        ggml_backend_sched_t     sched         = nullptr;
        ggml_tensor*             inp_tokens    = nullptr;
        ggml_tensor*             inp_pos       = nullptr;
        ggml_tensor*             inp_kv_idxs   = nullptr;
        ggml_tensor*             inp_ring_idxs = nullptr;
        ggml_tensor*             inp_zero_idx  = nullptr;
        ggml_tensor*             kq_mask       = nullptr;
        ggml_tensor*             kq_mask_ring  = nullptr;
        ggml_tensor*             out_logits    = nullptr;
        ggml_tensor*             out_argmax    = nullptr;
        int                      ring_len      = 0;
        std::vector<int32_t>     pos_host;
        std::vector<int64_t>     kv_idxs_host;
        std::vector<int64_t>     ring_idxs_host;
        std::vector<ggml_fp16_t> mask_host;
        std::vector<ggml_fp16_t> ring_mask_host;

        ~CachedGraph() {
            if (sched) ggml_backend_sched_free(sched);
            if (ctx)   ggml_free(ctx);
        }
    };

    struct BatchGraph {
        ggml_context*  ctx          = nullptr;
        ggml_cgraph*   gf           = nullptr;
        ggml_gallocr_t allocr       = nullptr;
        ggml_tensor*   inp_features = nullptr;
        ggml_tensor*   out_logits   = nullptr;

        ~BatchGraph() {
            if (allocr) ggml_gallocr_free(allocr);
            if (ctx)    ggml_free(ctx);
        }
    };

    CachedGraph* run_llm_graph(const CompiledIR&           compiled,
                               const std::vector<int32_t>& tokens,
                               int                         n_past,
                               bool                        with_argmax) {
        const int n_tokens = static_cast<int>(tokens.size());
        if (n_tokens <= 0) return nullptr;

        int max_append_len = cfg_.get_int("n_ctx", 512);
        for (const auto& spec : compiled.caches) {
            if (spec.mode == CacheMode::Append) {
                max_append_len = std::min(max_append_len, spec.length);
            }
        }
        const int n_kv_used = n_past + n_tokens;
        if (n_kv_used > max_append_len) {
            std::fprintf(stderr, "[llmoo/ggml] Context overflow: n_past(%d)+n_tokens(%d) > cache_len(%d)\n",
                         n_past, n_tokens, max_append_len);
            return nullptr;
        }
        const int n_kv_view = std::min(max_append_len, std::max(256, pad_up(n_kv_used, 256)));

        CachedGraph* cg = get_or_build_llm_graph(compiled, n_tokens, n_kv_view, with_argmax);
        if (!cg) return nullptr;

        cg->pos_host.resize(static_cast<size_t>(n_tokens));
        cg->kv_idxs_host.resize(static_cast<size_t>(n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            cg->pos_host[static_cast<size_t>(i)]     = n_past + i;
            cg->kv_idxs_host[static_cast<size_t>(i)] = static_cast<int64_t>(n_past + i);
        }

        if (cg->inp_ring_idxs) {
            cg->ring_idxs_host.resize(static_cast<size_t>(n_tokens));
            const int ring_len = std::max(1, cg->ring_len);
            for (int i = 0; i < n_tokens; ++i) {
                cg->ring_idxs_host[static_cast<size_t>(i)] = static_cast<int64_t>((n_past + i) % ring_len);
            }
        }
        if (cg->inp_zero_idx && cg->inp_zero_idx->buffer) {
            int64_t z = 0;
            ggml_backend_tensor_set(cg->inp_zero_idx, &z, 0, sizeof(int64_t));
        }

        const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-INFINITY);
        cg->mask_host.resize(static_cast<size_t>(n_kv_view) * static_cast<size_t>(n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            const int allow_max = n_past + i;
            ggml_fp16_t* row = cg->mask_host.data() + static_cast<size_t>(i) * static_cast<size_t>(n_kv_view);
            for (int j = 0; j <= allow_max; ++j) row[j] = zero_f16;
            for (int j = allow_max + 1; j < n_kv_view; ++j) row[j] = ninf_f16;
        }

        if (cg->inp_tokens && cg->inp_tokens->buffer) {
            ggml_backend_tensor_set(cg->inp_tokens, tokens.data(), 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        }
        if (cg->inp_pos && cg->inp_pos->buffer) {
            ggml_backend_tensor_set(cg->inp_pos, cg->pos_host.data(), 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        }
        if (cg->inp_kv_idxs && cg->inp_kv_idxs->buffer) {
            ggml_backend_tensor_set(cg->inp_kv_idxs, cg->kv_idxs_host.data(), 0, static_cast<size_t>(n_tokens) * sizeof(int64_t));
        }
        if (cg->inp_ring_idxs && cg->inp_ring_idxs->buffer) {
            ggml_backend_tensor_set(cg->inp_ring_idxs, cg->ring_idxs_host.data(), 0, static_cast<size_t>(n_tokens) * sizeof(int64_t));
        }
        if (cg->kq_mask && cg->kq_mask->buffer) {
            ggml_backend_tensor_set(cg->kq_mask, cg->mask_host.data(), 0, cg->mask_host.size() * sizeof(ggml_fp16_t));
        }
        if (cg->kq_mask_ring && cg->kq_mask_ring->buffer) {
            const int R = std::max(1, cg->ring_len);
            cg->ring_mask_host.resize(static_cast<size_t>(R) * static_cast<size_t>(n_tokens));
            for (int i = 0; i < n_tokens; ++i) {
                const int pos_q = n_past + i;
                ggml_fp16_t* row = cg->ring_mask_host.data() + static_cast<size_t>(i) * static_cast<size_t>(R);
                for (int j = 0; j < R; ++j) {
                    if (j >= n_kv_used) {
                        row[j] = ninf_f16;
                    } else {
                        const int rem      = (n_kv_used - 1 - j) % R;
                        const int latest_p = (n_kv_used - 1) - rem;
                        const bool valid   = (latest_p <= pos_q) && ((pos_q - latest_p) < R);
                        row[j] = valid ? zero_f16 : ninf_f16;
                    }
                }
            }
            ggml_backend_tensor_set(cg->kq_mask_ring, cg->ring_mask_host.data(), 0,
                                    cg->ring_mask_host.size() * sizeof(ggml_fp16_t));
        }

        ggml_backend_sched_graph_compute(cg->sched, cg->gf);
        return cg;
    }

    CachedGraph* get_or_build_llm_graph(const CompiledIR& compiled, int n_tokens, int n_kv_view, bool with_argmax) {
        const uint64_t key = (static_cast<uint64_t>(n_tokens) << 33) |
                             (static_cast<uint64_t>(static_cast<uint32_t>(n_kv_view)) << 1) |
                             (with_argmax ? 1ULL : 0ULL);
        auto it = llm_graphs_.find(key);
        if (it != llm_graphs_.end()) return it->second.get();

        // 限制缓存图数量防止动态 prompt 长度导致内存增长
        if (llm_graphs_.size() >= 12) {
            for (auto vit = llm_graphs_.begin(); vit != llm_graphs_.end(); ) {
                // 始终保留 Decode 静态图（n_tokens == 1）
                if ((vit->first >> 33) != 1) {
                    vit = llm_graphs_.erase(vit);
                } else {
                    ++vit;
                }
            }
        }

        auto cg = std::make_unique<CachedGraph>();
        const int n_head   = cfg_.get_int("n_head", 0);
        const int head_dim = (n_head > 0) ? (cfg_.get_int("n_embd", 0) / n_head) : 64;
        const size_t max_nodes = compiled.ir.ops.size() * 16 + 512;

        ggml_init_params gparams = {
            /* .mem_size   = */ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        cg->ctx = ggml_init(gparams);
        cg->gf  = ggml_new_graph_custom(cg->ctx, max_nodes, false);
        // 使用 ggml_backend_sched：自动触发 ggml_backend_graph_optimize（Metal 算子重排、并发发射与融合依赖分配）
        std::vector<ggml_backend_t> sched_backends;
        sched_backends.push_back(backend_);
        if (cpu_backend_) sched_backends.push_back(cpu_backend_);
        cg->sched = ggml_backend_sched_new(sched_backends.data(), nullptr,
                                           static_cast<int>(sched_backends.size()),
                                           max_nodes, /*parallel=*/false, /*op_offload=*/true);

        cg->inp_tokens  = ggml_new_tensor_1d(cg->ctx, GGML_TYPE_I32, n_tokens);
        cg->inp_pos     = ggml_new_tensor_1d(cg->ctx, GGML_TYPE_I32, n_tokens);
        cg->inp_kv_idxs = ggml_new_tensor_1d(cg->ctx, GGML_TYPE_I64, n_tokens);
        cg->kq_mask     = ggml_new_tensor_2d(cg->ctx, GGML_TYPE_F16, n_kv_view, n_tokens);
        ggml_set_input(cg->inp_tokens);
        ggml_set_input(cg->inp_pos);
        ggml_set_input(cg->inp_kv_idxs);
        ggml_set_input(cg->kq_mask);

        for (const auto& spec : compiled.caches) {
            if (spec.mode == CacheMode::Ring && !cg->inp_ring_idxs) {
                cg->ring_len      = spec.length;
                cg->inp_ring_idxs = ggml_new_tensor_1d(cg->ctx, GGML_TYPE_I64, n_tokens);
                cg->kq_mask_ring  = ggml_new_tensor_2d(cg->ctx, GGML_TYPE_F16, cg->ring_len, n_tokens);
                ggml_set_input(cg->inp_ring_idxs);
                ggml_set_input(cg->kq_mask_ring);
            } else if (spec.mode == CacheMode::Set && !cg->inp_zero_idx) {
                cg->inp_zero_idx = ggml_new_tensor_1d(cg->ctx, GGML_TYPE_I64, 1);
                ggml_set_input(cg->inp_zero_idx);
            }
        }

        ExecCtx ectx{
            cg->ctx, cg->gf, cg->inp_pos, cg->inp_kv_idxs,
            cg->inp_ring_idxs, cg->inp_zero_idx, cg->kq_mask, cg->kq_mask_ring,
            n_tokens, n_kv_view, head_dim, {}, {}
        };
        ectx.slots["tokens"] = cg->inp_tokens;

        const bool can_slice_tail = (n_tokens > 1 && compiled.prefill_last_token_slice_op >= 0);

        for (size_t idx = 0; idx < compiled.ir.ops.size(); ++idx) {
            if (can_slice_tail && static_cast<int>(idx) == compiled.prefill_last_token_slice_op) {
                for (const auto& sname : compiled.slice_live_slots) {
                    auto sit = ectx.slots.find(sname);
                    if (sit != ectx.slots.end() && sit->second) {
                        ggml_tensor* t = sit->second;
                        if (ggml_n_dims(t) == 3 && t->ne[2] == n_tokens) {
                            sit->second = ggml_view_3d(cg->ctx, t, t->ne[0], t->ne[1], 1,
                                                       t->nb[1], t->nb[2],
                                                       static_cast<size_t>(n_tokens - 1) * t->nb[2]);
                        } else if (ggml_n_dims(t) <= 2 && t->ne[1] == n_tokens) {
                            sit->second = ggml_view_2d(cg->ctx, t, t->ne[0], 1, t->nb[1],
                                                       static_cast<size_t>(n_tokens - 1) * t->nb[1]);
                        }
                    }
                }
                if (ectx.inp_pos && ectx.inp_pos->ne[0] == n_tokens) {
                    ectx.inp_pos = ggml_view_1d(cg->ctx, ectx.inp_pos, 1,
                                                static_cast<size_t>(n_tokens - 1) * ectx.inp_pos->nb[0]);
                }
                if (ectx.kq_mask && ectx.kq_mask->ne[1] == n_tokens) {
                    ectx.kq_mask = ggml_view_2d(cg->ctx, ectx.kq_mask, ectx.kq_mask->ne[0], 1,
                                                ectx.kq_mask->nb[1],
                                                static_cast<size_t>(n_tokens - 1) * ectx.kq_mask->nb[1]);
                }
                if (ectx.kq_mask_ring && ectx.kq_mask_ring->ne[1] == n_tokens) {
                    ectx.kq_mask_ring = ggml_view_2d(cg->ctx, ectx.kq_mask_ring, ectx.kq_mask_ring->ne[0], 1,
                                                     ectx.kq_mask_ring->nb[1],
                                                     static_cast<size_t>(n_tokens - 1) * ectx.kq_mask_ring->nb[1]);
                }
                ectx.n_tokens = 1;
            }
            dispatch_op(*this, compiled.ir.ops[idx], ectx);
        }

        ggml_tensor* logits = ectx.slots.at("logits");
        if (logits->ne[1] > 1) {
            logits = ggml_view_2d(cg->ctx, logits, logits->ne[0], 1, logits->nb[1],
                                  static_cast<size_t>(logits->ne[1] - 1) * logits->nb[1]);
        }
        cg->out_logits = logits;
        if (with_argmax) {
            cg->out_argmax = ggml_argmax(cg->ctx, logits);
            ggml_set_output(cg->out_argmax);
            ggml_build_forward_expand(cg->gf, cg->out_argmax);
        } else {
            ggml_set_output(cg->out_logits);
            ggml_build_forward_expand(cg->gf, cg->out_logits);
        }

        ggml_backend_sched_reset(cg->sched);
        ggml_backend_sched_set_tensor_backend(cg->sched, cg->inp_tokens, backend_);
        ggml_backend_sched_set_tensor_backend(cg->sched, cg->inp_pos, backend_);
        ggml_backend_sched_set_tensor_backend(cg->sched, cg->inp_kv_idxs, backend_);
        ggml_backend_sched_set_tensor_backend(cg->sched, cg->kq_mask, backend_);
        if (cg->inp_ring_idxs) ggml_backend_sched_set_tensor_backend(cg->sched, cg->inp_ring_idxs, backend_);
        if (cg->kq_mask_ring)  ggml_backend_sched_set_tensor_backend(cg->sched, cg->kq_mask_ring, backend_);
        if (cg->inp_zero_idx)  ggml_backend_sched_set_tensor_backend(cg->sched, cg->inp_zero_idx, backend_);
        if (!ggml_backend_sched_alloc_graph(cg->sched, cg->gf)) {
            std::fprintf(stderr, "[llmoo/ggml] ggml_backend_sched_alloc_graph failed\n");
            return nullptr;
        }

        CachedGraph* ptr = cg.get();
        llm_graphs_[key] = std::move(cg);
        return ptr;
    }

    BatchGraph* get_or_build_batch_graph(const CompiledIR& compiled, int batch_size) {
        auto it = batch_graphs_.find(batch_size);
        if (it != batch_graphs_.end()) return it->second.get();

        auto bg = std::make_unique<BatchGraph>();
        const size_t max_nodes = compiled.ir.ops.size() * 8 + 128;
        ggml_init_params gparams = {
            /* .mem_size   = */ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        bg->ctx    = ggml_init(gparams);
        bg->gf     = ggml_new_graph_custom(bg->ctx, max_nodes, false);
        bg->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));

        bg->inp_features = ggml_new_tensor_2d(bg->ctx, GGML_TYPE_F32, resolve_input_dim(compiled), batch_size);
        ggml_set_input(bg->inp_features);

        ExecCtx ectx{bg->ctx, bg->gf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     batch_size, 0, 1, {}, {}};
        ectx.slots["inputs"] = bg->inp_features;

        for (const auto& node : compiled.ir.ops) {
            dispatch_op(*this, node, ectx);
        }

        bg->out_logits = ectx.slots.at("logits");
        ggml_set_output(bg->out_logits);
        ggml_build_forward_expand(bg->gf, bg->out_logits);

        if (!ggml_gallocr_alloc_graph(bg->allocr, bg->gf)) {
            std::fprintf(stderr, "[llmoo/ggml] batch graph alloc failed\n");
            return nullptr;
        }

        BatchGraph* ptr = bg.get();
        batch_graphs_[batch_size] = std::move(bg);
        return ptr;
    }

    bool ensure_train_context(const CompiledIR&  compiled,
                              const TrainConfig& train_cfg) {
        if (train_opt_ctx_ && train_opt_type_ == train_cfg.optimizer) {
            return true;
        }
        release_train();

        // 构建后端调度器（优先 GPU/Metal，缺失的训练/Loss 算子自动无缝回退 CPU）
        std::vector<ggml_backend_t> backends;
        backends.push_back(backend_);
        if (cpu_backend_) backends.push_back(cpu_backend_);

        train_max_nodes_ = std::max<size_t>(GGML_DEFAULT_GRAPH_SIZE, compiled.ir.ops.size() * 16 + 512);
        train_sched_ = ggml_backend_sched_new(backends.data(), nullptr,
                                              static_cast<int>(backends.size()),
                                              train_max_nodes_, false, true);
        if (!train_sched_) return false;

        // 预分配每步复用的计算上下文内存池（容纳前向 + 反向 + 优化器 3 张图及节点元数据）
        const size_t compute_mem_bytes =
            ggml_tensor_overhead() * train_max_nodes_ + 4 * ggml_graph_overhead_custom(train_max_nodes_, true);
        train_compute_mem_.resize(compute_mem_bytes);

        train_opt_params_ = ggml_opt_get_default_optimizer_params(nullptr);

        // ctx_compute = nullptr 启用动态图模式（ggml_opt_prepare_alloc）
        ggml_opt_params oparams = ggml_opt_default_params(train_sched_, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
        oparams.build_type      = GGML_OPT_BUILD_TYPE_OPT;
        oparams.opt_period      = 1;
        oparams.optimizer       = (train_cfg.optimizer == OptimizerType::SGD)
                                      ? GGML_OPT_OPTIMIZER_TYPE_SGD
                                      : GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        oparams.get_opt_pars    = get_llmoo_opt_params;
        oparams.get_opt_pars_ud = &train_opt_params_;

        train_opt_ctx_  = ggml_opt_init(oparams);
        train_opt_res_  = ggml_opt_result_init();
        train_opt_type_ = train_cfg.optimizer;
        return train_opt_ctx_ != nullptr && train_opt_res_ != nullptr;
    }

    void release_train() {
        if (train_opt_res_) { ggml_opt_result_free(train_opt_res_);  train_opt_res_ = nullptr; }
        if (train_opt_ctx_) { ggml_opt_free(train_opt_ctx_);         train_opt_ctx_ = nullptr; }
        if (train_sched_)   { ggml_backend_sched_free(train_sched_); train_sched_   = nullptr; }
        train_compute_mem_.clear();
        train_max_nodes_ = 0;
    }

    void release_graphs() {
        llm_graphs_.clear();
        batch_graphs_.clear();
        release_train();
    }

    void release() {
        release_graphs();
        if (cache_buf_)  { ggml_backend_buffer_free(cache_buf_);  cache_buf_  = nullptr; }
        if (cache_ctx_)  { ggml_free(cache_ctx_);                 cache_ctx_  = nullptr; }
        if (weight_buf_) { ggml_backend_buffer_free(weight_buf_); weight_buf_ = nullptr; }
        if (weight_ctx_) { ggml_free(weight_ctx_);                weight_ctx_ = nullptr; }
        weights_.clear();
        weight_order_.clear();
        cache_banks_.clear();
    }

    ggml_backend_t        backend_     = nullptr;
    ggml_backend_t        cpu_backend_ = nullptr;
    ggml_context*         weight_ctx_  = nullptr;
    ggml_backend_buffer_t weight_buf_  = nullptr;
    ggml_context*         cache_ctx_   = nullptr;
    ggml_backend_buffer_t cache_buf_   = nullptr;

    ModelConfig                                   cfg_;
    std::unordered_map<std::string, ggml_tensor*> weights_;
    std::vector<std::string>                      weight_order_;
    std::unordered_map<std::string, CacheBank>    cache_banks_;

    std::unordered_map<uint64_t, std::unique_ptr<CachedGraph>> llm_graphs_;
    std::unordered_map<int, std::unique_ptr<BatchGraph>>       batch_graphs_;

    // 训练状态（ggml-opt 动态图 + GPU/CPU 异构调度）
    ggml_backend_sched_t      train_sched_       = nullptr;
    ggml_opt_context_t        train_opt_ctx_     = nullptr;
    ggml_opt_result_t         train_opt_res_     = nullptr;
    ggml_opt_optimizer_params train_opt_params_{};
    size_t                    train_max_nodes_   = 0;
    OptimizerType             train_opt_type_    = OptimizerType::AdamW;
    std::vector<uint8_t>      train_compute_mem_;
    std::vector<float>        train_onehot_host_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<GgmlBackend>();
}

} // namespace llmoo
