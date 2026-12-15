#include "llmoo/model/model.hpp"
#include "llmoo/ir/registry.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>

namespace llmoo {

Model::Model() : backend_(create_backend()) {}
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

bool Model::init(const char* gguf_path, int max_ctx, const ModelIR& custom_ir) {
    TensorShapeMap weight_shapes;
    if (!backend_->load_gguf(gguf_path, max_ctx, cfg_, vocab_, weight_shapes)) {
        return false;
    }
    if (std::filesystem::is_directory(gguf_path) && tokenizer_.load_tiktoken(gguf_path)) {
        // 已直接加载目录内的 tiktoken.model（如 Qwen4）
    } else {
        tokenizer_.init(vocab_);
    }

    ModelIR ir;
    if (!custom_ir.ops.empty()) {
        ir = custom_ir;
    } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, ir)) {
        std::fprintf(stderr, "[llmoo] Unregistered arch '%s' and no custom IR provided\n", cfg_.arch.c_str());
        return false;
    }

    std::string err;
    if (!compile_ir(ir, cfg_, weight_shapes, compiled_, &err)) {
        std::fprintf(stderr, "[llmoo] IR compile failed: %s\n", err.c_str());
        return false;
    }

    return backend_->init_caches(compiled_);
}

bool Model::init_empty(const ModelConfig& cfg, const ModelIR& custom_ir, uint64_t seed) {
    cfg_ = cfg;
    ModelIR ir;
    if (!custom_ir.ops.empty()) {
        ir = custom_ir;
    } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, ir)) {
        std::fprintf(stderr, "[llmoo] Unregistered arch '%s' for empty model init\n", cfg_.arch.c_str());
        return false;
    }

    TensorShapeMap weight_shapes;
    if (!backend_->init_empty(cfg_, ir, seed, weight_shapes)) {
        return false;
    }

    std::string err;
    if (!compile_ir(ir, cfg_, weight_shapes, compiled_, &err)) {
        std::fprintf(stderr, "[llmoo] IR compile failed (empty init): %s\n", err.c_str());
        return false;
    }

    return backend_->init_caches(compiled_);
}

bool Model::save_gguf(const char* gguf_path) const {
    return backend_ && backend_->save_gguf(gguf_path, cfg_);
}

void Model::set_generation_params(float temperature, int max_new_tokens) {
    temperature_    = temperature;
    max_new_tokens_ = max_new_tokens;
}

void Model::set_mtp_enabled(bool enabled, int n_drafts) {
    if (backend_) backend_->set_mtp_config(enabled, n_drafts);
}

std::vector<int32_t> Model::encode(const String& text) const {
    return tokenizer_.encode(text);
}

String Model::decode_token(int32_t token_id) const {
    return tokenizer_.decode_token(token_id);
}

void Model::reset_caches() {
    if (backend_) backend_->reset_caches();
}

bool Model::forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits) {
    return backend_->execute(compiled_, tokens, n_past, out_logits);
}

bool Model::forward_tokens_greedy(const std::vector<int32_t>& tokens, int n_past, int32_t& out_next_token) {
    return backend_->execute_greedy(compiled_, tokens, n_past, out_next_token);
}

bool Model::decode_greedy_steps(int32_t first_token, int n_past, int n_steps, bool stop_on_eos, std::vector<int32_t>& out_tokens) {
    return backend_->decode_greedy_steps(compiled_, first_token, n_past, n_steps, cfg_.eos_id, cfg_.bos_id, stop_on_eos, out_tokens);
}

int32_t Model::sample_greedy(const std::vector<float>& logits) const {
    int32_t best_id = 0;
    float   best_v  = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v  = logits[i];
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

void Model::generate(const String& prompt, String& output, std::vector<int32_t>* out_tokens) {
    output.clear();
    if (out_tokens) out_tokens->clear();
    backend_->reset_caches();

    std::vector<int32_t> prompt_ids = encode(prompt);
    if (prompt_ids.empty()) return;

    auto is_stop_id = [&](int32_t tid) {
        if (tid == cfg_.eos_id || tid == cfg_.bos_id) return true;
        return std::find(cfg_.eos_ids.begin(), cfg_.eos_ids.end(), tid) != cfg_.eos_ids.end();
    };

    int     n_past  = static_cast<int>(prompt_ids.size());
    int32_t next_id = 0;
    if (temperature_ <= 0.0f) {
        if (!backend_->execute_greedy(compiled_, prompt_ids, 0, next_id)) {
            std::fprintf(stderr, "[llmoo] Prefill failed\n");
            return;
        }
        if (max_new_tokens_ <= 0 || is_stop_id(next_id)) return;

        auto emit_tok = [&](int32_t tid) {
            if (out_tokens) out_tokens->push_back(tid);
            String piece = decode_token(tid);
            output.append(piece.c_str(), piece.size());
        };
        emit_tok(next_id);

        const int remaining = std::min(max_new_tokens_ - 1, std::max(0, cfg_.n_ctx - n_past));
        if (remaining > 0) {
            std::vector<int32_t> rest;
            if (backend_->decode_greedy_steps(compiled_, next_id, n_past, remaining,
                                              cfg_.eos_id, cfg_.bos_id, /*stop_on_eos=*/true, rest)) {
                for (int32_t tid : rest) {
                    if (is_stop_id(tid)) break;
                    emit_tok(tid);
                }
            }
        }
        return;
    }

    std::vector<float> logits;
    if (!backend_->execute(compiled_, prompt_ids, 0, logits)) {
        std::fprintf(stderr, "[llmoo] Prefill failed\n");
        return;
    }

    next_id = sample_greedy(logits);

    for (int step = 0; step < max_new_tokens_; ++step) {
        if (next_id == cfg_.eos_id || next_id == cfg_.bos_id) break;

        if (out_tokens) out_tokens->push_back(next_id);
        String piece = decode_token(next_id);
        output.append(piece.c_str(), piece.size());

        if (n_past >= cfg_.n_ctx) break;
        std::vector<int32_t> cur = {next_id};
        if (!backend_->execute(compiled_, cur, n_past, logits)) break;
        n_past += 1;
        next_id = sample_greedy(logits);
    }
}

bool Model::forward_batch(const std::vector<float>& inputs, int batch_size, std::vector<float>& out_logits) {
    return backend_->forward_batch(compiled_, inputs, batch_size, out_logits);
}

int32_t Model::predict_class(const std::vector<float>& single_input) {
    std::vector<float> logits;
    if (!forward_batch(single_input, 1, logits) || logits.empty()) return -1;
    return sample_greedy(logits);
}

bool Model::train_step(const std::vector<float>&   inputs,
                       const std::vector<int32_t>& labels,
                       int                         batch_size,
                       const TrainConfig&          train_cfg,
                       TrainMetrics&               out_metrics) {
    return backend_->train_step(compiled_, inputs, labels, batch_size, train_cfg, out_metrics);
}

bool Model::evaluate(const DatasetView& dataset, int batch_size, TrainMetrics& out_metrics) {
    if (!dataset.features || !dataset.labels || dataset.n_samples <= 0 || batch_size <= 0) {
        return false;
    }

    double total_loss    = 0.0;
    int    total_correct = 0;
    int    total_count   = 0;

    std::vector<float> batch_x;
    std::vector<float> logits;

    const int n_cls = cfg_.n_vocab;
    for (int offset = 0; offset < dataset.n_samples; offset += batch_size) {
        const int cur_b = std::min(batch_size, dataset.n_samples - offset);
        batch_x.assign(
            dataset.features + static_cast<size_t>(offset) * static_cast<size_t>(dataset.feature_dim),
            dataset.features + static_cast<size_t>(offset + cur_b) * static_cast<size_t>(dataset.feature_dim));

        if (!forward_batch(batch_x, cur_b, logits)) return false;

        for (int b = 0; b < cur_b; ++b) {
            const float* row = logits.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cls);
            float max_v = row[0];
            int   pred  = 0;
            for (int c = 1; c < n_cls; ++c) {
                if (row[c] > max_v) {
                    max_v = row[c];
                    pred  = c;
                }
            }
            double sum_exp = 0.0;
            for (int c = 0; c < n_cls; ++c) {
                sum_exp += std::exp(static_cast<double>(row[c] - max_v));
            }
            const int target = dataset.labels[offset + b];
            total_loss += -(static_cast<double>(row[target] - max_v) - std::log(sum_exp));
            if (pred == target) total_correct += 1;
            total_count += 1;
        }
    }

    out_metrics.total    = total_count;
    out_metrics.correct  = total_correct;
    out_metrics.loss     = total_count > 0 ? total_loss / total_count : 0.0;
    out_metrics.accuracy = total_count > 0 ? static_cast<double>(total_correct) / total_count : 0.0;
    return true;
}

bool Model::train(const DatasetView& train_data,
                  const TrainConfig& train_cfg,
                  const DatasetView* val_data,
                  EpochCallback      on_epoch) {
    if (!train_data.features || !train_data.labels || train_data.n_samples <= 0) {
        return false;
    }

    std::vector<int> indices(static_cast<size_t>(train_data.n_samples));
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937_64 rng(train_cfg.seed);

    const int bs   = train_cfg.batch_size;
    const int fdim = train_data.feature_dim;

    std::vector<float>   batch_x(static_cast<size_t>(bs) * static_cast<size_t>(fdim));
    std::vector<int32_t> batch_y(static_cast<size_t>(bs));

    // 为保持静态训练图尺寸一致，仅对完整 batch 执行优化步（最后一个不足 batch_size 的尾批跳过或填充）
    const int n_batches = train_data.n_samples / bs;
    if (n_batches <= 0) return false;

    for (int epoch = 1; epoch <= train_cfg.epochs; ++epoch) {
        auto t0 = std::chrono::steady_clock::now();
        if (train_cfg.shuffle) {
            std::shuffle(indices.begin(), indices.end(), rng);
        }

        double sum_loss    = 0.0;
        int    sum_correct = 0;
        int    sum_total   = 0;

        for (int b = 0; b < n_batches; ++b) {
            for (int i = 0; i < bs; ++i) {
                const int idx = indices[static_cast<size_t>(b * bs + i)];
                const float* src = train_data.features + static_cast<size_t>(idx) * static_cast<size_t>(fdim);
                std::copy(src, src + fdim, batch_x.data() + static_cast<size_t>(i) * static_cast<size_t>(fdim));
                batch_y[static_cast<size_t>(i)] = train_data.labels[idx];
            }

            TrainMetrics step_m;
            if (!train_step(batch_x, batch_y, bs, train_cfg, step_m)) {
                return false;
            }
            sum_loss    += step_m.loss * step_m.total;
            sum_correct += step_m.correct;
            sum_total   += step_m.total;
        }

        TrainMetrics train_m;
        train_m.total    = sum_total;
        train_m.correct  = sum_correct;
        train_m.loss     = sum_total > 0 ? sum_loss / sum_total : 0.0;
        train_m.accuracy = sum_total > 0 ? static_cast<double>(sum_correct) / sum_total : 0.0;

        TrainMetrics val_m;
        const TrainMetrics* val_ptr = nullptr;
        if (val_data && val_data->n_samples > 0) {
            if (!evaluate(*val_data, bs, val_m)) return false;
            val_ptr = &val_m;
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (on_epoch) {
            on_epoch(epoch, train_m, val_ptr, elapsed_ms);
        }
    }

    return true;
}

} // namespace llmoo
