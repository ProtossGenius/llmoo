#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/llmoo.hpp"
#ifdef LLMOO_BACKEND_WGPU
#include "../src/backend/wgpu/wgpu_backend.hpp"
#include "../src/backend/wgpu/wgpu_shaders.hpp"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

std::string asset_path(const std::string& rel) {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / rel).string();
#else
    return rel;
#endif
}

std::vector<uint8_t> read_all_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return {};
    const auto sz = ifs.tellg();
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!buf.empty()) ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

int32_t argmax_slice(const float* row, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i) {
        if (row[i] > row[best]) best = i;
    }
    return best;
}

} // namespace

TEST(WgpuMnistAndFormatsTest, OomDrivenMnistTrainingOver90PercentAndMultiFormatParity) {
    using namespace llmoo;
    using namespace llmoo::io;

    // 1. Extract `fn train` specification from embedded `arch/mnist_mlp.oom`
    const std::string* oom_src = ArchRegistry::instance().get_oom_source("mnist_mlp");
    ASSERT_NE(oom_src, nullptr);
    EXPECT_TRUE(oom::oom_has_train_fn(*oom_src));

    ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 784);
    cfg.set("hidden1", 128);
    cfg.set("hidden2", 64);
    cfg.set("out_dim", 10);
    cfg.set("n_cls", 10);

    oom::CompiledTrainSpec spec;
    std::string err;
    ASSERT_TRUE(oom::extract_oom_train_spec(*oom_src, cfg, spec, &err)) << err;
    ASSERT_TRUE(spec.present);
    EXPECT_EQ(spec.dataset_format, "idx");
    EXPECT_EQ(spec.loss_type, "cross_entropy");
    EXPECT_EQ(spec.optimizer_type, "adamw");

    // 2. Load real MNIST subset via DatasetLoaderRegistry ("idx")
    const std::filesystem::path subset_dir = asset_path("web/assets/mnist_subset");
    spec.dataset_attrs["images"]     = oom::TrainAttrValue((subset_dir / "train-images-idx3-ubyte").string());
    spec.dataset_attrs["labels"]     = oom::TrainAttrValue((subset_dir / "train-labels-idx1-ubyte").string());
    spec.dataset_attrs["val_images"] = oom::TrainAttrValue((subset_dir / "t10k-images-idx3-ubyte").string());
    spec.dataset_attrs["val_labels"] = oom::TrainAttrValue((subset_dir / "t10k-labels-idx1-ubyte").string());

    data::LoadedDataset ds;
    auto reader = data::make_disk_file_reader();
    ASSERT_TRUE(data::DatasetLoaderRegistry::instance().load(spec, reader, nullptr, ds, &err)) << err;
    EXPECT_EQ(ds.train_sample_count(), 2000);
    EXPECT_EQ(ds.val_sample_count(), 400);
    EXPECT_EQ(ds.feature_dim, 784);
    EXPECT_EQ(ds.num_classes, 10);

    DatasetView tr_view{ds.train_x.data(), ds.train_y.data(), ds.train_sample_count(), ds.feature_dim};
    DatasetView va_view{ds.val_x.data(), ds.val_y.data(), ds.val_sample_count(), ds.feature_dim};

    // 3. Initialize directly from `arch/mnist_mlp.oom` `fn arch` and train to >90% test accuracy
    Model model;
    ASSERT_TRUE(model.init_empty(cfg, /*seed=*/42));

    TrainConfig tcfg;
    tcfg.epochs       = std::max(spec.epochs, 12);
    tcfg.batch_size   = spec.batch_size;
    tcfg.lr           = static_cast<float>(spec.lr);
    tcfg.weight_decay = static_cast<float>(spec.weight_decay);
    tcfg.optimizer    = OptimizerType::AdamW;
    tcfg.shuffle      = true;
    tcfg.seed         = 42;

    TrainMetrics last_val{};
    std::string  last_log;
    const int steps_per_epoch = std::max(1, ds.train_sample_count() / tcfg.batch_size);
    ASSERT_TRUE(model.train(tr_view, tcfg, &va_view,
        [&](int epoch, const TrainMetrics& tr, const TrainMetrics* va, double ms) {
            if (va) last_val = *va;
            last_log = data::format_train_log_line(
                spec.log_format, epoch, tcfg.epochs, steps_per_epoch, steps_per_epoch, tr, va, tcfg.lr, ms);
        }));

    EXPECT_FALSE(last_log.empty());
    EXPECT_GT(last_val.accuracy, 0.90)
        << "Backend=" << model.backend_name()
        << " MNIST subset test accuracy=" << (last_val.accuracy * 100.0) << "% ("
        << last_val.correct << "/" << last_val.total << "), log=" << last_log;
    std::printf("[test_wgpu_mnist_and_formats] Backend=%s MNIST test_acc=%.2f%% (%d/%d) | %s\n",
                model.backend_name(), last_val.accuracy * 100.0, last_val.correct, last_val.total, last_log.c_str());

    // 4. Multi-format save & reload parity (GGUF, Safetensors, LlmooNative) — file & memory
    const int probe_n = 32;
    std::vector<float> probe_x(ds.val_x.begin(),
                               ds.val_x.begin() + static_cast<size_t>(probe_n) * static_cast<size_t>(ds.feature_dim));
    std::vector<float> ref_logits;
    ASSERT_TRUE(model.forward_batch(probe_x, probe_n, ref_logits));
    ASSERT_EQ(ref_logits.size(), static_cast<size_t>(probe_n * 10));

    std::vector<int32_t> ref_preds(static_cast<size_t>(probe_n));
    for (int i = 0; i < probe_n; ++i) {
        ref_preds[static_cast<size_t>(i)] = argmax_slice(ref_logits.data() + i * 10, 10);
    }

    const std::pair<ModelFileFormat, std::string> formats[] = {
        {ModelFileFormat::GGUF,        "/tmp/llmoo_wgpu_mnist_parity.gguf"},
        {ModelFileFormat::Safetensors, "/tmp/llmoo_wgpu_mnist_parity.safetensors"},
        {ModelFileFormat::LlmooNative, "/tmp/llmoo_wgpu_mnist_parity.llmoo"},
    };

    for (const auto& [fmt, path] : formats) {
        std::filesystem::remove(path);

        // File round-trip
        ASSERT_TRUE(model.save(path.c_str(), fmt)) << model_format_name(fmt);
        Model from_file;
        ASSERT_TRUE(from_file.init(path.c_str())) << model_format_name(fmt);

        std::vector<float> file_logits;
        ASSERT_TRUE(from_file.forward_batch(probe_x, probe_n, file_logits));
        ASSERT_EQ(file_logits.size(), ref_logits.size());
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            EXPECT_NEAR(file_logits[i], ref_logits[i], 1e-4f)
                << "file format=" << model_format_name(fmt) << " idx=" << i;
        }
        for (int i = 0; i < probe_n; ++i) {
            EXPECT_EQ(argmax_slice(file_logits.data() + i * 10, 10), ref_preds[static_cast<size_t>(i)])
                << "file pred mismatch format=" << model_format_name(fmt) << " sample=" << i;
        }
        TrainMetrics rel_eval{};
        ASSERT_TRUE(from_file.evaluate(va_view, 64, rel_eval));
        EXPECT_EQ(rel_eval.correct, last_val.correct) << model_format_name(fmt);

        // In-memory zero-POSIX round-trip
        std::vector<uint8_t> mem_bytes;
        ASSERT_TRUE(model.save_to_memory(fmt, mem_bytes, &err)) << model_format_name(fmt) << ": " << err;
        ASSERT_FALSE(mem_bytes.empty());

        Model from_mem;
        ASSERT_TRUE(from_mem.init_from_memory(mem_bytes.data(), mem_bytes.size(), "", 512, nullptr, 0, path))
            << model_format_name(fmt);

        std::vector<float> mem_logits;
        ASSERT_TRUE(from_mem.forward_batch(probe_x, probe_n, mem_logits));
        ASSERT_EQ(mem_logits.size(), ref_logits.size());
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            EXPECT_NEAR(mem_logits[i], ref_logits[i], 1e-4f)
                << "memory format=" << model_format_name(fmt) << " idx=" << i;
        }
        for (int i = 0; i < probe_n; ++i) {
            EXPECT_EQ(argmax_slice(mem_logits.data() + i * 10, 10), ref_preds[static_cast<size_t>(i)])
                << "memory pred mismatch format=" << model_format_name(fmt) << " sample=" << i;
        }

        std::filesystem::remove(path);
    }
}

TEST(WgpuMnistAndFormatsTest, Llama2cInferenceFormatParityAndGpuCausalLmTraining) {
    using namespace llmoo;
    using namespace llmoo::io;

    const std::string bin_path  = asset_path("web/assets/llama2c/stories260K.bin");
    const std::string tok_path  = asset_path("web/assets/llama2c/tokenizer.bin");
    const std::string text_path = asset_path("web/assets/llama2c/tinystories_sample.txt");
    ASSERT_TRUE(std::filesystem::exists(bin_path));
    ASSERT_TRUE(std::filesystem::exists(tok_path));
    ASSERT_TRUE(std::filesystem::exists(text_path));

    // 1. Verify embedded `arch/llama2c.oom` defines valid `fn train`
    const std::string* llama_oom = ArchRegistry::instance().get_oom_source("llama2c");
    ASSERT_NE(llama_oom, nullptr);
    EXPECT_TRUE(oom::oom_has_train_fn(*llama_oom));

    // 2. Load real `stories260K.bin` + sibling `tokenizer.bin` and generate coherent English story
    Model model;
    ASSERT_TRUE(model.init(bin_path.c_str(), 256));
    EXPECT_EQ(model.config().arch, "llama2c");
    EXPECT_EQ(model.config().get_int("n_vocab"), 512);

    model.set_generation_params(0.0f, 48);
    String story_out;
    model.generate(String("Once upon a time"), story_out);
    const std::string story = story_out.c_str();
    std::printf("[test_wgpu_mnist_and_formats] Backend=%s stories260K: Once upon a time%s\n",
                model.backend_name(), story.c_str());

    EXPECT_FALSE(story.empty());
    EXPECT_NE(story.find("Lily"), std::string::npos) << "Unexpected story output: " << story;
    EXPECT_NE(story.find("park"), std::string::npos) << "Unexpected story output: " << story;

    // Capture reference prompt logits
    const std::vector<int32_t> prompt_ids = model.encode(String("Once upon a time"));
    ASSERT_FALSE(prompt_ids.empty());
    model.reset_caches();
    std::vector<float> ref_logits;
    ASSERT_TRUE(model.forward_tokens(prompt_ids, 0, ref_logits));
    ASSERT_EQ(ref_logits.size(), 512u);

    // 3. File & in-memory save/reload parity across Llama2C (.bin), GGUF, and Safetensors
    const std::vector<uint8_t> tok_bytes = read_all_bytes(tok_path);
    ASSERT_FALSE(tok_bytes.empty());

    const std::pair<ModelFileFormat, std::string> formats[] = {
        {ModelFileFormat::Llama2C,     "/tmp/llmoo_wgpu_llama2c_parity.bin"},
        {ModelFileFormat::GGUF,        "/tmp/llmoo_wgpu_llama2c_parity.gguf"},
        {ModelFileFormat::Safetensors, "/tmp/llmoo_wgpu_llama2c_parity.safetensors"},
    };

    for (const auto& [fmt, path] : formats) {
        std::filesystem::remove(path);

        // File round-trip
        ASSERT_TRUE(model.save(path.c_str(), fmt)) << model_format_name(fmt);
        {
            Model rel_file;
            if (fmt == ModelFileFormat::Llama2C) {
                auto file_bytes = read_all_bytes(path);
                ASSERT_TRUE(rel_file.init_from_memory(file_bytes.data(), file_bytes.size(), "", 256,
                                                      tok_bytes.data(), tok_bytes.size(), path));
            } else {
                ASSERT_TRUE(rel_file.init(path.c_str(), 256)) << model_format_name(fmt);
            }
            rel_file.reset_caches();
            std::vector<float> logits;
            ASSERT_TRUE(rel_file.forward_tokens(prompt_ids, 0, logits));
            ASSERT_EQ(logits.size(), ref_logits.size());
            for (size_t i = 0; i < ref_logits.size(); ++i) {
                EXPECT_NEAR(logits[i], ref_logits[i], 1e-3f)
                    << "file format=" << model_format_name(fmt) << " logit[" << i << "]";
            }
            rel_file.set_generation_params(0.0f, 48);
            String rel_story;
            rel_file.generate(String("Once upon a time"), rel_story);
            EXPECT_EQ(std::string(rel_story.c_str()), story) << "file format=" << model_format_name(fmt);
        }

        // In-memory zero-POSIX round-trip
        std::vector<uint8_t> mem_bytes;
        std::string err;
        ASSERT_TRUE(model.save_to_memory(fmt, mem_bytes, &err)) << model_format_name(fmt) << ": " << err;
        ASSERT_FALSE(mem_bytes.empty());
        {
            Model rel_mem;
            const uint8_t* tptr = (fmt == ModelFileFormat::Llama2C) ? tok_bytes.data() : nullptr;
            const size_t   tsz  = (fmt == ModelFileFormat::Llama2C) ? tok_bytes.size() : 0u;
            ASSERT_TRUE(rel_mem.init_from_memory(mem_bytes.data(), mem_bytes.size(), "", 256, tptr, tsz, path))
                << model_format_name(fmt);
            rel_mem.reset_caches();
            std::vector<float> logits;
            ASSERT_TRUE(rel_mem.forward_tokens(prompt_ids, 0, logits));
            ASSERT_EQ(logits.size(), ref_logits.size());
            for (size_t i = 0; i < ref_logits.size(); ++i) {
                EXPECT_NEAR(logits[i], ref_logits[i], 1e-3f)
                    << "memory format=" << model_format_name(fmt) << " logit[" << i << "]";
            }
            rel_mem.set_generation_params(0.0f, 48);
            String rel_story;
            rel_mem.generate(String("Once upon a time"), rel_story);
            EXPECT_EQ(std::string(rel_story.c_str()), story) << "memory format=" << model_format_name(fmt);
        }

        std::filesystem::remove(path);
    }

    // 4. Extract `fn train` spec from `arch/llama2c.oom` & load `tinystories_sample.txt` via DatasetLoaderRegistry
    oom::CompiledTrainSpec lm_spec;
    std::string spec_err;
    ASSERT_TRUE(oom::extract_oom_train_spec(*llama_oom, model.config(), lm_spec, &spec_err)) << spec_err;
    ASSERT_TRUE(lm_spec.present);
    EXPECT_EQ(lm_spec.dataset_format, "text_tokens");
    EXPECT_EQ(lm_spec.loss_type, "causal_lm");
    EXPECT_EQ(lm_spec.checkpoint_path, "llama2c_tuned.bin");
    EXPECT_EQ(lm_spec.checkpoint_format, "llama2c");

    lm_spec.dataset_attrs["path"] = oom::TrainAttrValue(text_path);
    data::LoadedDataset lm_ds;
    auto reader = data::make_disk_file_reader();
    ASSERT_TRUE(data::DatasetLoaderRegistry::instance().load(lm_spec, reader, &model.tokenizer(), lm_ds, &spec_err))
        << spec_err;
    EXPECT_TRUE(lm_ds.is_token_sequence);
    EXPECT_GT(lm_ds.train_sample_count(), 0);
    EXPECT_EQ(lm_ds.seq_len, 64);

#ifdef LLMOO_BACKEND_WGPU
    // 5. Causal LM GPU `train_step_tokens` decreasing loss on real TinyStories tokens
    const int seq_len = lm_ds.seq_len;
    std::vector<int32_t> tokens(static_cast<size_t>(seq_len));
    std::vector<int32_t> targets(static_cast<size_t>(seq_len));
    for (int t = 0; t < seq_len; ++t) {
        tokens[static_cast<size_t>(t)]  = static_cast<int32_t>(lm_ds.train_x[static_cast<size_t>(t)]);
        targets[static_cast<size_t>(t)] = lm_ds.train_y[static_cast<size_t>(t)];
    }

    TrainConfig lm_tcfg;
    lm_tcfg.lr           = 2e-3f;
    lm_tcfg.weight_decay = 0.01f;
    lm_tcfg.optimizer    = OptimizerType::AdamW;

    TrainMetrics first_m{}, last_m{};
    for (int step = 0; step < 25; ++step) {
        TrainMetrics m{};
        ASSERT_TRUE(model.train_step_tokens(tokens, targets, lm_tcfg, m, /*max_grad_norm=*/1.0f));
        ASSERT_TRUE(std::isfinite(m.loss));
        if (step == 0) first_m = m;
        last_m = m;
    }

    std::printf("[test_wgpu_mnist_and_formats] WGPU llama2c Causal LM GPU training: "
                "loss %.4f -> %.4f | tok_acc %.2f%% -> %.2f%%\n",
                first_m.loss, last_m.loss, first_m.accuracy * 100.0, last_m.accuracy * 100.0);
    EXPECT_LT(last_m.loss, first_m.loss * 0.70);
    EXPECT_GT(last_m.accuracy, first_m.accuracy);

    // Verify tuned model still exports cleanly to Llama2C .bin and reloads
    const std::string tuned_path = "/tmp/llmoo_wgpu_llama2c_tuned.bin";
    std::filesystem::remove(tuned_path);
    ASSERT_TRUE(model.save(tuned_path.c_str(), ModelFileFormat::Llama2C));
    {
        auto tuned_bytes = read_all_bytes(tuned_path);
        Model tuned_reload;
        ASSERT_TRUE(tuned_reload.init_from_memory(tuned_bytes.data(), tuned_bytes.size(), "", 256,
                                                  tok_bytes.data(), tok_bytes.size(), tuned_path));
        std::vector<float> lg;
        ASSERT_TRUE(tuned_reload.forward_tokens(prompt_ids, 0, lg));
        ASSERT_EQ(lg.size(), 512u);
        for (float v : lg) EXPECT_TRUE(std::isfinite(v));
    }
    std::filesystem::remove(tuned_path);
#endif
}

namespace {

uint16_t wf_f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int32_t ne = static_cast<int32_t>(exp) - 127 + 15;
    if (ne >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - ne);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
    }
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(ne) << 10) + ((mant + 0x00001000u) >> 13)));
}

float wf_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) { float v = 0.0f; std::memcpy(&v, &sign, 4); return v; }
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u)
                              ? (sign | 0x7F800000u | (mant << 13))
                              : (sign | ((exp + 112u) << 23) | (mant << 13));
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

void wf_w16(uint8_t* p, uint16_t v) { p[0] = static_cast<uint8_t>(v & 0xFFu); p[1] = static_cast<uint8_t>(v >> 8); }
void wf_w32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu); p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu); p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

constexpr int8_t kWfIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

std::vector<uint8_t> wf_make_quant(llmoo::DType dt, size_t rows, size_t cols, uint32_t seed,
                                   std::vector<float>& out_ref, bool subnormal_d = false) {
    const size_t n = rows * cols;
    out_ref.assign(n, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_norm(0.002f, 0.015f);
    std::uniform_real_distribution<float> d_sub(1.2e-5f, 4.5e-5f);
    std::uniform_real_distribution<float> m_dist(-0.06f, 0.06f);
    auto pick_dh = [&](float mul = 1.0f) -> uint16_t {
        return subnormal_d ? wf_f32_to_f16(d_sub(rng)) : wf_f32_to_f16(d_norm(rng) * mul);
    };
    auto get_sm = [](int j, const uint8_t* sc_p, uint8_t& sc, uint8_t& m) {
        if (j < 4) { sc = sc_p[j] & 63u; m = sc_p[j + 4] & 63u; }
        else {
            sc = static_cast<uint8_t>((sc_p[j + 4] & 0x0Fu) | ((sc_p[j - 4] >> 6) << 4));
            m  = static_cast<uint8_t>((sc_p[j + 4] >> 4) | ((sc_p[j] >> 6) << 4));
        }
    };
    switch (dt) {
        case llmoo::DType::Q8_0: {
            const size_t nb = n / 32u; std::vector<uint8_t> raw(nb * 34u, 0);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = raw.data() + b * 34u;
                const uint16_t dh = pick_dh(0.15f); const float d = wf_f16_to_f32(dh); wf_w16(bp, dh);
                for (size_t i = 0; i < 32u; ++i) {
                    const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
                    bp[2 + i] = static_cast<uint8_t>(q); out_ref[b * 32u + i] = d * static_cast<float>(q);
                }
            }
            return raw;
        }
        case llmoo::DType::Q4_0: {
            const size_t nb = n / 32u; std::vector<uint8_t> raw(nb * 18u, 0);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = raw.data() + b * 18u;
                const uint16_t dh = pick_dh(1.5f); const float d = wf_f16_to_f32(dh); wf_w16(bp, dh);
                for (size_t j = 0; j < 16u; ++j) {
                    const uint32_t q0 = rng() & 15u, q1 = rng() & 15u;
                    bp[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
                    out_ref[b * 32u + j] = d * static_cast<float>(static_cast<int>(q0) - 8);
                    out_ref[b * 32u + j + 16u] = d * static_cast<float>(static_cast<int>(q1) - 8);
                }
            }
            return raw;
        }
        case llmoo::DType::Q4_1: {
            const size_t nb = n / 32u; std::vector<uint8_t> raw(nb * 20u, 0);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = raw.data() + b * 20u;
                const uint16_t dh = pick_dh(0.6f), mh = wf_f32_to_f16(m_dist(rng));
                const float d = wf_f16_to_f32(dh), m = wf_f16_to_f32(mh);
                wf_w16(bp, dh); wf_w16(bp + 2, mh);
                for (size_t j = 0; j < 16u; ++j) {
                    const uint32_t q0 = rng() & 15u, q1 = rng() & 15u;
                    bp[4 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
                    out_ref[b * 32u + j] = d * static_cast<float>(q0) + m;
                    out_ref[b * 32u + j + 16u] = d * static_cast<float>(q1) + m;
                }
            }
            return raw;
        }
        case llmoo::DType::Q5_0: {
            const size_t nb = n / 32u; std::vector<uint8_t> raw(nb * 22u, 0);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = raw.data() + b * 22u;
                const uint16_t dh = pick_dh(0.8f); const float d = wf_f16_to_f32(dh); wf_w16(bp, dh);
                uint32_t qh = 0u;
                for (size_t j = 0; j < 16u; ++j) {
                    const uint32_t q0 = rng() & 31u, q1 = rng() & 31u;
                    bp[6 + j] = static_cast<uint8_t>((q0 & 15u) | ((q1 & 15u) << 4));
                    if (q0 & 16u) qh |= (1u << j);
                    if (q1 & 16u) qh |= (1u << (j + 16u));
                    out_ref[b * 32u + j] = d * static_cast<float>(static_cast<int>(q0) - 16);
                    out_ref[b * 32u + j + 16u] = d * static_cast<float>(static_cast<int>(q1) - 16);
                }
                wf_w32(bp + 2, qh);
            }
            return raw;
        }
        case llmoo::DType::Q5_1: {
            const size_t nb = n / 32u; std::vector<uint8_t> raw(nb * 24u, 0);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = raw.data() + b * 24u;
                const uint16_t dh = pick_dh(0.3f), mh = wf_f32_to_f16(m_dist(rng));
                const float d = wf_f16_to_f32(dh), m = wf_f16_to_f32(mh);
                wf_w16(bp, dh); wf_w16(bp + 2, mh);
                uint32_t qh = 0u;
                for (size_t j = 0; j < 16u; ++j) {
                    const uint32_t q0 = rng() & 31u, q1 = rng() & 31u;
                    bp[8 + j] = static_cast<uint8_t>((q0 & 15u) | ((q1 & 15u) << 4));
                    if (q0 & 16u) qh |= (1u << j);
                    if (q1 & 16u) qh |= (1u << (j + 16u));
                    out_ref[b * 32u + j] = d * static_cast<float>(q0) + m;
                    out_ref[b * 32u + j + 16u] = d * static_cast<float>(q1) + m;
                }
                wf_w32(bp + 4, qh);
            }
            return raw;
        }
        case llmoo::DType::Q2_K: {
            const size_t nsb = n / 256u; std::vector<uint8_t> raw(nsb * 84u, 0);
            for (size_t sb = 0; sb < nsb; ++sb) {
                uint8_t* bp = raw.data() + sb * 84u;
                for (int i = 0; i < 16; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 64; ++i) bp[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                const uint16_t dh = pick_dh(0.35f), dmh = pick_dh(0.25f);
                const float d = wf_f16_to_f32(dh), dmin = wf_f16_to_f32(dmh);
                wf_w16(bp + 80, dh); wf_w16(bp + 82, dmh);
                float* y = out_ref.data() + sb * 256u; int is = 0;
                for (int nh = 0; nh < 2; ++nh) {
                    const uint8_t* q = bp + 16 + nh * 32; int sh = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = bp[is++]; float dl = d * (sc & 15u), ml = dmin * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> sh) & 3u) - ml;
                        sc = bp[is++]; dl = d * (sc & 15u); ml = dmin * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> sh) & 3u) - ml;
                        sh += 2;
                    }
                }
            }
            return raw;
        }
        case llmoo::DType::Q3_K: {
            const size_t nsb = n / 256u; std::vector<uint8_t> raw(nsb * 110u, 0);
            constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            for (size_t sb = 0; sb < nsb; ++sb) {
                uint8_t* bp = raw.data() + sb * 110u;
                for (int i = 0; i < 32; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 64; ++i) bp[32 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 12; ++i) bp[96 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                const uint16_t dh = pick_dh(0.15f); const float d_all = wf_f16_to_f32(dh); wf_w16(bp + 108, dh);
                uint32_t aux[4] = {}; std::memcpy(aux, bp + 96, 12);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
                aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
                aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
                aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
                uint8_t sc[16]; std::memcpy(sc, aux, 16);
                float* y = out_ref.data() + sb * 256u; uint8_t m = 1u; int is = 0;
                for (int nh = 0; nh < 2; ++nh) {
                    const uint8_t* q = bp + 32 + nh * 32; int sh = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int>((q[l] >> sh) & 3u) - ((bp[l] & m) ? 0 : 4));
                        dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int>((q[l + 16] >> sh) & 3u) - ((bp[l + 16] & m) ? 0 : 4));
                        sh += 2; m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            return raw;
        }
        case llmoo::DType::Q4_K: {
            const size_t nsb = n / 256u; std::vector<uint8_t> raw(nsb * 144u, 0);
            for (size_t sb = 0; sb < nsb; ++sb) {
                uint8_t* bp = raw.data() + sb * 144u;
                const uint16_t dh = pick_dh(0.025f), dmh = pick_dh(0.05f);
                const float d = wf_f16_to_f32(dh), dmin = wf_f16_to_f32(dmh);
                wf_w16(bp, dh); wf_w16(bp + 2, dmh);
                for (int i = 0; i < 12; ++i) bp[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 128; ++i) bp[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1; get_sm(2 * g + 0, bp + 4, sc0, m0); get_sm(2 * g + 1, bp + 4, sc1, m1);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = bp[16 + g * 32 + l];
                        out_ref[sb * 256u + (2 * g + 0) * 32 + l] = d * sc0 * (q & 15u) - dmin * m0;
                        out_ref[sb * 256u + (2 * g + 1) * 32 + l] = d * sc1 * (q >> 4)  - dmin * m1;
                    }
                }
            }
            return raw;
        }
        case llmoo::DType::Q5_K: {
            const size_t nsb = n / 256u; std::vector<uint8_t> raw(nsb * 176u, 0);
            for (size_t sb = 0; sb < nsb; ++sb) {
                uint8_t* bp = raw.data() + sb * 176u;
                const uint16_t dh = pick_dh(0.012f), dmh = pick_dh(0.05f);
                const float d = wf_f16_to_f32(dh), dmin = wf_f16_to_f32(dmh);
                wf_w16(bp, dh); wf_w16(bp + 2, dmh);
                for (int i = 0; i < 12; ++i) bp[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 32; ++i) bp[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 128; ++i) bp[48 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1; get_sm(2 * g + 0, bp + 4, sc0, m0); get_sm(2 * g + 1, bp + 4, sc1, m1);
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g)), u2 = static_cast<uint8_t>(1u << (2 * g + 1));
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = bp[48 + g * 32 + l];
                        out_ref[sb * 256u + (2 * g + 0) * 32 + l] = d * sc0 * ((q & 15u) + ((bp[16 + l] & u1) ? 16u : 0u)) - dmin * m0;
                        out_ref[sb * 256u + (2 * g + 1) * 32 + l] = d * sc1 * ((q >> 4)  + ((bp[16 + l] & u2) ? 16u : 0u)) - dmin * m1;
                    }
                }
            }
            return raw;
        }
        case llmoo::DType::Q6_K: {
            const size_t nsb = n / 256u; std::vector<uint8_t> raw(nsb * 210u, 0);
            for (size_t sb = 0; sb < nsb; ++sb) {
                uint8_t* bp = raw.data() + sb * 210u;
                for (int i = 0; i < 128; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 64; ++i)  bp[128 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 16; ++i)  bp[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 15u) - 7));
                const uint16_t dh = pick_dh(0.08f); const float d = wf_f16_to_f32(dh); wf_w16(bp + 208, dh);
                const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
                for (int nh = 0; nh < 2; ++nh) {
                    const uint8_t* ql_p = bp + nh * 64, *qh_p = bp + 128 + nh * 32;
                    const int8_t* sc_p = sc + nh * 8; float* on = out_ref.data() + sb * 256u + nh * 128u;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4; const uint8_t qlo0 = ql_p[l], qlo1 = ql_p[l + 32], qhi = qh_p[l];
                        on[l +  0] = d * sc_p[is + 0] * (static_cast<int>((qlo0 & 15u) | (((qhi >> 0) & 3u) << 4)) - 32);
                        on[l + 32] = d * sc_p[is + 2] * (static_cast<int>((qlo1 & 15u) | (((qhi >> 2) & 3u) << 4)) - 32);
                        on[l + 64] = d * sc_p[is + 4] * (static_cast<int>((qlo0 >> 4)  | (((qhi >> 4) & 3u) << 4)) - 32);
                        on[l + 96] = d * sc_p[is + 6] * (static_cast<int>((qlo1 >> 4)  | (((qhi >> 6) & 3u) << 4)) - 32);
                    }
                }
            }
            return raw;
        }
        case llmoo::DType::IQ4_NL: {
            const size_t nb = n / 32u; std::vector<uint8_t> raw(nb * 18u, 0);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = raw.data() + b * 18u;
                const uint16_t dh = pick_dh(0.12f); const float d = wf_f16_to_f32(dh); wf_w16(bp, dh);
                for (size_t j = 0; j < 16u; ++j) {
                    const uint32_t q0 = rng() & 15u, q1 = rng() & 15u;
                    bp[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
                    out_ref[b * 32u + j] = d * static_cast<float>(kWfIq4Nl[q0]);
                    out_ref[b * 32u + j + 16u] = d * static_cast<float>(kWfIq4Nl[q1]);
                }
            }
            return raw;
        }
        case llmoo::DType::IQ4_XS: {
            const size_t nsb = n / 256u; std::vector<uint8_t> raw(nsb * 136u, 0);
            for (size_t sb = 0; sb < nsb; ++sb) {
                uint8_t* bp = raw.data() + sb * 136u;
                const uint16_t dh = pick_dh(0.01f); const float d = wf_f16_to_f32(dh);
                const uint16_t sh = static_cast<uint16_t>(rng() & 0xFFFFu);
                wf_w16(bp, dh); wf_w16(bp + 2, sh);
                for (int i = 0; i < 4; ++i) bp[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int i = 0; i < 128; ++i) bp[8 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>((bp[4 + ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                   static_cast<int>(((sh >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = bp + 8 + ib * 16;
                    for (int j = 0; j < 16; ++j) {
                        out_ref[sb * 256u + ib * 32 + j]      = dl * static_cast<float>(kWfIq4Nl[q[j] & 15u]);
                        out_ref[sb * 256u + ib * 32 + j + 16] = dl * static_cast<float>(kWfIq4Nl[q[j] >> 4]);
                    }
                }
            }
            return raw;
        }
        default: return {};
    }
}

} // namespace

TEST(WgpuMnistAndFormatsTest, QuantizedAll12FormatsNativeKernelsShardingAndSubnormalParity) {
    using namespace llmoo;
    using namespace llmoo::io;

#ifdef LLMOO_BACKEND_WGPU
    {
        WgpuBackend probe;
        if (!probe.hal().is_ready()) {
            GTEST_SKIP() << "WebGPU adapter not available on this host";
        }
        const auto caps = probe.capabilities();
        for (DType dt : {DType::Q2_K, DType::Q3_K, DType::IQ4_NL, DType::IQ4_XS,
                         DType::Q8_0, DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1,
                         DType::Q4_K, DType::Q5_K, DType::Q6_K}) {
            EXPECT_TRUE(caps.has_fast_quant(dt)) << "Missing fast_quant capability for " << dtype_name(dt);
        }
        // Verify all 20 new Q2_K / Q3_K / IQ4_NL / IQ4_XS WGSL shaders are 100% mobile-safe (no raw unpack2x16float / bitcast<i32> / pow)
        const char* new_shaders[] = {
            wgpu_shaders::kEmbeddingQ2_KSplit,   wgpu_shaders::kGemvQ2_KVec4,   wgpu_shaders::kGemmQ2_KTiled32x64,
            wgpu_shaders::kFusedGateUpGemvQ2_K,  wgpu_shaders::kFusedGateUpGemmQ2_K,
            wgpu_shaders::kEmbeddingQ3_KSplit,   wgpu_shaders::kGemvQ3_KVec4,   wgpu_shaders::kGemmQ3_KTiled32x64,
            wgpu_shaders::kFusedGateUpGemvQ3_K,  wgpu_shaders::kFusedGateUpGemmQ3_K,
            wgpu_shaders::kEmbeddingIQ4_NLSplit, wgpu_shaders::kGemvIQ4_NLVec4, wgpu_shaders::kGemmIQ4_NLTiled32x64,
            wgpu_shaders::kFusedGateUpGemvIQ4_NL, wgpu_shaders::kFusedGateUpGemmIQ4_NL,
            wgpu_shaders::kEmbeddingIQ4_XSSplit, wgpu_shaders::kGemvIQ4_XSVec4, wgpu_shaders::kGemmIQ4_XSTiled32x64,
            wgpu_shaders::kFusedGateUpGemvIQ4_XS, wgpu_shaders::kFusedGateUpGemmIQ4_XS,
        };
        for (const char* s : new_shaders) {
            const std::string src(s);
            EXPECT_EQ(src.find("unpack2x16float"), std::string::npos);
            EXPECT_EQ(src.find("bitcast<i32>"), std::string::npos);
            EXPECT_EQ(src.find("bitcast<vec4<i32>>"), std::string::npos);
            EXPECT_EQ(src.find("pow("), std::string::npos);
        }
    }
#endif

    const DType all_12[] = {
        DType::Q8_0, DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1,
        DType::Q2_K, DType::Q3_K, DType::Q4_K, DType::Q5_K, DType::Q6_K,
        DType::IQ4_NL, DType::IQ4_XS,
    };

    const int V = 160, K = 256, N = 128, FF = 128;
    ModelConfig cfg;
    cfg.arch = "quant_all12_test";
    cfg.set("n_embd", K);
    cfg.set("n_vocab", V);
    cfg.set("n_ctx", 128);

    // Graph covers: EMBEDDING -> LINEAR+bias+RESIDUAL_ADD -> FusedGateUpSwiGLU -> FusedGateUpGeGLU -> CONCAT
    ModelIR ir;
    ir.arch_name = "quant_all12_test";
    ir.compute_schedule.enabled = true;
    ir.compute_schedule.prefill_last_token_only = false;
    { OpNode n; n.op = OpType::EMBEDDING; n.in0 = "tokens"; n.weight = "emb.weight"; n.out = "x"; n.layer_idx = 0; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "res_proj.weight"; n.out = "res"; n.layer_idx = 1; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "lin.weight"; n.bias = "lin.bias"; n.out = "lin_y"; n.layer_idx = 2; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::RESIDUAL_ADD; n.in0 = "lin_y"; n.in1 = "res"; n.out = "lin_res"; n.layer_idx = 2; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "wg.weight"; n.out = "g1"; n.layer_idx = 3; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "wu.weight"; n.out = "u1"; n.layer_idx = 3; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::SWIGLU; n.in0 = "g1"; n.in1 = "u1"; n.out = "swiglu_y"; n.layer_idx = 3; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "wg.weight"; n.out = "g2"; n.layer_idx = 4; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "wu.weight"; n.out = "u2"; n.layer_idx = 4; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::GEGLU; n.in0 = "g2"; n.in1 = "u2"; n.out = "geglu_y"; n.layer_idx = 4; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::CONCAT; n.in0 = "lin_res"; n.in1 = "swiglu_y"; n.out = "cat0"; n.layer_idx = 5; ir.ops.push_back(n); }
    { OpNode n; n.op = OpType::CONCAT; n.in0 = "cat0"; n.in1 = "geglu_y"; n.out = "logits"; n.layer_idx = 5; ir.ops.push_back(n); }

    std::vector<float> bias_f32(static_cast<size_t>(N)), res_w_f32(static_cast<size_t>(N * K));
    std::mt19937 brng(4242u);
    std::uniform_real_distribution<float> udist(-0.15f, 0.15f);
    for (float& v : bias_f32)  v = udist(brng);
    for (float& v : res_w_f32) v = udist(brng);

    auto f32_bytes = [](const std::vector<float>& f) {
        std::vector<uint8_t> b(f.size() * sizeof(float));
        std::memcpy(b.data(), f.data(), b.size());
        return b;
    };

    for (DType dt : all_12) {
        SCOPED_TRACE(std::string("BackendQuant=") + dtype_name(dt));
        // Test full normal dynamic range across all 12 formats (subnormal FP16 scales verified separately below!)
        std::vector<float> emb_ref, lin_ref, wg_ref, wu_ref;
        auto emb_raw = wf_make_quant(dt, V,  K, 3101u, emb_ref, /*subnormal_d=*/false);
        auto lin_raw = wf_make_quant(dt, N,  K, 3102u, lin_ref, /*subnormal_d=*/false);
        auto wg_raw  = wf_make_quant(dt, FF, K, 3103u, wg_ref,  /*subnormal_d=*/false);
        auto wu_raw  = wf_make_quant(dt, FF, K, 3104u, wu_ref,  /*subnormal_d=*/false);

        ParsedModel pm_q, pm_ref;
        pm_q.cfg = cfg; pm_ref.cfg = cfg;
        pm_q.tensors.push_back({"emb.weight",      {K, V},  dt,         emb_raw,              {}});
        pm_q.tensors.push_back({"res_proj.weight", {K, N},  DType::F32, f32_bytes(res_w_f32), {}});
        pm_q.tensors.push_back({"lin.weight",      {K, N},  dt,         lin_raw,              {}});
        pm_q.tensors.push_back({"lin.bias",        {N},     DType::F32, f32_bytes(bias_f32),  {}});
        pm_q.tensors.push_back({"wg.weight",       {K, FF}, dt,         wg_raw,               {}});
        pm_q.tensors.push_back({"wu.weight",       {K, FF}, dt,         wu_raw,               {}});

        pm_ref.tensors.push_back({"emb.weight",      {K, V},  DType::F32, f32_bytes(emb_ref),   {}});
        pm_ref.tensors.push_back({"res_proj.weight", {K, N},  DType::F32, f32_bytes(res_w_f32), {}});
        pm_ref.tensors.push_back({"lin.weight",      {K, N},  DType::F32, f32_bytes(lin_ref),   {}});
        pm_ref.tensors.push_back({"lin.bias",        {N},     DType::F32, f32_bytes(bias_f32),  {}});
        pm_ref.tensors.push_back({"wg.weight",       {K, FF}, DType::F32, f32_bytes(wg_ref),    {}});
        pm_ref.tensors.push_back({"wu.weight",       {K, FF}, DType::F32, f32_bytes(wu_ref),    {}});

        auto backend = create_backend();
        if (!backend || !backend->capabilities().supports_op(OpType::CONCAT)) {
            backend = create_cpu_backend();
        }
        auto cpu_ref = create_cpu_backend();
        ModelConfig oc1, oc2; VocabData ov1, ov2; TensorShapeMap sh_q, sh_ref;
        ASSERT_TRUE(backend->load_parsed_model(pm_q, oc1, ov1, sh_q));
        ASSERT_TRUE(cpu_ref->load_parsed_model(pm_ref, oc2, ov2, sh_ref));

#ifdef LLMOO_BACKEND_WGPU
        // Ensure WGPU keeps all 12 formats compressed (never CPU F32 fallback!)
        EXPECT_EQ(sh_q.at("emb.weight").dtype, dt) << dtype_name(dt);
        EXPECT_EQ(sh_q.at("lin.weight").dtype, dt) << dtype_name(dt);
        EXPECT_EQ(sh_q.at("wg.weight").dtype,  dt) << dtype_name(dt);
#endif

        CompiledIR cir_q, cir_ref;
        std::string err;
        ASSERT_TRUE(compile_ir(ir, oc1, sh_q,   backend->capabilities(), cir_q,   &err)) << err;
        ASSERT_TRUE(compile_ir(ir, oc2, sh_ref, cpu_ref->capabilities(), cir_ref, &err)) << err;

        std::vector<int32_t> toks_m1{137};
        std::vector<int32_t> toks_m7{1, 15, 42, 77, 100, 128, 159};
        std::vector<int32_t> toks_m40(40);
        for (int i = 0; i < 40; ++i) toks_m40[static_cast<size_t>(i)] = (i * 7 + 3) % V;

        float err_m1 = 0.0f, err_m7 = 0.0f, err_m40 = 0.0f;
        for (const auto& toks : {toks_m1, toks_m7, toks_m40}) {
            std::vector<float> out_b, out_r;
            ASSERT_TRUE(backend->execute(cir_q, toks, 0, out_b));
            ASSERT_TRUE(cpu_ref->execute(cir_ref, toks, 0, out_r));
            ASSERT_EQ(out_b.size(), out_r.size());
            float mx = 0.0f;
            for (size_t i = 0; i < out_b.size(); ++i) {
                ASSERT_TRUE(std::isfinite(out_b[i]));
                mx = std::max(mx, std::fabs(out_b[i] - out_r[i]));
            }
            if (toks.size() == 1) err_m1 = mx;
            else if (toks.size() == 7) err_m7 = mx;
            else err_m40 = mx;
            EXPECT_LE(mx, 2e-2f) << "Backend=" << backend->name() << " DType=" << dtype_name(dt) << " L=" << toks.size();
        }

        // Verify export_weights_f32 round-trip accuracy on active backend
        std::vector<ExportTensorF32> exp_w;
        ASSERT_TRUE(backend->export_weights_f32(exp_w));
        for (const auto& et : exp_w) {
            if (et.name == "lin.weight") {
                ASSERT_EQ(et.data.size(), lin_ref.size());
                float exp_mx = 0.0f;
                for (size_t i = 0; i < lin_ref.size(); ++i) exp_mx = std::max(exp_mx, std::fabs(et.data[i] - lin_ref[i]));
                EXPECT_LE(exp_mx, 2e-3f) << "export_weights_f32 mismatch for " << dtype_name(dt);
            }
        }

        std::printf("[%s-QuantParity] %-6s | L=1=%.2e | L=7=%.2e | L=40=%.2e | raw=%zu B\n",
                    backend->name(), dtype_name(dt), err_m1, err_m7, err_m40, lin_raw.size());
    }

#ifdef LLMOO_BACKEND_WGPU
    // Forced multi-shard row-sharding + FP16 subnormal d-scale verification for Q2_K, Q3_K, IQ4_NL, IQ4_XS
    // (EMBEDDING + LINEAR + FusedGateUpSwiGLU/GeGLU across normal & Adreno-660-critical subnormal d scales)
    for (DType dt : {DType::Q2_K, DType::Q3_K, DType::IQ4_NL, DType::IQ4_XS}) {
        for (bool subnormal_d : {false, true}) {
            SCOPED_TRACE(std::string("WgpuSharded=") + dtype_name(dt) + (subnormal_d ? "_subnormal" : "_normal"));
            const int Vs = 256, Ks = 256, Ns = 256;
            std::vector<float> emb_ref, lin_ref;
            auto emb_raw = wf_make_quant(dt, Vs, Ks, 4101u, emb_ref, subnormal_d);
            auto lin_raw = wf_make_quant(dt, Ns, Ks, 4102u, lin_ref, subnormal_d);

            ModelIR sir;
            sir.arch_name = "sharded_quant_test";
            sir.compute_schedule.enabled = true;
            sir.compute_schedule.prefill_last_token_only = false;
            { OpNode n; n.op = OpType::EMBEDDING; n.in0 = "tokens"; n.weight = "emb.weight"; n.out = "x"; n.layer_idx = 0; sir.ops.push_back(n); }
            { OpNode n; n.op = OpType::LINEAR; n.in0 = "x"; n.weight = "lin.weight"; n.out = "logits"; n.layer_idx = 1; sir.ops.push_back(n); }

            ModelConfig scfg; scfg.arch = "sharded_quant_test"; scfg.set("n_embd", Ks); scfg.set("n_vocab", Vs); scfg.set("n_ctx", 64);
            ParsedModel pm_s, pm_r;
            pm_s.cfg = scfg; pm_r.cfg = scfg;
            pm_s.tensors.push_back({"emb.weight", {Ks, Vs}, dt, emb_raw, {}});
            pm_s.tensors.push_back({"lin.weight", {Ks, Ns}, dt, lin_raw, {}});
            pm_r.tensors.push_back({"emb.weight", {Ks, Vs}, DType::F32, f32_bytes(emb_ref), {}});
            pm_r.tensors.push_back({"lin.weight", {Ks, Ns}, DType::F32, f32_bytes(lin_ref), {}});

            WgpuBackend wgpu;
            wgpu.set_max_weight_shard_bytes(8192u); // forces 4 shards of 64 rows each!
            auto cpu_ref = create_cpu_backend();
            ModelConfig oc1, oc2; VocabData ov1, ov2; TensorShapeMap sh1, sh2;
            ASSERT_TRUE(wgpu.load_parsed_model(pm_s, oc1, ov1, sh1));
            ASSERT_TRUE(cpu_ref->load_parsed_model(pm_r, oc2, ov2, sh2));
            EXPECT_EQ(sh1.at("emb.weight").dtype, dt);
            EXPECT_EQ(sh1.at("lin.weight").dtype, dt);

            CompiledIR c1, c2; std::string err;
            ASSERT_TRUE(compile_ir(sir, oc1, sh1, wgpu.capabilities(),     c1, &err)) << err;
            ASSERT_TRUE(compile_ir(sir, oc2, sh2, cpu_ref->capabilities(), c2, &err)) << err;

            std::vector<int32_t> high_toks_m1{251};
            std::vector<int32_t> high_toks_m40(40);
            for (int i = 0; i < 40; ++i) high_toks_m40[static_cast<size_t>(i)] = (i * 6 + 19) % Vs;
            for (const auto& toks : {high_toks_m1, high_toks_m40}) {
                std::vector<float> og, orf;
                ASSERT_TRUE(wgpu.execute(c1, toks, 0, og));
                ASSERT_TRUE(cpu_ref->execute(c2, toks, 0, orf));
                ASSERT_EQ(og.size(), orf.size());
                float mx = 0.0f, ref_max = 0.0f;
                for (size_t i = 0; i < og.size(); ++i) {
                    mx      = std::max(mx, std::fabs(og[i] - orf[i]));
                    ref_max = std::max(ref_max, std::fabs(orf[i]));
                }
                EXPECT_GT(ref_max, 0.0f);
                const float tol = subnormal_d ? std::max(1e-6f, ref_max * 1e-3f) : 2e-2f;
                EXPECT_LE(mx, tol) << "WGPU sharded mismatch for " << dtype_name(dt)
                                   << (subnormal_d ? " (subnormal)" : " (normal)") << " L=" << toks.size();
            }
        }
    }
#endif
}
