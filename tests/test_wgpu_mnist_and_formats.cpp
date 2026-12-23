#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/llmoo.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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
