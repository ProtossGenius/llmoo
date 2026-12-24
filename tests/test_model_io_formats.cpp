#include "llmoo/llmoo.hpp"
#include "llmoo/data/mnist_dataset.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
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

llmoo::ModelSpec make_mlp_spec() {
    return {
        {"fc1.weight", {"in_dim",  "hidden1"}, llmoo::InitType::HeNormal},
        {"fc1.bias",   {"hidden1"},            llmoo::InitType::Zeros},
        {"fc2.weight", {"hidden1", "hidden2"}, llmoo::InitType::HeNormal},
        {"fc2.bias",   {"hidden2"},            llmoo::InitType::Zeros},
        {"fc3.weight", {"hidden2", "n_cls"},   llmoo::InitType::HeNormal},
        {"fc3.bias",   {"n_cls"},              llmoo::InitType::Zeros},
    };
}

} // namespace

TEST(ModelIoFormatsTest, FormatParsingAndDetection) {
    using namespace llmoo::io;
    EXPECT_EQ(parse_model_format("auto"),        ModelFileFormat::Auto);
    EXPECT_EQ(parse_model_format("GGUF"),        ModelFileFormat::GGUF);
    EXPECT_EQ(parse_model_format("safetensors"), ModelFileFormat::Safetensors);
    EXPECT_EQ(parse_model_format("llama2c"),     ModelFileFormat::Llama2C);
    EXPECT_EQ(parse_model_format("bin"),         ModelFileFormat::Llama2C);
    EXPECT_EQ(parse_model_format("llmoo"),       ModelFileFormat::LlmooNative);

    EXPECT_STREQ(model_format_name(ModelFileFormat::GGUF),        "gguf");
    EXPECT_STREQ(model_format_name(ModelFileFormat::Safetensors), "safetensors");
    EXPECT_STREQ(model_format_name(ModelFileFormat::Llama2C),     "llama2c");
    EXPECT_STREQ(model_format_name(ModelFileFormat::LlmooNative), "llmoo");

    EXPECT_EQ(detect_model_format_from_path("/nonexistent/model.gguf"),        ModelFileFormat::GGUF);
    EXPECT_EQ(detect_model_format_from_path("/nonexistent/model.safetensors"), ModelFileFormat::Safetensors);
    EXPECT_EQ(detect_model_format_from_path("/nonexistent/model.bin"),         ModelFileFormat::Llama2C);
    EXPECT_EQ(detect_model_format_from_path("/nonexistent/model.llmoo"),       ModelFileFormat::LlmooNative);
}

TEST(ModelIoFormatsTest, MlpRoundTripGgufSafetensorsAndLlmooNativeFileAndMemory) {
    using namespace llmoo::io;

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 16);
    cfg.set("hidden1", 12);
    cfg.set("hidden2", 8);
    cfg.set("n_cls", 4);

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, make_mlp_spec(), 1234));

    std::vector<float> inp(2 * 16, 0.0f);
    for (size_t i = 0; i < inp.size(); ++i) inp[i] = 0.1f * static_cast<float>((i % 9) - 4);
    std::vector<float> ref_logits;
    ASSERT_TRUE(model.forward_batch(inp, 2, ref_logits));
    ASSERT_EQ(ref_logits.size(), 8u);

    const std::pair<ModelFileFormat, std::string> cases[] = {
        {ModelFileFormat::GGUF,        "/tmp/llmoo_io_test_mlp.gguf"},
        {ModelFileFormat::Safetensors, "/tmp/llmoo_io_test_mlp.safetensors"},
        {ModelFileFormat::LlmooNative, "/tmp/llmoo_io_test_mlp.llmoo"},
    };

    for (const auto& [fmt, path] : cases) {
        std::filesystem::remove(path);

        // 1. File save & reload
        ASSERT_TRUE(model.save(path.c_str(), fmt)) << model_format_name(fmt);
        EXPECT_EQ(detect_model_format_from_path(path), fmt);

        llmoo::Model from_file;
        ASSERT_TRUE(from_file.init(path.c_str())) << model_format_name(fmt);
        std::vector<float> file_logits;
        ASSERT_TRUE(from_file.forward_batch(inp, 2, file_logits));
        ASSERT_EQ(file_logits.size(), ref_logits.size());
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            EXPECT_NEAR(file_logits[i], ref_logits[i], 1e-5f) << "file format=" << model_format_name(fmt) << " i=" << i;
        }

        // 2. Memory save & reload (zero POSIX file I/O)
        std::vector<uint8_t> mem_bytes;
        std::string err;
        ASSERT_TRUE(model.save_to_memory(fmt, mem_bytes, &err)) << err;
        EXPECT_EQ(detect_model_format_from_bytes(mem_bytes.data(), mem_bytes.size()), fmt);

        llmoo::Model from_mem;
        ASSERT_TRUE(from_mem.init_from_memory(mem_bytes.data(), mem_bytes.size())) << model_format_name(fmt);
        std::vector<float> mem_logits;
        ASSERT_TRUE(from_mem.forward_batch(inp, 2, mem_logits));
        ASSERT_EQ(mem_logits.size(), ref_logits.size());
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            EXPECT_NEAR(mem_logits[i], ref_logits[i], 1e-5f) << "mem format=" << model_format_name(fmt) << " i=" << i;
        }

        std::filesystem::remove(path);
    }
}

TEST(ModelIoFormatsTest, Llama2CStories260KLoadGenerateAndAllFormatParity) {
    using namespace llmoo::io;

    const std::string bin_path = asset_path("web/assets/llama2c/stories260K.bin");
    const std::string tok_path = asset_path("web/assets/llama2c/tokenizer.bin");
    ASSERT_TRUE(std::filesystem::exists(bin_path)) << "Missing " << bin_path;
    ASSERT_TRUE(std::filesystem::exists(tok_path)) << "Missing " << tok_path;

    EXPECT_EQ(detect_model_format_from_path(bin_path), ModelFileFormat::Llama2C);

    // 1. Direct ParsedModel load check
    ParsedModel parsed;
    std::string err;
    ASSERT_TRUE(load_model_file(bin_path, 256, parsed, &err)) << err;
    EXPECT_EQ(parsed.format, ModelFileFormat::Llama2C);
    EXPECT_EQ(parsed.cfg.arch, "llama2c");
    EXPECT_EQ(parsed.cfg.get_int("n_embd"), 64);
    EXPECT_EQ(parsed.cfg.get_int("n_ff"), 172);
    EXPECT_EQ(parsed.cfg.get_int("n_layer"), 5);
    EXPECT_EQ(parsed.cfg.get_int("n_head"), 8);
    EXPECT_EQ(parsed.cfg.get_int("n_head_kv"), 4);
    EXPECT_EQ(parsed.cfg.get_int("n_vocab"), 512);
    EXPECT_NEAR(parsed.cfg.get_float("rope_freq_base"), 10000.0f, 1e-3f);
    EXPECT_NEAR(parsed.cfg.get_float("rms_norm_eps"), 1e-5f, 1e-7f);
    EXPECT_EQ(parsed.vocab.tokens.size(), 512u);
    EXPECT_EQ(parsed.vocab.scores.size(), 512u);
    EXPECT_EQ(parsed.vocab.bos_id, 1);
    EXPECT_EQ(parsed.vocab.eos_id, 2);

    // 2. End-to-end Model::init + coherent story generation on active backend (CPU / MLX)
    llmoo::Model model;
    ASSERT_TRUE(model.init(bin_path.c_str(), 256));
    model.set_generation_params(0.0f, 40);

    const auto prompt_ids = model.encode(llmoo::String("Once upon a time"));
    EXPECT_EQ(prompt_ids, (std::vector<int32_t>{1, 403, 407, 261, 378}));

    llmoo::String gen_text;
    std::vector<int32_t> gen_tokens;
    model.generate(llmoo::String("Once upon a time"), gen_text, &gen_tokens);
    ASSERT_GE(gen_tokens.size(), 20u);
    const std::string out_s(gen_text.c_str(), gen_text.size());
    EXPECT_NE(out_s.find("there was a little"), std::string::npos) << "Unexpected stories260K output: " << out_s;

    // Reference prefill logits
    std::vector<float> ref_logits;
    model.reset_caches();
    ASSERT_TRUE(model.forward_tokens(prompt_ids, 0, ref_logits));
    ASSERT_EQ(ref_logits.size(), 512u);

    // 3. Pure in-memory load of stories260K.bin + tokenizer.bin
    {
        auto bin_bytes = read_all_bytes(bin_path);
        auto tok_bytes = read_all_bytes(tok_path);
        ASSERT_FALSE(bin_bytes.empty());
        ASSERT_FALSE(tok_bytes.empty());
        EXPECT_EQ(detect_model_format_from_bytes(bin_bytes.data(), bin_bytes.size()), ModelFileFormat::Llama2C);

        llmoo::Model mem_model;
        ASSERT_TRUE(mem_model.init_from_memory(bin_bytes.data(), bin_bytes.size(), "", 256,
                                               tok_bytes.data(), tok_bytes.size(), "stories260K.bin"));
        mem_model.set_generation_params(0.0f, 40);
        llmoo::String mem_out;
        mem_model.generate(llmoo::String("Once upon a time"), mem_out);
        EXPECT_EQ(std::string(mem_out.c_str()), out_s);
    }

    // 4. Cross-format export & reload parity: Llama2C -> GGUF / Safetensors / LlmooNative / Llama2C (.bin)
    const std::pair<ModelFileFormat, std::string> exports[] = {
        {ModelFileFormat::GGUF,        "/tmp/llmoo_stories_roundtrip.gguf"},
        {ModelFileFormat::Safetensors, "/tmp/llmoo_stories_roundtrip.safetensors"},
        {ModelFileFormat::LlmooNative, "/tmp/llmoo_stories_roundtrip.llmoo"},
        {ModelFileFormat::Llama2C,     "/tmp/llmoo_stories_roundtrip.bin"},
    };
    for (const auto& [fmt, path] : exports) {
        std::filesystem::remove(path);
        ASSERT_TRUE(model.save(path.c_str(), fmt)) << model_format_name(fmt);
        EXPECT_EQ(detect_model_format_from_path(path), fmt);

        if (fmt == ModelFileFormat::Llama2C) {
            // Verify exported .bin reloads via load_model_memory with tok_bytes and produces identical logits & story!
            auto exp_bin = read_all_bytes(path);
            auto tok_bytes = read_all_bytes(tok_path);
            llmoo::Model reloaded;
            ASSERT_TRUE(reloaded.init_from_memory(exp_bin.data(), exp_bin.size(), "", 256,
                                                  tok_bytes.data(), tok_bytes.size(), path));
            std::vector<float> logits;
            reloaded.reset_caches();
            ASSERT_TRUE(reloaded.forward_tokens(prompt_ids, 0, logits));
            ASSERT_EQ(logits.size(), ref_logits.size());
            for (size_t i = 0; i < ref_logits.size(); ++i) {
                EXPECT_NEAR(logits[i], ref_logits[i], 1e-4f) << "llama2c export logit mismatch at " << i;
            }
            reloaded.set_generation_params(0.0f, 40);
            llmoo::String rel_out;
            reloaded.generate(llmoo::String("Once upon a time"), rel_out);
            EXPECT_EQ(std::string(rel_out.c_str()), out_s);
        } else {
            llmoo::Model reloaded;
            ASSERT_TRUE(reloaded.init(path.c_str(), 256)) << model_format_name(fmt);
            std::vector<float> logits;
            reloaded.reset_caches();
            ASSERT_TRUE(reloaded.forward_tokens(prompt_ids, 0, logits));
            ASSERT_EQ(logits.size(), ref_logits.size());
            for (size_t i = 0; i < ref_logits.size(); ++i) {
                EXPECT_NEAR(logits[i], ref_logits[i], 1e-4f) << "format=" << model_format_name(fmt) << " i=" << i;
            }
            reloaded.set_generation_params(0.0f, 40);
            llmoo::String rel_out;
            reloaded.generate(llmoo::String("Once upon a time"), rel_out);
            EXPECT_EQ(std::string(rel_out.c_str()), out_s) << "format=" << model_format_name(fmt);
        }
        std::filesystem::remove(path);
    }
}

TEST(ModelIoFormatsTest, Llama2CAk42V1AndV2HeadersLoadCleanly) {
    using namespace llmoo::io;

    // Build minimal synthetic ak42 v1 (F32, untied) and v2 (Q8_0, group_size=4, tied) buffers
    const int32_t dim = 8, hidden = 16, n_layers = 1, n_heads = 2, n_kv_heads = 2, vocab = 12, seq_len = 16;

    // v1 untied
    {
        std::vector<uint8_t> buf(256, 0);
        uint32_t magic = 0x616b3432u;
        int32_t  ver   = 1;
        uint8_t  shared = 0;
        std::memcpy(buf.data() + 0,  &magic, 4);
        std::memcpy(buf.data() + 4,  &ver, 4);
        std::memcpy(buf.data() + 8,  &dim, 4);
        std::memcpy(buf.data() + 12, &hidden, 4);
        std::memcpy(buf.data() + 16, &n_layers, 4);
        std::memcpy(buf.data() + 20, &n_heads, 4);
        std::memcpy(buf.data() + 24, &n_kv_heads, 4);
        std::memcpy(buf.data() + 28, &vocab, 4);
        std::memcpy(buf.data() + 32, &seq_len, 4);
        buf[36] = shared;

        const size_t n_floats =
            dim + dim + dim + vocab * dim +
            dim * dim + dim * dim + dim * dim + dim * dim +
            dim * hidden + hidden * dim + dim * hidden +
            vocab * dim;
        std::vector<float> weights(n_floats, 0.05f);
        const size_t old_sz = buf.size();
        buf.resize(old_sz + weights.size() * sizeof(float));
        std::memcpy(buf.data() + old_sz, weights.data(), weights.size() * sizeof(float));

        EXPECT_EQ(detect_model_format_from_bytes(buf.data(), buf.size()), ModelFileFormat::Llama2C);
        ParsedModel parsed;
        std::string err;
        ASSERT_TRUE(load_model_memory(buf.data(), buf.size(), 32, parsed, &err)) << err;
        EXPECT_EQ(parsed.cfg.arch, "llama2c");
        EXPECT_FALSE(parsed.cfg.get_bool("tie_word_embeddings"));
        EXPECT_TRUE(parsed.weight_shapes.count("output.weight") > 0);
        EXPECT_TRUE(parsed.weight_shapes.count("token_embd.weight") > 0);
    }

    // v2 Q8_0 tied (group_size = 4)
    {
        std::vector<uint8_t> buf(256, 0);
        uint32_t magic = 0x616b3432u;
        int32_t  ver   = 2;
        uint8_t  shared = 1;
        int32_t  gs = 4;
        std::memcpy(buf.data() + 0,  &magic, 4);
        std::memcpy(buf.data() + 4,  &ver, 4);
        std::memcpy(buf.data() + 8,  &dim, 4);
        std::memcpy(buf.data() + 12, &hidden, 4);
        std::memcpy(buf.data() + 16, &n_layers, 4);
        std::memcpy(buf.data() + 20, &n_heads, 4);
        std::memcpy(buf.data() + 24, &n_kv_heads, 4);
        std::memcpy(buf.data() + 28, &vocab, 4);
        std::memcpy(buf.data() + 32, &seq_len, 4);
        buf[36] = shared;
        std::memcpy(buf.data() + 37, &gs, 4);

        auto append_f32 = [&](size_t n, float val) {
            std::vector<float> v(n, val);
            const auto* p = reinterpret_cast<const uint8_t*>(v.data());
            buf.insert(buf.end(), p, p + v.size() * sizeof(float));
        };
        auto append_q8 = [&](size_t n, int8_t qval, float sval) {
            std::vector<int8_t> q(n, qval);
            std::vector<float>  s(n / static_cast<size_t>(gs), sval);
            buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(q.data()),
                       reinterpret_cast<const uint8_t*>(q.data()) + q.size());
            buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(s.data()),
                       reinterpret_cast<const uint8_t*>(s.data()) + s.size() * sizeof(float));
        };
        append_f32(dim, 1.0f); // attn_norm
        append_f32(dim, 1.0f); // ffn_norm
        append_f32(dim, 1.0f); // output_norm
        append_q8(vocab * dim, 2, 0.25f);   // token_embd -> 0.5f
        append_q8(dim * dim, 1, 0.1f);      // wq
        append_q8(dim * dim, 1, 0.1f);      // wk
        append_q8(dim * dim, 1, 0.1f);      // wv
        append_q8(dim * dim, 1, 0.1f);      // wo
        append_q8(dim * hidden, 1, 0.1f);   // w1
        append_q8(hidden * dim, 1, 0.1f);   // w2
        append_q8(dim * hidden, 1, 0.1f);   // w3

        ParsedModel parsed;
        std::string err;
        ASSERT_TRUE(load_model_memory(buf.data(), buf.size(), 32, parsed, &err)) << err;
        EXPECT_TRUE(parsed.cfg.get_bool("tie_word_embeddings"));
        bool found_emb = false;
        for (const auto& t : parsed.tensors) {
            if (t.name == "token_embd.weight") {
                found_emb = true;
                std::vector<float> f;
                ASSERT_TRUE(decode_tensor_f32(t, f));
                ASSERT_EQ(f.size(), static_cast<size_t>(vocab * dim));
                EXPECT_NEAR(f[0], 0.5f, 1e-6f);
            }
        }
        EXPECT_TRUE(found_emb);
    }
}

TEST(ModelIoFormatsTest, TrainConfigSaveFormatCheckpoints) {
    const std::string base_path = "/tmp/llmoo_ckpt_fmt_test.gguf";
    const std::string best_st   = "/tmp/llmoo_ckpt_fmt_test.best.safetensors";
    const std::string latest_st = "/tmp/llmoo_ckpt_fmt_test.latest.safetensors";
    std::filesystem::remove(base_path);
    std::filesystem::remove(best_st);
    std::filesystem::remove(latest_st);

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 8);
    cfg.set("hidden1", 16);
    cfg.set("hidden2", 8);
    cfg.set("n_cls", 4);

    llmoo::Model model;
    ASSERT_TRUE(model.init(cfg, make_mlp_spec(), base_path, llmoo::BackupPolicy::best_and_latest(), 42));

    std::vector<float>   xs(32 * 8, 0.25f);
    std::vector<int32_t> ys(32, 0);
    for (int i = 0; i < 32; ++i) ys[static_cast<size_t>(i)] = i % 4;
    llmoo::DatasetView ds{xs.data(), ys.data(), 32, 8};

    llmoo::TrainConfig tcfg;
    tcfg.epochs      = 2;
    tcfg.batch_size  = 16;
    tcfg.lr          = 1e-3f;
    tcfg.save_format = "safetensors";
    ASSERT_TRUE(model.train(ds, tcfg));

    EXPECT_TRUE(std::filesystem::exists(best_st));
    EXPECT_TRUE(std::filesystem::exists(latest_st));
    EXPECT_EQ(llmoo::io::detect_model_format_from_path(best_st), llmoo::io::ModelFileFormat::Safetensors);

    llmoo::Model reloaded;
    ASSERT_TRUE(reloaded.init(latest_st.c_str()));

    std::filesystem::remove(base_path);
    std::filesystem::remove(best_st);
    std::filesystem::remove(latest_st);
}

TEST(ModelIoFormatsTest, MnistSubsetAssetsLoadAndConvergeOver90Percent) {
    const std::filesystem::path subset_dir = asset_path("web/assets/mnist_subset");
    ASSERT_TRUE(std::filesystem::exists(subset_dir / "train-images-idx3-ubyte"));
    ASSERT_TRUE(std::filesystem::exists(subset_dir / "t10k-images-idx3-ubyte"));

    auto train_ds = llmoo::data::MnistDataset::load_training_set(subset_dir);
    auto test_ds  = llmoo::data::MnistDataset::load_test_set(subset_dir);
    ASSERT_GE(train_ds.size(), 1000u);
    ASSERT_GE(test_ds.size(), 200u);

    std::vector<float>   tr_x, te_x;
    std::vector<int32_t> tr_y, te_y;
    train_ds.to_flat_arrays(tr_x, tr_y);
    test_ds.to_flat_arrays(te_x, te_y);
    llmoo::DatasetView tr_view{tr_x.data(), tr_y.data(), static_cast<int>(train_ds.size()), train_ds.feature_dim()};
    llmoo::DatasetView te_view{te_x.data(), te_y.data(), static_cast<int>(test_ds.size()), test_ds.feature_dim()};

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 784);
    cfg.set("hidden1", 128);
    cfg.set("hidden2", 64);
    cfg.set("n_cls", 10);

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, make_mlp_spec(), 42));

    llmoo::TrainConfig tcfg;
    tcfg.epochs       = 15;
    tcfg.batch_size   = 64;
    tcfg.lr           = 2e-3f;
    tcfg.weight_decay = 1e-4f;
    tcfg.optimizer    = llmoo::OptimizerType::AdamW;
    tcfg.shuffle      = true;
    tcfg.seed         = 42;
    ASSERT_TRUE(model.train(tr_view, tcfg));

    llmoo::TrainMetrics eval_m{};
    ASSERT_TRUE(model.evaluate(te_view, 64, eval_m));
    EXPECT_GE(eval_m.accuracy, 0.90) << "MNIST subset test accuracy=" << (eval_m.accuracy * 100.0) << "%";
}

TEST(ModelIoFormatsTest, SafetensorsHfNameNormalizationAndPyTorchShapeOrder) {
    using namespace llmoo::io;

    // Construct a minimal HF-style Safetensors buffer (PyTorch shape [out=4, in=8]) without llmoo metadata
    nlohmann::json hdr = {
        {"model.embed_tokens.weight", {
            {"dtype", "F32"},
            {"shape", {4, 8}},
            {"data_offsets", {0, 4 * 8 * 4}},
        }},
        {"model.layers.0.self_attn.q_proj.weight", {
            {"dtype", "F32"},
            {"shape", {8, 8}},
            {"data_offsets", {4 * 8 * 4, (4 * 8 + 8 * 8) * 4}},
        }},
        {"model.norm.weight", {
            {"dtype", "F32"},
            {"shape", {8}},
            {"data_offsets", {(4 * 8 + 8 * 8) * 4, (4 * 8 + 8 * 8 + 8) * 4}},
        }},
    };
    const std::string hdr_str = hdr.dump();
    std::vector<uint8_t> buf(8 + hdr_str.size() + (4 * 8 + 8 * 8 + 8) * sizeof(float), 0);
    const uint64_t hlen = hdr_str.size();
    std::memcpy(buf.data(), &hlen, 8);
    std::memcpy(buf.data() + 8, hdr_str.data(), hdr_str.size());

    ParsedModel parsed;
    std::string err;
    ASSERT_TRUE(load_model_memory(buf.data(), buf.size(), 64, parsed, &err)) << err;
    EXPECT_EQ(parsed.format, ModelFileFormat::Safetensors);
    ASSERT_TRUE(parsed.weight_shapes.count("token_embd.weight") > 0);
    ASSERT_TRUE(parsed.weight_shapes.count("blk.0.attn_q.weight") > 0);
    ASSERT_TRUE(parsed.weight_shapes.count("output_norm.weight") > 0);
    // PyTorch [out=4, in=8] -> llmoo [in=8, out=4]
    EXPECT_EQ(parsed.weight_shapes.at("token_embd.weight").dims, (std::vector<int64_t>{8, 4}));
    EXPECT_EQ(parsed.weight_shapes.at("blk.0.attn_q.weight").dims, (std::vector<int64_t>{8, 8}));
    EXPECT_EQ(parsed.weight_shapes.at("output_norm.weight").dims, (std::vector<int64_t>{8}));
}

TEST(ModelIoFormatsTest, QuantizedTensorDecodeParityF16Bf16Q80Q40) {
    using namespace llmoo::io;

    // 1. F16: 1.0f = 0x3C00, -2.0f = 0xC000
    {
        RawTensorData t;
        t.name  = "f16_t";
        t.dims  = {2};
        t.dtype = llmoo::DType::F16;
        uint16_t vals[2] = {0x3C00u, 0xC000u};
        t.bytes.resize(4);
        std::memcpy(t.bytes.data(), vals, 4);
        std::vector<float> out;
        ASSERT_TRUE(decode_tensor_f32(t, out));
        ASSERT_EQ(out.size(), 2u);
        EXPECT_NEAR(out[0], 1.0f, 1e-6f);
        EXPECT_NEAR(out[1], -2.0f, 1e-6f);
    }

    // 2. BF16: 1.5f = 0x3FC0, -0.5f = 0xBF00
    {
        RawTensorData t;
        t.name  = "bf16_t";
        t.dims  = {2};
        t.dtype = llmoo::DType::BF16;
        uint16_t vals[2] = {0x3FC0u, 0xBF00u};
        t.bytes.resize(4);
        std::memcpy(t.bytes.data(), vals, 4);
        std::vector<float> out;
        ASSERT_TRUE(decode_tensor_f32(t, out));
        ASSERT_EQ(out.size(), 2u);
        EXPECT_NEAR(out[0], 1.5f, 1e-6f);
        EXPECT_NEAR(out[1], -0.5f, 1e-6f);
    }

    // 3. Q8_0: 1 block of 32 elems, scale=0.5 (fp16 0x3800), qs[i] = i - 16
    {
        RawTensorData t;
        t.name  = "q8_t";
        t.dims  = {32};
        t.dtype = llmoo::DType::Q8_0;
        t.bytes.resize(34);
        uint16_t d = 0x3800u; // 0.5f
        std::memcpy(t.bytes.data(), &d, 2);
        for (int i = 0; i < 32; ++i) t.bytes[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
        std::vector<float> out;
        ASSERT_TRUE(decode_tensor_f32(t, out));
        ASSERT_EQ(out.size(), 32u);
        for (int i = 0; i < 32; ++i) {
            EXPECT_NEAR(out[static_cast<size_t>(i)], 0.5f * static_cast<float>(i - 16), 1e-6f);
        }
    }

    // 4. Q4_0: 1 block of 32 elems, scale=1.0 (fp16 0x3C00), low nibble=9 (+1), high nibble=6 (-2)
    {
        RawTensorData t;
        t.name  = "q4_t";
        t.dims  = {32};
        t.dtype = llmoo::DType::Q4_0;
        t.bytes.resize(18);
        uint16_t d = 0x3C00u; // 1.0f
        std::memcpy(t.bytes.data(), &d, 2);
        for (int j = 0; j < 16; ++j) t.bytes[2 + j] = static_cast<uint8_t>((6u << 4) | 9u);
        std::vector<float> out;
        ASSERT_TRUE(decode_tensor_f32(t, out));
        ASSERT_EQ(out.size(), 32u);
        for (int j = 0; j < 16; ++j) {
            EXPECT_NEAR(out[static_cast<size_t>(j)], 1.0f, 1e-6f);
            EXPECT_NEAR(out[static_cast<size_t>(j + 16)], -2.0f, 1e-6f);
        }
    }
}

TEST(ModelIoFormatsTest, MlxAffine4BitAnd8BitSafetensorsAndStreamingLoad) {
    using namespace llmoo::io;

    auto make_mlx_st = [](int bits, int gs, int out_f, int in_f, const std::string& sc_dt) {
        const int vals_per_u32 = 32 / bits;
        const int packed_in = in_f / vals_per_u32;
        const int n_groups  = in_f / gs;
        std::vector<uint32_t> w_u32(static_cast<size_t>(out_f * packed_in), 0u);
        std::vector<uint16_t> sc_u16(static_cast<size_t>(out_f * n_groups), 0u);
        std::vector<uint16_t> bi_u16(static_cast<size_t>(out_f * n_groups), 0u);
        const uint16_t sc_val = (sc_dt == "BF16") ? 0x3E80u : 0x3400u; // 0.25 in BF16 or F16
        const uint16_t bi_val = (sc_dt == "BF16") ? 0xBF80u : 0xBC00u; // -1.0 in BF16 or F16
        for (size_t i = 0; i < sc_u16.size(); ++i) {
            sc_u16[i] = sc_val;
            bi_u16[i] = bi_val;
        }
        const uint32_t qmax = (bits == 4) ? 15u : 255u;
        for (int r = 0; r < out_f; ++r) {
            for (int c = 0; c < in_f; ++c) {
                const uint32_t q = static_cast<uint32_t>((r * 3 + c) % (qmax + 1u));
                w_u32[static_cast<size_t>(r * packed_in + c / vals_per_u32)] |=
                    (q << static_cast<uint32_t>((c % vals_per_u32) * bits));
            }
        }
        const size_t wb = w_u32.size() * 4u;
        const size_t sb = sc_u16.size() * 2u;
        const size_t bb = bi_u16.size() * 2u;
        nlohmann::json hdr = {
            {"__metadata__", {
                {"quantization", nlohmann::json{{"bits", bits}, {"group_size", gs}, {"mode", "affine"}}.dump()}
            }},
            {"proj.weight", {{"dtype", "U32"}, {"shape", {out_f, packed_in}}, {"data_offsets", {0, wb}}}},
            {"proj.scales", {{"dtype", sc_dt}, {"shape", {out_f, n_groups}},  {"data_offsets", {wb, wb + sb}}}},
            {"proj.biases", {{"dtype", sc_dt}, {"shape", {out_f, n_groups}},  {"data_offsets", {wb + sb, wb + sb + bb}}}},
        };
        std::string hs = hdr.dump();
        std::vector<uint8_t> buf(8 + hs.size() + wb + sb + bb, 0);
        const uint64_t hl = hs.size();
        std::memcpy(buf.data(), &hl, 8);
        std::memcpy(buf.data() + 8, hs.data(), hs.size());
        std::memcpy(buf.data() + 8 + hs.size(), w_u32.data(), wb);
        std::memcpy(buf.data() + 8 + hs.size() + wb, sc_u16.data(), sb);
        std::memcpy(buf.data() + 8 + hs.size() + wb + sb, bi_u16.data(), bb);
        return buf;
    };

    for (int bits : {8, 4}) {
        const int gs = (bits == 8) ? 64 : 32;
        const auto buf = make_mlx_st(bits, gs, 4, 64, bits == 8 ? "BF16" : "F16");

        // 1. Metadata-only inspect
        ParsedModel meta;
        std::string err;
        ASSERT_TRUE(inspect_model_metadata_memory(buf.data(), buf.size(), meta, &err)) << err;
        ASSERT_EQ(meta.weight_shapes.count("proj.weight"), 1u);
        EXPECT_EQ(meta.weight_shapes.at("proj.weight").dims, (std::vector<int64_t>{64, 4}));
        EXPECT_EQ(meta.weight_shapes.at("proj.weight").dtype, bits == 4 ? llmoo::DType::Q4_0 : llmoo::DType::Q8_0);

        // 2. Full load + decode_tensor_f32 parity
        ParsedModel full;
        ASSERT_TRUE(load_model_memory(buf.data(), buf.size(), 64, full, &err)) << err;
        ASSERT_EQ(full.tensors.size(), 1u);
        EXPECT_TRUE(full.tensors[0].mlx_affine.enabled);
        EXPECT_EQ(full.tensors[0].mlx_affine.bits, bits);
        EXPECT_EQ(full.tensors[0].mlx_affine.group_size, gs);
        std::vector<float> f32;
        ASSERT_TRUE(decode_tensor_f32(full.tensors[0], f32, &err)) << err;
        ASSERT_EQ(f32.size(), static_cast<size_t>(4 * 64));
        const uint32_t qmax = (bits == 4) ? 15u : 255u;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 64; ++c) {
                const float ref = 0.25f * static_cast<float>((r * 3 + c) % (qmax + 1u)) - 1.0f;
                EXPECT_NEAR(f32[static_cast<size_t>(r * 64 + c)], ref, 1e-5f);
            }
        }
    }
}

TEST(ModelIoFormatsTest, GgufExtraQuantsQ5KQ51Q2KQ3KQ8KDecodeToF16) {
    using namespace llmoo::io;

    // Build a GGUF v3 file in memory containing raw GGML types:
    // Q5_1 (7, 24B/32), Q2_K (10, 84B/256), Q3_K (11, 110B/256), Q5_K (13, 176B/256), Q8_K (15, 292B/256)
    std::vector<uint8_t> gguf;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        gguf.insert(gguf.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_str = [&](const std::string& s) { push_u64(s.size()); push_bytes(s.data(), s.size()); };

    // Construct payloads with exact known reference values
    // 1. Q5_1 (32 elems, 24 bytes): d=0.5 (0x3800), m=-1.0 (0xBC00), qh=0xFFFF0000 (upper 16 have bit4=1), qs=0x32 (lo=2, hi=3)
    //    -> elems[0..15] = 2 * 0.5 - 1.0 = 0.0; elems[16..31] = (3 + 16) * 0.5 - 1.0 = 8.5
    std::vector<uint8_t> q51(24, 0);
    {
        uint16_t d = 0x3800u, m = 0xBC00u;
        uint32_t qh = 0xFFFF0000u;
        std::memcpy(q51.data() + 0, &d, 2);
        std::memcpy(q51.data() + 2, &m, 2);
        std::memcpy(q51.data() + 4, &qh, 4);
        std::fill(q51.begin() + 8, q51.end(), static_cast<uint8_t>(0x32u));
    }

    // 2. Q5_K (256 elems, 176 bytes): d=0.25 (0x3400), dmin=0.5 (0x3800), sc=2, m=1 for all sub-blocks,
    //    qh=0xFF (all high bits set => +16), qs=0x21 (lo=1 => q=17, hi=2 => q=18)
    //    -> even 32-blocks: 0.25*2*17 - 0.5*1 = 8.0; odd 32-blocks: 0.25*2*18 - 0.5*1 = 8.5
    std::vector<uint8_t> q5k(176, 0);
    {
        uint16_t d = 0x3400u, dmin = 0x3800u;
        std::memcpy(q5k.data() + 0, &d, 2);
        std::memcpy(q5k.data() + 2, &dmin, 2);
        for (int j = 0; j < 4; ++j) {
            q5k[4 + j]     = 2u;
            q5k[4 + j + 4] = 1u;
            q5k[4 + j + 8] = static_cast<uint8_t>(2u | (1u << 4));
        }
        std::fill(q5k.begin() + 16, q5k.begin() + 48, static_cast<uint8_t>(0xFFu));
        std::fill(q5k.begin() + 48, q5k.end(), static_cast<uint8_t>(0x21u));
    }

    // 3. Q2_K (256 elems, 84 bytes): scales=0x12 (sc=2, m=1), qs=0x55 (all 2-bit quants=1), d=1.0 (0x3C00), dmin=0.5 (0x3800)
    //    -> all 256 elems = 1.0*2*1 - 0.5*1 = 1.5
    std::vector<uint8_t> q2k(84, 0);
    {
        std::fill(q2k.begin(), q2k.begin() + 16, static_cast<uint8_t>(0x12u));
        std::fill(q2k.begin() + 16, q2k.begin() + 80, static_cast<uint8_t>(0x55u));
        uint16_t d = 0x3C00u, dmin = 0x3800u;
        std::memcpy(q2k.data() + 80, &d, 2);
        std::memcpy(q2k.data() + 82, &dmin, 2);
    }

    // 4. Q3_K (256 elems, 110 bytes): hmask=0xFF (no -4), qs=0xAA (all 2-bit quants=2), scales=all 34 (34-32=+2), d=0.5 (0x3800)
    //    -> all 256 elems = 0.5 * 2 * 2 = 2.0
    std::vector<uint8_t> q3k(110, 0);
    {
        std::fill(q3k.begin(), q3k.begin() + 32, static_cast<uint8_t>(0xFFu));
        std::fill(q3k.begin() + 32, q3k.begin() + 96, static_cast<uint8_t>(0xAAu));
        // Pack 16 values of 34 (0x22 = low nibble 2, high 2 bits = 2) into 12 bytes
        for (int i = 0; i < 8; ++i) q3k[96 + i] = 0x22u;
        for (int i = 0; i < 4; ++i) q3k[104 + i] = 0xAAu; // 0b10_10_10_10 -> high 2 bits = 2 for all 4 groups
        uint16_t d = 0x3800u;
        std::memcpy(q3k.data() + 108, &d, 2);
    }

    // 5. Q8_K (256 elems, 292 bytes): f32 d=0.25, qs[i]=4 -> all 256 elems = 1.0
    std::vector<uint8_t> q8k(292, 0);
    {
        float d = 0.25f;
        std::memcpy(q8k.data(), &d, 4);
        std::fill(q8k.begin() + 4, q8k.begin() + 260, static_cast<uint8_t>(4));
    }

    struct EntrySpec { const char* name; uint64_t nel; uint32_t raw_type; const std::vector<uint8_t>* payload; };
    const EntrySpec specs[] = {
        {"t_q5_1", 32,  7,  &q51},
        {"t_q5_k", 256, 13, &q5k},
        {"t_q2_k", 256, 10, &q2k},
        {"t_q3_k", 256, 11, &q3k},
        {"t_q8_k", 256, 15, &q8k},
    };

    push_bytes("GGUF", 4);
    push_u32(3); // version
    push_u64(5); // n_tensors
    push_u64(1); // n_kv
    push_str("general.architecture");
    push_u32(8); // STRING
    push_str("llama");

    uint64_t cur_off = 0;
    for (const auto& s : specs) {
        push_str(s.name);
        push_u32(1); // 1D
        push_u64(s.nel);
        push_u32(s.raw_type);
        push_u64(cur_off);
        cur_off = ((cur_off + s.payload->size() + 31u) / 32u) * 32u;
    }
    while ((gguf.size() % 32u) != 0u) gguf.push_back(0);
    for (const auto& s : specs) {
        push_bytes(s.payload->data(), s.payload->size());
        while ((gguf.size() % 32u) != 0u) gguf.push_back(0);
    }

    // 1. Metadata-only inspect MUST report DType::F16 (never UNKNOWN!) and exact raw GGUF byte counts
    ParsedModel meta;
    std::string err;
    ASSERT_TRUE(inspect_model_metadata_memory(gguf.data(), gguf.size(), meta, &err)) << err;
    for (const auto& s : specs) {
        ASSERT_EQ(meta.weight_shapes.count(s.name), 1u);
        EXPECT_EQ(meta.weight_shapes.at(s.name).dtype, llmoo::DType::F16);
        EXPECT_EQ(meta.weight_shapes.at(s.name).storage_bytes, s.payload->size());
    }

    // 2. Full load dequantizes all 5 cleanly to compact DType::F16 with exact numerical values
    ParsedModel full;
    ASSERT_TRUE(load_model_memory(gguf.data(), gguf.size(), 64, full, &err)) << err;
    ASSERT_EQ(full.tensors.size(), 5u);
    auto check_t = [&](size_t idx, float exp0, float exp1) {
        EXPECT_EQ(full.tensors[idx].dtype, llmoo::DType::F16);
        std::vector<float> v;
        ASSERT_TRUE(decode_tensor_f32(full.tensors[idx], v, &err)) << err;
        EXPECT_NEAR(v.front(), exp0, 1e-2f) << full.tensors[idx].name;
        EXPECT_NEAR(v.back(),  exp1, 1e-2f) << full.tensors[idx].name;
    };
    check_t(0, 0.0f, 8.5f); // Q5_1
    check_t(1, 8.0f, 8.5f); // Q5_K
    check_t(2, 1.5f, 1.5f); // Q2_K
    check_t(3, 2.0f, 2.0f); // Q3_K
    check_t(4, 1.0f, 1.0f); // Q8_K
}

TEST(ModelIoFormatsTest, StandaloneHfWhisperAndDitSafetensorsNormalization) {
    using namespace llmoo::io;

    auto build_st_from_f32 = [](const std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>>& items) {
        nlohmann::json hdr = nlohmann::json::object();
        size_t off = 0;
        for (const auto& [name, shape, data] : items) {
            const size_t nb = data.size() * sizeof(float);
            hdr[name] = {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {off, off + nb}}};
            off += nb;
        }
        const std::string hs = hdr.dump();
        std::vector<uint8_t> buf(8 + hs.size() + off, 0);
        const uint64_t hl = hs.size();
        std::memcpy(buf.data(), &hl, 8);
        std::memcpy(buf.data() + 8, hs.data(), hs.size());
        size_t pos = 8 + hs.size();
        for (const auto& [_, __, data] : items) {
            std::memcpy(buf.data() + pos, data.data(), data.size() * sizeof(float));
            pos += data.size() * sizeof(float);
        }
        return buf;
    };

    // 1. Standalone HF OpenAI Whisper Safetensors (no config.json, no k_proj.bias, tied embed_tokens -> proj_out)
    {
        const int D = 64, MELS = 80, FF = 256, V = 128;
        std::vector<float> conv1_w(static_cast<size_t>(D * MELS * 3));
        for (int co = 0; co < D; ++co) {
            for (int ic = 0; ic < MELS; ++ic) {
                for (int k = 0; k < 3; ++k) {
                    conv1_w[static_cast<size_t>((co * MELS + ic) * 3 + k)] = static_cast<float>(co * 1000 + ic * 10 + k);
                }
            }
        }
        std::vector<float> q_b(D, 1.0f), v_b(D, 3.0f);
        auto buf = build_st_from_f32({
            {"model.encoder.conv1.weight", {D, MELS, 3}, conv1_w},
            {"model.encoder.conv1.bias",   {D},          std::vector<float>(D, 0.0f)},
            {"model.encoder.conv2.weight", {D, D, 3},    std::vector<float>(static_cast<size_t>(D * D * 3), 0.1f)},
            {"model.encoder.conv2.bias",   {D},          std::vector<float>(D, 0.0f)},
            {"model.encoder.layer_norm.weight", {D},     std::vector<float>(D, 1.0f)},
            {"model.encoder.layer_norm.bias",   {D},     std::vector<float>(D, 0.0f)},
            {"model.encoder.layers.0.self_attn.q_proj.weight", {D, D}, std::vector<float>(D * D, 1.0f)},
            {"model.encoder.layers.0.self_attn.k_proj.weight", {D, D}, std::vector<float>(D * D, 2.0f)},
            {"model.encoder.layers.0.self_attn.v_proj.weight", {D, D}, std::vector<float>(D * D, 3.0f)},
            {"model.encoder.layers.0.self_attn.q_proj.bias",   {D},    q_b},
            {"model.encoder.layers.0.self_attn.v_proj.bias",   {D},    v_b},
            {"model.encoder.layers.0.self_attn.out_proj.weight", {D, D}, std::vector<float>(D * D, 0.5f)},
            {"model.encoder.layers.0.self_attn_layer_norm.weight", {D}, std::vector<float>(D, 1.0f)},
            {"model.encoder.layers.0.final_layer_norm.weight", {D}, std::vector<float>(D, 1.0f)},
            {"model.encoder.layers.0.fc1.weight", {FF, D}, std::vector<float>(FF * D, 0.2f)},
            {"model.encoder.layers.0.fc2.weight", {D, FF}, std::vector<float>(D * FF, 0.2f)},
            {"model.decoder.layers.0.encoder_attn.q_proj.weight", {D, D}, std::vector<float>(D * D, 0.1f)},
            {"model.decoder.layer_norm.weight", {D}, std::vector<float>(D, 1.0f)},
            {"model.decoder.embed_tokens.weight", {V, D}, std::vector<float>(V * D, 0.4f)},
        });

        ParsedModel parsed;
        std::string err;
        ASSERT_TRUE(load_model_memory(buf.data(), buf.size(), 64, parsed, &err)) << err;
        EXPECT_EQ(parsed.cfg.arch, "whisper");
        EXPECT_EQ(parsed.cfg.get_int("n_embd"),  D);
        EXPECT_EQ(parsed.cfg.get_int("n_mels"),  MELS);
        EXPECT_EQ(parsed.cfg.get_int("n_layer"), 1);
        EXPECT_EQ(parsed.cfg.get_int("n_head"),  1);
        EXPECT_EQ(parsed.cfg.get_int("head_dim"), 64);
        EXPECT_EQ(parsed.cfg.get_int("n_ff"),    FF);
        EXPECT_EQ(parsed.cfg.get_int("n_vocab"), V);

        ASSERT_EQ(parsed.weight_shapes.count("encoder.conv1.weight"), 1u);
        EXPECT_EQ(parsed.weight_shapes.at("encoder.conv1.weight").dims, (std::vector<int64_t>{MELS, 3, D}));
        ASSERT_EQ(parsed.weight_shapes.count("encoder.blocks.0.attn.qkv.weight"), 1u);
        EXPECT_EQ(parsed.weight_shapes.at("encoder.blocks.0.attn.qkv.weight").dims, (std::vector<int64_t>{D, 3 * D}));
        ASSERT_EQ(parsed.weight_shapes.count("encoder.blocks.0.attn.qkv.bias"), 1u);
        EXPECT_EQ(parsed.weight_shapes.at("encoder.blocks.0.attn.qkv.bias").dims, (std::vector<int64_t>{3 * D}));
        ASSERT_EQ(parsed.weight_shapes.count("encoder.blocks.0.attn.out.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("encoder.blocks.0.mlp.0.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("decoder.blocks.0.cross_attn.q.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("decoder.proj_out.weight"), 1u);
        EXPECT_EQ(parsed.weight_shapes.at("decoder.proj_out.weight").dims, (std::vector<int64_t>{D, V}));

        // Verify Conv1d transpose & zero-filled K bias
        for (const auto& t : parsed.tensors) {
            if (t.name == "encoder.conv1.weight") {
                std::vector<float> f;
                ASSERT_TRUE(decode_tensor_f32(t, f));
                // llmoo layout [co, k, ic] -> co=2, k=1, ic=5
                EXPECT_FLOAT_EQ(f[static_cast<size_t>((2 * 3 + 1) * MELS + 5)], 2051.0f);
            }
            if (t.name == "encoder.blocks.0.attn.qkv.bias") {
                std::vector<float> f;
                ASSERT_TRUE(decode_tensor_f32(t, f));
                EXPECT_FLOAT_EQ(f[0], 1.0f);
                EXPECT_FLOAT_EQ(f[D], 0.0f);
                EXPECT_FLOAT_EQ(f[2 * D], 3.0f);
            }
        }
    }

    // 2. Standalone HF DiT / Sana Safetensors (no config.json, 4D patch_embed.proj, separate attn1.to_{q,k,v})
    {
        const int D = 64, CIN = 4, KH = 2, KW = 2, FF = 128, PD = 16;
        auto buf = build_st_from_f32({
            {"patch_embed.proj.weight", {D, CIN, KH, KW}, std::vector<float>(D * CIN * KH * KW, 0.1f)},
            {"patch_embed.proj.bias",   {D},              std::vector<float>(D, 0.0f)},
            {"transformer_blocks.0.norm1.weight",         {D},     std::vector<float>(D, 1.0f)},
            {"transformer_blocks.0.attn1.to_q.weight",    {D, D},  std::vector<float>(D * D, 1.0f)},
            {"transformer_blocks.0.attn1.to_k.weight",    {D, D},  std::vector<float>(D * D, 2.0f)},
            {"transformer_blocks.0.attn1.to_v.weight",    {D, D},  std::vector<float>(D * D, 3.0f)},
            {"transformer_blocks.0.attn1.to_out.0.weight",{D, D},  std::vector<float>(D * D, 0.5f)},
            {"transformer_blocks.0.norm2.weight",         {D},     std::vector<float>(D, 1.0f)},
            {"transformer_blocks.0.ff.net.0.proj.weight", {FF, D}, std::vector<float>(FF * D, 0.2f)},
            {"transformer_blocks.0.ff.net.2.weight",      {D, FF}, std::vector<float>(D * FF, 0.2f)},
            {"norm_out.weight", {D},     std::vector<float>(D, 1.0f)},
            {"proj_out.weight", {PD, D}, std::vector<float>(PD * D, 0.3f)},
        });

        ParsedModel parsed;
        std::string err;
        ASSERT_TRUE(load_model_memory(buf.data(), buf.size(), 64, parsed, &err)) << err;
        EXPECT_EQ(parsed.cfg.arch, "image_gen");
        EXPECT_EQ(parsed.cfg.get_int("n_embd"),    D);
        EXPECT_EQ(parsed.cfg.get_int("input_dim"), CIN * KH * KW);
        EXPECT_EQ(parsed.cfg.get_int("n_layer"),   1);
        EXPECT_EQ(parsed.cfg.get_int("n_head"),    1);
        EXPECT_EQ(parsed.cfg.get_int("head_dim"),  64);
        EXPECT_EQ(parsed.cfg.get_int("n_ff"),      FF);
        EXPECT_EQ(parsed.cfg.get_int("patch_dim"), PD);

        ASSERT_EQ(parsed.weight_shapes.count("patch_embed.weight"), 1u);
        EXPECT_EQ(parsed.weight_shapes.at("patch_embed.weight").dims, (std::vector<int64_t>{CIN * KH * KW, D}));
        ASSERT_EQ(parsed.weight_shapes.count("dit.blk.0.attn.qkv.weight"), 1u);
        EXPECT_EQ(parsed.weight_shapes.at("dit.blk.0.attn.qkv.weight").dims, (std::vector<int64_t>{D, 3 * D}));
        ASSERT_EQ(parsed.weight_shapes.count("dit.blk.0.attn.out.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("dit.blk.0.mlp.fc1.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("dit.blk.0.mlp.fc2.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("final_ln.weight"), 1u);
        ASSERT_EQ(parsed.weight_shapes.count("unpatch.weight"), 1u);
    }
}
