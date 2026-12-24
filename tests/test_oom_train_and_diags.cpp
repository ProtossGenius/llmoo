#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/llmoo.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

namespace {

void push_be_u32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

void push_le_u16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void push_le_i32(std::vector<uint8_t>& buf, int32_t v) {
    uint32_t u = static_cast<uint32_t>(v);
    buf.push_back(static_cast<uint8_t>(u & 0xFF));
    buf.push_back(static_cast<uint8_t>((u >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((u >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((u >> 24) & 0xFF));
}

std::vector<uint8_t> str_to_bytes(const std::string& s) {
    return std::vector<uint8_t>(s.begin(), s.end());
}

llmoo::data::FileReadProvider make_mem_reader(const std::unordered_map<std::string, std::vector<uint8_t>>& vfs) {
    return [vfs](const std::string& path, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(path);
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };
}

} // namespace

// ============================================================================
// 1. `fn train` Parsing, Typechecking, Extraction & Extensibility Tests
// ============================================================================

TEST(OomTrainSpecTest, EmbeddedMnistMlpHasValidTrainSpecAndCompilesCleanly) {
    const std::string* src = llmoo::ArchRegistry::instance().get_oom_source("mnist_mlp");
    ASSERT_NE(src, nullptr);

    EXPECT_TRUE(llmoo::oom::oom_has_train_fn(*src));

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";

    llmoo::oom::CompiledTrainSpec spec;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_train_spec(*src, cfg, spec, &err)) << err;
    ASSERT_TRUE(spec.present);

    EXPECT_EQ(spec.dataset_format, "idx");
    EXPECT_EQ(spec.get_string("images"), "data/mnist/train-images-idx3-ubyte");
    EXPECT_EQ(spec.get_string("labels"), "data/mnist/train-labels-idx1-ubyte");
    EXPECT_EQ(spec.get_string("val_images"), "data/mnist/t10k-images-idx3-ubyte");
    EXPECT_EQ(spec.get_string("val_labels"), "data/mnist/t10k-labels-idx1-ubyte");
    EXPECT_DOUBLE_EQ(spec.get_double("normalize"), 255.0);
    EXPECT_EQ(spec.get_int("num_classes"), 10);

    // Direct TrainAttrValue helper getters & std::variant access
    ASSERT_TRUE(spec.has_dataset_attr("images"));
    EXPECT_EQ(spec.dataset_attrs.at("images").get_string(), "data/mnist/train-images-idx3-ubyte");
    EXPECT_TRUE(std::holds_alternative<std::string>(spec.dataset_attrs.at("images")));
    EXPECT_DOUBLE_EQ(spec.dataset_attrs.at("normalize").get_double(), 255.0);
    EXPECT_EQ(spec.dataset_attrs.at("num_classes").get_int(), 10);

    EXPECT_EQ(spec.optimizer_type, "adamw");
    EXPECT_DOUBLE_EQ(spec.lr, 0.002);
    EXPECT_DOUBLE_EQ(spec.weight_decay, 0.0001);
    EXPECT_EQ(spec.loss_type, "cross_entropy");
    EXPECT_EQ(spec.epochs, 8);
    EXPECT_EQ(spec.batch_size, 64);
    EXPECT_EQ(spec.checkpoint_path, "mnist_mlp.gguf");
    EXPECT_EQ(spec.checkpoint_format, "gguf");
    EXPECT_TRUE(spec.save_best);
    EXPECT_NE(spec.log_format.find("{epoch}/{epochs}"), std::string::npos);
    EXPECT_EQ(spec.metrics, (std::vector<std::string>{"loss", "accuracy"}));

    // Inference IR & ParamSpec extraction remain 100% functional
    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(*src, cfg, {}, ir, &err)) << err;
    EXPECT_EQ(ir.ops.size(), 5u);

    std::vector<llmoo::ParamSpec> pspecs;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(*src, cfg, pspecs, &err)) << err;
    EXPECT_EQ(pspecs.size(), 6u);
}

TEST(OomTrainSpecTest, InferenceOnlyScriptHasOptionalTrainFn) {
    const std::string src = R"oom(
@arch("inf_only")
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 8);
    weight w("w.weight"): f32[d, d];
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
    return x >> linear(a.w);
}
)oom";

    EXPECT_FALSE(llmoo::oom::oom_has_train_fn(src));

    llmoo::ModelConfig cfg;
    llmoo::oom::CompiledTrainSpec spec;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_train_spec(src, cfg, spec, &err)) << err;
    EXPECT_FALSE(spec.present);
}

TEST(OomTrainSpecTest, ExtensibleCustomDatasetAttributesAndPluginLoader) {
    const std::string src = R"oom(
@arch("custom_sensor_net")
fn arch(cfg: Config) -> Arch {
    let in_dim  = cfg.int("in_dim", 4);
    let out_dim = cfg.int("out_dim", 3);
    weight w("fc.weight"): f32[in_dim, out_dim] init(he_normal);
}
fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    return x >> linear(a.w);
}
fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data: DatasetSpec = dataset(
        format="custom_sensor_v1",
        uri="sensor://stream0",
        channels=a.in_dim,
        scale=0.5,
        shuffle_windows=true,
        tags=["accel", "gyro"],
        mean=[0.1, 0.2, 0.3, 0.4]
    );
    let opt: OptimizerSpec = optimizer(
        type="sgd",
        lr=cfg.float("lr", 0.01),
        weight_decay=0.001,
        schedule="cosine",
        warmup_steps=15,
        grad_clip=2.0
    );
    let ckpt: CheckpointSpec = checkpoint(
        path="sensor.safetensors",
        format="safetensors",
        save_best=false,
        save_every_epochs=2
    );
    return train_spec(
        data=data,
        optimizer=opt,
        checkpoint=ckpt,
        loss="mse",
        epochs=cfg.int("epochs", 12),
        batch_size=32,
        seed=1337,
        log_every=4,
        metrics=["loss"]
    );
}
)oom";

    llmoo::ModelConfig cfg;
    cfg.set("in_dim", 4);
    cfg.set("out_dim", 3);
    cfg.set("epochs", 7);
    cfg.set("lr", 0.025);

    llmoo::oom::CompiledTrainSpec spec;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_train_spec(src, cfg, spec, &err)) << err;
    ASSERT_TRUE(spec.present);
    EXPECT_EQ(spec.dataset_format, "custom_sensor_v1");
    EXPECT_EQ(spec.get_string("uri"), "sensor://stream0");
    EXPECT_EQ(spec.get_int("channels"), 4);
    EXPECT_DOUBLE_EQ(spec.get_double("scale"), 0.5);
    EXPECT_TRUE(spec.get_bool("shuffle_windows"));
    EXPECT_EQ(spec.get_string_list("tags"), (std::vector<std::string>{"accel", "gyro"}));
    auto means = spec.dataset_attrs.at("mean").get_double_list();
    ASSERT_EQ(means.size(), 4u);
    EXPECT_NEAR(means[2], 0.3, 1e-6);

    EXPECT_EQ(spec.optimizer_type, "sgd");
    EXPECT_NEAR(spec.lr, 0.025, 1e-9);
    EXPECT_EQ(spec.lr_schedule, "cosine");
    EXPECT_EQ(spec.warmup_steps, 15);
    EXPECT_DOUBLE_EQ(spec.grad_clip, 2.0);
    EXPECT_EQ(spec.loss_type, "mse");
    EXPECT_EQ(spec.epochs, 7);
    EXPECT_EQ(spec.batch_size, 32);
    EXPECT_EQ(spec.seed, 1337);
    EXPECT_EQ(spec.log_every, 4);
    EXPECT_EQ(spec.checkpoint_path, "sensor.safetensors");
    EXPECT_EQ(spec.checkpoint_format, "safetensors");
    EXPECT_FALSE(spec.save_best);
    EXPECT_EQ(spec.save_every_epochs, 2);

    // Register a custom plugin loader and load through DatasetLoaderRegistry!
    auto& reg = llmoo::data::DatasetLoaderRegistry::instance();
    reg.register_loader("custom_sensor_v1",
        [](const llmoo::oom::CompiledTrainSpec& sp,
           const llmoo::data::FileReadProvider& reader,
           const llmoo::ByteBpeTokenizer*       /*tok*/,
           llmoo::data::LoadedDataset&          out,
           std::string*                         perr) -> bool {
            std::vector<uint8_t> raw;
            if (!reader(sp.get_string("uri"), raw)) {
                if (perr) *perr = "missing sensor uri";
                return false;
            }
            const int ch = static_cast<int>(sp.get_int("channels", 1));
            const float scale = static_cast<float>(sp.get_double("scale", 1.0));
            out.feature_dim = ch;
            out.num_classes = 3;
            out.train_x.resize(static_cast<size_t>(ch) * 2, static_cast<float>(raw[0]) * scale);
            out.train_y = {0, 2};
            return true;
        });
    EXPECT_TRUE(reg.has_loader("custom_sensor_v1"));

    std::unordered_map<std::string, std::vector<uint8_t>> vfs = {
        {"sensor://stream0", {10}}
    };
    llmoo::data::LoadedDataset loaded;
    ASSERT_TRUE(reg.load(spec, make_mem_reader(vfs), nullptr, loaded, &err)) << err;
    EXPECT_EQ(loaded.feature_dim, 4);
    EXPECT_EQ(loaded.num_classes, 3);
    EXPECT_EQ(loaded.train_sample_count(), 2);
    EXPECT_FLOAT_EQ(loaded.train_x[0], 5.0f);
    EXPECT_EQ(loaded.train_y, (std::vector<int32_t>{0, 2}));
}

// ============================================================================
// 2. DatasetLoaderRegistry: All 5 Built-In Formats (In-Memory VFS + Real MNIST)
// ============================================================================

TEST(DatasetRegistryTest, AllFiveBuiltinFormatsViaInMemoryFileReadProvider) {
    auto& reg = llmoo::data::DatasetLoaderRegistry::instance();
    std::string err;

    // 1. "idx" (synthetic 2x2 images, 3 train + 1 val)
    {
        std::vector<uint8_t> tr_img, tr_lbl, va_img, va_lbl;
        push_be_u32(tr_img, 2051); push_be_u32(tr_img, 3); push_be_u32(tr_img, 2); push_be_u32(tr_img, 2);
        for (int i = 0; i < 12; ++i) tr_img.push_back(static_cast<uint8_t>(i * 20));
        push_be_u32(tr_lbl, 2049); push_be_u32(tr_lbl, 3);
        tr_lbl.push_back(1); tr_lbl.push_back(4); tr_lbl.push_back(2);

        push_be_u32(va_img, 2051); push_be_u32(va_img, 1); push_be_u32(va_img, 2); push_be_u32(va_img, 2);
        for (int i = 0; i < 4; ++i) va_img.push_back(255);
        push_be_u32(va_lbl, 2049); push_be_u32(va_lbl, 1); va_lbl.push_back(3);

        std::unordered_map<std::string, std::vector<uint8_t>> vfs = {
            {"tr.img", tr_img}, {"tr.lbl", tr_lbl}, {"va.img", va_img}, {"va.lbl", va_lbl}
        };
        llmoo::oom::CompiledTrainSpec sp;
        sp.dataset_format = "idx";
        sp.dataset_attrs["images"]     = std::string("tr.img");
        sp.dataset_attrs["labels"]     = std::string("tr.lbl");
        sp.dataset_attrs["val_images"] = std::string("va.img");
        sp.dataset_attrs["val_labels"] = std::string("va.lbl");
        sp.dataset_attrs["normalize"]  = 255.0;

        llmoo::data::LoadedDataset ds;
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_EQ(ds.feature_dim, 4);
        EXPECT_EQ(ds.num_classes, 5); // max label 4 -> 5 classes
        EXPECT_FALSE(ds.is_token_sequence);
        EXPECT_EQ(ds.train_sample_count(), 3);
        EXPECT_EQ(ds.val_sample_count(), 1);
        EXPECT_NEAR(ds.train_x[1], 20.0f / 255.0f, 1e-6f);
        EXPECT_FLOAT_EQ(ds.val_x[0], 1.0f);
        EXPECT_EQ(ds.val_y[0], 3);
    }

    // 2. "token_bin" (uint16 and int32 streams)
    {
        std::vector<uint8_t> u16_bin;
        for (uint16_t t = 10; t < 20; ++t) push_le_u16(u16_bin, t); // 10 tokens -> seq_len=4, stride=2 => 3 windows (starts 0,2,4)

        std::unordered_map<std::string, std::vector<uint8_t>> vfs = {{"train.bin", u16_bin}};
        llmoo::oom::CompiledTrainSpec sp;
        sp.dataset_format = "token_bin";
        sp.dataset_attrs["path"]    = std::string("train.bin");
        sp.dataset_attrs["dtype"]   = std::string("uint16");
        sp.dataset_attrs["seq_len"] = int64_t(4);
        sp.dataset_attrs["stride"]  = int64_t(2);

        llmoo::data::LoadedDataset ds;
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_TRUE(ds.is_token_sequence);
        EXPECT_EQ(ds.seq_len, 4);
        EXPECT_EQ(ds.feature_dim, 4);
        EXPECT_EQ(ds.train_sample_count(), 3);
        EXPECT_EQ(ds.num_classes, 19); // 3 windows cover tokens 10..18 -> vocab >= 19
        // Window 0: x=[10,11,12,13], y=[11,12,13,14]
        EXPECT_FLOAT_EQ(ds.train_x[0], 10.0f);
        EXPECT_EQ(ds.train_y[0], 11);
        EXPECT_FLOAT_EQ(ds.train_x[3], 13.0f);
        EXPECT_EQ(ds.train_y[3], 14);
        // Window 1 (stride 2): x=[12,13,14,15], y=[13,14,15,16]
        EXPECT_FLOAT_EQ(ds.train_x[4], 12.0f);
        EXPECT_EQ(ds.train_y[4], 13);
        // Window 2 (stride 2): x=[14,15,16,17], y=[15,16,17,18]
        EXPECT_FLOAT_EQ(ds.train_x[8], 14.0f);
        EXPECT_EQ(ds.train_y[11], 18);

        // Also check int32 dtype
        std::vector<uint8_t> i32_bin;
        for (int32_t t = 100; t < 107; ++t) push_le_i32(i32_bin, t);
        vfs["i32.bin"] = i32_bin;
        sp.dataset_attrs["path"]   = std::string("i32.bin");
        sp.dataset_attrs["dtype"]  = std::string("int32");
        sp.dataset_attrs["stride"] = int64_t(4);
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_EQ(ds.train_sample_count(), 1);
        EXPECT_FLOAT_EQ(ds.train_x[0], 100.0f);
        EXPECT_EQ(ds.train_y[3], 104);
    }

    // 3. "text_tokens" (byte-level fallback when tokenizer is null)
    {
        const std::string story = "Once upon a time, a tiny cat sat on a warm mat.";
        std::unordered_map<std::string, std::vector<uint8_t>> vfs = {
            {"story.txt", str_to_bytes(story)}
        };
        llmoo::oom::CompiledTrainSpec sp;
        sp.dataset_format = "text_tokens";
        sp.dataset_attrs["path"]    = std::string("story.txt");
        sp.dataset_attrs["seq_len"] = int64_t(8);
        sp.dataset_attrs["stride"]  = int64_t(8);

        llmoo::data::LoadedDataset ds;
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_TRUE(ds.is_token_sequence);
        EXPECT_EQ(ds.seq_len, 8);
        EXPECT_GE(ds.num_classes, 256);
        EXPECT_GE(ds.train_sample_count(), 5);
        EXPECT_EQ(static_cast<char>(ds.train_x[0]), 'O');
        EXPECT_EQ(static_cast<char>(ds.train_y[0]), 'n');
    }

    // 4. "csv" (header + custom delimiter + negative label_col + normalize)
    {
        const std::string csv_data =
            "f0;f1;f2;label\n"
            "10;20;30;0\n"
            "40;50;60;2\n"
            "70;80;90;1\n";
        std::unordered_map<std::string, std::vector<uint8_t>> vfs = {
            {"data.csv", str_to_bytes(csv_data)}
        };
        llmoo::oom::CompiledTrainSpec sp;
        sp.dataset_format = "csv";
        sp.dataset_attrs["path"]       = std::string("data.csv");
        sp.dataset_attrs["has_header"] = true;
        sp.dataset_attrs["label_col"]  = int64_t(-1);
        sp.dataset_attrs["delimiter"]  = std::string(";");
        sp.dataset_attrs["normalize"]  = 10.0;

        llmoo::data::LoadedDataset ds;
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_FALSE(ds.is_token_sequence);
        EXPECT_EQ(ds.feature_dim, 3);
        EXPECT_EQ(ds.num_classes, 3);
        EXPECT_EQ(ds.train_sample_count(), 3);
        EXPECT_FLOAT_EQ(ds.train_x[0], 1.0f);
        EXPECT_FLOAT_EQ(ds.train_x[2], 3.0f);
        EXPECT_EQ(ds.train_y, (std::vector<int32_t>{0, 2, 1}));
    }

    // 5a. "jsonl" (features + label mode)
    {
        const std::string jl_feat =
            "{\"features\": [2.0, 4.0], \"label\": 1}\n"
            "{\"features\": [6.0, 8.0], \"label\": 0}\n";
        std::unordered_map<std::string, std::vector<uint8_t>> vfs = {
            {"feat.jsonl", str_to_bytes(jl_feat)}
        };
        llmoo::oom::CompiledTrainSpec sp;
        sp.dataset_format = "jsonl";
        sp.dataset_attrs["path"]           = std::string("feat.jsonl");
        sp.dataset_attrs["features_field"] = std::string("features");
        sp.dataset_attrs["label_field"]    = std::string("label");
        sp.dataset_attrs["normalize"]      = 2.0;

        llmoo::data::LoadedDataset ds;
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_FALSE(ds.is_token_sequence);
        EXPECT_EQ(ds.feature_dim, 2);
        EXPECT_EQ(ds.num_classes, 2);
        EXPECT_EQ(ds.train_sample_count(), 2);
        EXPECT_FLOAT_EQ(ds.train_x[0], 1.0f);
        EXPECT_FLOAT_EQ(ds.train_x[3], 4.0f);
        EXPECT_EQ(ds.train_y, (std::vector<int32_t>{1, 0}));
    }

    // 5b. "jsonl" (text causal LM mode)
    {
        const std::string jl_text =
            "{\"content\": \"Hello world from llmoo!\"}\n"
            "{\"content\": \"Training with oom DSL is fun.\"}\n";
        std::unordered_map<std::string, std::vector<uint8_t>> vfs = {
            {"text.jsonl", str_to_bytes(jl_text)}
        };
        llmoo::oom::CompiledTrainSpec sp;
        sp.dataset_format = "jsonl";
        sp.dataset_attrs["path"]       = std::string("text.jsonl");
        sp.dataset_attrs["text_field"] = std::string("content");
        sp.dataset_attrs["seq_len"]    = int64_t(8);

        llmoo::data::LoadedDataset ds;
        ASSERT_TRUE(reg.load(sp, make_mem_reader(vfs), nullptr, ds, &err)) << err;
        EXPECT_TRUE(ds.is_token_sequence);
        EXPECT_EQ(ds.seq_len, 8);
        EXPECT_GE(ds.train_sample_count(), 5);
        EXPECT_EQ(static_cast<char>(ds.train_x[0]), 'H');
        EXPECT_EQ(static_cast<char>(ds.train_y[0]), 'e');
    }
}

TEST(DatasetRegistryTest, RealMnistIdxFilesViaDiskProvider) {
    const std::string mnist_dir = "/Users/suremoon/workspace/learn_ml/data/mnist";
    if (!std::filesystem::exists(mnist_dir + "/train-images-idx3-ubyte")) {
        GTEST_SKIP() << "Local MNIST dataset not found at " << mnist_dir;
    }

    llmoo::oom::CompiledTrainSpec sp;
    sp.dataset_format = "idx";
    sp.dataset_attrs["images"]          = std::string("train-images-idx3-ubyte");
    sp.dataset_attrs["labels"]          = std::string("train-labels-idx1-ubyte");
    sp.dataset_attrs["val_images"]      = std::string("t10k-images-idx3-ubyte");
    sp.dataset_attrs["val_labels"]      = std::string("t10k-labels-idx1-ubyte");
    sp.dataset_attrs["normalize"]       = 255.0;
    sp.dataset_attrs["num_classes"]     = int64_t(10);
    sp.dataset_attrs["max_samples"]     = int64_t(256);
    sp.dataset_attrs["val_max_samples"] = int64_t(64);

    llmoo::data::LoadedDataset ds;
    std::string err;
    ASSERT_TRUE(llmoo::data::DatasetLoaderRegistry::instance().load(
        sp, llmoo::data::make_disk_file_reader(mnist_dir), nullptr, ds, &err)) << err;

    EXPECT_EQ(ds.feature_dim, 784);
    EXPECT_EQ(ds.num_classes, 10);
    EXPECT_FALSE(ds.is_token_sequence);
    EXPECT_EQ(ds.train_sample_count(), 256);
    EXPECT_EQ(ds.val_sample_count(), 64);
    EXPECT_EQ(ds.train_y.size(), 256u);
    EXPECT_EQ(ds.val_y.size(), 64u);
    // First MNIST training image is digit '5'
    EXPECT_EQ(ds.train_y[0], 5);
    // All normalized pixel values are within [0, 1]
    for (float v : ds.train_x) {
        ASSERT_GE(v, 0.0f);
        ASSERT_LE(v, 1.0f);
    }
}

TEST(DatasetRegistryTest, FormatTrainLogLinePlaceholdersAndDefaults) {
    llmoo::TrainMetrics tr{0.23456, 0.9125, 912, 1000};
    llmoo::TrainMetrics va{0.19876, 0.9450, 189, 200};

    const std::string custom = llmoo::data::format_train_log_line(
        "[Epoch {epoch}/{epochs} Step {step}/{steps}] loss={loss} acc={acc} val_loss={val_loss} val_acc={val_acc} lr={lr} ({ms}ms, {samples_per_sec}/s)",
        2, 8, 10, 50, tr, &va, 0.002f, 250.0);
    EXPECT_NE(custom.find("[Epoch 2/8 Step 10/50]"), std::string::npos) << custom;
    EXPECT_NE(custom.find("loss=0.2346"), std::string::npos) << custom;
    EXPECT_NE(custom.find("acc=91.25%"), std::string::npos) << custom;
    EXPECT_NE(custom.find("val_loss=0.1988"), std::string::npos) << custom;
    EXPECT_NE(custom.find("val_acc=94.50%"), std::string::npos) << custom;
    EXPECT_NE(custom.find("lr=0.002"), std::string::npos) << custom;
    EXPECT_NE(custom.find("250.0ms"), std::string::npos) << custom;
    EXPECT_NE(custom.find("4000.0/s"), std::string::npos) << custom;

    const std::string def_no_val = llmoo::data::format_train_log_line("", 1, 5, 1, 10, tr, nullptr, 0.001f, 100.0);
    EXPECT_NE(def_no_val.find("[Epoch 1/5 Step 1/10]"), std::string::npos) << def_no_val;
    EXPECT_EQ(def_no_val.find("val_loss"), std::string::npos) << def_no_val;
}

// ============================================================================
// 3. Human-Readable Diagnostics Audit (`format_oom_diagnostics_human`)
// ============================================================================

TEST(OomHumanDiagnosticsTest, RendersRustClangStyleForAllDiagnosticCategories) {
    auto assert_human_rendered = [](const std::string& rendered,
                                    const std::string& expected_code,
                                    const std::string& expected_loc,
                                    const std::string& expected_src_snip) {
        EXPECT_NE(rendered.find(expected_code), std::string::npos) << rendered;
        EXPECT_NE(rendered.find("--> " + expected_loc), std::string::npos) << rendered;
        EXPECT_NE(rendered.find(expected_src_snip), std::string::npos) << rendered;
        EXPECT_NE(rendered.find("^"), std::string::npos) << rendered;
        EXPECT_NE(rendered.find("= hint:"), std::string::npos) << rendered;
    };

    // 1. Syntax error (unexpected single-quote character -> E003 with hint)
    {
        const std::string src =
            "fn arch(cfg: Config) -> Arch {\n"
            "    weight w('w'): f32[8, 4];\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 4] {\n"
            "    return x >> linear(a.w);\n"
            "}\n";
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> diags;
        EXPECT_FALSE(llmoo::oom::parse_oom(src, mod, diags));
        std::string out = llmoo::oom::format_oom_diagnostics_human(src, diags, "syntax.oom");
        assert_human_rendered(out, "error[E003]", "syntax.oom:2:14", "weight w('w'): f32[8, 4];");
        EXPECT_NE(out.find("double quotes"), std::string::npos) << out;
    }

    // 2. Type / rank mismatch + missing '>>' pipeline call + unknown weight member with fuzzy suggestion
    {
        const std::string src =
            "fn arch(cfg: Config) -> Arch {\n"
            "    weight fc1_weight(\"fc1.weight\"): f32[8, 4];\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 4] {\n"
            "    let h = linear(x, a.fc1_weigh);\n"
            "    return h;\n"
            "}\n";
        std::string err;
        llmoo::ModelIR ir;
        EXPECT_FALSE(llmoo::oom::compile_oom_to_ir(src, {}, {}, ir, &err));
        assert_human_rendered(err, "error[E026]", "<script.oom>:5:23", "linear(x, a.fc1_weigh)");
        EXPECT_NE(err.find("fc1_weight"), std::string::npos) << err; // fuzzy suggestion!
        EXPECT_NE(err.find("error[E034]"), std::string::npos) << err;
        EXPECT_NE(err.find(">>"), std::string::npos) << err;
    }

    // 3. Tensor rank & dimension mismatch
    {
        const std::string src =
            "fn arch(cfg: Config) -> Arch {\n"
            "    weight w(\"w\"): f32[16, 4];\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 1, 4] {\n"
            "    return x >> linear(a.w);\n"
            "}\n";
        std::string err;
        llmoo::ModelIR ir;
        EXPECT_FALSE(llmoo::oom::compile_oom_to_ir(src, {}, {}, ir, &err));
        assert_human_rendered(err, "error[E032]", "<script.oom>:5:17", "return x >> linear(a.w);");
        EXPECT_NE(err.find("error[E031]"), std::string::npos) << err; // rank mismatch 3D vs 2D
    }

    // 4. Invalid `fn train` arguments (missing format, bad optimizer type, invalid lr, invalid loss)
    {
        const std::string src =
            "fn arch(cfg: Config) -> Arch {\n"
            "    weight w(\"w\"): f32[8, 4];\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 4] {\n"
            "    return x >> linear(a.w);\n"
            "}\n"
            "fn train(a: Arch, cfg: Config) -> TrainSpec {\n"
            "    let data = dataset(images=\"foo\");\n"
            "    let opt = optimizer(type=\"adamz\", lr=-0.01);\n"
            "    return train_spec(data=data, optimizer=opt, loss=\"huber\", epochs=0);\n"
            "}\n";
        llmoo::oom::CompiledTrainSpec sp;
        std::string err;
        EXPECT_FALSE(llmoo::oom::extract_oom_train_spec(src, {}, sp, &err));
        assert_human_rendered(err, "error[E052]", "<script.oom>:8:16", "dataset(images=\"foo\")");
        EXPECT_NE(err.find("error[E053]"), std::string::npos) << err;
        EXPECT_NE(err.find("adamw"), std::string::npos) << err; // fuzzy suggestion for adamz!
        EXPECT_NE(err.find("error[E055]"), std::string::npos) << err;
    }

    // 5. Quantized non-frozen weight with `fn train` -> E051
    {
        const std::string src =
            "fn arch(cfg: Config) -> Arch {\n"
            "    weight w(\"w\"): q4_0[8, 4];\n"
            "}\n"
            "fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 4] {\n"
            "    return x >> linear(a.w);\n"
            "}\n"
            "fn train(a: Arch, cfg: Config) -> TrainSpec {\n"
            "    let d = dataset(format=\"csv\", path=\"a.csv\");\n"
            "    return train_spec(data=d);\n"
            "}\n";
        llmoo::oom::CompiledTrainSpec sp;
        std::string err;
        EXPECT_FALSE(llmoo::oom::extract_oom_train_spec(src, {}, sp, &err));
        assert_human_rendered(err, "error[E051]", "<script.oom>:2:20", "q4_0[8, 4]");
        EXPECT_NE(err.find("frozen"), std::string::npos) << err;
    }

    // 6. Training with inference-only `cache_append` -> W001 human-readable warning
    {
        const std::string src =
            "fn arch(cfg: Config) -> Arch {\n"
            "    weight emb(\"emb.weight\"): f32[16, 32];\n"
            "    weight out(\"out.weight\"): f32[16, 32];\n"
            "    cache k_cache: Append<f16>[0, 16];\n"
            "}\n"
            "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, _, 32] {\n"
            "    let h = tokens >> embedding(a.emb) >> cache_append(a.k_cache);\n"
            "    return h >> linear(a.out);\n"
            "}\n"
            "fn train(a: Arch, cfg: Config) -> TrainSpec {\n"
            "    let d = dataset(format=\"text_tokens\", path=\"sample.txt\", seq_len=16);\n"
            "    return train_spec(data=d, loss=\"causal_lm\", epochs=2, batch_size=8);\n"
            "}\n";
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(src, mod, pdiags));
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_TRUE(tc.ok); // Warning does not block dual-mode inference+training compilation!
        ASSERT_FALSE(tc.diagnostics.empty());
        EXPECT_EQ(tc.diagnostics[0].severity, llmoo::oom::Diagnostic::Severity::Warning);
        EXPECT_EQ(tc.diagnostics[0].code, "W001");
        std::string rendered = llmoo::oom::format_oom_diagnostics_human(src, tc.diagnostics, "lm.oom");
        assert_human_rendered(rendered, "warning[W001]", "lm.oom:7:43", "cache_append(a.k_cache)");
    }
}

// ============================================================================
// 4. Reusable In-Memory `OomLspSession` (JSON-RPC + VFS Imports + `fn train`)
// ============================================================================

TEST(OomLspSessionTest, FullJsonRpcFlowWithTrainFnAndVirtualFileImports) {
    llmoo::oom::OomLspSession session;
    std::vector<std::string> notifs;

    // 1. Initialize
    auto init_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "initialize"},
        {"params", {{"processId", nullptr}, {"rootUri", nullptr}, {"capabilities", json::object()}}}
    }).dump(), notifs);
    ASSERT_TRUE(init_opt.has_value());
    json init_resp = json::parse(*init_opt);
    EXPECT_TRUE(init_resp["result"]["capabilities"]["hoverProvider"].get<bool>());
    EXPECT_TRUE(init_resp["result"]["capabilities"]["inlayHintProvider"].get<bool>());

    // 2. Register an in-memory virtual file (no disk I/O — mirrors Browser WASM VFS!)
    session.set_virtual_file("blocks/mlp_block.oom",
        "fn arch(cfg: Config) -> Arch {\n"
        "    let d = cfg.int(\"d\", 16);\n"
        "    weight w(\"w.weight\"): f32[d, d] init(he_normal);\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {\n"
        "    return x >> linear(a.w) >> relu();\n"
        "}\n");

    const std::string main_doc =
        "@arch(\"vfs_train_demo\")\n"
        "import \"blocks/mlp_block.oom\" as hidden_blk\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let d = cfg.int(\"d\", 16);\n"
        "    let c = cfg.int(\"c\", 4);\n"
        "    block hidden_blk;\n"
        "    weight head(\"head.weight\"): f32[d, c];\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.c] {\n"
        "    let h = x >> a.hidden_blk();\n"
        "    return h >> linear(a.head);\n"
        "}\n"
        "fn train(a: Arch, cfg: Config) -> TrainSpec {\n"
        "    let data = dataset(format=\"csv\", path=\"train.csv\", num_classes=a.c);\n"
        "    let opt = optimizer(type=\"adamw\", lr=0.001);\n"
        "    let ckpt = checkpoint(path=\"demo.gguf\", format=\"gguf\");\n"
        "    return train_spec(data=data, optimizer=opt, checkpoint=ckpt, epochs=5, batch_size=16);\n"
        "}\n";

    // 3. Direct analyze_document API
    auto analysis = session.analyze_document("vfs:///main.oom", main_doc);
    EXPECT_TRUE(analysis.ok) << analysis.formatted_diagnostics;
    EXPECT_TRUE(analysis.has_train_fn);
    EXPECT_TRUE(analysis.diagnostics.empty());
    EXPECT_FALSE(analysis.symbols.empty());

    // 4. JSON-RPC didOpen -> empty diagnostics
    notifs.clear();
    auto open_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", main_doc}}}}}
    }).dump(), notifs);
    EXPECT_FALSE(open_opt.has_value());
    ASSERT_EQ(notifs.size(), 1u);
    json diag_msg = json::parse(notifs[0]);
    EXPECT_EQ(diag_msg["method"], "textDocument/publishDiagnostics");
    EXPECT_TRUE(diag_msg["params"]["diagnostics"].empty()) << diag_msg.dump();

    // 5. Hover on `data` (line 13, col 9) -> DatasetSpec
    notifs.clear();
    auto hover_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 2}, {"method", "textDocument/hover"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}}}, {"position", {{"line", 13}, {"character", 9}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(hover_opt.has_value());
    json hover_resp = json::parse(*hover_opt);
    ASSERT_FALSE(hover_resp["result"].is_null());
    EXPECT_NE(hover_resp["result"]["contents"]["value"].get<std::string>().find("DatasetSpec"), std::string::npos);

    // 6. Inlay hints include `: DatasetSpec`, `: OptimizerSpec`, `: CheckpointSpec`
    auto ih_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 3}, {"method", "textDocument/inlayHint"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}}},
                    {"range", {{"start", {{"line", 0}, {"character", 0}}}, {"end", {{"line", 30}, {"character", 0}}}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(ih_opt.has_value());
    json ih_resp = json::parse(*ih_opt);
    bool saw_ds = false, saw_opt = false, saw_ckpt = false;
    for (const auto& h : ih_resp["result"]) {
        std::string lbl = h["label"].get<std::string>();
        if (lbl == ": DatasetSpec") saw_ds = true;
        if (lbl == ": OptimizerSpec") saw_opt = true;
        if (lbl == ": CheckpointSpec") saw_ckpt = true;
    }
    EXPECT_TRUE(saw_ds);
    EXPECT_TRUE(saw_opt);
    EXPECT_TRUE(saw_ckpt);

    // 7. Document symbols include arch, forward, AND train
    auto sym_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 4}, {"method", "textDocument/documentSymbol"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(sym_opt.has_value());
    json sym_resp = json::parse(*sym_opt);
    ASSERT_EQ(sym_resp["result"].size(), 3u);
    EXPECT_EQ(sym_resp["result"][0]["name"], "arch");
    EXPECT_EQ(sym_resp["result"][1]["name"], "forward");
    EXPECT_EQ(sym_resp["result"][2]["name"], "train");

    // 8. Completion after `a.` inside `fn train` (line 12, col 70 is inside `a.c`)
    auto comp_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 5}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}}}, {"position", {{"line", 12}, {"character", 70}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(comp_opt.has_value());
    json comp_resp = json::parse(*comp_opt);
    bool found_c = false;
    for (const auto& it : comp_resp["result"]) {
        if (it["label"] == "c") found_c = true;
    }
    EXPECT_TRUE(found_c);

    // 9. General completion includes `dataset`, `optimizer`, `checkpoint`, `train_spec`, and imported `hidden_blk`
    auto gen_comp_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 6}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}}}, {"position", {{"line", 11}, {"character", 0}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(gen_comp_opt.has_value());
    json gen_comp = json::parse(*gen_comp_opt);
    bool has_dataset = false, has_train_spec = false, has_hidden_blk = false;
    for (const auto& it : gen_comp["result"]) {
        if (it["label"] == "dataset") has_dataset = true;
        if (it["label"] == "train_spec") has_train_spec = true;
        if (it["label"] == "hidden_blk") has_hidden_blk = true;
    }
    EXPECT_TRUE(has_dataset);
    EXPECT_TRUE(has_train_spec);
    EXPECT_TRUE(has_hidden_blk);

    // 10. Removing the virtual file causes an E020 unresolved-import diagnostic on re-analysis!
    session.remove_virtual_file("blocks/mlp_block.oom");
    notifs.clear();
    session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didChange"},
        {"params", {{"textDocument", {{"uri", "vfs:///main.oom"}, {"version", 2}}},
                    {"contentChanges", {{{"text", main_doc}}}}}}
    }).dump(), notifs);
    ASSERT_EQ(notifs.size(), 1u);
    json err_diag = json::parse(notifs[0]);
    ASSERT_FALSE(err_diag["params"]["diagnostics"].empty());
    EXPECT_EQ(err_diag["params"]["diagnostics"][0]["code"], "E020");
    EXPECT_NE(err_diag["params"]["diagnostics"][0]["message"].get<std::string>().find("hint:"), std::string::npos);
}

TEST(OomTrainSpecTest, Llama2cInterleavedRopeAndCausalLmTrainSpecCompiles) {
    const std::string src = R"oom(
@arch("llama2c_doc_example")

fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 64);
    let n_ff      = cfg.int("n_ff", 172);
    let n_layer   = cfg.int("n_layer", 2);
    let n_head    = cfg.int("n_head", 8);
    let n_head_kv = cfg.int("n_head_kv", 4);
    let head_dim  = cfg.int("head_dim", n_embd / max(1, n_head));
    let q_dim     = n_head * head_dim;
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 512);

    weight token_embd("token_embd.weight"):   f32[n_embd, n_vocab] init(normal);
    weight output_norm("output_norm.weight"): f32[n_embd]          init(ones);
    weight output("output.weight"):           f32[n_embd, n_vocab] fallback(token_embd);

    cache k_cache: Append<f16>[0, kv_dim];
    cache v_cache: Append<f16>[0, kv_dim];

    layer blk[n_layer]("blk.{l}.") {
        weight attn_norm("attn_norm.weight"):   f32[n_embd]          init(ones);
        weight attn_q("attn_q.weight"):         f32[n_embd, q_dim]   init(xavier_uniform);
        weight attn_k("attn_k.weight"):         f32[n_embd, kv_dim]  init(xavier_uniform);
        weight attn_v("attn_v.weight"):         f32[n_embd, kv_dim]  init(xavier_uniform);
        weight attn_out("attn_output.weight"):  f32[q_dim, n_embd]   init(xavier_uniform);
        weight ffn_norm("ffn_norm.weight"):     f32[n_embd]          init(ones);
        weight ffn_gate("ffn_gate.weight"):     f32[n_embd, n_ff]    init(he_normal);
        weight ffn_up("ffn_up.weight"):         f32[n_embd, n_ff]    init(he_normal);
        weight ffn_down("ffn_down.weight"):     f32[n_ff, n_embd]    init(xavier_uniform);
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);
    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm);
        let q = h >> linear(b.attn_q) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, interleaved=true);
        let k = h >> linear(b.attn_k) >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, interleaved=true)
                  >> cache_append(a.k_cache);
        let v = h >> linear(b.attn_v) >> cache_append(a.v_cache);
        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_out) >> add(x);
        let fh   = x >> rmsnorm(b.ffn_norm);
        let gate = fh >> linear(b.ffn_gate);
        let up   = fh >> linear(b.ffn_up);
        x = up >> swiglu(gate) >> linear(b.ffn_down) >> add(x);
    }
    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}

fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(
        format="text_tokens",
        path="tinystories_sample.txt",
        seq_len=cfg.int("seq_len", 64),
        stride=32,
        vocab_size=a.n_vocab
    );
    let opt = optimizer(
        type="adamw",
        lr=0.001,
        weight_decay=0.01,
        grad_clip=1.0,
        schedule="cosine",
        warmup_steps=20
    );
    let ckpt = checkpoint(path="stories260K_ft.bin", format="llama2c", save_best=true);
    return train_spec(data=data, optimizer=opt, checkpoint=ckpt, loss="causal_lm", epochs=3, batch_size=16);
}
)oom";

    llmoo::ModelConfig cfg;
    cfg.set("n_vocab", 512);
    llmoo::oom::CompiledTrainSpec sp;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_train_spec(src, cfg, sp, &err)) << err;
    EXPECT_TRUE(sp.present);
    EXPECT_EQ(sp.dataset_format, "text_tokens");
    EXPECT_EQ(sp.get_int("vocab_size"), 512);
    EXPECT_EQ(sp.get_int("seq_len"), 64);
    EXPECT_EQ(sp.loss_type, "causal_lm");
    EXPECT_EQ(sp.checkpoint_format, "llama2c");
    EXPECT_EQ(sp.lr_schedule, "cosine");
    EXPECT_EQ(sp.warmup_steps, 20);
}
