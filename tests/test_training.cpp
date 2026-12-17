// FILE_PATH: /home/fakename/workspace/llmoo/tests/test_training.cpp
#include "llmoo/llmoo.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

llmoo::ModelSpec make_mnist_mlp_spec() {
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

TEST(TrainingTest, SyntheticMlpConvergenceAndGgufRoundTrip) {
    const int n_samples = 256;
    const int fdim      = 8;
    const int n_cls     = 4;

    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0.0f, 0.2f);
    std::vector<float>   xs(static_cast<size_t>(n_samples) * fdim, 0.0f);
    std::vector<int32_t> ys(static_cast<size_t>(n_samples), 0);

    for (int i = 0; i < n_samples; ++i) {
        int cls = i % n_cls;
        ys[static_cast<size_t>(i)] = cls;
        for (int j = 0; j < fdim; ++j) {
            xs[static_cast<size_t>(i) * fdim + j] = noise(rng);
        }
        xs[static_cast<size_t>(i) * fdim + cls * 2]     += 2.5f;
        xs[static_cast<size_t>(i) * fdim + cls * 2 + 1] -= 2.5f;
    }

    const std::string tmp_path = "/tmp/llmoo_test_trained.gguf";
    const std::string bak_path = tmp_path + ".bak";
    std::filesystem::remove(tmp_path);
    std::filesystem::remove(bak_path);

    const auto spec = make_mnist_mlp_spec();

    // 1. 新模型文件不存在时，使用 cfg + spec 随机初始化并自动创建文件
    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", fdim);
    cfg.set("hidden1", 32);
    cfg.set("hidden2", 16);
    cfg.set("n_cls", n_cls);

    llmoo::BackupPolicy bp = llmoo::BackupPolicy::best_and_latest();
    llmoo::Model model;
    ASSERT_TRUE(model.init(cfg, spec, tmp_path, bp, 42));
    EXPECT_TRUE(std::filesystem::exists(tmp_path));

    llmoo::DatasetView ds{xs.data(), ys.data(), n_samples, fdim};
    llmoo::TrainMetrics before{}, after{};
    ASSERT_TRUE(model.evaluate(ds, 32, before));

    llmoo::TrainConfig tcfg;
    tcfg.epochs     = 15;
    tcfg.batch_size = 32;
    tcfg.lr         = 5e-3f;
    tcfg.optimizer  = llmoo::OptimizerType::AdamW;
    ASSERT_TRUE(model.train(ds, tcfg));
    ASSERT_TRUE(model.evaluate(ds, 32, after));

    EXPECT_LT(after.loss, before.loss);
    EXPECT_GE(after.accuracy, 0.95);
    EXPECT_TRUE(std::filesystem::exists("/tmp/llmoo_test_trained.best.gguf"));
    EXPECT_TRUE(std::filesystem::exists("/tmp/llmoo_test_trained.latest.gguf"));

    ASSERT_TRUE(model.save_gguf(tmp_path.c_str()));

    // 2. 推理路径重载校验一致
    {
        llmoo::Model reloaded;
        ASSERT_TRUE(reloaded.init(tmp_path.c_str()));
        llmoo::TrainMetrics rel{};
        ASSERT_TRUE(reloaded.evaluate(ds, 32, rel));
        EXPECT_NEAR(rel.loss, after.loss, 1e-4);
        EXPECT_EQ(rel.correct, after.correct);
    }

    // 3. 训练路径从已有文件加载：空 cfg 自动回填、触发备份、且可继续训练
    {
        llmoo::ModelConfig resume_cfg;
        resume_cfg.arch = "mnist_mlp";
        llmoo::Model resumed;
        ASSERT_TRUE(resumed.init(resume_cfg, spec, tmp_path, bp, 42));
        EXPECT_TRUE(std::filesystem::exists(bak_path));
        EXPECT_EQ(resume_cfg.get_int("in_dim"), fdim);
        EXPECT_EQ(resume_cfg.get_int("hidden1"), 32);
        EXPECT_EQ(resume_cfg.get_int("hidden2"), 16);
        EXPECT_EQ(resume_cfg.get_int("n_cls"), n_cls);

        llmoo::TrainMetrics resumed_eval{};
        ASSERT_TRUE(resumed.evaluate(ds, 32, resumed_eval));
        EXPECT_NEAR(resumed_eval.loss, after.loss, 1e-4);

        llmoo::TrainConfig resume_tcfg = tcfg;
        resume_tcfg.epochs = 2;
        ASSERT_TRUE(resumed.train(ds, resume_tcfg));
    }

    std::filesystem::remove(tmp_path);
    std::filesystem::remove(bak_path);
    std::filesystem::remove("/tmp/llmoo_test_trained.best.gguf");
    std::filesystem::remove("/tmp/llmoo_test_trained.latest.gguf");
}

TEST(TrainingTest, BackupPolicyEveryEpochAndCustomFilenameLambda) {
    const std::string tmp_path = "/tmp/llmoo_test_ckpt.gguf";
    for (int e = 0; e <= 3; ++e) {
        std::filesystem::remove("/tmp/llmoo_custom_ep_" + std::to_string(e) + ".gguf");
    }
    std::filesystem::remove(tmp_path);

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 8);
    cfg.set("hidden1", 16);
    cfg.set("hidden2", 8);
    cfg.set("n_cls", 4);

    llmoo::BackupPolicy bp;
    bp.save_every_epoch = true;
    bp.filename_fn = [](int epoch) {
        return "/tmp/llmoo_custom_ep_" + std::to_string(epoch) + ".gguf";
    };

    llmoo::Model model;
    ASSERT_TRUE(model.init(cfg, make_mnist_mlp_spec(), tmp_path, bp, 7));

    std::vector<float>   xs(32 * 8, 0.1f);
    std::vector<int32_t> ys(32, 1);
    llmoo::DatasetView ds{xs.data(), ys.data(), 32, 8};

    llmoo::TrainConfig tcfg;
    tcfg.epochs     = 3;
    tcfg.batch_size = 16;
    tcfg.lr         = 1e-3f;
    ASSERT_TRUE(model.train(ds, tcfg));

    EXPECT_TRUE(std::filesystem::exists("/tmp/llmoo_custom_ep_1.gguf"));
    EXPECT_TRUE(std::filesystem::exists("/tmp/llmoo_custom_ep_2.gguf"));
    EXPECT_TRUE(std::filesystem::exists("/tmp/llmoo_custom_ep_3.gguf"));

    std::filesystem::remove(tmp_path);
    for (int e = 0; e <= 3; ++e) {
        std::filesystem::remove("/tmp/llmoo_custom_ep_" + std::to_string(e) + ".gguf");
    }
}

TEST(TrainingTest, WeightFreezeRegexAndInvert) {
    llmoo::WeightFreezeConfig freeze;
    freeze.patterns = {"^fc1\\..*", "fc2\\.bias$"};
    freeze.invert   = false;
    EXPECT_TRUE(llmoo::is_weight_frozen("fc1.weight", freeze));
    EXPECT_TRUE(llmoo::is_weight_frozen("fc1.bias", freeze));
    EXPECT_FALSE(llmoo::is_weight_frozen("fc2.weight", freeze));
    EXPECT_TRUE(llmoo::is_weight_frozen("fc2.bias", freeze));
    EXPECT_FALSE(llmoo::is_weight_frozen("fc3.weight", freeze));

    // 反选：仅训练 fc3.*
    llmoo::WeightFreezeConfig only_fc3;
    only_fc3.patterns = {"^fc3\\..*"};
    only_fc3.invert   = true;
    EXPECT_TRUE(llmoo::is_weight_frozen("fc1.weight", only_fc3));
    EXPECT_TRUE(llmoo::is_weight_frozen("fc2.weight", only_fc3));
    EXPECT_FALSE(llmoo::is_weight_frozen("fc3.weight", only_fc3));
    EXPECT_FALSE(llmoo::is_weight_frozen("fc3.bias", only_fc3));

    // 端到端验证：冻结全部参数时，训练前后 loss 与 accuracy 严格不变
    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 8);
    cfg.set("hidden1", 16);
    cfg.set("hidden2", 8);
    cfg.set("n_cls", 4);

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, make_mnist_mlp_spec(), 42));

    std::vector<float>   xs(64 * 8, 0.5f);
    std::vector<int32_t> ys(64, 0);
    for (int i = 0; i < 64; ++i) ys[static_cast<size_t>(i)] = i % 4;
    llmoo::DatasetView ds{xs.data(), ys.data(), 64, 8};

    llmoo::TrainMetrics before{}, after_frozen{};
    ASSERT_TRUE(model.evaluate(ds, 32, before));

    llmoo::TrainConfig tcfg;
    tcfg.epochs     = 3;
    tcfg.batch_size = 32;
    tcfg.lr         = 1e-2f;
    tcfg.frozen_weights.patterns = {".*"};
    ASSERT_TRUE(model.train(ds, tcfg));
    ASSERT_TRUE(model.evaluate(ds, 32, after_frozen));
    EXPECT_NEAR(after_frozen.loss, before.loss, 1e-6);
    EXPECT_EQ(after_frozen.correct, before.correct);
}

TEST(TrainingTest, InitValidationRejectsMissingConfigOrSpec) {
    const std::string tmp_path = "/tmp/llmoo_test_invalid_init.gguf";
    std::filesystem::remove(tmp_path);

    const auto spec = make_mnist_mlp_spec();

    // A. 文件不存在且缺少必要配置键 hidden1 -> 报错且不创建文件
    {
        llmoo::ModelConfig bad_cfg;
        bad_cfg.arch = "mnist_mlp";
        bad_cfg.set("in_dim", 8);
        bad_cfg.set("hidden2", 16);
        bad_cfg.set("n_cls", 4);

        llmoo::Model m;
        EXPECT_FALSE(m.init(bad_cfg, spec, tmp_path, llmoo::BackupPolicy::none(), 42));
        EXPECT_FALSE(std::filesystem::exists(tmp_path));
    }

    // B. ModelSpec 缺失 arch 所需权重 fc3.weight -> 校验失败
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "mnist_mlp";
        cfg.set("in_dim", 8);
        cfg.set("hidden1", 32);
        cfg.set("hidden2", 16);
        cfg.set("n_cls", 4);

        llmoo::ModelSpec incomplete_spec = spec;
        incomplete_spec.pop_back(); // drop fc3.bias
        incomplete_spec.pop_back(); // drop fc3.weight

        llmoo::Model m;
        EXPECT_FALSE(m.init(cfg, incomplete_spec, tmp_path, llmoo::BackupPolicy::none(), 42));
        EXPECT_FALSE(std::filesystem::exists(tmp_path));
    }
}
