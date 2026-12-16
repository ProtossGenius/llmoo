// FILE_PATH: /home/fakename/workspace/llmoo/tests/test_training.cpp
#include "llmoo/llmoo.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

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

    llmoo::ModelConfig cfg;
    cfg.arch      = "mnist_mlp";
    cfg.input_dim = fdim;
    cfg.n_embd    = 32;
    cfg.n_ff      = 16;
    cfg.n_vocab   = n_cls;

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, {}, 42));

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

    const std::string tmp_path = "/tmp/llmoo_test_trained.gguf";
    if (model.save_gguf(tmp_path.c_str())) {
        llmoo::Model reloaded;
        ASSERT_TRUE(reloaded.init(tmp_path.c_str()));
        llmoo::TrainMetrics rel{};
        ASSERT_TRUE(reloaded.evaluate(ds, 32, rel));
        EXPECT_NEAR(rel.loss, after.loss, 1e-4);
        EXPECT_EQ(rel.correct, after.correct);
        std::filesystem::remove(tmp_path);
    }
}
