#include "llmoo/llmoo.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

#define LLMOO_CHECK(cond)                                                                         \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

int main() {
    // 构造一个 8 维 4 分类线性可分合成数据集，验证空模型从 0 训练收敛 + GGUF 保存/重载一致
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
    LLMOO_CHECK(model.init_empty(cfg, {}, 42));
    std::printf("[test_training] Backend: %s\n", model.backend_name());

    llmoo::DatasetView ds{xs.data(), ys.data(), n_samples, fdim};
    llmoo::TrainMetrics before{}, after{};
    LLMOO_CHECK(model.evaluate(ds, 32, before));

    llmoo::TrainConfig tcfg;
    tcfg.epochs     = 15;
    tcfg.batch_size = 32;
    tcfg.lr         = 5e-3f;
    tcfg.optimizer  = llmoo::OptimizerType::AdamW;
    LLMOO_CHECK(model.train(ds, tcfg));
    LLMOO_CHECK(model.evaluate(ds, 32, after));

    std::printf("[test_training] before: loss=%.4f acc=%.2f%% -> after: loss=%.4f acc=%.2f%%\n",
                before.loss, before.accuracy * 100.0, after.loss, after.accuracy * 100.0);
    LLMOO_CHECK(after.loss < before.loss);
    LLMOO_CHECK(after.accuracy >= 0.95);

    // 验证 GGUF 导出与重新加载（仅在支持 GGUF 导出的后端上测试）
    const std::string tmp_path = "/tmp/llmoo_test_trained.gguf";
    if (model.save_gguf(tmp_path.c_str())) {
        llmoo::Model reloaded;
        LLMOO_CHECK(reloaded.init(tmp_path.c_str()));
        llmoo::TrainMetrics rel{};
        LLMOO_CHECK(reloaded.evaluate(ds, 32, rel));
        std::printf("[test_training] reloaded GGUF: loss=%.4f acc=%.2f%%\n", rel.loss, rel.accuracy * 100.0);
        LLMOO_CHECK(std::fabs(rel.loss - after.loss) < 1e-4);
        LLMOO_CHECK(rel.correct == after.correct);
        std::filesystem::remove(tmp_path);
    }

    std::printf("[PASS] test_training\n");
    return 0;
}
