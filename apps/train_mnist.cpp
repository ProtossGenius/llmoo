#include "llmoo/data/mnist_dataset.hpp"
#include "llmoo/llmoo.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_mnist_dir(const char* arg_dir) {
    if (arg_dir && arg_dir[0] != '\0') return std::filesystem::path(arg_dir);
    const char* candidates[] = {
        "data/mnist",
        "../data/mnist",
        "../learn_ml/data/mnist",
        "../../learn_ml/data/mnist",
    };
    for (const char* c : candidates) {
        std::filesystem::path p(c);
        if (std::filesystem::exists(p / "train-images-idx3-ubyte")) return p;
    }
    return std::filesystem::path("data/mnist");
}

} // namespace

int main(int argc, char* argv[]) {
    bool        eval_mode   = false;
    std::string save_format = "auto";
    std::vector<const char*> pos_args;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--eval") == 0) {
            eval_mode = true;
        } else if (std::strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            save_format = argv[++i];
        } else if (std::strncmp(argv[i], "--format=", 9) == 0) {
            save_format = argv[i] + 9;
        } else {
            pos_args.push_back(argv[i]);
        }
    }

    if (eval_mode && !pos_args.empty()) {
        const std::string model_path = pos_args[0];
        const std::filesystem::path data_dir = find_mnist_dir(pos_args.size() >= 2 ? pos_args[1] : nullptr);
        llmoo::data::MnistDataset test_ds;
        try {
            test_ds = llmoo::data::MnistDataset::load_test_set(data_dir);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[train_mnist] Error: %s\n", ex.what());
            return 1;
        }
        std::vector<float> test_x;
        std::vector<int32_t> test_y;
        test_ds.to_flat_arrays(test_x, test_y);
        llmoo::DatasetView test_view{test_x.data(), test_y.data(), static_cast<int>(test_ds.size()), test_ds.feature_dim()};

        llmoo::Model model;
        if (!model.init(model_path.c_str())) {
            std::fprintf(stderr, "[train_mnist] Failed to load %s\n", model_path.c_str());
            return 1;
        }
        llmoo::TrainMetrics eval_m{};
        if (!model.evaluate(test_view, 128, eval_m)) return 1;
        std::printf("[train_mnist] Eval %s on %s: test_loss=%.4f test_acc=%.2f%% (%d/%d)\n",
                    model_path.c_str(), model.backend_name(),
                    eval_m.loss, eval_m.accuracy * 100.0, eval_m.correct, eval_m.total);
        return 0;
    }

    const llmoo::io::ModelFileFormat fmt = llmoo::io::parse_model_format(save_format);
    const std::filesystem::path data_dir = find_mnist_dir(pos_args.size() >= 1 ? pos_args[0] : nullptr);
    const int   epochs     = (pos_args.size() >= 2) ? std::atoi(pos_args[1]) : 5;
    const int   batch_size = (pos_args.size() >= 3) ? std::atoi(pos_args[2]) : 128;
    const float lr         = (pos_args.size() >= 4) ? std::strtof(pos_args[3], nullptr) : 1e-3f;
    const std::string default_path = std::string("mnist_mlp_trained") + llmoo::io::model_format_extension(fmt);
    const std::string save_path    = (pos_args.size() >= 5) ? std::string(pos_args[4]) : default_path;

    std::printf("[train_mnist] Loading MNIST dataset from: %s\n", data_dir.c_str());
    llmoo::data::MnistDataset train_ds, test_ds;
    try {
        train_ds = llmoo::data::MnistDataset::load_training_set(data_dir);
        test_ds  = llmoo::data::MnistDataset::load_test_set(data_dir);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[train_mnist] Error: %s\n", ex.what());
        std::fprintf(stderr, "Run ./scripts/download_mnist.sh or pass <mnist_data_dir> as argv[1].\n");
        return 1;
    }
    std::printf("[train_mnist] Loaded train=%zu (%dx%d), test=%zu\n",
                train_ds.size(), train_ds.rows(), train_ds.cols(), test_ds.size());

    std::vector<float>   train_x, test_x;
    std::vector<int32_t> train_y, test_y;
    train_ds.to_flat_arrays(train_x, train_y);
    test_ds.to_flat_arrays(test_x, test_y);

    llmoo::DatasetView train_view{train_x.data(), train_y.data(), static_cast<int>(train_ds.size()), train_ds.feature_dim()};
    llmoo::DatasetView test_view{test_x.data(), test_y.data(), static_cast<int>(test_ds.size()), test_ds.feature_dim()};

    // 1. 声明动态配置与外部参数描述（支持从已有模型文件续训或自动初始化创建新文件）
    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", train_ds.feature_dim()); // 784
    cfg.set("hidden1", 256);
    cfg.set("hidden2", 128);
    cfg.set("n_cls", 10);

    const llmoo::ModelSpec model_spec = {
        {"fc1.weight", {"in_dim",  "hidden1"}, llmoo::InitType::HeNormal},
        {"fc1.bias",   {"hidden1"},            llmoo::InitType::Zeros},
        {"fc2.weight", {"hidden1", "hidden2"}, llmoo::InitType::HeNormal},
        {"fc2.bias",   {"hidden2"},            llmoo::InitType::Zeros},
        {"fc3.weight", {"hidden2", "n_cls"},   llmoo::InitType::HeNormal},
        {"fc3.bias",   {"n_cls"},              llmoo::InitType::Zeros},
    };

    llmoo::BackupPolicy backup_policy;
    backup_policy.save_best   = true;
    backup_policy.save_latest = true;

    llmoo::Model model;
    if (!model.init(cfg, model_spec, save_path, backup_policy, /*seed=*/42)) {
        std::fprintf(stderr, "[train_mnist] Failed to initialize mnist_mlp model at %s\n", save_path.c_str());
        return 1;
    }
    std::printf("[train_mnist] Backend: %s | Model initialized (%d -> %d -> %d -> %d) at %s\n",
                model.backend_name(),
                cfg.get_int("in_dim"), cfg.get_int("hidden1"),
                cfg.get_int("hidden2"), cfg.get_int("n_cls"),
                save_path.c_str());

    // 训练前随机权重基线评估
    llmoo::TrainMetrics init_eval;
    model.evaluate(test_view, batch_size, init_eval);
    std::printf("[train_mnist] Epoch 0 (untrained): test_loss=%.4f test_acc=%.2f%%\n",
                init_eval.loss, init_eval.accuracy * 100.0);

    // 2. 启动端到端训练
    llmoo::TrainConfig tcfg;
    tcfg.epochs       = epochs;
    tcfg.batch_size   = batch_size;
    tcfg.lr           = lr;
    tcfg.weight_decay = 1e-4f;
    tcfg.optimizer    = llmoo::OptimizerType::AdamW;
    tcfg.shuffle      = true;
    tcfg.seed         = 42;
    tcfg.save_format  = save_format;

    llmoo::TrainMetrics final_val{};
    bool ok = model.train(train_view, tcfg, &test_view,
        [&](int epoch, const llmoo::TrainMetrics& tr, const llmoo::TrainMetrics* va, double ms) {
            if (va) {
                final_val = *va;
                std::printf("[train_mnist] Epoch %d/%d (%.1f ms) | train_loss=%.4f train_acc=%.2f%% | test_loss=%.4f test_acc=%.2f%%\n",
                            epoch, epochs, ms,
                            tr.loss, tr.accuracy * 100.0,
                            va->loss, va->accuracy * 100.0);
            } else {
                std::printf("[train_mnist] Epoch %d/%d (%.1f ms) | train_loss=%.4f train_acc=%.2f%%\n",
                            epoch, epochs, ms, tr.loss, tr.accuracy * 100.0);
            }
        });
    if (!ok) {
        std::fprintf(stderr, "[train_mnist] Training failed!\n");
        return 1;
    }

    // 3. 保存指定格式模型并重新加载验证推理一致性
    if (model.save(save_path.c_str(), fmt)) {
        std::printf("[train_mnist] Saved trained weights (%s) to %s\n",
                    llmoo::io::model_format_name(fmt), save_path.c_str());
        llmoo::Model reloaded;
        if (reloaded.init(save_path.c_str())) {
            llmoo::TrainMetrics reload_eval;
            reloaded.evaluate(test_view, batch_size, reload_eval);
            std::printf("[train_mnist] Reloaded model verify: test_loss=%.4f test_acc=%.2f%% (%d/%d)\n",
                        reload_eval.loss, reload_eval.accuracy * 100.0,
                        reload_eval.correct, reload_eval.total);

            // 打印前 10 张测试样本预测结果
            std::printf("[train_mnist] First 10 test digits (true -> pred): ");
            for (int i = 0; i < 10; ++i) {
                auto sample = test_ds.sample_to_normalized_floats(static_cast<size_t>(i));
                int32_t pred = reloaded.predict_class(sample);
                std::printf("%d->%d ", static_cast<int>(test_ds.sample(static_cast<size_t>(i)).label), pred);
            }
            std::printf("\n");
        }
    }

    if (final_val.accuracy < 0.95) {
        std::fprintf(stderr, "[train_mnist] Warning: test accuracy %.2f%% < 95%%\n", final_val.accuracy * 100.0);
        return 1;
    }
    std::printf("[train_mnist] PASS: MNIST handwritten digit classifier reached %.2f%% test accuracy!\n",
                final_val.accuracy * 100.0);
    return 0;
}
