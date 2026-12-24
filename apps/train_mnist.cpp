#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/data/mnist_dataset.hpp"
#include "llmoo/llmoo.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_mnist_dir(const char* arg_dir) {
    if (arg_dir && arg_dir[0] != '\0') return std::filesystem::path(arg_dir);
    const char* candidates[] = {
        "data/mnist",
        "../data/mnist",
        "web/assets/mnist_subset",
        "../web/assets/mnist_subset",
        "../learn_ml/data/mnist",
        "../../learn_ml/data/mnist",
    };
    for (const char* c : candidates) {
        std::filesystem::path p(c);
        if (std::filesystem::exists(p / "train-images-idx3-ubyte")) return p;
    }
    return std::filesystem::path("data/mnist");
}

bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

bool apply_oom_use_on_disk(const std::string& oom_path) {
    if (oom_path.empty()) return true;
    std::string raw;
    if (!read_text_file(oom_path, raw)) {
        std::fprintf(stderr, "[train_mnist] --apply-use: failed to open %s\n", oom_path.c_str());
        return false;
    }
    const std::string base_dir = std::filesystem::path(oom_path).parent_path().string();
    auto sync = llmoo::oom::sync_oom_use_directive(raw, /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        std::fprintf(stderr, "[train_mnist] --apply-use failed on %s: %s\n",
                     oom_path.c_str(), sync.error_message.c_str());
        return false;
    }
    if (sync.changed) {
        std::ofstream ofs(oom_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(sync.new_source.data(), static_cast<std::streamsize>(sync.new_source.size()))) {
            std::fprintf(stderr, "[train_mnist] --apply-use: failed writing %s\n", oom_path.c_str());
            return false;
        }
        std::printf("[train_mnist] Applied latest @use(\"%s\") to %s\n", sync.use_path.c_str(), oom_path.c_str());
    }
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    bool        eval_mode       = false;
    bool        apply_use       = false;
    bool        format_override = false;
    std::string save_format     = "auto";
    std::string oom_path;
    std::vector<const char*> pos_args;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--eval") == 0) {
            eval_mode = true;
        } else if (std::strcmp(argv[i], "--apply-use") == 0) {
            apply_use = true;
        } else if (std::strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            save_format     = argv[++i];
            format_override = true;
        } else if (std::strncmp(argv[i], "--format=", 9) == 0) {
            save_format     = argv[i] + 9;
            format_override = true;
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else if (std::strncmp(argv[i], "--oom=", 6) == 0) {
            oom_path = argv[i] + 6;
        } else {
            pos_args.push_back(argv[i]);
        }
    }

    if (apply_use && !apply_oom_use_on_disk(oom_path)) {
        return 1;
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
        bool ok_init = oom_path.empty()
                           ? model.init(model_path.c_str())
                           : model.init_from_oom(model_path.c_str(), oom_path.c_str());
        if (!ok_init) {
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

    // 1. Load `.oom` source (from --oom or embedded arch/mnist_mlp.oom) and extract optional `fn train`
    std::string oom_src;
    std::string oom_base_dir;
    if (!oom_path.empty()) {
        if (!read_text_file(oom_path, oom_src)) {
            std::fprintf(stderr, "[train_mnist] Failed to open .oom file: %s\n", oom_path.c_str());
            return 1;
        }
        oom_base_dir = std::filesystem::path(oom_path).parent_path().string();
    } else if (const std::string* reg_src = llmoo::ArchRegistry::instance().get_oom_source("mnist_mlp")) {
        oom_src = *reg_src;
    }

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_mlp";
    cfg.set("in_dim", 784);
    cfg.set("hidden1", 256);
    cfg.set("hidden2", 128);
    cfg.set("out_dim", 10);
    cfg.set("n_cls", 10);

    llmoo::oom::CompiledTrainSpec oom_train_spec;
    if (!oom_src.empty() && llmoo::oom::oom_has_train_fn(oom_src)) {
        std::string spec_err;
        if (!llmoo::oom::extract_oom_train_spec(oom_src, cfg, oom_train_spec, &spec_err, oom_base_dir)) {
            std::fprintf(stderr, "[train_mnist] Failed to extract fn train spec:\n%s\n", spec_err.c_str());
            return 1;
        }
    }

    // 2. Resolve CLI overrides on top of `.oom` `fn train` defaults (preserving all legacy positional args)
    if (!format_override && oom_train_spec.present && !oom_train_spec.checkpoint_format.empty()) {
        save_format = oom_train_spec.checkpoint_format;
    }
    const llmoo::io::ModelFileFormat fmt = llmoo::io::parse_model_format(save_format);

    const bool has_cli_data_dir = (pos_args.size() >= 1 && pos_args[0][0] != '\0');
    const std::filesystem::path data_dir = find_mnist_dir(has_cli_data_dir ? pos_args[0] : nullptr);
    const int   epochs     = (pos_args.size() >= 2) ? std::atoi(pos_args[1])
                           : (oom_train_spec.present ? oom_train_spec.epochs : 5);
    const int   batch_size = (pos_args.size() >= 3) ? std::atoi(pos_args[2])
                           : (oom_train_spec.present ? oom_train_spec.batch_size : 128);
    const float lr         = (pos_args.size() >= 4) ? std::strtof(pos_args[3], nullptr)
                           : (oom_train_spec.present ? static_cast<float>(oom_train_spec.lr) : 1e-3f);

    std::string default_path = std::string("mnist_mlp_trained") + llmoo::io::model_format_extension(fmt);
    if (!format_override && oom_train_spec.present && !oom_train_spec.checkpoint_path.empty()) {
        default_path = oom_train_spec.checkpoint_path;
    }
    const std::string save_path = (pos_args.size() >= 5) ? std::string(pos_args[4]) : default_path;

    // 3. Load dataset through DatasetLoaderRegistry (using `.oom` `fn train` spec + CLI data_dir override)
    llmoo::oom::CompiledTrainSpec load_spec = oom_train_spec;
    if (!load_spec.present || load_spec.dataset_format.empty()) {
        load_spec.present        = true;
        load_spec.dataset_format = "idx";
        load_spec.dataset_attrs["normalize"]   = llmoo::oom::TrainAttrValue(255.0);
        load_spec.dataset_attrs["num_classes"] = llmoo::oom::TrainAttrValue(int64_t{10});
    }
    if (load_spec.dataset_format == "idx") {
        const std::string spec_img = load_spec.get_string("images", "");
        const bool spec_img_exists = !spec_img.empty() && std::filesystem::exists(spec_img);
        if (has_cli_data_dir || !spec_img_exists) {
            load_spec.dataset_attrs["images"]     = llmoo::oom::TrainAttrValue((data_dir / "train-images-idx3-ubyte").string());
            load_spec.dataset_attrs["labels"]     = llmoo::oom::TrainAttrValue((data_dir / "train-labels-idx1-ubyte").string());
            load_spec.dataset_attrs["val_images"] = llmoo::oom::TrainAttrValue((data_dir / "t10k-images-idx3-ubyte").string());
            load_spec.dataset_attrs["val_labels"] = llmoo::oom::TrainAttrValue((data_dir / "t10k-labels-idx1-ubyte").string());
        }
    }

    std::printf("[train_mnist] Loading dataset (format=%s) via DatasetLoaderRegistry from: %s\n",
                load_spec.dataset_format.c_str(),
                load_spec.get_string("images", load_spec.get_string("path", data_dir.string())).c_str());

    llmoo::data::LoadedDataset loaded_ds;
    std::string ds_err;
    auto reader = llmoo::data::make_disk_file_reader(oom_base_dir);
    if (!llmoo::data::DatasetLoaderRegistry::instance().load(load_spec, reader, nullptr, loaded_ds, &ds_err)) {
        std::fprintf(stderr, "[train_mnist] Dataset load error: %s\n", ds_err.c_str());
        std::fprintf(stderr, "Run ./scripts/download_mnist.sh or pass <mnist_data_dir> as argv[1].\n");
        return 1;
    }

    const int n_train = loaded_ds.train_sample_count();
    const int n_val   = loaded_ds.val_sample_count();
    const int n_cls   = (loaded_ds.num_classes > 0) ? loaded_ds.num_classes : 10;
    std::printf("[train_mnist] Loaded train=%d, val=%d (feature_dim=%d, num_classes=%d)\n",
                n_train, n_val, loaded_ds.feature_dim, n_cls);

    llmoo::DatasetView train_view{loaded_ds.train_x.data(), loaded_ds.train_y.data(), n_train, loaded_ds.feature_dim};
    llmoo::DatasetView test_view{loaded_ds.val_x.data(), loaded_ds.val_y.data(), n_val, loaded_ds.feature_dim};

    cfg.set("in_dim", loaded_ds.feature_dim);
    cfg.set("out_dim", n_cls);
    cfg.set("n_cls", n_cls);

    // 4. Initialize model (using `.oom` weights if `--oom` was given, or ModelSpec with backup/resume)
    llmoo::Model model;
    if (!oom_path.empty()) {
        if (!model.init_empty(cfg, /*seed=*/static_cast<uint64_t>(oom_train_spec.present ? oom_train_spec.seed : 42), oom_path)) {
            std::fprintf(stderr, "[train_mnist] Failed to initialize model from .oom: %s\n", oom_path.c_str());
            return 1;
        }
    } else {
        const llmoo::ModelSpec model_spec = {
            {"fc1.weight", {"in_dim",  "hidden1"}, llmoo::InitType::HeNormal},
            {"fc1.bias",   {"hidden1"},            llmoo::InitType::Zeros},
            {"fc2.weight", {"hidden1", "hidden2"}, llmoo::InitType::HeNormal},
            {"fc2.bias",   {"hidden2"},            llmoo::InitType::Zeros},
            {"fc3.weight", {"hidden2", "n_cls"},   llmoo::InitType::HeNormal},
            {"fc3.bias",   {"n_cls"},              llmoo::InitType::Zeros},
        };

        llmoo::BackupPolicy backup_policy;
        backup_policy.save_best   = oom_train_spec.present ? oom_train_spec.save_best : true;
        backup_policy.save_latest = true;

        if (!model.init(cfg, model_spec, save_path, backup_policy, /*seed=*/42)) {
            std::fprintf(stderr, "[train_mnist] Failed to initialize mnist_mlp model at %s\n", save_path.c_str());
            return 1;
        }
    }

    std::printf("[train_mnist] Backend: %s | Model initialized (%d -> %d -> %d -> %d) -> %s (%s)\n",
                model.backend_name(),
                cfg.get_int("in_dim"), cfg.get_int("hidden1"),
                cfg.get_int("hidden2"), cfg.get_int("n_cls"),
                save_path.c_str(), llmoo::io::model_format_name(fmt));

    if (n_val > 0) {
        llmoo::TrainMetrics init_eval{};
        model.evaluate(test_view, batch_size, init_eval);
        std::printf("[train_mnist] Epoch 0 (untrained): test_loss=%.4f test_acc=%.2f%%\n",
                    init_eval.loss, init_eval.accuracy * 100.0);
    }

    // 5. Run end-to-end training with `.oom` log_format formatting
    llmoo::TrainConfig tcfg;
    tcfg.epochs       = epochs;
    tcfg.batch_size   = batch_size;
    tcfg.lr           = lr;
    tcfg.weight_decay = oom_train_spec.present ? static_cast<float>(oom_train_spec.weight_decay) : 1e-4f;
    tcfg.beta1        = oom_train_spec.present ? static_cast<float>(oom_train_spec.beta1) : 0.9f;
    tcfg.beta2        = oom_train_spec.present ? static_cast<float>(oom_train_spec.beta2) : 0.999f;
    tcfg.optimizer    = (oom_train_spec.present && oom_train_spec.optimizer_type == "sgd")
                            ? llmoo::OptimizerType::SGD
                            : llmoo::OptimizerType::AdamW;
    tcfg.shuffle      = true;
    tcfg.seed         = oom_train_spec.present ? static_cast<uint64_t>(oom_train_spec.seed) : 42ULL;
    tcfg.save_format  = save_format;

    const std::string log_tmpl =
        (oom_train_spec.present && !oom_train_spec.log_format.empty())
            ? oom_train_spec.log_format
            : "[Epoch {epoch}/{epochs} Step {step}/{steps}] loss={loss} acc={acc} val_loss={val_loss} val_acc={val_acc} lr={lr} ({ms}ms)";
    const int steps_per_epoch = std::max(1, n_train / std::max(1, batch_size));

    llmoo::TrainMetrics final_val{};
    bool ok = model.train(train_view, tcfg, (n_val > 0) ? &test_view : nullptr,
        [&](int epoch, const llmoo::TrainMetrics& tr, const llmoo::TrainMetrics* va, double ms) {
            if (va) final_val = *va;
            std::string line = llmoo::data::format_train_log_line(
                log_tmpl, epoch, epochs, steps_per_epoch, steps_per_epoch, tr, va, lr, ms);
            std::printf("[train_mnist] %s\n", line.c_str());
        });
    if (!ok) {
        std::fprintf(stderr, "[train_mnist] Training failed!\n");
        return 1;
    }

    // 6. Save in requested format and verify reload parity
    if (model.save(save_path.c_str(), fmt)) {
        std::printf("[train_mnist] Saved trained weights (%s) to %s\n",
                    llmoo::io::model_format_name(fmt), save_path.c_str());
        llmoo::Model reloaded;
        bool reload_ok = oom_path.empty()
                             ? reloaded.init(save_path.c_str())
                             : reloaded.init_from_oom(save_path.c_str(), oom_path.c_str());
        if (reload_ok && n_val > 0) {
            llmoo::TrainMetrics reload_eval{};
            reloaded.evaluate(test_view, batch_size, reload_eval);
            std::printf("[train_mnist] Reloaded model verify: test_loss=%.4f test_acc=%.2f%% (%d/%d)\n",
                        reload_eval.loss, reload_eval.accuracy * 100.0,
                        reload_eval.correct, reload_eval.total);

            const int preview = std::min(10, n_val);
            std::printf("[train_mnist] First %d test digits (true -> pred): ", preview);
            for (int i = 0; i < preview; ++i) {
                std::vector<float> sample(
                    loaded_ds.val_x.begin() + static_cast<size_t>(i) * static_cast<size_t>(loaded_ds.feature_dim),
                    loaded_ds.val_x.begin() + static_cast<size_t>(i + 1) * static_cast<size_t>(loaded_ds.feature_dim));
                int32_t pred = reloaded.predict_class(sample);
                std::printf("%d->%d ", loaded_ds.val_y[static_cast<size_t>(i)], pred);
            }
            std::printf("\n");
        }
    }

    const double min_acc = (n_val >= 5000) ? 0.95 : 0.90;
    if (n_val > 0 && final_val.accuracy < min_acc) {
        std::fprintf(stderr, "[train_mnist] Warning: test accuracy %.2f%% < %.0f%%\n",
                     final_val.accuracy * 100.0, min_acc * 100.0);
        return 1;
    }
    std::printf("[train_mnist] PASS: MNIST handwritten digit classifier reached %.2f%% test accuracy!\n",
                final_val.accuracy * 100.0);
    return 0;
}
