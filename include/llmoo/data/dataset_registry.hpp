#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/model/tokenizer.hpp"
#include "llmoo/oom/compiler.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::data {

// Abstract byte-reading callback so native disk and Browser WASM VFS share identical dataset loaders
using FileReadProvider = std::function<bool(const std::string& path, std::vector<uint8_t>& out_bytes)>;

// Default disk-backed FileReadProvider (resolves relative paths against `base_dir`, then current directory)
FileReadProvider make_disk_file_reader(const std::string& base_dir = "");

struct LoadedDataset {
    std::vector<float>   train_x;
    std::vector<int32_t> train_y;
    std::vector<float>   val_x;
    std::vector<int32_t> val_y;
    int                  feature_dim       = 0;
    int                  num_classes       = 0;
    bool                 is_token_sequence = false;
    int                  seq_len           = 0;

    int train_sample_count() const noexcept {
        if (feature_dim <= 0) return 0;
        return static_cast<int>(train_x.size() / static_cast<size_t>(feature_dim));
    }

    int val_sample_count() const noexcept {
        if (feature_dim <= 0) return 0;
        return static_cast<int>(val_x.size() / static_cast<size_t>(feature_dim));
    }
};

// Plugin registry for extensible `.oom` `dataset(format=..., ...)` formats
class DatasetLoaderRegistry {
public:
    using LoaderFn = std::function<bool(const oom::CompiledTrainSpec& spec,
                                        const FileReadProvider&       reader,
                                        const ByteBpeTokenizer*       tok,
                                        LoadedDataset&                out,
                                        std::string*                  err)>;

    static DatasetLoaderRegistry& instance();

    void register_loader(const std::string& format, LoaderFn fn);
    bool has_loader(const std::string& format) const;
    std::vector<std::string> list_formats() const;

    bool load(const oom::CompiledTrainSpec& spec,
              const FileReadProvider&       reader,
              const ByteBpeTokenizer*       tok,
              LoadedDataset&                out,
              std::string*                  err = nullptr) const;

private:
    DatasetLoaderRegistry();
    void register_builtin_loaders();

    mutable std::mutex                        mu_;
    std::unordered_map<std::string, LoaderFn> loaders_;
};

// Format a training progress log line using placeholders:
// {epoch}, {epochs}, {step}, {steps}, {loss}, {acc}, {val_loss}, {val_acc}, {lr}, {ms}, {samples_per_sec}
std::string format_train_log_line(const std::string&  fmt_template,
                                  int                 epoch,
                                  int                 total_epochs,
                                  int                 step,
                                  int                 total_steps,
                                  const TrainMetrics& train_m,
                                  const TrainMetrics* val_m,
                                  float               lr,
                                  double              elapsed_ms);

} // namespace llmoo::data
