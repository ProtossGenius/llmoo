#pragma once

#include "llmoo/core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <string>
#include <vector>

namespace llmoo::data {

struct MnistSample {
    std::uint8_t              label = 0;
    std::vector<std::uint8_t> pixels;
};

class MnistDataset {
public:
    static MnistDataset load(const std::filesystem::path& images_path,
                             const std::filesystem::path& labels_path);

    static MnistDataset load_training_set(const std::filesystem::path& dataset_root);
    static MnistDataset load_test_set(const std::filesystem::path& dataset_root);

    const MnistSample& sample(std::size_t index) const;
    std::vector<float> sample_to_normalized_floats(std::size_t index) const;

    // 导出连续平铺的浮点特征与 int32 标签，直接对接 llmoo::DatasetView
    void to_flat_arrays(std::vector<float>& out_features,
                        std::vector<int32_t>& out_labels,
                        std::size_t max_samples = 0) const;

    std::size_t size() const noexcept { return samples_.size(); }
    int         rows() const noexcept { return rows_; }
    int         cols() const noexcept { return cols_; }
    int         feature_dim() const noexcept { return rows_ * cols_; }
    bool        empty() const noexcept { return samples_.empty(); }

private:
    static std::uint32_t read_be_u32(std::istream& input);
    static void          expect_magic(std::uint32_t actual, std::uint32_t expected, const std::string& kind);

    int                      rows_ = 0;
    int                      cols_ = 0;
    std::vector<MnistSample> samples_;
};

} // namespace llmoo::data
