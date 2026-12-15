#include "llmoo/data/mnist_dataset.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace llmoo::data {

namespace {

constexpr std::uint32_t kImageMagic = 2051;
constexpr std::uint32_t kLabelMagic = 2049;

std::ifstream open_binary(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Failed to open MNIST file: " + path.string());
    }
    return stream;
}

} // namespace

MnistDataset MnistDataset::load(const std::filesystem::path& images_path,
                                const std::filesystem::path& labels_path) {
    std::ifstream images = open_binary(images_path);
    std::ifstream labels = open_binary(labels_path);

    expect_magic(read_be_u32(images), kImageMagic, "MNIST image");
    expect_magic(read_be_u32(labels), kLabelMagic, "MNIST label");

    const std::uint32_t image_count = read_be_u32(images);
    const std::uint32_t label_count = read_be_u32(labels);
    if (image_count != label_count) {
        throw std::runtime_error("MNIST image count does not match label count.");
    }

    MnistDataset dataset;
    dataset.rows_ = static_cast<int>(read_be_u32(images));
    dataset.cols_ = static_cast<int>(read_be_u32(images));

    const std::size_t pixels_per_image =
        static_cast<std::size_t>(dataset.rows_) * static_cast<std::size_t>(dataset.cols_);
    dataset.samples_.resize(image_count);

    for (std::uint32_t i = 0; i < image_count; ++i) {
        auto& s = dataset.samples_[i];
        s.pixels.resize(pixels_per_image);
        images.read(reinterpret_cast<char*>(s.pixels.data()),
                    static_cast<std::streamsize>(s.pixels.size()));
        labels.read(reinterpret_cast<char*>(&s.label), 1);
        if (!images || !labels) {
            throw std::runtime_error("Unexpected EOF while reading MNIST IDX files.");
        }
    }
    return dataset;
}

MnistDataset MnistDataset::load_training_set(const std::filesystem::path& dataset_root) {
    return load(dataset_root / "train-images-idx3-ubyte",
                dataset_root / "train-labels-idx1-ubyte");
}

MnistDataset MnistDataset::load_test_set(const std::filesystem::path& dataset_root) {
    return load(dataset_root / "t10k-images-idx3-ubyte",
                dataset_root / "t10k-labels-idx1-ubyte");
}

const MnistSample& MnistDataset::sample(std::size_t index) const {
    if (index >= samples_.size()) {
        throw std::out_of_range("MNIST sample index out of range.");
    }
    return samples_[index];
}

std::vector<float> MnistDataset::sample_to_normalized_floats(std::size_t index) const {
    const auto& s = sample(index);
    std::vector<float> out(s.pixels.size());
    for (std::size_t i = 0; i < s.pixels.size(); ++i) {
        out[i] = static_cast<float>(s.pixels[i]) / 255.0f;
    }
    return out;
}

void MnistDataset::to_flat_arrays(std::vector<float>& out_features,
                                  std::vector<int32_t>& out_labels,
                                  std::size_t max_samples) const {
    const std::size_t count = (max_samples > 0) ? std::min(max_samples, samples_.size()) : samples_.size();
    const std::size_t fdim  = static_cast<std::size_t>(feature_dim());
    out_features.resize(count * fdim);
    out_labels.resize(count);

    for (std::size_t i = 0; i < count; ++i) {
        out_labels[i] = static_cast<int32_t>(samples_[i].label);
        float* dst    = out_features.data() + i * fdim;
        for (std::size_t j = 0; j < fdim; ++j) {
            dst[j] = static_cast<float>(samples_[i].pixels[j]) / 255.0f;
        }
    }
}

std::uint32_t MnistDataset::read_be_u32(std::istream& input) {
    unsigned char bytes[4] = {};
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) {
        throw std::runtime_error("Failed to read 32-bit IDX header field.");
    }
    return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
           (static_cast<std::uint32_t>(bytes[1]) << 16U) |
           (static_cast<std::uint32_t>(bytes[2]) << 8U)  |
           static_cast<std::uint32_t>(bytes[3]);
}

void MnistDataset::expect_magic(std::uint32_t actual, std::uint32_t expected, const std::string& kind) {
    if (actual != expected) {
        throw std::runtime_error(kind + " file unexpected magic: " + std::to_string(actual));
    }
}

} // namespace llmoo::data
