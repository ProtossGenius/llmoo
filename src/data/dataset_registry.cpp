#include "llmoo/data/dataset_registry.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace llmoo::data {

namespace {

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool read_file_bytes_disk(const std::filesystem::path& p, std::vector<uint8_t>& out_bytes) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return false;
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const auto sz = ifs.tellg();
    if (sz < 0) return false;
    out_bytes.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz);
        if (!ifs) return false;
    }
    return true;
}

uint32_t read_be_u32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24U) |
           (static_cast<uint32_t>(p[1]) << 16U) |
           (static_cast<uint32_t>(p[2]) << 8U)  |
           static_cast<uint32_t>(p[3]);
}

uint16_t read_le_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

int32_t read_le_i32(const uint8_t* p) {
    uint32_t v = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8U) |
                 (static_cast<uint32_t>(p[2]) << 16U) |
                 (static_cast<uint32_t>(p[3]) << 24U);
    int32_t out = 0;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

// ============================================================================
// 1. Built-in Loader: "idx" (IDX3/IDX2 images + IDX1 labels, e.g. MNIST)
// ============================================================================
bool parse_idx_pair(const std::vector<uint8_t>& img_bytes,
                    const std::vector<uint8_t>& lbl_bytes,
                    double                      normalize,
                    int64_t                     max_samples,
                    std::vector<float>&         out_x,
                    std::vector<int32_t>&       out_y,
                    int&                        out_feature_dim,
                    int&                        out_max_label,
                    std::string*                err) {
    if (img_bytes.size() < 8) {
        return set_err(err, "IDX image file is too small (< 8 bytes)");
    }
    if (lbl_bytes.size() < 8) {
        return set_err(err, "IDX label file is too small (< 8 bytes)");
    }

    const uint32_t img_magic = read_be_u32(img_bytes.data());
    const uint32_t lbl_magic = read_be_u32(lbl_bytes.data());
    if (img_magic != 2051U && img_magic != 2050U) {
        return set_err(err, "Unexpected IDX image magic " + std::to_string(img_magic) +
                            " (expected 2051 for IDX3 or 2050 for IDX2)");
    }
    if (lbl_magic != 2049U) {
        return set_err(err, "Unexpected IDX label magic " + std::to_string(lbl_magic) +
                            " (expected 2049 for IDX1)");
    }

    const uint32_t img_count = read_be_u32(img_bytes.data() + 4);
    const uint32_t lbl_count = read_be_u32(lbl_bytes.data() + 4);
    if (img_count != lbl_count) {
        return set_err(err, "IDX image count (" + std::to_string(img_count) +
                            ") does not match label count (" + std::to_string(lbl_count) + ")");
    }

    size_t img_header_size = 0;
    size_t fdim = 0;
    if (img_magic == 2051U) {
        if (img_bytes.size() < 16) {
            return set_err(err, "IDX3 image file truncated in 16-byte header");
        }
        const uint32_t rows = read_be_u32(img_bytes.data() + 8);
        const uint32_t cols = read_be_u32(img_bytes.data() + 12);
        fdim = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        img_header_size = 16;
    } else {
        if (img_bytes.size() < 12) {
            return set_err(err, "IDX2 feature file truncated in 12-byte header");
        }
        fdim = static_cast<size_t>(read_be_u32(img_bytes.data() + 8));
        img_header_size = 12;
    }

    if (fdim == 0) {
        return set_err(err, "IDX image feature dimension is 0");
    }

    const size_t expected_img_bytes = img_header_size + static_cast<size_t>(img_count) * fdim;
    const size_t expected_lbl_bytes = 8 + static_cast<size_t>(lbl_count);
    if (img_bytes.size() < expected_img_bytes) {
        return set_err(err, "IDX image file truncated: expected " + std::to_string(expected_img_bytes) +
                            " bytes, got " + std::to_string(img_bytes.size()));
    }
    if (lbl_bytes.size() < expected_lbl_bytes) {
        return set_err(err, "IDX label file truncated: expected " + std::to_string(expected_lbl_bytes) +
                            " bytes, got " + std::to_string(lbl_bytes.size()));
    }

    const size_t count = (max_samples > 0)
                             ? std::min(static_cast<size_t>(max_samples), static_cast<size_t>(img_count))
                             : static_cast<size_t>(img_count);
    const float inv_norm = (normalize > 0.0) ? static_cast<float>(1.0 / normalize) : 1.0f;

    out_feature_dim = static_cast<int>(fdim);
    out_x.resize(count * fdim);
    out_y.resize(count);

    const uint8_t* pix_base = img_bytes.data() + img_header_size;
    const uint8_t* lbl_base = lbl_bytes.data() + 8;

    for (size_t i = 0; i < count; ++i) {
        const int32_t y = static_cast<int32_t>(lbl_base[i]);
        out_y[i] = y;
        if (y > out_max_label) out_max_label = y;

        const uint8_t* src = pix_base + i * fdim;
        float*         dst = out_x.data() + i * fdim;
        for (size_t j = 0; j < fdim; ++j) {
            dst[j] = static_cast<float>(src[j]) * inv_norm;
        }
    }
    return true;
}

bool load_idx_dataset(const oom::CompiledTrainSpec& spec,
                      const FileReadProvider&       reader,
                      const ByteBpeTokenizer*       /*tok*/,
                      LoadedDataset&                out,
                      std::string*                  err) {
    const std::string images_path = spec.get_string("images", spec.get_string("path", ""));
    const std::string labels_path = spec.get_string("labels", "");
    if (images_path.empty() || labels_path.empty()) {
        return set_err(err, "IDX dataset requires 'images' and 'labels' paths in dataset(format=\"idx\", ...)");
    }

    const double  normalize       = spec.get_double("normalize", 255.0);
    const int64_t max_samples     = spec.get_int("max_samples", 0);
    const int64_t val_max_samples = spec.get_int("val_max_samples", 0);
    const int     cfg_classes     = static_cast<int>(spec.get_int("num_classes", 0));

    std::vector<uint8_t> img_bytes, lbl_bytes;
    if (!reader(images_path, img_bytes)) {
        return set_err(err, "Failed to read IDX images file: '" + images_path + "'");
    }
    if (!reader(labels_path, lbl_bytes)) {
        return set_err(err, "Failed to read IDX labels file: '" + labels_path + "'");
    }

    int max_label = -1;
    int fdim = 0;
    if (!parse_idx_pair(img_bytes, lbl_bytes, normalize, max_samples,
                        out.train_x, out.train_y, fdim, max_label, err)) {
        return false;
    }

    const std::string val_images = spec.get_string("val_images", "");
    const std::string val_labels = spec.get_string("val_labels", "");
    if (!val_images.empty() && !val_labels.empty()) {
        std::vector<uint8_t> vimg, vlbl;
        if (!reader(val_images, vimg)) {
            return set_err(err, "Failed to read IDX validation images file: '" + val_images + "'");
        }
        if (!reader(val_labels, vlbl)) {
            return set_err(err, "Failed to read IDX validation labels file: '" + val_labels + "'");
        }
        int val_fdim = 0;
        if (!parse_idx_pair(vimg, vlbl, normalize, val_max_samples,
                            out.val_x, out.val_y, val_fdim, max_label, err)) {
            return false;
        }
        if (val_fdim != fdim) {
            return set_err(err, "IDX validation feature_dim (" + std::to_string(val_fdim) +
                                ") does not match training feature_dim (" + std::to_string(fdim) + ")");
        }
    }

    out.feature_dim       = fdim;
    out.num_classes       = (cfg_classes > 0) ? cfg_classes : std::max(0, max_label + 1);
    out.is_token_sequence = false;
    out.seq_len           = 0;
    return true;
}

// ============================================================================
// Shared Causal LM Window Builder (used by token_bin, text_tokens, jsonl)
// ============================================================================
bool build_causal_lm_windows(const std::vector<int32_t>& tokens,
                             int                         seq_len,
                             int                         stride,
                             int64_t                     max_samples,
                             std::vector<float>&         out_x,
                             std::vector<int32_t>&       out_y,
                             int&                        out_max_tok,
                             const std::string&          source_desc,
                             std::string*                err) {
    if (seq_len <= 0) {
        return set_err(err, source_desc + ": 'seq_len' must be > 0");
    }
    if (stride <= 0) stride = seq_len;
    if (tokens.size() < static_cast<size_t>(seq_len) + 1U) {
        return set_err(err, source_desc + ": contains only " + std::to_string(tokens.size()) +
                            " tokens, need at least seq_len + 1 (" + std::to_string(seq_len + 1) + ")");
    }

    const size_t max_start = tokens.size() - static_cast<size_t>(seq_len) - 1U;
    size_t n_windows = (max_start / static_cast<size_t>(stride)) + 1U;
    if (max_samples > 0 && static_cast<size_t>(max_samples) < n_windows) {
        n_windows = static_cast<size_t>(max_samples);
    }

    out_x.resize(n_windows * static_cast<size_t>(seq_len));
    out_y.resize(n_windows * static_cast<size_t>(seq_len));

    for (size_t w = 0; w < n_windows; ++w) {
        const size_t base = w * static_cast<size_t>(stride);
        float*   dst_x = out_x.data() + w * static_cast<size_t>(seq_len);
        int32_t* dst_y = out_y.data() + w * static_cast<size_t>(seq_len);
        for (int t = 0; t < seq_len; ++t) {
            const int32_t inp = tokens[base + static_cast<size_t>(t)];
            const int32_t tgt = tokens[base + static_cast<size_t>(t) + 1U];
            dst_x[t] = static_cast<float>(inp);
            dst_y[t] = tgt;
            if (inp > out_max_tok) out_max_tok = inp;
            if (tgt > out_max_tok) out_max_tok = tgt;
        }
    }
    return true;
}

std::vector<int32_t> tokenize_utf8_text(const std::string&      text,
                                        const ByteBpeTokenizer* tok,
                                        bool&                   used_byte_fallback) {
    if (tok && !tok->empty()) {
        used_byte_fallback = false;
        return tok->encode(String(text));
    }
    used_byte_fallback = true;
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) {
        ids.push_back(static_cast<int32_t>(c));
    }
    return ids;
}

// ============================================================================
// 2. Built-in Loader: "token_bin" (raw uint16 / int32 binary token stream)
// ============================================================================
bool decode_token_bin_bytes(const std::vector<uint8_t>& bytes,
                            const std::string&          dtype,
                            std::vector<int32_t>&       out_tokens,
                            std::string*                err) {
    if (dtype == "uint16" || dtype == "u16") {
        if (bytes.size() % 2 != 0) {
            return set_err(err, "token_bin file size (" + std::to_string(bytes.size()) +
                                " bytes) is not divisible by 2 for dtype='uint16'");
        }
        const size_t n = bytes.size() / 2;
        out_tokens.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out_tokens[i] = static_cast<int32_t>(read_le_u16(bytes.data() + i * 2));
        }
        return true;
    }
    if (dtype == "int32" || dtype == "i32" || dtype == "uint32" || dtype == "u32") {
        if (bytes.size() % 4 != 0) {
            return set_err(err, "token_bin file size (" + std::to_string(bytes.size()) +
                                " bytes) is not divisible by 4 for dtype='" + dtype + "'");
        }
        const size_t n = bytes.size() / 4;
        out_tokens.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out_tokens[i] = read_le_i32(bytes.data() + i * 4);
        }
        return true;
    }
    return set_err(err, "Unsupported token_bin dtype '" + dtype + "' (supported: \"uint16\", \"int32\")");
}

bool load_token_bin_dataset(const oom::CompiledTrainSpec& spec,
                            const FileReadProvider&       reader,
                            const ByteBpeTokenizer*       /*tok*/,
                            LoadedDataset&                out,
                            std::string*                  err) {
    const std::string path = spec.get_string("path", "");
    if (path.empty()) {
        return set_err(err, "token_bin dataset requires 'path' attribute");
    }
    const std::string dtype       = spec.get_string("dtype", "uint16");
    const int         seq_len     = static_cast<int>(spec.get_int("seq_len", 64));
    const int         stride      = static_cast<int>(spec.get_int("stride", seq_len));
    const int         vocab_size  = static_cast<int>(spec.get_int("vocab_size", 0));
    const int64_t     max_samples = spec.get_int("max_samples", 0);
    const int64_t     val_max     = spec.get_int("val_max_samples", 0);

    std::vector<uint8_t> raw;
    if (!reader(path, raw)) {
        return set_err(err, "Failed to read token_bin file: '" + path + "'");
    }
    std::vector<int32_t> tokens;
    if (!decode_token_bin_bytes(raw, dtype, tokens, err)) return false;

    int max_tok = -1;
    if (!build_causal_lm_windows(tokens, seq_len, stride, max_samples,
                                 out.train_x, out.train_y, max_tok, "token_bin '" + path + "'", err)) {
        return false;
    }

    const std::string val_path = spec.get_string("val_path", "");
    if (!val_path.empty()) {
        std::vector<uint8_t> vraw;
        if (!reader(val_path, vraw)) {
            return set_err(err, "Failed to read token_bin validation file: '" + val_path + "'");
        }
        std::vector<int32_t> vtoks;
        if (!decode_token_bin_bytes(vraw, dtype, vtoks, err)) return false;
        if (!build_causal_lm_windows(vtoks, seq_len, stride, val_max,
                                     out.val_x, out.val_y, max_tok, "token_bin '" + val_path + "'", err)) {
            return false;
        }
    }

    out.feature_dim       = seq_len;
    out.seq_len           = seq_len;
    out.num_classes       = (vocab_size > 0) ? vocab_size : std::max(0, max_tok + 1);
    out.is_token_sequence = true;
    return true;
}

// ============================================================================
// 3. Built-in Loader: "text_tokens" (UTF-8 text tokenized via BPE or bytes)
// ============================================================================
bool load_text_tokens_dataset(const oom::CompiledTrainSpec& spec,
                              const FileReadProvider&       reader,
                              const ByteBpeTokenizer*       tok,
                              LoadedDataset&                out,
                              std::string*                  err) {
    const std::string path = spec.get_string("path", "");
    if (path.empty()) {
        return set_err(err, "text_tokens dataset requires 'path' attribute");
    }
    const int     seq_len     = static_cast<int>(spec.get_int("seq_len", 64));
    const int     stride      = static_cast<int>(spec.get_int("stride", seq_len));
    const int     vocab_size  = static_cast<int>(spec.get_int("vocab_size", 0));
    const int64_t max_samples = spec.get_int("max_samples", 0);
    const int64_t val_max     = spec.get_int("val_max_samples", 0);

    std::vector<uint8_t> raw;
    if (!reader(path, raw)) {
        return set_err(err, "Failed to read text_tokens file: '" + path + "'");
    }
    std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
    bool byte_fb = false;
    std::vector<int32_t> tokens = tokenize_utf8_text(text, tok, byte_fb);

    int max_tok = -1;
    if (!build_causal_lm_windows(tokens, seq_len, stride, max_samples,
                                 out.train_x, out.train_y, max_tok, "text_tokens '" + path + "'", err)) {
        return false;
    }

    const std::string val_path = spec.get_string("val_path", "");
    if (!val_path.empty()) {
        std::vector<uint8_t> vraw;
        if (!reader(val_path, vraw)) {
            return set_err(err, "Failed to read text_tokens validation file: '" + val_path + "'");
        }
        std::string vtext(reinterpret_cast<const char*>(vraw.data()), vraw.size());
        bool vfb = false;
        std::vector<int32_t> vtoks = tokenize_utf8_text(vtext, tok, vfb);
        if (!build_causal_lm_windows(vtoks, seq_len, stride, val_max,
                                     out.val_x, out.val_y, max_tok, "text_tokens '" + val_path + "'", err)) {
            return false;
        }
    }

    int inferred_vocab = std::max(0, max_tok + 1);
    if (byte_fb && inferred_vocab < 256) inferred_vocab = 256;

    out.feature_dim       = seq_len;
    out.seq_len           = seq_len;
    out.num_classes       = (vocab_size > 0) ? vocab_size : inferred_vocab;
    out.is_token_sequence = true;
    return true;
}

// ============================================================================
// 4. Built-in Loader: "csv" (tabular numeric CSV)
// ============================================================================
std::vector<std::string> split_csv_row(const std::string& line, char delim) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                cur.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (c == delim && !in_quotes) {
            fields.push_back(trim_copy(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    fields.push_back(trim_copy(cur));
    return fields;
}

bool parse_csv_bytes(const std::vector<uint8_t>& bytes,
                     char                        delim,
                     bool                        has_header,
                     int                         label_col,
                     double                      normalize,
                     int64_t                     max_samples,
                     std::vector<float>&         out_x,
                     std::vector<int32_t>&       out_y,
                     int&                        out_fdim,
                     int&                        out_max_label,
                     const std::string&          path_desc,
                     std::string*                err) {
    std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::istringstream iss(text);
    std::string line;
    int line_no = 0;
    bool skipped_header = !has_header;
    int expected_cols = -1;
    int resolved_label_col = -1;
    const float inv_norm = (normalize != 0.0) ? static_cast<float>(1.0 / normalize) : 1.0f;
    size_t row_count = 0;

    while (std::getline(iss, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim_copy(line).empty()) continue;

        if (!skipped_header) {
            skipped_header = true;
            continue;
        }
        if (max_samples > 0 && row_count >= static_cast<size_t>(max_samples)) break;

        auto fields = split_csv_row(line, delim);
        if (fields.size() < 2) {
            return set_err(err, "CSV '" + path_desc + "' line " + std::to_string(line_no) +
                                ": expected at least 2 columns (features + label)");
        }
        if (expected_cols < 0) {
            expected_cols = static_cast<int>(fields.size());
            resolved_label_col = (label_col < 0) ? (expected_cols + label_col) : label_col;
            if (resolved_label_col < 0 || resolved_label_col >= expected_cols) {
                return set_err(err, "CSV '" + path_desc + "': label_col=" + std::to_string(label_col) +
                                    " out of range for " + std::to_string(expected_cols) + " columns");
            }
            out_fdim = expected_cols - 1;
        } else if (static_cast<int>(fields.size()) != expected_cols) {
            return set_err(err, "CSV '" + path_desc + "' line " + std::to_string(line_no) +
                                ": column count mismatch (expected " + std::to_string(expected_cols) +
                                ", got " + std::to_string(fields.size()) + ")");
        }

        int32_t lbl = 0;
        for (int c = 0; c < expected_cols; ++c) {
            const std::string& f = fields[static_cast<size_t>(c)];
            char* endp = nullptr;
            if (c == resolved_label_col) {
                long long v = std::strtoll(f.c_str(), &endp, 10);
                if (!endp || endp == f.c_str() || *endp != '\0') {
                    double dv = std::strtod(f.c_str(), &endp);
                    if (!endp || endp == f.c_str() || *endp != '\0') {
                        return set_err(err, "CSV '" + path_desc + "' line " + std::to_string(line_no) +
                                            ": non-numeric label '" + f + "'");
                    }
                    lbl = static_cast<int32_t>(dv);
                } else {
                    lbl = static_cast<int32_t>(v);
                }
            } else {
                double fv = std::strtod(f.c_str(), &endp);
                if (!endp || endp == f.c_str() || *endp != '\0') {
                    return set_err(err, "CSV '" + path_desc + "' line " + std::to_string(line_no) +
                                        " col " + std::to_string(c) + ": non-numeric feature '" + f + "'");
                }
                out_x.push_back(static_cast<float>(fv) * inv_norm);
            }
        }
        out_y.push_back(lbl);
        if (lbl > out_max_label) out_max_label = lbl;
        ++row_count;
    }

    if (row_count == 0) {
        return set_err(err, "CSV '" + path_desc + "' contains no data rows");
    }
    return true;
}

bool load_csv_dataset(const oom::CompiledTrainSpec& spec,
                      const FileReadProvider&       reader,
                      const ByteBpeTokenizer*       /*tok*/,
                      LoadedDataset&                out,
                      std::string*                  err) {
    const std::string path = spec.get_string("path", "");
    if (path.empty()) {
        return set_err(err, "CSV dataset requires 'path' attribute");
    }
    const std::string delim_s     = spec.get_string("delimiter", ",");
    const char        delim       = delim_s.empty() ? ',' : delim_s[0];
    const bool        has_header  = spec.get_bool("has_header", true);
    const int         label_col   = static_cast<int>(spec.get_int("label_col", -1));
    const double      normalize   = spec.get_double("normalize", 1.0);
    const int         cfg_classes = static_cast<int>(spec.get_int("num_classes", 0));
    const int64_t     max_samples = spec.get_int("max_samples", 0);
    const int64_t     val_max     = spec.get_int("val_max_samples", 0);

    std::vector<uint8_t> raw;
    if (!reader(path, raw)) {
        return set_err(err, "Failed to read CSV file: '" + path + "'");
    }

    int fdim = 0;
    int max_label = -1;
    if (!parse_csv_bytes(raw, delim, has_header, label_col, normalize, max_samples,
                         out.train_x, out.train_y, fdim, max_label, path, err)) {
        return false;
    }

    const std::string val_path = spec.get_string("val_path", "");
    if (!val_path.empty()) {
        std::vector<uint8_t> vraw;
        if (!reader(val_path, vraw)) {
            return set_err(err, "Failed to read CSV validation file: '" + val_path + "'");
        }
        int val_fdim = 0;
        if (!parse_csv_bytes(vraw, delim, has_header, label_col, normalize, val_max,
                             out.val_x, out.val_y, val_fdim, max_label, val_path, err)) {
            return false;
        }
        if (val_fdim != fdim) {
            return set_err(err, "CSV validation feature_dim (" + std::to_string(val_fdim) +
                                ") does not match training feature_dim (" + std::to_string(fdim) + ")");
        }
    }

    out.feature_dim       = fdim;
    out.num_classes       = (cfg_classes > 0) ? cfg_classes : std::max(0, max_label + 1);
    out.is_token_sequence = false;
    out.seq_len           = 0;
    return true;
}

// ============================================================================
// 5. Built-in Loader: "jsonl" (JSON Lines: text causal LM OR features+label)
// ============================================================================
bool parse_jsonl_features(const std::vector<uint8_t>& bytes,
                          const std::string&          features_field,
                          const std::string&          label_field,
                          double                      normalize,
                          int64_t                     max_samples,
                          std::vector<float>&         out_x,
                          std::vector<int32_t>&       out_y,
                          int&                        out_fdim,
                          int&                        out_max_label,
                          const std::string&          path_desc,
                          std::string*                err) {
    std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::istringstream iss(text);
    std::string line;
    int line_no = 0;
    const float inv_norm = (normalize != 0.0) ? static_cast<float>(1.0 / normalize) : 1.0f;
    size_t row_count = 0;

    while (std::getline(iss, line)) {
        ++line_no;
        std::string trimmed = trim_copy(line);
        if (trimmed.empty()) continue;
        if (max_samples > 0 && row_count >= static_cast<size_t>(max_samples)) break;

        nlohmann::json obj;
        try {
            obj = nlohmann::json::parse(trimmed);
        } catch (const std::exception& ex) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": invalid JSON (" + ex.what() + ")");
        }
        if (!obj.is_object()) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": expected JSON object");
        }
        if (!obj.contains(features_field) || !obj[features_field].is_array()) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": missing array field '" + features_field + "'");
        }
        if (!obj.contains(label_field) || !obj[label_field].is_number()) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": missing numeric label field '" + label_field + "'");
        }
        const auto& arr = obj[features_field];
        const int fdim = static_cast<int>(arr.size());
        if (fdim == 0) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": empty features array");
        }
        if (out_fdim == 0) {
            out_fdim = fdim;
        } else if (fdim != out_fdim) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": feature_dim mismatch (expected " + std::to_string(out_fdim) +
                                ", got " + std::to_string(fdim) + ")");
        }

        for (const auto& el : arr) {
            if (!el.is_number()) {
                return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                    ": non-numeric element in '" + features_field + "'");
            }
            out_x.push_back(el.get<float>() * inv_norm);
        }
        const int32_t lbl = obj[label_field].get<int32_t>();
        out_y.push_back(lbl);
        if (lbl > out_max_label) out_max_label = lbl;
        ++row_count;
    }

    if (row_count == 0) {
        return set_err(err, "JSONL '" + path_desc + "' contains no records");
    }
    return true;
}

bool parse_jsonl_text(const std::vector<uint8_t>& bytes,
                      const std::string&          text_field,
                      const ByteBpeTokenizer*     tok,
                      int                         seq_len,
                      int                         stride,
                      int64_t                     max_samples,
                      std::vector<float>&         out_x,
                      std::vector<int32_t>&       out_y,
                      int&                        out_max_tok,
                      bool&                       used_byte_fallback,
                      const std::string&          path_desc,
                      std::string*                err) {
    std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::istringstream iss(text);
    std::string line;
    int line_no = 0;
    std::string combined;

    while (std::getline(iss, line)) {
        ++line_no;
        std::string trimmed = trim_copy(line);
        if (trimmed.empty()) continue;

        nlohmann::json obj;
        try {
            obj = nlohmann::json::parse(trimmed);
        } catch (const std::exception& ex) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": invalid JSON (" + ex.what() + ")");
        }
        if (!obj.is_object() || !obj.contains(text_field) || !obj[text_field].is_string()) {
            return set_err(err, "JSONL '" + path_desc + "' line " + std::to_string(line_no) +
                                ": missing string field '" + text_field + "'");
        }
        if (!combined.empty()) combined.push_back('\n');
        combined += obj[text_field].get<std::string>();
    }

    if (combined.empty()) {
        return set_err(err, "JSONL '" + path_desc + "' contains no text records");
    }

    std::vector<int32_t> tokens = tokenize_utf8_text(combined, tok, used_byte_fallback);
    return build_causal_lm_windows(tokens, seq_len, stride, max_samples,
                                   out_x, out_y, out_max_tok, "JSONL '" + path_desc + "'", err);
}

bool load_jsonl_dataset(const oom::CompiledTrainSpec& spec,
                        const FileReadProvider&       reader,
                        const ByteBpeTokenizer*       tok,
                        LoadedDataset&                out,
                        std::string*                  err) {
    const std::string path = spec.get_string("path", "");
    if (path.empty()) {
        return set_err(err, "JSONL dataset requires 'path' attribute");
    }
    std::vector<uint8_t> raw;
    if (!reader(path, raw)) {
        return set_err(err, "Failed to read JSONL file: '" + path + "'");
    }

    std::string text_field     = spec.get_string("text_field", "");
    std::string features_field = spec.get_string("features_field", "");
    const std::string label_field = spec.get_string("label_field", "label");

    // Auto-detect mode if neither text_field nor features_field is explicitly specified
    if (text_field.empty() && features_field.empty()) {
        std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            std::string trimmed = trim_copy(line);
            if (trimmed.empty()) continue;
            try {
                auto obj = nlohmann::json::parse(trimmed);
                if (obj.is_object() && obj.contains("features") && obj["features"].is_array()) {
                    features_field = "features";
                } else {
                    text_field = "text";
                }
            } catch (...) {
                text_field = "text";
            }
            break;
        }
        if (text_field.empty() && features_field.empty()) text_field = "text";
    }

    const int64_t     max_samples = spec.get_int("max_samples", 0);
    const int64_t     val_max     = spec.get_int("val_max_samples", 0);
    const std::string val_path    = spec.get_string("val_path", "");

    if (!features_field.empty()) {
        const double normalize   = spec.get_double("normalize", 1.0);
        const int    cfg_classes = static_cast<int>(spec.get_int("num_classes", 0));
        int fdim = 0, max_label = -1;
        if (!parse_jsonl_features(raw, features_field, label_field, normalize, max_samples,
                                  out.train_x, out.train_y, fdim, max_label, path, err)) {
            return false;
        }
        if (!val_path.empty()) {
            std::vector<uint8_t> vraw;
            if (!reader(val_path, vraw)) {
                return set_err(err, "Failed to read JSONL validation file: '" + val_path + "'");
            }
            int vfdim = 0;
            if (!parse_jsonl_features(vraw, features_field, label_field, normalize, val_max,
                                      out.val_x, out.val_y, vfdim, max_label, val_path, err)) {
                return false;
            }
            if (vfdim != fdim) {
                return set_err(err, "JSONL validation feature_dim (" + std::to_string(vfdim) +
                                    ") does not match training feature_dim (" + std::to_string(fdim) + ")");
            }
        }
        out.feature_dim       = fdim;
        out.num_classes       = (cfg_classes > 0) ? cfg_classes : std::max(0, max_label + 1);
        out.is_token_sequence = false;
        out.seq_len           = 0;
        return true;
    }

    // Text causal LM mode
    const int seq_len    = static_cast<int>(spec.get_int("seq_len", 64));
    const int stride     = static_cast<int>(spec.get_int("stride", seq_len));
    const int vocab_size = static_cast<int>(spec.get_int("vocab_size", 0));
    int max_tok = -1;
    bool byte_fb = false;
    if (!parse_jsonl_text(raw, text_field, tok, seq_len, stride, max_samples,
                          out.train_x, out.train_y, max_tok, byte_fb, path, err)) {
        return false;
    }
    if (!val_path.empty()) {
        std::vector<uint8_t> vraw;
        if (!reader(val_path, vraw)) {
            return set_err(err, "Failed to read JSONL validation file: '" + val_path + "'");
        }
        bool vfb = false;
        if (!parse_jsonl_text(vraw, text_field, tok, seq_len, stride, val_max,
                              out.val_x, out.val_y, max_tok, vfb, val_path, err)) {
            return false;
        }
    }
    int inferred_vocab = std::max(0, max_tok + 1);
    if (byte_fb && inferred_vocab < 256) inferred_vocab = 256;

    out.feature_dim       = seq_len;
    out.seq_len           = seq_len;
    out.num_classes       = (vocab_size > 0) ? vocab_size : inferred_vocab;
    out.is_token_sequence = true;
    return true;
}

} // namespace

FileReadProvider make_disk_file_reader(const std::string& base_dir) {
    return [base_dir](const std::string& path, std::vector<uint8_t>& out_bytes) -> bool {
        namespace fs = std::filesystem;
        if (path.empty()) return false;
        fs::path p(path);
        if (p.is_absolute()) {
            return read_file_bytes_disk(p, out_bytes);
        }
        if (!base_dir.empty()) {
            fs::path cand = fs::path(base_dir) / p;
            if (read_file_bytes_disk(cand, out_bytes)) return true;
        }
        return read_file_bytes_disk(p, out_bytes);
    };
}

DatasetLoaderRegistry::DatasetLoaderRegistry() {
    register_builtin_loaders();
}

void DatasetLoaderRegistry::register_builtin_loaders() {
    loaders_["idx"]         = load_idx_dataset;
    loaders_["token_bin"]   = load_token_bin_dataset;
    loaders_["text_tokens"] = load_text_tokens_dataset;
    loaders_["csv"]         = load_csv_dataset;
    loaders_["jsonl"]       = load_jsonl_dataset;
}

DatasetLoaderRegistry& DatasetLoaderRegistry::instance() {
    static DatasetLoaderRegistry reg;
    return reg;
}

void DatasetLoaderRegistry::register_loader(const std::string& format, LoaderFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    loaders_[format] = std::move(fn);
}

bool DatasetLoaderRegistry::has_loader(const std::string& format) const {
    std::lock_guard<std::mutex> lk(mu_);
    return loaders_.find(format) != loaders_.end();
}

std::vector<std::string> DatasetLoaderRegistry::list_formats() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> fmts;
    fmts.reserve(loaders_.size());
    for (const auto& kv : loaders_) fmts.push_back(kv.first);
    std::sort(fmts.begin(), fmts.end());
    return fmts;
}

bool DatasetLoaderRegistry::load(const oom::CompiledTrainSpec& spec,
                                 const FileReadProvider&       reader,
                                 const ByteBpeTokenizer*       tok,
                                 LoadedDataset&                out,
                                 std::string*                  err) const {
    out = LoadedDataset{};
    if (!reader) {
        return set_err(err, "DatasetLoaderRegistry::load() requires a non-null FileReadProvider");
    }
    if (spec.dataset_format.empty()) {
        return set_err(err, "CompiledTrainSpec has empty dataset_format (specify dataset(format=\"...\", ...))");
    }

    LoaderFn fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = loaders_.find(spec.dataset_format);
        if (it == loaders_.end()) {
            std::string avail;
            for (const auto& kv : loaders_) {
                if (!avail.empty()) avail += ", ";
                avail += "\"" + kv.first + "\"";
            }
            return set_err(err, "No dataset loader registered for format '" + spec.dataset_format +
                                "' (available formats: " + avail +
                                "; register custom formats via DatasetLoaderRegistry::instance().register_loader(...))");
        }
        fn = it->second;
    }

    return fn(spec, reader, tok, out, err);
}

std::string format_train_log_line(const std::string&  fmt_template,
                                  int                 epoch,
                                  int                 total_epochs,
                                  int                 step,
                                  int                 total_steps,
                                  const TrainMetrics& train_m,
                                  const TrainMetrics* val_m,
                                  float               lr,
                                  double              elapsed_ms) {
    auto fmt_num = [](const char* pattern, double val) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), pattern, val);
        return std::string(buf);
    };

    std::string tmpl = fmt_template;
    if (tmpl.empty()) {
        tmpl = val_m
                   ? "[Epoch {epoch}/{epochs} Step {step}/{steps}] loss={loss} acc={acc} val_loss={val_loss} val_acc={val_acc} lr={lr} ({ms}ms, {samples_per_sec} samples/s)"
                   : "[Epoch {epoch}/{epochs} Step {step}/{steps}] loss={loss} acc={acc} lr={lr} ({ms}ms, {samples_per_sec} samples/s)";
    }

    const double sps = (elapsed_ms > 0.0 && train_m.total > 0)
                           ? (static_cast<double>(train_m.total) * 1000.0 / elapsed_ms)
                           : 0.0;

    tmpl = replace_all(std::move(tmpl), "{epoch}",           std::to_string(epoch));
    tmpl = replace_all(std::move(tmpl), "{epochs}",          std::to_string(total_epochs));
    tmpl = replace_all(std::move(tmpl), "{step}",            std::to_string(step));
    tmpl = replace_all(std::move(tmpl), "{steps}",           std::to_string(total_steps));
    tmpl = replace_all(std::move(tmpl), "{loss}",            fmt_num("%.4f", train_m.loss));
    tmpl = replace_all(std::move(tmpl), "{acc}",             fmt_num("%.2f%%", train_m.accuracy * 100.0));
    tmpl = replace_all(std::move(tmpl), "{val_loss}",        val_m ? fmt_num("%.4f", val_m->loss) : "n/a");
    tmpl = replace_all(std::move(tmpl), "{val_acc}",         val_m ? fmt_num("%.2f%%", val_m->accuracy * 100.0) : "n/a");
    tmpl = replace_all(std::move(tmpl), "{lr}",              fmt_num("%.6g", static_cast<double>(lr)));
    tmpl = replace_all(std::move(tmpl), "{ms}",              fmt_num("%.1f", elapsed_ms));
    tmpl = replace_all(std::move(tmpl), "{samples_per_sec}", fmt_num("%.1f", sps));
    return tmpl;
}

} // namespace llmoo::data
