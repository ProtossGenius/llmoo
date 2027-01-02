#include "llmoo/model/oom_pipeline_runner.hpp"

#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/pass.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

namespace llmoo {

namespace {

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string expand_tilde(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() == 1 || p[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home && home[0] != '\0') return std::string(home) + p.substr(1);
    }
    return p;
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool wildcard_match_segment(const char* pat, const char* str, bool ci) {
    const char* star_p = nullptr;
    const char* star_s = nullptr;
    auto eq = [&](char a, char b) {
        if (!ci) return a == b;
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    while (*str) {
        if (*pat == '*') {
            star_p = pat++;
            star_s = str;
        } else if (*pat == '?' || eq(*pat, *str)) {
            ++pat;
            ++str;
        } else if (star_p) {
            pat = star_p + 1;
            str = ++star_s;
        } else {
            return false;
        }
    }
    while (*pat == '*') ++pat;
    return *pat == '\0';
}

bool resolve_single_glob(const std::string& root_dir,
                         const std::string& raw_pattern,
                         std::string&       out_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string pat = expand_tilde(trim_ws(raw_pattern));
    if (pat.empty()) return false;

    const bool has_glob = (pat.find('*') != std::string::npos || pat.find('?') != std::string::npos);
    fs::path p(pat);
    if (!has_glob) {
        if (p.is_absolute()) {
            if (fs::exists(p, ec)) { out_path = p.string(); return true; }
            return false;
        }
        if (!root_dir.empty()) {
            fs::path cand = (fs::path(root_dir) / p).lexically_normal();
            if (fs::exists(cand, ec)) { out_path = cand.string(); return true; }
        }
        if (fs::exists(p, ec)) { out_path = p.string(); return true; }
        return false;
    }

    fs::path dir_part = p.parent_path();
    const std::string file_pat = p.filename().string();
    fs::path search_dir = p.is_absolute()
                              ? dir_part
                              : (root_dir.empty() ? (dir_part.empty() ? fs::path(".") : dir_part)
                                                  : (fs::path(root_dir) / dir_part));
    if (!fs::is_directory(search_dir, ec)) return false;

    std::vector<std::string> matches;
    for (const auto& entry : fs::directory_iterator(search_dir, ec)) {
        const std::string fname = entry.path().filename().string();
        if (wildcard_match_segment(file_pat.c_str(), fname.c_str(), /*ci=*/true)) {
            matches.push_back(entry.path().string());
        }
    }
    if (matches.empty()) return false;
    std::sort(matches.begin(), matches.end());
    out_path = matches.front();
    return true;
}

bool resolve_multi_glob(const std::string& root_dir,
                        const std::string& alt_patterns,
                        std::string&       out_path) {
    size_t pos = 0;
    while (pos <= alt_patterns.size()) {
        size_t bar = alt_patterns.find('|', pos);
        if (bar == std::string::npos) bar = alt_patterns.size();
        const std::string seg = trim_ws(alt_patterns.substr(pos, bar - pos));
        if (!seg.empty() && resolve_single_glob(root_dir, seg, out_path)) {
            return true;
        }
        if (bar == alt_patterns.size()) break;
        pos = bar + 1;
    }
    return false;
}

float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float round_bf16_scalar(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool read_safetensors_header(const std::string& path, nlohmann::json& out_hdr, uint64_t& out_data_base) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (128ULL << 20)) return false;
    std::string raw(static_cast<size_t>(hdr_len), '\0');
    ifs.read(raw.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;
    out_hdr = nlohmann::json::parse(raw, nullptr, false);
    if (!out_hdr.is_object()) return false;
    out_data_base = 8ULL + hdr_len;
    return true;
}

bool read_weight_tensor_small(const std::string& path, const std::string& key, PipelineTensor& out_t) {
    nlohmann::json hdr;
    uint64_t data_base = 0;
    if (read_safetensors_header(path, hdr, data_base)) {
        std::string eff_key = key;
        if (!hdr.contains(eff_key)) eff_key = "model.diffusion_model." + key;
        if (!hdr.contains(eff_key) || !hdr[eff_key].is_object()) return false;
        const auto& entry = hdr[eff_key];
        const std::string dt = entry.value("dtype", "");
        const auto& offs = entry["data_offsets"];
        if (!offs.is_array() || offs.size() != 2u) return false;
        const uint64_t beg = offs[0].get<uint64_t>();
        const uint64_t end = offs[1].get<uint64_t>();
        if (end < beg) return false;
        const size_t nbytes = static_cast<size_t>(end - beg);
        std::vector<uint8_t> raw(nbytes);
        if (nbytes > 0) {
            std::ifstream ifs(path, std::ios::binary);
            ifs.seekg(static_cast<std::streamoff>(data_base + beg), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
            if (!ifs) return false;
        }
        std::vector<int64_t> shape;
        if (entry.contains("shape") && entry["shape"].is_array()) {
            for (const auto& d : entry["shape"]) shape.push_back(d.get<int64_t>());
        }
        if (dt == "I32") {
            const size_t n = nbytes / 4;
            std::vector<int32_t> vals(n);
            if (n > 0) std::memcpy(vals.data(), raw.data(), n * 4);
            if (shape.empty()) shape = {static_cast<int64_t>(n)};
            out_t = PipelineTensor::make_i32(std::move(shape), std::move(vals));
            return true;
        }
        if (dt == "F32") {
            const size_t n = nbytes / 4;
            std::vector<float> vals(n);
            if (n > 0) std::memcpy(vals.data(), raw.data(), n * 4);
            if (shape.empty()) shape = {static_cast<int64_t>(n)};
            out_t = PipelineTensor::make_f32(std::move(shape), std::move(vals));
            return true;
        }
        if (dt == "BF16") {
            const size_t n = nbytes / 2;
            std::vector<float> vals(n);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) vals[i] = bf16_to_f32(src[i]);
            if (shape.empty()) shape = {static_cast<int64_t>(n)};
            out_t = PipelineTensor::make_f32(std::move(shape), std::move(vals));
            return true;
        }
        if (dt == "F16") {
            const size_t n = nbytes / 2;
            std::vector<float> vals(n);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) vals[i] = fp16_to_f32(src[i]);
            if (shape.empty()) shape = {static_cast<int64_t>(n)};
            out_t = PipelineTensor::make_f32(std::move(shape), std::move(vals));
            return true;
        }
        return false;
    }

    // Fallback for GGUF / LlmooNative small checkpoints
    io::ParsedModel parsed;
    if (!io::load_model_file(path, 0, parsed, nullptr)) return false;
    for (const auto& rt : parsed.tensors) {
        if (rt.name == key) {
            std::vector<float> f32;
            if (!io::decode_tensor_f32(rt, f32, nullptr)) return false;
            out_t = PipelineTensor::make_f32(rt.dims, std::move(f32));
            return true;
        }
    }
    return false;
}

bool lookup_json_dot_path(const nlohmann::json& j, const std::string& dot_path, nlohmann::json& out_val) {
    if (!j.is_object()) return false;
    if (j.contains(dot_path)) {
        out_val = j[dot_path];
        return true;
    }
    const nlohmann::json* cur = &j;
    size_t pos = 0;
    while (pos <= dot_path.size()) {
        size_t dot = dot_path.find('.', pos);
        if (dot == std::string::npos) dot = dot_path.size();
        const std::string seg = dot_path.substr(pos, dot - pos);
        if (!cur->is_object() || !cur->contains(seg)) return false;
        cur = &((*cur)[seg]);
        if (dot == dot_path.size()) {
            out_val = *cur;
            return true;
        }
        pos = dot + 1;
    }
    return false;
}

bool read_weight_metadata_json(const std::string& path, const ModelConfig& cfg,
                               const std::string& dot_path, nlohmann::json& out_val) {
    if (cfg.has(dot_path)) {
        if (cfg.data.is_object() && cfg.data.contains(dot_path)) {
            out_val = cfg.data[dot_path];
            return true;
        }
    }
    nlohmann::json hdr;
    uint64_t data_base = 0;
    if (!read_safetensors_header(path, hdr, data_base)) return false;
    if (!hdr.contains("__metadata__") || !hdr["__metadata__"].is_object()) return false;
    const auto& meta = hdr["__metadata__"];
    if (lookup_json_dot_path(meta, dot_path, out_val)) return true;
    for (auto it = meta.begin(); it != meta.end(); ++it) {
        if (!it.value().is_string()) continue;
        auto parsed = nlohmann::json::parse(it.value().get<std::string>(), nullptr, false);
        if (parsed.is_object() && lookup_json_dot_path(parsed, dot_path, out_val)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Pure N-D Tensor Math & View Operations for Executable Pipelines
// ============================================================================

std::vector<int64_t> compute_strides(const std::vector<int64_t>& dims) {
    std::vector<int64_t> st(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
        st[static_cast<size_t>(i)] = st[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    return st;
}

PipelineTensor tensor_to_f32(const PipelineTensor& t) {
    if (t.dtype == DType::F32) return t;
    std::vector<float> out;
    if (t.dtype == DType::I32) {
        out.resize(t.i32.size());
        for (size_t i = 0; i < t.i32.size(); ++i) out[i] = static_cast<float>(t.i32[i]);
    }
    return PipelineTensor::make_f32(t.dims, std::move(out));
}

PipelineTensor tensor_to_i32(const PipelineTensor& t) {
    if (t.dtype == DType::I32) return t;
    std::vector<int32_t> out;
    if (t.dtype == DType::F32) {
        out.resize(t.f32.size());
        for (size_t i = 0; i < t.f32.size(); ++i) out[i] = static_cast<int32_t>(std::llround(t.f32[i]));
    }
    return PipelineTensor::make_i32(t.dims, std::move(out));
}

bool tensor_broadcast_binary(const PipelineTensor& a_in,
                             const PipelineTensor& b_in,
                             oom::TokenKind        op,
                             PipelineTensor&       out,
                             std::string*          out_err) {
    const PipelineTensor a = tensor_to_f32(a_in);
    const PipelineTensor b = tensor_to_f32(b_in);
    const size_t ra = a.dims.size();
    const size_t rb = b.dims.size();
    const size_t ro = std::max(ra, rb);
    std::vector<int64_t> out_dims(ro, 1);
    std::vector<int64_t> a_dims_pad(ro, 1), b_dims_pad(ro, 1);
    for (size_t i = 0; i < ra; ++i) a_dims_pad[ro - ra + i] = a.dims[i];
    for (size_t i = 0; i < rb; ++i) b_dims_pad[ro - rb + i] = b.dims[i];
    for (size_t i = 0; i < ro; ++i) {
        if (a_dims_pad[i] == b_dims_pad[i]) out_dims[i] = a_dims_pad[i];
        else if (a_dims_pad[i] == 1)        out_dims[i] = b_dims_pad[i];
        else if (b_dims_pad[i] == 1)        out_dims[i] = a_dims_pad[i];
        else {
            if (out_err) *out_err = "Incompatible tensor broadcast shapes";
            return false;
        }
    }
    const auto a_st = compute_strides(a_dims_pad);
    const auto b_st = compute_strides(b_dims_pad);
    size_t total = 1;
    for (int64_t d : out_dims) total *= static_cast<size_t>(std::max<int64_t>(0, d));
    std::vector<float> dst(total, 0.0f);

    if (a.f32.size() == total && b.f32.size() == total && a_dims_pad == b_dims_pad) {
        for (size_t i = 0; i < total; ++i) {
            const float x = a.f32[i], y = b.f32[i];
            if (op == oom::TokenKind::Plus)       dst[i] = x + y;
            else if (op == oom::TokenKind::Minus) dst[i] = x - y;
            else if (op == oom::TokenKind::Star)  dst[i] = x * y;
            else                                  dst[i] = x / y;
        }
    } else if (ro > 0 && total > 0) {
        std::vector<int64_t> coord(ro, 0);
        for (size_t flat = 0; flat < total; ++flat) {
            size_t ia = 0, ib = 0;
            for (size_t d = 0; d < ro; ++d) {
                if (a_dims_pad[d] > 1) ia += static_cast<size_t>(coord[d] * a_st[d]);
                if (b_dims_pad[d] > 1) ib += static_cast<size_t>(coord[d] * b_st[d]);
            }
            const float x = a.f32[ia], y = b.f32[ib];
            if (op == oom::TokenKind::Plus)       dst[flat] = x + y;
            else if (op == oom::TokenKind::Minus) dst[flat] = x - y;
            else if (op == oom::TokenKind::Star)  dst[flat] = x * y;
            else                                  dst[flat] = x / y;

            for (int d = static_cast<int>(ro) - 1; d >= 0; --d) {
                coord[static_cast<size_t>(d)] += 1;
                if (coord[static_cast<size_t>(d)] < out_dims[static_cast<size_t>(d)]) break;
                coord[static_cast<size_t>(d)] = 0;
            }
        }
    }
    out = PipelineTensor::make_f32(std::move(out_dims), std::move(dst));
    return true;
}

bool tensor_broadcast_pow(const PipelineTensor& a_in,
                          const PipelineTensor& b_in,
                          PipelineTensor&       out,
                          std::string*          out_err) {
    const PipelineTensor a = tensor_to_f32(a_in);
    const PipelineTensor b = tensor_to_f32(b_in);
    const size_t ra = a.dims.size();
    const size_t rb = b.dims.size();
    const size_t ro = std::max(ra, rb);
    std::vector<int64_t> out_dims(ro, 1);
    std::vector<int64_t> a_dims_pad(ro, 1), b_dims_pad(ro, 1);
    for (size_t i = 0; i < ra; ++i) a_dims_pad[ro - ra + i] = a.dims[i];
    for (size_t i = 0; i < rb; ++i) b_dims_pad[ro - rb + i] = b.dims[i];
    for (size_t i = 0; i < ro; ++i) {
        if (a_dims_pad[i] == b_dims_pad[i]) out_dims[i] = a_dims_pad[i];
        else if (a_dims_pad[i] == 1)        out_dims[i] = b_dims_pad[i];
        else if (b_dims_pad[i] == 1)        out_dims[i] = a_dims_pad[i];
        else {
            if (out_err) *out_err = "Incompatible tensor broadcast shapes for pow()";
            return false;
        }
    }
    const auto a_st = compute_strides(a_dims_pad);
    const auto b_st = compute_strides(b_dims_pad);
    size_t total = 1;
    for (int64_t d : out_dims) total *= static_cast<size_t>(std::max<int64_t>(0, d));
    std::vector<float> dst(total, 0.0f);

    if (a.f32.size() == total && b.f32.size() == total && a_dims_pad == b_dims_pad) {
        for (size_t i = 0; i < total; ++i) {
            dst[i] = static_cast<float>(std::pow(static_cast<double>(a.f32[i]), static_cast<double>(b.f32[i])));
        }
    } else if (ro > 0 && total > 0) {
        std::vector<int64_t> coord(ro, 0);
        for (size_t flat = 0; flat < total; ++flat) {
            size_t ia = 0, ib = 0;
            for (size_t d = 0; d < ro; ++d) {
                if (a_dims_pad[d] > 1) ia += static_cast<size_t>(coord[d] * a_st[d]);
                if (b_dims_pad[d] > 1) ib += static_cast<size_t>(coord[d] * b_st[d]);
            }
            dst[flat] = static_cast<float>(std::pow(static_cast<double>(a.f32[ia]), static_cast<double>(b.f32[ib])));
            for (int d = static_cast<int>(ro) - 1; d >= 0; --d) {
                coord[static_cast<size_t>(d)] += 1;
                if (coord[static_cast<size_t>(d)] < out_dims[static_cast<size_t>(d)]) break;
                coord[static_cast<size_t>(d)] = 0;
            }
        }
    }
    out = PipelineTensor::make_f32(std::move(out_dims), std::move(dst));
    return true;
}

bool tensor_reshape(const PipelineTensor& in, const std::vector<int64_t>& req_dims,
                    PipelineTensor& out, std::string* out_err) {
    const size_t total = in.numel();
    std::vector<int64_t> dims = req_dims;
    int neg_idx = -1;
    int64_t prod = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] < 0) {
            if (neg_idx >= 0) {
                if (out_err) *out_err = "reshape() allows at most one -1 dimension";
                return false;
            }
            neg_idx = static_cast<int>(i);
        } else {
            prod *= dims[i];
        }
    }
    if (neg_idx >= 0) {
        if (prod <= 0 || (static_cast<int64_t>(total) % prod) != 0) {
            if (out_err) *out_err = "reshape() cannot infer -1 dimension for numel=" + std::to_string(total);
            return false;
        }
        dims[static_cast<size_t>(neg_idx)] = static_cast<int64_t>(total) / prod;
        prod = static_cast<int64_t>(total);
    }
    if (prod != static_cast<int64_t>(total)) {
        if (out_err) *out_err = "reshape() element count mismatch (" + std::to_string(total) + " vs " + std::to_string(prod) + ")";
        return false;
    }
    out = in;
    out.dims = std::move(dims);
    return true;
}

bool tensor_permute(const PipelineTensor& in, const std::vector<int64_t>& axes,
                    PipelineTensor& out, std::string* out_err) {
    const size_t rank = in.dims.size();
    if (axes.size() != rank) {
        if (out_err) *out_err = "permute() rank mismatch";
        return false;
    }
    std::vector<bool> seen(rank, false);
    std::vector<int64_t> out_dims(rank);
    for (size_t i = 0; i < rank; ++i) {
        int64_t a = axes[i];
        if (a < 0) a += static_cast<int64_t>(rank);
        if (a < 0 || a >= static_cast<int64_t>(rank) || seen[static_cast<size_t>(a)]) {
            if (out_err) *out_err = "permute() invalid axes";
            return false;
        }
        seen[static_cast<size_t>(a)] = true;
        out_dims[i] = in.dims[static_cast<size_t>(a)];
    }
    const auto in_st = compute_strides(in.dims);
    const size_t total = in.numel();
    std::vector<int64_t> coord(rank, 0);

    if (in.dtype == DType::I32) {
        std::vector<int32_t> dst(total);
        for (size_t flat = 0; flat < total; ++flat) {
            size_t src_idx = 0;
            for (size_t d = 0; d < rank; ++d) {
                int64_t ax = axes[d] < 0 ? axes[d] + static_cast<int64_t>(rank) : axes[d];
                src_idx += static_cast<size_t>(coord[d] * in_st[static_cast<size_t>(ax)]);
            }
            dst[flat] = in.i32[src_idx];
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                if (++coord[static_cast<size_t>(d)] < out_dims[static_cast<size_t>(d)]) break;
                coord[static_cast<size_t>(d)] = 0;
            }
        }
        out = PipelineTensor::make_i32(std::move(out_dims), std::move(dst));
        return true;
    }

    const PipelineTensor f = tensor_to_f32(in);
    std::vector<float> dst(total);
    for (size_t flat = 0; flat < total; ++flat) {
        size_t src_idx = 0;
        for (size_t d = 0; d < rank; ++d) {
            int64_t ax = axes[d] < 0 ? axes[d] + static_cast<int64_t>(rank) : axes[d];
            src_idx += static_cast<size_t>(coord[d] * in_st[static_cast<size_t>(ax)]);
        }
        dst[flat] = f.f32[src_idx];
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
            if (++coord[static_cast<size_t>(d)] < out_dims[static_cast<size_t>(d)]) break;
            coord[static_cast<size_t>(d)] = 0;
        }
    }
    out = PipelineTensor::make_f32(std::move(out_dims), std::move(dst));
    return true;
}

bool tensor_slice(const PipelineTensor& in, int64_t start, int64_t len, int64_t axis,
                  PipelineTensor& out, std::string* out_err) {
    const int64_t rank = static_cast<int64_t>(in.dims.size());
    if (rank == 0) {
        if (out_err) *out_err = "slice() on empty-rank tensor";
        return false;
    }
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        if (out_err) *out_err = "slice() axis out of range";
        return false;
    }
    const int64_t dim = in.dims[static_cast<size_t>(axis)];
    if (start < 0) start += dim;
    start = std::clamp<int64_t>(start, 0, dim);
    if (len < 0) len = std::max<int64_t>(0, (dim + len) - start);
    len = std::clamp<int64_t>(len, 0, dim - start);

    std::vector<int64_t> out_dims = in.dims;
    out_dims[static_cast<size_t>(axis)] = len;

    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= in.dims[static_cast<size_t>(i)];
    for (int64_t i = axis + 1; i < rank; ++i) inner *= in.dims[static_cast<size_t>(i)];

    if (in.dtype == DType::I32) {
        std::vector<int32_t> dst(static_cast<size_t>(outer * len * inner));
        for (int64_t o = 0; o < outer; ++o) {
            const int32_t* src = in.i32.data() + (o * dim + start) * inner;
            int32_t*       dp  = dst.data() + (o * len) * inner;
            if (len * inner > 0) std::memcpy(dp, src, static_cast<size_t>(len * inner) * sizeof(int32_t));
        }
        out = PipelineTensor::make_i32(std::move(out_dims), std::move(dst));
        return true;
    }
    const PipelineTensor f = tensor_to_f32(in);
    std::vector<float> dst(static_cast<size_t>(outer * len * inner));
    for (int64_t o = 0; o < outer; ++o) {
        const float* src = f.f32.data() + (o * dim + start) * inner;
        float*       dp  = dst.data() + (o * len) * inner;
        if (len * inner > 0) std::memcpy(dp, src, static_cast<size_t>(len * inner) * sizeof(float));
    }
    out = PipelineTensor::make_f32(std::move(out_dims), std::move(dst));
    return true;
}

bool tensor_concat(const std::vector<PipelineTensor>& inputs, int64_t axis,
                   PipelineTensor& out, std::string* out_err) {
    if (inputs.empty()) {
        if (out_err) *out_err = "concat() requires at least 1 tensor";
        return false;
    }
    const int64_t rank = static_cast<int64_t>(inputs[0].dims.size());
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        if (out_err) *out_err = "concat() axis out of range";
        return false;
    }
    const bool all_i32 = std::all_of(inputs.begin(), inputs.end(),
                                     [](const PipelineTensor& t) { return t.dtype == DType::I32; });
    int64_t cat_dim = 0;
    for (const auto& t : inputs) {
        if (static_cast<int64_t>(t.dims.size()) != rank) {
            if (out_err) *out_err = "concat() rank mismatch";
            return false;
        }
        for (int64_t d = 0; d < rank; ++d) {
            if (d != axis && t.dims[static_cast<size_t>(d)] != inputs[0].dims[static_cast<size_t>(d)]) {
                if (out_err) *out_err = "concat() non-concat axis shape mismatch";
                return false;
            }
        }
        cat_dim += t.dims[static_cast<size_t>(axis)];
    }
    std::vector<int64_t> out_dims = inputs[0].dims;
    out_dims[static_cast<size_t>(axis)] = cat_dim;
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= out_dims[static_cast<size_t>(i)];
    for (int64_t i = axis + 1; i < rank; ++i) inner *= out_dims[static_cast<size_t>(i)];

    if (all_i32) {
        std::vector<int32_t> dst(static_cast<size_t>(outer * cat_dim * inner));
        for (int64_t o = 0; o < outer; ++o) {
            int64_t off = 0;
            for (const auto& t : inputs) {
                const int64_t len = t.dims[static_cast<size_t>(axis)];
                if (len * inner > 0) {
                    std::memcpy(dst.data() + (o * cat_dim + off) * inner,
                                t.i32.data() + (o * len) * inner,
                                static_cast<size_t>(len * inner) * sizeof(int32_t));
                }
                off += len;
            }
        }
        out = PipelineTensor::make_i32(std::move(out_dims), std::move(dst));
        return true;
    }

    std::vector<float> dst(static_cast<size_t>(outer * cat_dim * inner));
    for (int64_t o = 0; o < outer; ++o) {
        int64_t off = 0;
        for (const auto& raw_t : inputs) {
            const PipelineTensor t = tensor_to_f32(raw_t);
            const int64_t len = t.dims[static_cast<size_t>(axis)];
            if (len * inner > 0) {
                std::memcpy(dst.data() + (o * cat_dim + off) * inner,
                            t.f32.data() + (o * len) * inner,
                            static_cast<size_t>(len * inner) * sizeof(float));
            }
            off += len;
        }
    }
    out = PipelineTensor::make_f32(std::move(out_dims), std::move(dst));
    return true;
}

bool tensor_scatter_slice(const PipelineTensor& dst_in, const PipelineTensor& src_in,
                          int64_t start, int64_t axis, PipelineTensor& out, std::string* out_err) {
    const int64_t rank = static_cast<int64_t>(dst_in.dims.size());
    if (rank == 0 || static_cast<int64_t>(src_in.dims.size()) != rank) {
        if (out_err) *out_err = "scatter_slice() rank mismatch";
        return false;
    }
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        if (out_err) *out_err = "scatter_slice() axis out of range";
        return false;
    }
    for (int64_t d = 0; d < rank; ++d) {
        if (d != axis && dst_in.dims[static_cast<size_t>(d)] != src_in.dims[static_cast<size_t>(d)]) {
            if (out_err) *out_err = "scatter_slice() non-axis shape mismatch";
            return false;
        }
    }
    const int64_t dim = dst_in.dims[static_cast<size_t>(axis)];
    const int64_t len = src_in.dims[static_cast<size_t>(axis)];
    if (start < 0) start += dim;
    if (start < 0 || start + len > dim) {
        if (out_err) *out_err = "scatter_slice() range out of bounds";
        return false;
    }
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= dst_in.dims[static_cast<size_t>(i)];
    for (int64_t i = axis + 1; i < rank; ++i) inner *= dst_in.dims[static_cast<size_t>(i)];

    out = tensor_to_f32(dst_in);
    const PipelineTensor src = tensor_to_f32(src_in);
    for (int64_t o = 0; o < outer; ++o) {
        if (len * inner > 0) {
            std::memcpy(out.f32.data() + (o * dim + start) * inner,
                        src.f32.data() + (o * len) * inner,
                        static_cast<size_t>(len * inner) * sizeof(float));
        }
    }
    return true;
}

bool tensor_gather(const PipelineTensor& x_in, const std::vector<int64_t>& indices, int64_t axis,
                   PipelineTensor& out, std::string* out_err) {
    const int64_t rank = static_cast<int64_t>(x_in.dims.size());
    if (rank == 0) {
        if (out_err) *out_err = "gather() on empty tensor";
        return false;
    }
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        if (out_err) *out_err = "gather() axis out of range";
        return false;
    }
    const int64_t dim = x_in.dims[static_cast<size_t>(axis)];
    const int64_t n_idx = static_cast<int64_t>(indices.size());
    std::vector<int64_t> out_dims = x_in.dims;
    out_dims[static_cast<size_t>(axis)] = n_idx;
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= x_in.dims[static_cast<size_t>(i)];
    for (int64_t i = axis + 1; i < rank; ++i) inner *= x_in.dims[static_cast<size_t>(i)];

    const PipelineTensor f = tensor_to_f32(x_in);
    std::vector<float> dst(static_cast<size_t>(outer * n_idx * inner));
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t j = 0; j < n_idx; ++j) {
            int64_t idx = indices[static_cast<size_t>(j)];
            if (idx < 0) idx += dim;
            idx = std::clamp<int64_t>(idx, 0, std::max<int64_t>(0, dim - 1));
            if (inner > 0) {
                std::memcpy(dst.data() + (o * n_idx + j) * inner,
                            f.f32.data() + (o * dim + idx) * inner,
                            static_cast<size_t>(inner) * sizeof(float));
            }
        }
    }
    out = PipelineTensor::make_f32(std::move(out_dims), std::move(dst));
    return true;
}

nlohmann::json pipeline_value_to_json(const PipelineValue& v) {
    switch (v.kind) {
        case PipelineValue::Kind::Null:   return nullptr;
        case PipelineValue::Kind::Int:    return v.int_val;
        case PipelineValue::Kind::Float:  return v.float_val;
        case PipelineValue::Kind::Bool:   return v.bool_val;
        case PipelineValue::Kind::String: return v.str_val;
        case PipelineValue::Kind::List:
        case PipelineValue::Kind::Tuple: {
            nlohmann::json arr = nlohmann::json::array();
            for (const auto& e : v.list_val) arr.push_back(pipeline_value_to_json(e));
            return arr;
        }
        case PipelineValue::Kind::Dict: {
            nlohmann::json obj = nlohmann::json::object();
            for (const auto& [k, val] : v.dict_val) obj[k] = pipeline_value_to_json(val);
            return obj;
        }
        default:
            return nullptr;
    }
}

std::string value_to_string(const PipelineValue& v) {
    switch (v.kind) {
        case PipelineValue::Kind::String: return v.str_val;
        case PipelineValue::Kind::Int:    return std::to_string(v.int_val);
        case PipelineValue::Kind::Float: {
            std::ostringstream oss;
            oss << v.float_val;
            return oss.str();
        }
        case PipelineValue::Kind::Bool:   return v.bool_val ? "true" : "false";
        case PipelineValue::Kind::Null:   return "";
        default:                          return "";
    }
}

bool extract_int_list(const PipelineValue& v, std::vector<int64_t>& out) {
    out.clear();
    if (v.kind == PipelineValue::Kind::List || v.kind == PipelineValue::Kind::Tuple) {
        for (const auto& e : v.list_val) out.push_back(e.as_int());
        return true;
    }
    if (v.kind == PipelineValue::Kind::Tensor) {
        if (v.tensor_val.dtype == DType::I32) {
            for (int32_t x : v.tensor_val.i32) out.push_back(x);
            return true;
        }
        if (v.tensor_val.dtype == DType::F32) {
            for (float x : v.tensor_val.f32) out.push_back(static_cast<int64_t>(std::llround(x)));
            return true;
        }
    }
    if (v.is_numeric()) {
        out.push_back(v.as_int());
        return true;
    }
    return false;
}

bool extract_float_list(const PipelineValue& v, std::vector<float>& out) {
    out.clear();
    if (v.kind == PipelineValue::Kind::List || v.kind == PipelineValue::Kind::Tuple) {
        for (const auto& e : v.list_val) out.push_back(static_cast<float>(e.as_double()));
        return true;
    }
    if (v.kind == PipelineValue::Kind::Tensor) {
        const PipelineTensor f = tensor_to_f32(v.tensor_val);
        out = f.f32;
        return true;
    }
    if (v.is_numeric()) {
        out.push_back(static_cast<float>(v.as_double()));
        return true;
    }
    return false;
}

bool eval_static_expr(const oom::ExprPtr& e, const ModelConfig& cfg, PipelineValue& out) {
    if (!e) return false;
    switch (e->kind) {
        case oom::Expr::Kind::IntLit:    out = PipelineValue::make_int(e->int_val); return true;
        case oom::Expr::Kind::FloatLit:  out = PipelineValue::make_float(e->float_val); return true;
        case oom::Expr::Kind::BoolLit:   out = PipelineValue::make_bool(e->bool_val); return true;
        case oom::Expr::Kind::StringLit: out = PipelineValue::make_string(e->str_val); return true;
        case oom::Expr::Kind::Ident:
            out = PipelineValue::make_string(e->str_val);
            return true;
        case oom::Expr::Kind::Unary: {
            PipelineValue sub;
            if (!eval_static_expr(e->lhs, cfg, sub)) return false;
            if (e->op == oom::TokenKind::Minus) {
                out = (sub.kind == PipelineValue::Kind::Int)
                          ? PipelineValue::make_int(-sub.int_val)
                          : PipelineValue::make_float(-sub.as_double());
                return true;
            }
            if (e->op == oom::TokenKind::Bang) {
                out = PipelineValue::make_bool(!sub.as_bool());
                return true;
            }
            return false;
        }
        case oom::Expr::Kind::Binary: {
            PipelineValue l, r;
            if (!eval_static_expr(e->lhs, cfg, l) || !eval_static_expr(e->rhs, cfg, r)) return false;
            if (e->op == oom::TokenKind::Plus && l.kind == PipelineValue::Kind::String) {
                out = PipelineValue::make_string(l.str_val + value_to_string(r));
                return true;
            }
            if (l.kind == PipelineValue::Kind::Int && r.kind == PipelineValue::Kind::Int) {
                if (e->op == oom::TokenKind::Plus)  { out = PipelineValue::make_int(l.int_val + r.int_val); return true; }
                if (e->op == oom::TokenKind::Minus) { out = PipelineValue::make_int(l.int_val - r.int_val); return true; }
                if (e->op == oom::TokenKind::Star)  { out = PipelineValue::make_int(l.int_val * r.int_val); return true; }
                if (e->op == oom::TokenKind::Slash && r.int_val != 0) { out = PipelineValue::make_int(l.int_val / r.int_val); return true; }
            }
            double a = l.as_double(), b = r.as_double();
            if (e->op == oom::TokenKind::Plus)  { out = PipelineValue::make_float(a + b); return true; }
            if (e->op == oom::TokenKind::Minus) { out = PipelineValue::make_float(a - b); return true; }
            if (e->op == oom::TokenKind::Star)  { out = PipelineValue::make_float(a * b); return true; }
            if (e->op == oom::TokenKind::Slash && b != 0.0) { out = PipelineValue::make_float(a / b); return true; }
            return false;
        }
        case oom::Expr::Kind::ListLit: {
            std::vector<PipelineValue> elems;
            for (const auto& el : e->elements) {
                PipelineValue v;
                if (!eval_static_expr(el, cfg, v)) return false;
                elems.push_back(std::move(v));
            }
            out = PipelineValue::make_list(std::move(elems));
            return true;
        }
        default:
            return false;
    }
}

void apply_value_to_model_config(ModelConfig& cfg, const std::string& key, const PipelineValue& v) {
    if (key == "arch" && v.kind == PipelineValue::Kind::String) {
        cfg.arch = v.str_val;
        cfg.set("arch", v.str_val);
        return;
    }
    if (v.kind == PipelineValue::Kind::Int)         cfg.set(key, static_cast<int>(v.int_val));
    else if (v.kind == PipelineValue::Kind::Float)  cfg.set(key, static_cast<float>(v.float_val));
    else if (v.kind == PipelineValue::Kind::Bool)   cfg.set(key, v.bool_val);
    else if (v.kind == PipelineValue::Kind::String) cfg.set(key, v.str_val);
}

bool bundle_matches_globs(const std::string& bundle_dir, const std::vector<std::string>& globs) {
    if (globs.empty()) return false;
    std::string matched;
    for (const auto& g : globs) {
        if (resolve_multi_glob(bundle_dir, g, matched)) {
            return true;
        }
    }
    return false;
}

} // namespace

// ============================================================================
// OomPipelineRunner Lifecycle & Initialization
// ============================================================================

OomPipelineRunner::~OomPipelineRunner() {
    release();
}

void OomPipelineRunner::release() {
    std::lock_guard<std::mutex> lk(run_mu_);
    for (auto& [_, ws] : weights_) {
        if (ws.backend) {
            ws.backend->release_unused_cache();
            ws.backend.reset();
        }
        ws.loaded = false;
    }
    weights_.clear();
    weights_order_.clear();
    modules_.clear();
    codecs_.clear();
    helpers_.clear();
    memo_cache_.clear();
    memo_order_.clear();
    active_backend_name_.clear();
    initialized_ = false;
}

nlohmann::json OomPipelineRunner::service_defaults() const {
    std::lock_guard<std::mutex> lk(run_mu_);
    nlohmann::json out = nlohmann::json::object();
    if (!mod_.service_decl.present) return out;
    for (const auto& arg : mod_.service_decl.args) {
        if (arg.name.empty() || arg.name == "endpoint" || arg.name == "kind") continue;
        PipelineValue v;
        if (eval_static_expr(arg.value, overrides_cfg_, v)) {
            out[arg.name] = pipeline_value_to_json(v);
        }
    }
    return out;
}

bool OomPipelineRunner::resolve_glob_in_root(const std::string& pattern, std::string& out_path) const {
    if (!bundle_root_.empty() && resolve_multi_glob(bundle_root_, pattern, out_path)) return true;
    if (!base_dir_.empty() && base_dir_ != bundle_root_ && resolve_multi_glob(base_dir_, pattern, out_path)) return true;
    return resolve_multi_glob("", pattern, out_path);
}

bool OomPipelineRunner::init_from_file(const std::string& oom_path,
                                       const std::string& bundle_root_dir,
                                       const std::string& preferred_backend,
                                       const ModelConfig& overrides_cfg,
                                       std::string*       out_err) {
    const std::string src = read_text_file(oom_path);
    if (src.empty()) {
        if (out_err) *out_err = "Failed to read executable .oom file: " + oom_path;
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p = fs::weakly_canonical(oom_path, ec);
    const std::string canon = ec ? oom_path : p.string();
    const std::string base  = fs::path(canon).parent_path().string();
    const std::string root  = bundle_root_dir.empty() ? base : bundle_root_dir;
    source_path_ = canon;
    return init_from_source(src, base, root, preferred_backend, overrides_cfg, out_err);
}

bool OomPipelineRunner::init_from_source(const std::string& source,
                                         const std::string& base_dir,
                                         const std::string& bundle_root_dir,
                                         const std::string& preferred_backend,
                                         const ModelConfig& overrides_cfg,
                                         std::string*       out_err) {
    release();
    std::lock_guard<std::mutex> lk(run_mu_);

    source_            = source;
    base_dir_          = base_dir;
    bundle_root_       = bundle_root_dir.empty() ? base_dir : bundle_root_dir;
    preferred_backend_ = preferred_backend;
    overrides_cfg_     = overrides_cfg;

    std::vector<oom::Diagnostic> parse_diags;
    if (!oom::parse_oom(source_, mod_, parse_diags)) {
        if (out_err) *out_err = oom::format_oom_diagnostics_human(source_, parse_diags,
                                                                  source_path_.empty() ? "<pipeline.oom>" : source_path_);
        return false;
    }
    if (!mod_.is_executable()) {
        if (out_err) *out_err = "Expected an executable pipeline .oom (@pipeline / fn main), got a normal graph .oom";
        return false;
    }

    auto tc = oom::typecheck_oom(mod_, base_dir_);
    if (!tc.ok) {
        if (out_err) *out_err = oom::format_oom_diagnostics_human(source_, tc.diagnostics,
                                                                  source_path_.empty() ? "<pipeline.oom>" : source_path_);
        return false;
    }

    pipeline_name_ = !mod_.pipeline_names.empty() ? mod_.pipeline_names.front() : "pipeline";
    service_kind_  = mod_.service_decl.present ? mod_.service_decl.kind : "";
    endpoint_      = mod_.service_decl.present ? mod_.service_decl.endpoint : "";

    // 1. Register helper functions
    for (const auto& hf : mod_.helper_fns) {
        helpers_[hf.name] = &hf;
    }

    // 2. Resolve & instantiate `importcpp` C++ codec operators
    for (const auto& ci : mod_.cpp_imports) {
        CodecSlot cs;
        cs.alias = ci.alias;
        cs.spec  = ci.spec;
        if (!resolve_importcpp_codec(ci.spec, base_dir_, cs.info, out_err)) {
            return false;
        }
        cs.instance = create_codec_instance(cs.info, "", nullptr, out_err);
        if (!cs.instance) return false;
        codecs_.emplace(cs.alias, std::move(cs));
    }

    // 3. Resolve `weights` handles (paths, globs, LoRA specs, residency policy)
    for (const auto& wd : mod_.weights_decls) {
        WeightSlot ws;
        ws.name = wd.name;
        PipelineValue pv;
        if (wd.path_expr && eval_static_expr(wd.path_expr, overrides_cfg_, pv)) {
            ws.pattern = value_to_string(pv);
        }
        for (const auto& arg : wd.args) {
            PipelineValue av;
            if (!eval_static_expr(arg.value, overrides_cfg_, av)) continue;
            if (arg.name == "optional")           ws.is_optional   = av.as_bool();
            else if (arg.name == "residency")     ws.on_demand     = (value_to_string(av) == "on_demand");
            else if (arg.name == "cfg_key")       ws.cfg_key       = value_to_string(av);
            else if (arg.name == "lora")          ws.lora_pattern  = value_to_string(av);
            else if (arg.name == "lora_strength") ws.lora_strength = static_cast<float>(av.as_double());
            else if (arg.name == "max_ctx")       ws.max_ctx       = static_cast<int>(av.as_int());
        }

        // Apply explicit overrides_cfg override if cfg_key was specified
        if (!ws.cfg_key.empty() && overrides_cfg_.has(ws.cfg_key)) {
            const std::string ov = overrides_cfg_.get_str(ws.cfg_key, "");
            if (!ov.empty()) ws.resolved_path = expand_tilde(ov);
        }
        if (ws.resolved_path.empty() && !ws.pattern.empty()) {
            (void)resolve_glob_in_root(ws.pattern, ws.resolved_path);
        }
        if (!ws.lora_pattern.empty()) {
            (void)resolve_glob_in_root(ws.lora_pattern, ws.resolved_lora_path);
        }
        if (ws.resolved_path.empty() && !ws.is_optional) {
            if (out_err) {
                *out_err = "Failed to resolve required weights '" + ws.name + "' (pattern='" +
                           ws.pattern + "', root='" + bundle_root_ + "')";
            }
            return false;
        }
        weights_order_.push_back(ws.name);
        weights_.emplace(ws.name, std::move(ws));
    }

    // 4. Resolve imported sub-`.oom` sources for every `module` declaration
    std::unordered_map<std::string, std::string> alias_to_import_path;
    for (const auto& imp : mod_.imports) {
        alias_to_import_path[imp.alias] = imp.path;
    }

    for (const auto& md : mod_.module_decls) {
        auto iit = alias_to_import_path.find(md.import_alias);
        if (iit == alias_to_import_path.end()) {
            if (out_err) *out_err = "Unknown imported alias '" + md.import_alias + "' for module '" + md.name + "'";
            return false;
        }
        ModuleSlot ms;
        ms.name         = md.name;
        ms.import_alias = md.import_alias;
        ms.import_path  = iit->second;

        std::string resolved_id, disk_path;
        if (!oom::resolve_oom_import(ms.import_path, base_dir_, ms.sub_source, resolved_id, &disk_path)) {
            if (out_err) *out_err = "Failed to resolve imported sub-.oom '" + ms.import_path + "' for module '" + md.name + "'";
            return false;
        }
        if (disk_path.rfind("virtual://", 0) == 0) {
            ms.sub_base_dir = std::filesystem::path(disk_path.substr(10)).parent_path().string();
        } else if (disk_path.rfind("vfs:///", 0) == 0) {
            ms.sub_base_dir = std::filesystem::path(disk_path.substr(7)).parent_path().string();
        } else if (disk_path.rfind("vfs://", 0) == 0) {
            ms.sub_base_dir = std::filesystem::path(disk_path.substr(6)).parent_path().string();
        } else if (!disk_path.empty()) {
            ms.sub_base_dir = std::filesystem::path(disk_path).parent_path().string();
        } else {
            ms.sub_base_dir = base_dir_;
        }

        std::vector<oom::Diagnostic> sub_diags;
        if (!oom::parse_oom(ms.sub_source, ms.sub_ast, sub_diags)) {
            if (out_err) *out_err = "Failed to parse imported sub-.oom '" + ms.import_path + "'";
            return false;
        }
        for (const auto& fp : ms.sub_ast.forward_fn.params) {
            if (fp.is_arch) continue;
            ms.param_names.push_back(fp.name);
            ms.param_dtypes.push_back(fp.tensor_type.has_value() ? fp.tensor_type->dtype : DType::F32);
        }
        ms.num_outputs = !ms.sub_ast.forward_fn.tuple_return_types.empty()
                             ? static_cast<int>(ms.sub_ast.forward_fn.tuple_return_types.size())
                             : 1;

        for (const auto& arg : md.args) {
            if (arg.name == "weights" && arg.value && arg.value->kind == oom::Expr::Kind::Ident) {
                ms.weights_handle = arg.value->str_val;
            } else if (arg.name == "slice_last_token") {
                PipelineValue av;
                if (eval_static_expr(arg.value, overrides_cfg_, av)) ms.slice_last_token = av.as_bool();
            } else if (!arg.name.empty()) {
                PipelineValue av;
                if (eval_static_expr(arg.value, overrides_cfg_, av)) {
                    apply_value_to_model_config(ms.cfg_overrides, arg.name, av);
                }
            }
        }
        modules_.emplace(ms.name, std::move(ms));
    }

    // 5. Eagerly load all `residency="resident"` weights handles that are bound to at least one `module`
    std::unordered_set<std::string> module_bound_weights;
    for (const auto& [_, ms] : modules_) {
        if (!ms.weights_handle.empty()) module_bound_weights.insert(ms.weights_handle);
    }
    for (const auto& wname : weights_order_) {
        auto& ws = weights_[wname];
        if (ws.on_demand || ws.resolved_path.empty() || !module_bound_weights.count(wname)) continue;
        if (!ensure_weights_loaded(ws, out_err)) return false;
    }
    for (auto& [_, ms] : modules_) {
        if (ms.weights_handle.empty()) continue;
        auto wit = weights_.find(ms.weights_handle);
        if (wit != weights_.end() && wit->second.loaded) {
            if (!ensure_module_compiled(ms, out_err)) return false;
        }
    }
    if (active_backend_name_.empty()) {
        auto probe = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
        if (probe) active_backend_name_ = probe->name();
    }

    initialized_ = true;
    return true;
}

bool OomPipelineRunner::ensure_weights_loaded(WeightSlot& ws, std::string* out_err) {
    if (ws.loaded && ws.backend) return true;
    if (ws.resolved_path.empty()) {
        if (out_err) *out_err = "Weights handle '" + ws.name + "' has no resolved checkpoint file";
        return false;
    }
    ws.backend = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
    if (!ws.backend) {
        if (out_err) *out_err = "Failed to create backend for weights '" + ws.name + "'";
        return false;
    }
    if (active_backend_name_.empty()) {
        active_backend_name_ = ws.backend->name();
    }
    // Extract and merge `.oom`-schema-driven WeightLoadHints from ALL modules bound to this weights handle!
    io::WeightLoadHints merged_hints;
    for (const auto& [_, ms] : modules_) {
        if (ms.weights_handle != ws.name) continue;
        io::WeightLoadHints mh;
        if (oom::extract_weight_load_hints(ms.sub_ast, ms.sub_base_dir, mh)) {
            merged_hints.merge_from(mh);
        }
    }
    nlohmann::json load_opts = nlohmann::json::object();
    if (!ws.resolved_lora_path.empty() && std::fabs(ws.lora_strength) >= 1e-9f) {
        load_opts["loras"] = nlohmann::json::array({{{"path", ws.resolved_lora_path}, {"strength", ws.lora_strength}}});
    }
    if (!merged_hints.empty()) {
        load_opts["weight_load_hints"] = merged_hints.to_json();
    }
    if (!load_opts.empty()) {
        ws.backend->set_runtime_schedule_json(load_opts.dump());
    }
    if (!ws.backend->load_gguf(ws.resolved_path.c_str(), ws.max_ctx, ws.cfg, ws.vocab, ws.shapes)) {
        if (out_err) *out_err = "Failed to load checkpoint '" + ws.resolved_path + "' for weights '" + ws.name + "'";
        ws.backend.reset();
        return false;
    }
    ws.loaded = true;
    return true;
}

bool OomPipelineRunner::unload_weights(const std::string& name) {
    auto wit = weights_.find(name);
    if (wit == weights_.end()) return false;
    if (wit->second.backend) {
        wit->second.backend->release_unused_cache();
        wit->second.backend.reset();
    }
    wit->second.loaded = false;
    wit->second.shapes.clear();
    for (auto& [_, ms] : modules_) {
        if (ms.weights_handle == name) {
            ms.compiled_ready = false;
            ms.compiled       = CompiledIR{};
        }
    }
    return true;
}

bool OomPipelineRunner::ensure_module_compiled(ModuleSlot& ms, std::string* out_err) {
    auto wit = weights_.find(ms.weights_handle);
    if (wit == weights_.end()) {
        if (out_err) *out_err = "Module '" + ms.name + "' references unknown weights handle '" + ms.weights_handle + "'";
        return false;
    }
    if (!ensure_weights_loaded(wit->second, out_err)) return false;
    if (ms.compiled_ready) return true;

    ModelConfig cfg = wit->second.cfg;
    if (!ms.sub_ast.arch_names.empty()) {
        cfg.arch = ms.sub_ast.arch_names.front();
        cfg.set("arch", cfg.arch);
    }
    // Apply explicit module-level config overrides
    if (ms.cfg_overrides.data.is_object()) {
        for (auto it = ms.cfg_overrides.data.begin(); it != ms.cfg_overrides.data.end(); ++it) {
            cfg.data[it.key()] = it.value();
            if (it.key() == "arch" && it.value().is_string()) {
                cfg.arch = it.value().get<std::string>();
            }
        }
    }

    ModelIR ir;
    std::string cerr;
    if (!oom::compile_oom_to_ir(ms.sub_source, cfg, wit->second.shapes, ir, &cerr, ms.sub_base_dir)) {
        if (out_err) *out_err = "compile_oom_to_ir(" + ms.name + ") failed: " + cerr;
        return false;
    }
    if (!compile_ir(ir, cfg, wit->second.shapes, wit->second.backend->capabilities(), ms.compiled, &cerr)) {
        if (out_err) *out_err = "compile_ir(" + ms.name + ") failed: " + cerr;
        return false;
    }
    if (!ms.slice_last_token) {
        ms.compiled.prefill_last_token_slice_op = -1;
    }
    if (!wit->second.backend->init_caches(ms.compiled)) {
        if (out_err) *out_err = "init_caches(" + ms.name + ") failed";
        return false;
    }
    ms.compiled_ready = true;
    return true;
}

std::vector<std::string> OomPipelineRunner::resolved_weight_paths() const {
    std::lock_guard<std::mutex> lk(run_mu_);
    std::vector<std::string> paths;
    for (const auto& name : weights_order_) {
        auto it = weights_.find(name);
        if (it != weights_.end() && !it->second.resolved_path.empty()) {
            paths.push_back(it->second.resolved_path);
        }
    }
    return paths;
}

bool OomPipelineRunner::is_weight_loaded(const std::string& handle_name) const {
    std::lock_guard<std::mutex> lk(run_mu_);
    auto it = weights_.find(handle_name);
    return it != weights_.end() && it->second.loaded && it->second.backend != nullptr;
}

// ============================================================================
// Executable `.oom` Pipeline Interpreter (`fn main` & helper `fn`s)
// ============================================================================

bool OomPipelineRunner::run(const PipelineRequest& req,
                            PipelineResponse&      out_resp,
                            std::string*           out_err) {
    std::lock_guard<std::mutex> lk(run_mu_);
    if (!initialized_) {
        if (out_err) *out_err = "OomPipelineRunner is not initialized";
        return false;
    }
    out_resp = PipelineResponse{};

    struct ExecState {
        OomPipelineRunner*                                           runner;
        const PipelineRequest*                                       req;
        std::vector<std::unordered_map<std::string, PipelineValue>>  scopes;
        std::string                                                  err;
        bool                                                         failed = false;

        void push_scope() { scopes.emplace_back(); }
        void pop_scope()  { if (!scopes.empty()) scopes.pop_back(); }

        void define(const std::string& name, PipelineValue val) {
            if (scopes.empty()) push_scope();
            scopes.back()[name] = std::move(val);
        }

        PipelineValue* lookup(const std::string& name) {
            for (int i = static_cast<int>(scopes.size()) - 1; i >= 0; --i) {
                auto it = scopes[static_cast<size_t>(i)].find(name);
                if (it != scopes[static_cast<size_t>(i)].end()) return &it->second;
            }
            return nullptr;
        }

        bool set_error(std::string msg) {
            if (!failed) {
                err    = std::move(msg);
                failed = true;
            }
            return false;
        }

        struct ArgList {
            std::vector<PipelineValue>                            pos;
            std::unordered_map<std::string, PipelineValue>        kw;
        };

        bool eval_args(const std::vector<oom::NamedArg>& raw,
                       const PipelineValue*              piped_lhs,
                       ArgList&                          out_args) {
            if (piped_lhs) out_args.pos.push_back(*piped_lhs);
            for (const auto& a : raw) {
                PipelineValue v;
                if (!eval_expr(a.value, v)) return false;
                if (a.name.empty()) out_args.pos.push_back(std::move(v));
                else                out_args.kw[a.name] = std::move(v);
            }
            return true;
        }

        const PipelineValue* get_arg(const ArgList& a, size_t idx, const char* name = nullptr) const {
            if (name) {
                auto it = a.kw.find(name);
                if (it != a.kw.end()) return &it->second;
            }
            if (idx < a.pos.size()) return &a.pos[idx];
            return nullptr;
        }

        bool invoke_module(const std::string& mod_name, const ArgList& args, PipelineValue& out) {
            auto mit = runner->modules_.find(mod_name);
            if (mit == runner->modules_.end()) return set_error("Unknown module '" + mod_name + "'");
            ModuleSlot& ms = mit->second;
            std::string cerr;
            if (!runner->ensure_module_compiled(ms, &cerr)) return set_error(cerr);
            WeightSlot& ws = runner->weights_.at(ms.weights_handle);

            std::vector<int32_t> tokens;
            std::unordered_map<std::string, std::vector<float>> in_slots;
            int n_past = 0;

            if (const auto* np = get_arg(args, 9999, "n_past")) {
                n_past = static_cast<int>(np->as_int());
            }
            if (const auto* rc = get_arg(args, 9999, "reset_cache")) {
                if (rc->as_bool()) ws.backend->reset_caches();
            }
            if (const auto* g = get_arg(args, 9999, "grid_thw")) {
                std::vector<float> gf;
                if (extract_float_list(*g, gf) && gf.size() >= 3u) {
                    in_slots["__grid_thw"] = std::move(gf);
                }
            }
            if (const auto* bs = get_arg(args, 9999, "batch_size")) {
                in_slots["__batch_size"] = {static_cast<float>(bs->as_int())};
            }
            if (const auto* vl = get_arg(args, 9999, "cross_attn_valid_lens")) {
                std::vector<float> vf;
                if (extract_float_list(*vl, vf)) in_slots["__cross_attn_valid_lens"] = std::move(vf);
            }

            // Map positional + named arguments to sub-.oom forward parameters
            for (size_t i = 0; i < ms.param_names.size(); ++i) {
                const std::string& pname = ms.param_names[i];
                const PipelineValue* val = nullptr;
                auto kwit = args.kw.find(pname);
                if (kwit != args.kw.end()) val = &kwit->second;
                else if (i < args.pos.size()) val = &args.pos[i];
                if (!val) continue;

                const DType pdt = (i < ms.param_dtypes.size()) ? ms.param_dtypes[i] : DType::F32;
                if (i == 0 && pdt == DType::I32) {
                    if (val->kind == PipelineValue::Kind::Tensor) {
                        const PipelineTensor ti = tensor_to_i32(val->tensor_val);
                        tokens = ti.i32;
                    } else {
                        std::vector<int64_t> il;
                        if (extract_int_list(*val, il)) {
                            tokens.reserve(il.size());
                            for (int64_t x : il) tokens.push_back(static_cast<int32_t>(x));
                        }
                    }
                } else {
                    std::vector<float> fv;
                    if (!extract_float_list(*val, fv)) {
                        return set_error("Module '" + mod_name + "' argument '" + pname + "' must be a tensor");
                    }
                    const std::string slot_key = (i == 0 && pdt != DType::I32) ? std::string("inputs") : pname;
                    in_slots[slot_key] = std::move(fv);
                }
            }

            // Also pass through any extra named tensor kwargs not already matched (e.g. optional slots)
            for (const auto& [k, v] : args.kw) {
                if (k == "n_past" || k == "grid_thw" || k == "batch_size" ||
                    k == "cross_attn_valid_lens" || k == "reset_cache") {
                    continue;
                }
                if (v.kind == PipelineValue::Kind::Tensor && in_slots.find(k) == in_slots.end()) {
                    in_slots[k] = tensor_to_f32(v.tensor_val).f32;
                }
            }

            std::unordered_map<std::string, std::vector<float>> out_slots;
            const int n_ops = static_cast<int>(ms.compiled.ir.ops.size());
            if (!ws.backend->execute_subgraph(ms.compiled, 0, n_ops, tokens, n_past, in_slots, out_slots)) {
                return set_error("Module '" + mod_name + "' execute_subgraph failed");
            }

            auto make_out_tensor = [&](const std::string& slot_name, int fallback_dim) -> PipelineTensor {
                auto it = out_slots.find(slot_name);
                std::vector<float> data = (it != out_slots.end()) ? std::move(it->second) : std::vector<float>{};
                int feat = fallback_dim;
                if (auto dit = ms.compiled.slot_feature_dims.find(slot_name);
                    dit != ms.compiled.slot_feature_dims.end() && dit->second > 0) {
                    feat = dit->second;
                }
                std::vector<int64_t> dims;
                if (feat > 0 && !data.empty() && (data.size() % static_cast<size_t>(feat)) == 0) {
                    dims = {static_cast<int64_t>(data.size() / static_cast<size_t>(feat)), static_cast<int64_t>(feat)};
                } else {
                    dims = {static_cast<int64_t>(data.size())};
                }
                return PipelineTensor::make_f32(std::move(dims), std::move(data));
            };

            if (ms.num_outputs <= 1) {
                out = PipelineValue::make_tensor(make_out_tensor("logits", ms.compiled.ir.output_feature_dim));
            } else {
                std::vector<PipelineValue> tup;
                tup.reserve(static_cast<size_t>(ms.num_outputs));
                for (int k = 0; k < ms.num_outputs; ++k) {
                    const std::string sn = (k == 0) ? "logits" : ("logits_" + std::to_string(k));
                    tup.push_back(PipelineValue::make_tensor(make_out_tensor(sn, k == 0 ? ms.compiled.ir.output_feature_dim : 0)));
                }
                out = PipelineValue::make_tuple(std::move(tup));
            }
            return true;
        }

        bool invoke_codec(const std::string& codec_alias, const ArgList& args, PipelineValue& out) {
            auto cit = runner->codecs_.find(codec_alias);
            if (cit == runner->codecs_.end() || !cit->second.instance) {
                return set_error("Unknown importcpp codec '" + codec_alias + "'");
            }
            struct OwnedView {
                std::string          name;
                std::vector<int64_t> dims;
                DType                dtype = DType::F32;
                int32_t              raw_dtype = 0;
                const void*          ptr = nullptr;
                size_t               nbytes = 0;
                std::string          owned_str;
            };
            std::vector<OwnedView> owned;
            owned.reserve(args.pos.size() + args.kw.size());

            auto push_value_as_view = [&](const std::string& vname, const PipelineValue& v) {
                OwnedView ov;
                ov.name = vname;
                if (v.kind == PipelineValue::Kind::Tensor) {
                    ov.dims = v.tensor_val.dims;
                    if (v.tensor_val.dtype == DType::I32) {
                        ov.raw_dtype = static_cast<int32_t>(DType::I32);
                        ov.ptr       = v.tensor_val.i32.data();
                        ov.nbytes    = v.tensor_val.i32.size() * sizeof(int32_t);
                    } else if (v.tensor_val.dtype == DType::F32) {
                        ov.raw_dtype = static_cast<int32_t>(DType::F32);
                        ov.ptr       = v.tensor_val.f32.data();
                        ov.nbytes    = v.tensor_val.f32.size() * sizeof(float);
                    } else {
                        ov.raw_dtype = kCodecDTypeBytes;
                        ov.ptr       = v.tensor_val.bytes.data();
                        ov.nbytes    = v.tensor_val.bytes.size();
                    }
                    owned.push_back(std::move(ov));
                } else if (v.kind == PipelineValue::Kind::Bytes) {
                    ov.dims      = {static_cast<int64_t>(v.bytes_val.size())};
                    ov.raw_dtype = kCodecDTypeBytes;
                    ov.ptr       = v.bytes_val.data();
                    ov.nbytes    = v.bytes_val.size();
                    owned.push_back(std::move(ov));
                } else if (v.kind == PipelineValue::Kind::String) {
                    ov.owned_str = v.str_val;
                    ov.dims      = {static_cast<int64_t>(ov.owned_str.size())};
                    ov.raw_dtype = kCodecDTypeBytes;
                    ov.ptr       = nullptr; // populated after `owned` vector is finalized (avoids SSO dangling ptr!)
                    ov.nbytes    = ov.owned_str.size();
                    owned.push_back(std::move(ov));
                }
            };

            for (size_t i = 0; i < args.pos.size(); ++i) {
                push_value_as_view("in" + std::to_string(i), args.pos[i]);
            }

            nlohmann::json params = nlohmann::json::object();
            for (const auto& [k, v] : args.kw) {
                if (v.kind == PipelineValue::Kind::WeightsHandle) {
                    auto wit = runner->weights_.find(v.handle_name);
                    params[k] = (wit != runner->weights_.end()) ? wit->second.resolved_path : "";
                } else if (v.kind == PipelineValue::Kind::Tensor || v.kind == PipelineValue::Kind::Bytes) {
                    push_value_as_view(k, v);
                } else {
                    params[k] = pipeline_value_to_json(v);
                }
            }

            std::vector<llmoo_c_tensor_view_t> views;
            views.reserve(owned.size());
            for (const auto& ov : owned) {
                llmoo_c_tensor_view_t tv{};
                tv.name      = ov.name.c_str();
                tv.n_dims    = static_cast<int32_t>(std::min<size_t>(ov.dims.size(), 8u));
                for (int32_t di = 0; di < tv.n_dims; ++di) tv.dims[di] = ov.dims[static_cast<size_t>(di)];
                tv.dtype     = ov.raw_dtype;
                tv.data      = static_cast<const uint8_t*>(ov.ptr ? ov.ptr : static_cast<const void*>(ov.owned_str.data()));
                tv.byte_size = ov.nbytes;
                views.push_back(tv);
            }

            std::vector<CodecTensor> outputs;
            std::string cerr;
            if (!cit->second.instance->process(views, params.dump(), outputs, &cerr)) {
                return set_error("Codec '" + codec_alias + "' failed: " + cerr);
            }

            auto convert_ct = [](const CodecTensor& ct) -> PipelineValue {
                const int32_t raw_dt = static_cast<int32_t>(ct.dtype);
                if (raw_dt == kCodecDTypeBytes) {
                    if (ct.name == "text") {
                        return PipelineValue::make_string(
                            std::string(reinterpret_cast<const char*>(ct.bytes.data()), ct.bytes.size()));
                    }
                    return PipelineValue::make_bytes(ct.bytes);
                }
                if (ct.dtype == DType::I32) {
                    const size_t n = ct.bytes.size() / sizeof(int32_t);
                    std::vector<int32_t> vals(n);
                    if (n > 0) std::memcpy(vals.data(), ct.bytes.data(), n * sizeof(int32_t));
                    std::vector<int64_t> dims = ct.dims.empty() ? std::vector<int64_t>{static_cast<int64_t>(n)} : ct.dims;
                    return PipelineValue::make_tensor(PipelineTensor::make_i32(std::move(dims), std::move(vals)));
                }
                const size_t n = ct.bytes.size() / sizeof(float);
                std::vector<float> vals(n);
                if (n > 0) std::memcpy(vals.data(), ct.bytes.data(), n * sizeof(float));
                std::vector<int64_t> dims = ct.dims.empty() ? std::vector<int64_t>{static_cast<int64_t>(n)} : ct.dims;
                return PipelineValue::make_tensor(PipelineTensor::make_f32(std::move(dims), std::move(vals)));
            };

            if (outputs.empty()) {
                out = PipelineValue::make_null();
            } else if (outputs.size() == 1u) {
                out = convert_ct(outputs[0]);
            } else {
                std::vector<PipelineValue> tup;
                tup.reserve(outputs.size());
                for (const auto& ct : outputs) tup.push_back(convert_ct(ct));
                out = PipelineValue::make_tuple(std::move(tup));
            }
            return true;
        }

        bool invoke_helper(const oom::HelperFn* hf, const ArgList& args, PipelineValue& out) {
            push_scope();
            for (size_t i = 0; i < hf->params.size(); ++i) {
                const auto& p = hf->params[i];
                const PipelineValue* val = nullptr;
                auto kwit = args.kw.find(p.name);
                if (kwit != args.kw.end()) val = &kwit->second;
                else if (i < args.pos.size()) val = &args.pos[i];
                define(p.name, val ? *val : PipelineValue::make_null());
            }
            PipelineValue ret;
            bool did_return = false;
            const bool ok = exec_stmts(hf->body, ret, did_return);
            pop_scope();
            if (!ok) return false;
            out = did_return ? std::move(ret) : PipelineValue::make_null();
            return true;
        }

        bool invoke_method(const PipelineValue& base, const std::string& m, const ArgList& args, PipelineValue& out) {
            if (base.kind == PipelineValue::Kind::RequestHandle) {
                const std::string key = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                const bool has_key = !key.empty() &&
                                     (req->params.contains(key) || req->tensors.count(key) > 0);
                if (m == "has") {
                    out = PipelineValue::make_bool(has_key);
                    return true;
                }
                if (m == "tensor") {
                    auto tit = req->tensors.find(key);
                    if (tit != req->tensors.end()) {
                        out = PipelineValue::make_tensor(tit->second);
                        return true;
                    }
                    out = (args.pos.size() >= 2) ? args.pos[1] : PipelineValue::make_null();
                    return true;
                }
                if (m == "str") {
                    std::string def = args.pos.size() >= 2 ? value_to_string(args.pos[1]) : "";
                    if (req->params.contains(key) && req->params[key].is_string()) {
                        out = PipelineValue::make_string(req->params[key].get<std::string>());
                    } else {
                        out = PipelineValue::make_string(def);
                    }
                    return true;
                }
                if (m == "int") {
                    int64_t def = args.pos.size() >= 2 ? args.pos[1].as_int() : 0;
                    if (req->params.contains(key) && req->params[key].is_number()) {
                        out = PipelineValue::make_int(req->params[key].get<int64_t>());
                    } else {
                        out = PipelineValue::make_int(def);
                    }
                    return true;
                }
                if (m == "float") {
                    double def = args.pos.size() >= 2 ? args.pos[1].as_double() : 0.0;
                    if (req->params.contains(key) && req->params[key].is_number()) {
                        out = PipelineValue::make_float(req->params[key].get<double>());
                    } else {
                        out = PipelineValue::make_float(def);
                    }
                    return true;
                }
                if (m == "bool") {
                    bool def = args.pos.size() >= 2 ? args.pos[1].as_bool() : false;
                    if (req->params.contains(key) && req->params[key].is_boolean()) {
                        out = PipelineValue::make_bool(req->params[key].get<bool>());
                    } else if (req->params.contains(key) && req->params[key].is_number()) {
                        out = PipelineValue::make_bool(req->params[key].get<int64_t>() != 0);
                    } else {
                        out = PipelineValue::make_bool(def);
                    }
                    return true;
                }
                return set_error("Unknown Request method '." + m + "()'");
            }

            if (base.kind == PipelineValue::Kind::StateHandle) {
                const std::string key = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                auto sit = req->state.find(key);
                if (m == "has") {
                    out = PipelineValue::make_bool(sit != req->state.end());
                    return true;
                }
                if (m == "tensor") {
                    if (sit != req->state.end() && sit->second.kind == PipelineValue::Kind::Tensor) {
                        out = sit->second;
                    } else {
                        out = args.pos.size() >= 2 ? args.pos[1] : PipelineValue::make_null();
                    }
                    return true;
                }
                if (m == "int") {
                    int64_t def = args.pos.size() >= 2 ? args.pos[1].as_int() : 0;
                    out = PipelineValue::make_int(sit != req->state.end() ? sit->second.as_int() : def);
                    return true;
                }
                if (m == "float") {
                    double def = args.pos.size() >= 2 ? args.pos[1].as_double() : 0.0;
                    out = PipelineValue::make_float(sit != req->state.end() ? sit->second.as_double() : def);
                    return true;
                }
                if (m == "bool") {
                    bool def = args.pos.size() >= 2 ? args.pos[1].as_bool() : false;
                    out = PipelineValue::make_bool(sit != req->state.end() ? sit->second.as_bool() : def);
                    return true;
                }
                if (m == "str") {
                    std::string def = args.pos.size() >= 2 ? value_to_string(args.pos[1]) : "";
                    out = PipelineValue::make_string(sit != req->state.end() ? value_to_string(sit->second) : def);
                    return true;
                }
                return set_error("Unknown State method '." + m + "()'");
            }

            if (base.kind == PipelineValue::Kind::WeightsHandle) {
                auto wit = runner->weights_.find(base.handle_name);
                if (wit == runner->weights_.end()) return set_error("Unknown weights handle '" + base.handle_name + "'");
                const WeightSlot& ws = wit->second;
                if (m == "exists") {
                    out = PipelineValue::make_bool(!ws.resolved_path.empty());
                    return true;
                }
                if (m == "path") {
                    out = PipelineValue::make_string(ws.resolved_path);
                    return true;
                }
                if (m == "tensor") {
                    const std::string key = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                    PipelineTensor t;
                    if (!ws.resolved_path.empty() && read_weight_tensor_small(ws.resolved_path, key, t)) {
                        out = PipelineValue::make_tensor(std::move(t));
                        return true;
                    }
                    if (args.pos.size() >= 2) {
                        out = args.pos[1];
                        return true;
                    }
                    return set_error("Weights '" + ws.name + "' failed to read tensor '" + key + "'");
                }
                if (m == "meta_float") {
                    const std::string key = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                    double def = args.pos.size() >= 2 ? args.pos[1].as_double() : 0.0;
                    nlohmann::json jv;
                    if (!ws.resolved_path.empty() && read_weight_metadata_json(ws.resolved_path, ws.cfg, key, jv) && jv.is_number()) {
                        out = PipelineValue::make_float(jv.get<double>());
                    } else {
                        out = PipelineValue::make_float(def);
                    }
                    return true;
                }
                if (m == "meta_int") {
                    const std::string key = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                    int64_t def = args.pos.size() >= 2 ? args.pos[1].as_int() : 0;
                    nlohmann::json jv;
                    if (!ws.resolved_path.empty() && read_weight_metadata_json(ws.resolved_path, ws.cfg, key, jv) && jv.is_number()) {
                        out = PipelineValue::make_int(jv.get<int64_t>());
                    } else {
                        out = PipelineValue::make_int(def);
                    }
                    return true;
                }
                return set_error("Unknown WeightsHandle method '." + m + "()'");
            }

            if (base.kind == PipelineValue::Kind::Tensor) {
                if (m == "shape") {
                    if (args.pos.empty()) {
                        std::vector<PipelineValue> dims;
                        for (int64_t d : base.tensor_val.dims) dims.push_back(PipelineValue::make_int(d));
                        out = PipelineValue::make_list(std::move(dims));
                        return true;
                    }
                    int64_t ax = args.pos[0].as_int();
                    const int64_t rank = static_cast<int64_t>(base.tensor_val.dims.size());
                    if (ax < 0) ax += rank;
                    if (ax < 0 || ax >= rank) return set_error("Tensor .shape(axis) out of bounds");
                    out = PipelineValue::make_int(base.tensor_val.dims[static_cast<size_t>(ax)]);
                    return true;
                }
                if (m == "ndim") {
                    out = PipelineValue::make_int(static_cast<int64_t>(base.tensor_val.dims.size()));
                    return true;
                }
                if (m == "numel") {
                    out = PipelineValue::make_int(static_cast<int64_t>(base.tensor_val.numel()));
                    return true;
                }
                // Allow calling tensor ops as methods too (`x.reshape(...)`)
                ArgList fwd = args;
                fwd.pos.insert(fwd.pos.begin(), base);
                return invoke_builtin(m, fwd, out);
            }

            if (base.kind == PipelineValue::Kind::String) {
                if (m == "trim") {
                    out = PipelineValue::make_string(trim_ws(base.str_val));
                    return true;
                }
                if (m == "len") {
                    out = PipelineValue::make_int(static_cast<int64_t>(base.str_val.size()));
                    return true;
                }
                if (m == "contains") {
                    const std::string sub = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                    out = PipelineValue::make_bool(base.str_val.find(sub) != std::string::npos);
                    return true;
                }
            }

            if (base.kind == PipelineValue::Kind::List || base.kind == PipelineValue::Kind::Tuple) {
                if (m == "len") {
                    out = PipelineValue::make_int(static_cast<int64_t>(base.list_val.size()));
                    return true;
                }
            }

            if (base.kind == PipelineValue::Kind::Bytes) {
                if (m == "len") {
                    out = PipelineValue::make_int(static_cast<int64_t>(base.bytes_val.size()));
                    return true;
                }
            }

            if (base.kind == PipelineValue::Kind::Dict) {
                if (m == "has") {
                    const std::string k = args.pos.empty() ? "" : value_to_string(args.pos[0]);
                    out = PipelineValue::make_bool(base.dict_val.count(k) > 0);
                    return true;
                }
                if (m == "len") {
                    out = PipelineValue::make_int(static_cast<int64_t>(base.dict_val.size()));
                    return true;
                }
            }

            return set_error("Unsupported method '." + m + "()'");
        }

        bool invoke_builtin(const std::string& fn, const ArgList& args, PipelineValue& out) {
            // 1. Check module / codec / helper dispatch first
            if (runner->modules_.count(fn)) return invoke_module(fn, args, out);
            if (runner->codecs_.count(fn))  return invoke_codec(fn, args, out);
            if (auto hit = runner->helpers_.find(fn); hit != runner->helpers_.end()) {
                return invoke_helper(hit->second, args, out);
            }

            // 2. Lifecycle & response builders
            if (fn == "unload") {
                if (args.pos.empty() || args.pos[0].kind != PipelineValue::Kind::WeightsHandle) {
                    return set_error("unload() expects a weights handle");
                }
                out = PipelineValue::make_bool(runner->unload_weights(args.pos[0].handle_name));
                return true;
            }
            if (fn == "response") {
                PipelineValue resp;
                resp.kind     = PipelineValue::Kind::ResponseObj;
                resp.dict_val = args.kw;
                out = std::move(resp);
                return true;
            }
            if (fn == "time_ms") {
                const auto now = std::chrono::steady_clock::now().time_since_epoch();
                out = PipelineValue::make_float(std::chrono::duration<double, std::milli>(now).count());
                return true;
            }
            if (fn == "cache_has") {
                if (args.pos.empty()) return set_error("cache_has() requires a key");
                const std::string key = value_to_string(args.pos[0]);
                out = PipelineValue::make_bool(runner->memo_cache_.count(key) > 0);
                return true;
            }
            if (fn == "cache_get") {
                if (args.pos.empty()) return set_error("cache_get() requires a key");
                const std::string key = value_to_string(args.pos[0]);
                auto it = runner->memo_cache_.find(key);
                out = (it != runner->memo_cache_.end()) ? it->second : PipelineValue::make_null();
                return true;
            }
            if (fn == "cache_put") {
                if (args.pos.size() < 2u) return set_error("cache_put() requires (key, value)");
                const std::string key = value_to_string(args.pos[0]);
                if (runner->memo_cache_.find(key) == runner->memo_cache_.end()) {
                    runner->memo_order_.push_back(key);
                    while (runner->memo_order_.size() > 16u) {
                        const std::string old = runner->memo_order_.front();
                        runner->memo_order_.erase(runner->memo_order_.begin());
                        runner->memo_cache_.erase(old);
                    }
                }
                runner->memo_cache_[key] = args.pos[1];
                out = args.pos[1];
                return true;
            }

            // 3. Tensor constructors
            if (fn == "zeros" || fn == "ones" || fn == "full") {
                std::vector<int64_t> dims;
                if (args.pos.empty() || !extract_int_list(args.pos[0], dims)) {
                    return set_error(fn + "() requires shape list");
                }
                size_t total = 1;
                for (int64_t d : dims) total *= static_cast<size_t>(std::max<int64_t>(0, d));
                float fill = (fn == "ones") ? 1.0f : 0.0f;
                if (fn == "full") {
                    const auto* fv = get_arg(args, 1, "value");
                    if (fv) fill = static_cast<float>(fv->as_double());
                }
                const auto* dtv = get_arg(args, 9999, "dtype");
                if (dtv && value_to_string(*dtv) == "i32") {
                    out = PipelineValue::make_tensor(PipelineTensor::make_i32(
                        std::move(dims), std::vector<int32_t>(total, static_cast<int32_t>(std::llround(fill)))));
                } else {
                    out = PipelineValue::make_tensor(PipelineTensor::make_f32(
                        std::move(dims), std::vector<float>(total, fill)));
                }
                return true;
            }
            if (fn == "randn") {
                std::vector<int64_t> dims;
                if (args.pos.empty() || !extract_int_list(args.pos[0], dims)) {
                    return set_error("randn() requires shape list");
                }
                size_t total = 1;
                for (int64_t d : dims) total *= static_cast<size_t>(std::max<int64_t>(0, d));
                uint64_t seed = 42;
                if (const auto* sv = get_arg(args, 1, "seed")) seed = static_cast<uint64_t>(sv->as_int());
                std::mt19937_64 rng(seed);
                std::normal_distribution<float> dist(0.0f, 1.0f);
                std::vector<float> data(total);
                for (size_t i = 0; i < total; ++i) data[i] = dist(rng);
                out = PipelineValue::make_tensor(PipelineTensor::make_f32(std::move(dims), std::move(data)));
                return true;
            }
            if (fn == "arange") {
                double start = 0.0, end = 0.0, step = 1.0;
                if (args.pos.size() == 1u) {
                    end = args.pos[0].as_double();
                } else if (args.pos.size() >= 2u) {
                    start = args.pos[0].as_double();
                    end   = args.pos[1].as_double();
                    if (args.pos.size() >= 3u) step = args.pos[2].as_double();
                }
                if (const auto* sv = get_arg(args, 9999, "step")) step = sv->as_double();
                if (step == 0.0) return set_error("arange() step must be non-zero");
                std::vector<float> data;
                if (step > 0.0) {
                    for (double v = start; v < end - 1e-9; v += step) data.push_back(static_cast<float>(v));
                } else {
                    for (double v = start; v > end + 1e-9; v += step) data.push_back(static_cast<float>(v));
                }
                const auto* dtv = get_arg(args, 9999, "dtype");
                if (dtv && value_to_string(*dtv) == "i32") {
                    std::vector<int32_t> idata(data.size());
                    for (size_t i = 0; i < data.size(); ++i) idata[i] = static_cast<int32_t>(std::llround(data[i]));
                    out = PipelineValue::make_tensor(PipelineTensor::make_i32({static_cast<int64_t>(idata.size())}, std::move(idata)));
                } else {
                    out = PipelineValue::make_tensor(PipelineTensor::make_f32({static_cast<int64_t>(data.size())}, std::move(data)));
                }
                return true;
            }
            if (fn == "tensor") {
                if (args.pos.empty()) return set_error("tensor() requires data list or tensor");
                const auto* dtv = get_arg(args, 9999, "dtype");
                const bool want_i32 = (dtv && value_to_string(*dtv) == "i32");
                PipelineTensor t;
                if (want_i32) {
                    std::vector<int64_t> il;
                    extract_int_list(args.pos[0], il);
                    std::vector<int32_t> iv(il.size());
                    for (size_t i = 0; i < il.size(); ++i) iv[i] = static_cast<int32_t>(il[i]);
                    t = PipelineTensor::make_i32({static_cast<int64_t>(iv.size())}, std::move(iv));
                } else {
                    std::vector<float> fv;
                    extract_float_list(args.pos[0], fv);
                    t = PipelineTensor::make_f32({static_cast<int64_t>(fv.size())}, std::move(fv));
                }
                if (const auto* shv = get_arg(args, 1, "shape")) {
                    std::vector<int64_t> dims;
                    if (extract_int_list(*shv, dims)) {
                        std::string rerr;
                        PipelineTensor reshaped;
                        if (!tensor_reshape(t, dims, reshaped, &rerr)) return set_error(rerr);
                        t = std::move(reshaped);
                    }
                }
                out = PipelineValue::make_tensor(std::move(t));
                return true;
            }

            // 4. Tensor shape/view/slice/concat/repeat/gather/scatter ops
            if (fn == "reshape") {
                if (args.pos.size() < 2u || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error("reshape() requires (tensor, shape)");
                }
                std::vector<int64_t> dims;
                if (!extract_int_list(args.pos[1], dims)) return set_error("reshape() invalid shape");
                PipelineTensor res;
                std::string rerr;
                if (!tensor_reshape(args.pos[0].tensor_val, dims, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "permute") {
                if (args.pos.size() < 2u || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error("permute() requires (tensor, axes)");
                }
                std::vector<int64_t> axes;
                if (!extract_int_list(args.pos[1], axes)) return set_error("permute() invalid axes");
                PipelineTensor res;
                std::string rerr;
                if (!tensor_permute(args.pos[0].tensor_val, axes, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "transpose") {
                if (args.pos.empty() || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error("transpose() requires a tensor");
                }
                const auto& dims = args.pos[0].tensor_val.dims;
                const int64_t rank = static_cast<int64_t>(dims.size());
                if (rank < 2) { out = args.pos[0]; return true; }
                int64_t a0 = (args.pos.size() >= 2u) ? args.pos[1].as_int() : (rank - 2);
                int64_t a1 = (args.pos.size() >= 3u) ? args.pos[2].as_int() : (rank - 1);
                if (a0 < 0) a0 += rank;
                if (a1 < 0) a1 += rank;
                if (a0 < 0 || a0 >= rank || a1 < 0 || a1 >= rank) return set_error("transpose() axis out of bounds");
                std::vector<int64_t> axes(static_cast<size_t>(rank));
                for (int64_t i = 0; i < rank; ++i) axes[static_cast<size_t>(i)] = i;
                std::swap(axes[static_cast<size_t>(a0)], axes[static_cast<size_t>(a1)]);
                PipelineTensor res;
                std::string rerr;
                if (!tensor_permute(args.pos[0].tensor_val, axes, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "slice") {
                if (args.pos.size() < 3u || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error("slice() requires (tensor, start, len, [axis=0])");
                }
                const int64_t start = args.pos[1].as_int();
                const int64_t len   = args.pos[2].as_int();
                int64_t axis = 0;
                if (const auto* av = get_arg(args, 3, "axis")) axis = av->as_int();
                PipelineTensor res;
                std::string rerr;
                if (!tensor_slice(args.pos[0].tensor_val, start, len, axis, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "concat") {
                int64_t axis = 0;
                if (const auto* av = get_arg(args, 9999, "axis")) axis = av->as_int();
                std::vector<PipelineTensor> list;
                if (args.pos.size() == 1u &&
                    (args.pos[0].kind == PipelineValue::Kind::List || args.pos[0].kind == PipelineValue::Kind::Tuple)) {
                    for (const auto& el : args.pos[0].list_val) {
                        if (el.kind != PipelineValue::Kind::Tensor) return set_error("concat() list contains non-tensor");
                        list.push_back(el.tensor_val);
                    }
                } else {
                    for (const auto& el : args.pos) {
                        if (el.kind == PipelineValue::Kind::Tensor) list.push_back(el.tensor_val);
                    }
                }
                PipelineTensor res;
                std::string rerr;
                if (!tensor_concat(list, axis, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "scatter_slice") {
                if (args.pos.size() < 3u || args.pos[0].kind != PipelineValue::Kind::Tensor ||
                    args.pos[1].kind != PipelineValue::Kind::Tensor) {
                    return set_error("scatter_slice() requires (dst, src, start, [axis=0])");
                }
                const int64_t start = args.pos[2].as_int();
                int64_t axis = 0;
                if (const auto* av = get_arg(args, 3, "axis")) axis = av->as_int();
                PipelineTensor res;
                std::string rerr;
                if (!tensor_scatter_slice(args.pos[0].tensor_val, args.pos[1].tensor_val, start, axis, res, &rerr)) {
                    return set_error(rerr);
                }
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "repeat") {
                if (args.pos.size() < 2u || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error("repeat() requires (tensor, count, [axis=0])");
                }
                const int64_t n = std::max<int64_t>(1, args.pos[1].as_int());
                int64_t axis = 0;
                if (const auto* av = get_arg(args, 2, "axis")) axis = av->as_int();
                std::vector<PipelineTensor> reps(static_cast<size_t>(n), args.pos[0].tensor_val);
                PipelineTensor res;
                std::string rerr;
                if (!tensor_concat(reps, axis, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "gather") {
                if (args.pos.size() < 2u || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error("gather() requires (tensor, indices, [axis=0])");
                }
                std::vector<int64_t> idx;
                if (!extract_int_list(args.pos[1], idx)) return set_error("gather() invalid indices");
                int64_t axis = 0;
                if (const auto* av = get_arg(args, 2, "axis")) axis = av->as_int();
                PipelineTensor res;
                std::string rerr;
                if (!tensor_gather(args.pos[0].tensor_val, idx, axis, res, &rerr)) return set_error(rerr);
                out = PipelineValue::make_tensor(std::move(res));
                return true;
            }
            if (fn == "to_i32" && !args.pos.empty() && args.pos[0].kind == PipelineValue::Kind::Tensor) {
                out = PipelineValue::make_tensor(tensor_to_i32(args.pos[0].tensor_val));
                return true;
            }
            if (fn == "to_f32" && !args.pos.empty() && args.pos[0].kind == PipelineValue::Kind::Tensor) {
                out = PipelineValue::make_tensor(tensor_to_f32(args.pos[0].tensor_val));
                return true;
            }

            // 5. Elementwise tensor or scalar math
            auto apply_unary_math = [&](auto&& f_op) -> bool {
                if (args.pos.empty()) return set_error(fn + "() requires 1 argument");
                if (args.pos[0].kind == PipelineValue::Kind::Tensor) {
                    PipelineTensor t = tensor_to_f32(args.pos[0].tensor_val);
                    for (float& v : t.f32) v = static_cast<float>(f_op(static_cast<double>(v)));
                    out = PipelineValue::make_tensor(std::move(t));
                    return true;
                }
                out = PipelineValue::make_float(f_op(args.pos[0].as_double()));
                return true;
            };
            if (fn == "sin")        return apply_unary_math([](double x) { return std::sin(x); });
            if (fn == "cos")        return apply_unary_math([](double x) { return std::cos(x); });
            if (fn == "exp")        return apply_unary_math([](double x) { return std::exp(x); });
            if (fn == "expm1")      return apply_unary_math([](double x) { return std::expm1(x); });
            if (fn == "log")        return apply_unary_math([](double x) { return std::log(x); });
            if (fn == "sqrt")       return apply_unary_math([](double x) { return std::sqrt(x); });
            if (fn == "rsqrt")      return apply_unary_math([](double x) { return 1.0 / std::sqrt(x); });
            if (fn == "abs")        return apply_unary_math([](double x) { return std::fabs(x); });
            if (fn == "tanh")       return apply_unary_math([](double x) { return std::tanh(x); });
            if (fn == "sigmoid")    return apply_unary_math([](double x) { return 1.0 / (1.0 + std::exp(-x)); });
            if (fn == "silu")       return apply_unary_math([](double x) { return x / (1.0 + std::exp(-x)); });
            if (fn == "round_bf16") return apply_unary_math([](double x) { return static_cast<double>(round_bf16_scalar(static_cast<float>(x))); });

            if (fn == "pow") {
                if (args.pos.size() < 2u) return set_error("pow() requires 2 arguments");
                if (args.pos[0].kind == PipelineValue::Kind::Tensor ||
                    args.pos[1].kind == PipelineValue::Kind::Tensor) {
                    PipelineTensor a = (args.pos[0].kind == PipelineValue::Kind::Tensor)
                                           ? args.pos[0].tensor_val
                                           : PipelineTensor::make_f32({1}, {static_cast<float>(args.pos[0].as_double())});
                    PipelineTensor b = (args.pos[1].kind == PipelineValue::Kind::Tensor)
                                           ? args.pos[1].tensor_val
                                           : PipelineTensor::make_f32({1}, {static_cast<float>(args.pos[1].as_double())});
                    PipelineTensor res;
                    std::string perr;
                    if (!tensor_broadcast_pow(a, b, res, &perr)) return set_error(perr);
                    out = PipelineValue::make_tensor(std::move(res));
                    return true;
                }
                out = PipelineValue::make_float(std::pow(args.pos[0].as_double(), args.pos[1].as_double()));
                return true;
            }
            if (fn == "clamp") {
                if (args.pos.size() < 3u) return set_error("clamp() requires (x, lo, hi)");
                const double lo = args.pos[1].as_double();
                const double hi = args.pos[2].as_double();
                if (args.pos[0].kind == PipelineValue::Kind::Tensor) {
                    PipelineTensor t = tensor_to_f32(args.pos[0].tensor_val);
                    for (float& v : t.f32) v = static_cast<float>(std::clamp<double>(v, lo, hi));
                    out = PipelineValue::make_tensor(std::move(t));
                    return true;
                }
                out = PipelineValue::make_float(std::clamp<double>(args.pos[0].as_double(), lo, hi));
                return true;
            }
            if (fn == "reduce_mean" || fn == "reduce_sum" || fn == "std") {
                if (args.pos.empty() || args.pos[0].kind != PipelineValue::Kind::Tensor) {
                    return set_error(fn + "() requires a tensor");
                }
                const PipelineTensor t = tensor_to_f32(args.pos[0].tensor_val);
                const auto* av = get_arg(args, 1, "axis");
                if (!av) {
                    double sum = 0.0;
                    for (float v : t.f32) sum += v;
                    if (fn == "reduce_sum") {
                        out = PipelineValue::make_float(sum);
                        return true;
                    }
                    const double mean = t.f32.empty() ? 0.0 : sum / static_cast<double>(t.f32.size());
                    if (fn == "reduce_mean") {
                        out = PipelineValue::make_float(mean);
                        return true;
                    }
                    double var = 0.0;
                    for (float v : t.f32) { double d = v - mean; var += d * d; }
                    out = PipelineValue::make_float(t.f32.empty() ? 0.0 : std::sqrt(var / static_cast<double>(t.f32.size())));
                    return true;
                }
                const int64_t rank = static_cast<int64_t>(t.dims.size());
                int64_t axis = av->as_int();
                if (axis < 0) axis += rank;
                if (axis < 0 || axis >= rank) return set_error(fn + "() axis out of range");
                const int64_t dim = t.dims[static_cast<size_t>(axis)];
                int64_t outer = 1, inner = 1;
                for (int64_t i = 0; i < axis; ++i) outer *= t.dims[static_cast<size_t>(i)];
                for (int64_t i = axis + 1; i < rank; ++i) inner *= t.dims[static_cast<size_t>(i)];
                std::vector<int64_t> out_dims;
                const bool keepdim = get_arg(args, 2, "keepdim") && get_arg(args, 2, "keepdim")->as_bool();
                for (int64_t i = 0; i < rank; ++i) {
                    if (i == axis) { if (keepdim) out_dims.push_back(1); }
                    else out_dims.push_back(t.dims[static_cast<size_t>(i)]);
                }
                if (out_dims.empty()) out_dims.push_back(1);
                std::vector<float> dst(static_cast<size_t>(outer * inner), 0.0f);
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t inn = 0; inn < inner; ++inn) {
                        double s = 0.0;
                        for (int64_t k = 0; k < dim; ++k) s += t.f32[(o * dim + k) * inner + inn];
                        if (fn == "reduce_sum") {
                            dst[static_cast<size_t>(o * inner + inn)] = static_cast<float>(s);
                        } else {
                            double m = dim > 0 ? s / static_cast<double>(dim) : 0.0;
                            if (fn == "reduce_mean") {
                                dst[static_cast<size_t>(o * inner + inn)] = static_cast<float>(m);
                            } else {
                                double v = 0.0;
                                for (int64_t k = 0; k < dim; ++k) {
                                    double d = t.f32[(o * dim + k) * inner + inn] - m;
                                    v += d * d;
                                }
                                dst[static_cast<size_t>(o * inner + inn)] = static_cast<float>(dim > 0 ? std::sqrt(v / static_cast<double>(dim)) : 0.0);
                            }
                        }
                    }
                }
                out = PipelineValue::make_tensor(PipelineTensor::make_f32(std::move(out_dims), std::move(dst)));
                return true;
            }

            // 6. Scalar & container helpers
            if (fn == "int" && !args.pos.empty())   { out = PipelineValue::make_int(args.pos[0].as_int()); return true; }
            if (fn == "float" && !args.pos.empty()) { out = PipelineValue::make_float(args.pos[0].as_double()); return true; }
            if (fn == "bool" && !args.pos.empty())  { out = PipelineValue::make_bool(args.pos[0].as_bool()); return true; }
            if (fn == "str" && !args.pos.empty())   { out = PipelineValue::make_string(value_to_string(args.pos[0])); return true; }
            if (fn == "floor" && !args.pos.empty()) { out = PipelineValue::make_int(static_cast<int64_t>(std::floor(args.pos[0].as_double()))); return true; }
            if (fn == "ceil" && !args.pos.empty())  { out = PipelineValue::make_int(static_cast<int64_t>(std::ceil(args.pos[0].as_double()))); return true; }
            if (fn == "round" && !args.pos.empty()) { out = PipelineValue::make_int(static_cast<int64_t>(std::llround(args.pos[0].as_double()))); return true; }
            if (fn == "min" && args.pos.size() >= 2u) {
                if (args.pos[0].kind == PipelineValue::Kind::Int && args.pos[1].kind == PipelineValue::Kind::Int)
                    out = PipelineValue::make_int(std::min(args.pos[0].int_val, args.pos[1].int_val));
                else
                    out = PipelineValue::make_float(std::min(args.pos[0].as_double(), args.pos[1].as_double()));
                return true;
            }
            if (fn == "max" && args.pos.size() >= 2u) {
                if (args.pos[0].kind == PipelineValue::Kind::Int && args.pos[1].kind == PipelineValue::Kind::Int)
                    out = PipelineValue::make_int(std::max(args.pos[0].int_val, args.pos[1].int_val));
                else
                    out = PipelineValue::make_float(std::max(args.pos[0].as_double(), args.pos[1].as_double()));
                return true;
            }
            if (fn == "len" && !args.pos.empty()) {
                const auto& v = args.pos[0];
                if (v.kind == PipelineValue::Kind::List || v.kind == PipelineValue::Kind::Tuple)
                    out = PipelineValue::make_int(static_cast<int64_t>(v.list_val.size()));
                else if (v.kind == PipelineValue::Kind::String)
                    out = PipelineValue::make_int(static_cast<int64_t>(v.str_val.size()));
                else if (v.kind == PipelineValue::Kind::Bytes)
                    out = PipelineValue::make_int(static_cast<int64_t>(v.bytes_val.size()));
                else if (v.kind == PipelineValue::Kind::Dict)
                    out = PipelineValue::make_int(static_cast<int64_t>(v.dict_val.size()));
                else if (v.kind == PipelineValue::Kind::Tensor)
                    out = PipelineValue::make_int(v.tensor_val.dims.empty() ? 0 : v.tensor_val.dims[0]);
                else
                    out = PipelineValue::make_int(0);
                return true;
            }
            if (fn == "append" && args.pos.size() >= 2u && args.pos[0].kind == PipelineValue::Kind::List) {
                PipelineValue copy = args.pos[0];
                copy.list_val.push_back(args.pos[1]);
                out = std::move(copy);
                return true;
            }

            return set_error("Unknown pipeline function '" + fn + "'");
        }

        bool eval_expr(const oom::ExprPtr& e, PipelineValue& out) {
            if (!e) { out = PipelineValue::make_null(); return true; }
            switch (e->kind) {
                case oom::Expr::Kind::IntLit:    out = PipelineValue::make_int(e->int_val); return true;
                case oom::Expr::Kind::FloatLit:  out = PipelineValue::make_float(e->float_val); return true;
                case oom::Expr::Kind::BoolLit:   out = PipelineValue::make_bool(e->bool_val); return true;
                case oom::Expr::Kind::StringLit: out = PipelineValue::make_string(e->str_val); return true;
                case oom::Expr::Kind::Ident: {
                    if (auto* v = lookup(e->str_val)) { out = *v; return true; }
                    if (runner->weights_.count(e->str_val)) {
                        PipelineValue h;
                        h.kind = PipelineValue::Kind::WeightsHandle;
                        h.handle_name = e->str_val;
                        out = std::move(h);
                        return true;
                    }
                    if (runner->modules_.count(e->str_val)) {
                        PipelineValue h;
                        h.kind = PipelineValue::Kind::ModuleHandle;
                        h.handle_name = e->str_val;
                        out = std::move(h);
                        return true;
                    }
                    if (runner->codecs_.count(e->str_val)) {
                        PipelineValue h;
                        h.kind = PipelineValue::Kind::CodecHandle;
                        h.handle_name = e->str_val;
                        out = std::move(h);
                        return true;
                    }
                    return set_error("Undefined identifier '" + e->str_val + "' in pipeline execution");
                }
                case oom::Expr::Kind::ListLit: {
                    std::vector<PipelineValue> elems;
                    elems.reserve(e->elements.size());
                    for (const auto& el : e->elements) {
                        PipelineValue v;
                        if (!eval_expr(el, v)) return false;
                        elems.push_back(std::move(v));
                    }
                    out = PipelineValue::make_list(std::move(elems));
                    return true;
                }
                case oom::Expr::Kind::TupleLit: {
                    std::vector<PipelineValue> elems;
                    elems.reserve(e->elements.size());
                    for (const auto& el : e->elements) {
                        PipelineValue v;
                        if (!eval_expr(el, v)) return false;
                        elems.push_back(std::move(v));
                    }
                    out = PipelineValue::make_tuple(std::move(elems));
                    return true;
                }
                case oom::Expr::Kind::DictLit: {
                    std::unordered_map<std::string, PipelineValue> m;
                    for (const auto& [k, ve] : e->dict_entries) {
                        PipelineValue v;
                        if (!eval_expr(ve, v)) return false;
                        m[k] = std::move(v);
                    }
                    out = PipelineValue::make_dict(std::move(m));
                    return true;
                }
                case oom::Expr::Kind::Member: {
                    PipelineValue base;
                    if (!eval_expr(e->lhs, base)) return false;
                    if (base.kind == PipelineValue::Kind::Dict) {
                        auto it = base.dict_val.find(e->str_val);
                        out = (it != base.dict_val.end()) ? it->second : PipelineValue::make_null();
                        return true;
                    }
                    return set_error("Cannot access member '." + e->str_val + "' on non-dict value");
                }
                case oom::Expr::Kind::Index: {
                    PipelineValue base, idx;
                    if (!eval_expr(e->lhs, base) || !eval_expr(e->rhs, idx)) return false;
                    if (base.kind == PipelineValue::Kind::List || base.kind == PipelineValue::Kind::Tuple) {
                        int64_t i = idx.as_int();
                        if (i < 0) i += static_cast<int64_t>(base.list_val.size());
                        if (i < 0 || i >= static_cast<int64_t>(base.list_val.size())) {
                            return set_error("List index out of bounds");
                        }
                        out = base.list_val[static_cast<size_t>(i)];
                        return true;
                    }
                    if (base.kind == PipelineValue::Kind::Dict) {
                        auto it = base.dict_val.find(value_to_string(idx));
                        out = (it != base.dict_val.end()) ? it->second : PipelineValue::make_null();
                        return true;
                    }
                    if (base.kind == PipelineValue::Kind::Tensor) {
                        int64_t i = idx.as_int();
                        if (base.tensor_val.dims.size() <= 1u) {
                            const int64_t n = static_cast<int64_t>(base.tensor_val.numel());
                            if (i < 0) i += n;
                            if (i < 0 || i >= n) return set_error("Tensor index out of bounds");
                            if (base.tensor_val.dtype == DType::I32) out = PipelineValue::make_int(base.tensor_val.i32[static_cast<size_t>(i)]);
                            else out = PipelineValue::make_float(base.tensor_val.f32[static_cast<size_t>(i)]);
                            return true;
                        }
                        PipelineTensor sl;
                        std::string rerr;
                        if (!tensor_slice(base.tensor_val, i, 1, 0, sl, &rerr)) return set_error(rerr);
                        if (sl.dims.size() > 1u) sl.dims.erase(sl.dims.begin());
                        out = PipelineValue::make_tensor(std::move(sl));
                        return true;
                    }
                    return set_error("Indexing is not supported on this value type");
                }
                case oom::Expr::Kind::Unary: {
                    PipelineValue sub;
                    if (!eval_expr(e->lhs, sub)) return false;
                    if (e->op == oom::TokenKind::Bang) {
                        out = PipelineValue::make_bool(!sub.as_bool());
                        return true;
                    }
                    if (e->op == oom::TokenKind::Minus) {
                        if (sub.kind == PipelineValue::Kind::Tensor) {
                            PipelineTensor t = tensor_to_f32(sub.tensor_val);
                            for (float& x : t.f32) x = -x;
                            out = PipelineValue::make_tensor(std::move(t));
                            return true;
                        }
                        if (sub.kind == PipelineValue::Kind::Int) out = PipelineValue::make_int(-sub.int_val);
                        else out = PipelineValue::make_float(-sub.as_double());
                        return true;
                    }
                    out = std::move(sub);
                    return true;
                }
                case oom::Expr::Kind::Binary: {
                    if (e->op == oom::TokenKind::AmpAmp) {
                        PipelineValue l;
                        if (!eval_expr(e->lhs, l)) return false;
                        if (!l.as_bool()) { out = PipelineValue::make_bool(false); return true; }
                        PipelineValue r;
                        if (!eval_expr(e->rhs, r)) return false;
                        out = PipelineValue::make_bool(r.as_bool());
                        return true;
                    }
                    if (e->op == oom::TokenKind::BarBar) {
                        PipelineValue l;
                        if (!eval_expr(e->lhs, l)) return false;
                        if (l.as_bool()) { out = PipelineValue::make_bool(true); return true; }
                        PipelineValue r;
                        if (!eval_expr(e->rhs, r)) return false;
                        out = PipelineValue::make_bool(r.as_bool());
                        return true;
                    }
                    PipelineValue l, r;
                    if (!eval_expr(e->lhs, l) || !eval_expr(e->rhs, r)) return false;

                    if (e->op == oom::TokenKind::EqEq || e->op == oom::TokenKind::BangEq) {
                        bool eq = false;
                        if (l.kind == PipelineValue::Kind::String || r.kind == PipelineValue::Kind::String)
                            eq = (value_to_string(l) == value_to_string(r));
                        else if (l.kind == PipelineValue::Kind::Bool && r.kind == PipelineValue::Kind::Bool)
                            eq = (l.bool_val == r.bool_val);
                        else if (l.kind == PipelineValue::Kind::Int && r.kind == PipelineValue::Kind::Int)
                            eq = (l.int_val == r.int_val);
                        else
                            eq = (l.as_double() == r.as_double());
                        out = PipelineValue::make_bool(e->op == oom::TokenKind::EqEq ? eq : !eq);
                        return true;
                    }
                    if (e->op == oom::TokenKind::Lt || e->op == oom::TokenKind::LtEq ||
                        e->op == oom::TokenKind::Gt || e->op == oom::TokenKind::GtEq) {
                        double a = l.as_double(), b = r.as_double();
                        bool res = false;
                        if (e->op == oom::TokenKind::Lt)        res = a < b;
                        else if (e->op == oom::TokenKind::LtEq) res = a <= b;
                        else if (e->op == oom::TokenKind::Gt)   res = a > b;
                        else                                    res = a >= b;
                        out = PipelineValue::make_bool(res);
                        return true;
                    }
                    if (e->op == oom::TokenKind::Plus &&
                        (l.kind == PipelineValue::Kind::String || r.kind == PipelineValue::Kind::String)) {
                        out = PipelineValue::make_string(value_to_string(l) + value_to_string(r));
                        return true;
                    }
                    if (e->op == oom::TokenKind::Plus &&
                        l.kind == PipelineValue::Kind::List && r.kind == PipelineValue::Kind::List) {
                        PipelineValue res = l;
                        res.list_val.insert(res.list_val.end(), r.list_val.begin(), r.list_val.end());
                        out = std::move(res);
                        return true;
                    }
                    if (l.kind == PipelineValue::Kind::Tensor || r.kind == PipelineValue::Kind::Tensor) {
                        PipelineTensor lt = (l.kind == PipelineValue::Kind::Tensor)
                                                ? l.tensor_val
                                                : PipelineTensor::make_f32({1}, {static_cast<float>(l.as_double())});
                        PipelineTensor rt = (r.kind == PipelineValue::Kind::Tensor)
                                                ? r.tensor_val
                                                : PipelineTensor::make_f32({1}, {static_cast<float>(r.as_double())});
                        PipelineTensor res;
                        std::string berr;
                        if (!tensor_broadcast_binary(lt, rt, e->op, res, &berr)) return set_error(berr);
                        out = PipelineValue::make_tensor(std::move(res));
                        return true;
                    }
                    if (l.kind == PipelineValue::Kind::Int && r.kind == PipelineValue::Kind::Int) {
                        if (e->op == oom::TokenKind::Plus)    { out = PipelineValue::make_int(l.int_val + r.int_val); return true; }
                        if (e->op == oom::TokenKind::Minus)   { out = PipelineValue::make_int(l.int_val - r.int_val); return true; }
                        if (e->op == oom::TokenKind::Star)    { out = PipelineValue::make_int(l.int_val * r.int_val); return true; }
                        if (e->op == oom::TokenKind::Percent) {
                            if (r.int_val == 0) return set_error("Modulo by zero");
                            out = PipelineValue::make_int(l.int_val % r.int_val);
                            return true;
                        }
                        if (e->op == oom::TokenKind::Slash) {
                            if (r.int_val == 0) return set_error("Division by zero");
                            out = PipelineValue::make_int(l.int_val / r.int_val);
                            return true;
                        }
                    }
                    double a = l.as_double(), b = r.as_double();
                    if (e->op == oom::TokenKind::Plus)    { out = PipelineValue::make_float(a + b); return true; }
                    if (e->op == oom::TokenKind::Minus)   { out = PipelineValue::make_float(a - b); return true; }
                    if (e->op == oom::TokenKind::Star)    { out = PipelineValue::make_float(a * b); return true; }
                    if (e->op == oom::TokenKind::Percent) { out = PipelineValue::make_float(std::fmod(a, b)); return true; }
                    if (e->op == oom::TokenKind::Slash) {
                        if (b == 0.0) return set_error("Division by zero");
                        out = PipelineValue::make_float(a / b);
                        return true;
                    }
                    return set_error("Unsupported binary operator");
                }
                case oom::Expr::Kind::Ternary: {
                    PipelineValue c;
                    if (!eval_expr(e->cond, c)) return false;
                    return eval_expr(c.as_bool() ? e->lhs : e->rhs, out);
                }
                case oom::Expr::Kind::Call: {
                    if (!e->str_val.empty()) {
                        ArgList args;
                        if (!eval_args(e->args, nullptr, args)) return false;
                        return invoke_builtin(e->str_val, args, out);
                    }
                    if (e->lhs && e->lhs->kind == oom::Expr::Kind::Member) {
                        PipelineValue base;
                        if (!eval_expr(e->lhs->lhs, base)) return false;
                        ArgList args;
                        if (!eval_args(e->args, nullptr, args)) return false;
                        return invoke_method(base, e->lhs->str_val, args, out);
                    }
                    return set_error("Unsupported call target");
                }
                case oom::Expr::Kind::Pipe: {
                    PipelineValue lhs_val;
                    if (!eval_expr(e->lhs, lhs_val)) return false;
                    if (!e->rhs || e->rhs->kind != oom::Expr::Kind::Call) {
                        return set_error("Right-hand side of '>>' must be a call");
                    }
                    ArgList args;
                    if (!eval_args(e->rhs->args, &lhs_val, args)) return false;
                    return invoke_builtin(e->rhs->str_val, args, out);
                }
            }
            return set_error("Unsupported expression kind");
        }

        bool exec_stmts(const std::vector<oom::StmtPtr>& stmts, PipelineValue& ret_val, bool& did_return) {
            for (const auto& st : stmts) {
                if (!st) continue;
                switch (st->kind) {
                    case oom::Stmt::Kind::Let: {
                        PipelineValue v;
                        if (!eval_expr(st->expr, v)) return false;
                        define(st->name, std::move(v));
                        break;
                    }
                    case oom::Stmt::Kind::TupleLet: {
                        PipelineValue v;
                        if (!eval_expr(st->expr, v)) return false;
                        if (v.kind != PipelineValue::Kind::Tuple && v.kind != PipelineValue::Kind::List) {
                            return set_error("Tuple destructuring requires tuple/list value");
                        }
                        for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                            define(st->tuple_names[i], i < v.list_val.size() ? v.list_val[i] : PipelineValue::make_null());
                        }
                        break;
                    }
                    case oom::Stmt::Kind::Assign: {
                        PipelineValue v;
                        if (!eval_expr(st->expr, v)) return false;
                        if (auto* slot = lookup(st->name)) *slot = std::move(v);
                        else return set_error("Assignment to undeclared variable '" + st->name + "'");
                        break;
                    }
                    case oom::Stmt::Kind::For: {
                        PipelineValue sv, ev;
                        if (!eval_expr(st->range_start, sv) || !eval_expr(st->range_end, ev)) return false;
                        const int64_t a = sv.as_int(), b = ev.as_int();
                        for (int64_t i = a; i < b; ++i) {
                            push_scope();
                            define(st->name, PipelineValue::make_int(i));
                            const bool ok = exec_stmts(st->body, ret_val, did_return);
                            pop_scope();
                            if (!ok) return false;
                            if (did_return) return true;
                        }
                        break;
                    }
                    case oom::Stmt::Kind::While: {
                        int guard = 0;
                        while (true) {
                            if (++guard > 1000000) return set_error("while loop exceeded 1,000,000 iterations");
                            PipelineValue cv;
                            if (!eval_expr(st->expr, cv)) return false;
                            if (!cv.as_bool()) break;
                            push_scope();
                            const bool ok = exec_stmts(st->body, ret_val, did_return);
                            pop_scope();
                            if (!ok) return false;
                            if (did_return) return true;
                        }
                        break;
                    }
                    case oom::Stmt::Kind::If: {
                        PipelineValue cv;
                        if (!eval_expr(st->expr, cv)) return false;
                        const auto& branch = cv.as_bool() ? st->body : st->else_body;
                        if (!branch.empty()) {
                            push_scope();
                            const bool ok = exec_stmts(branch, ret_val, did_return);
                            pop_scope();
                            if (!ok) return false;
                            if (did_return) return true;
                        }
                        break;
                    }
                    case oom::Stmt::Kind::Return: {
                        if (!eval_expr(st->expr, ret_val)) return false;
                        did_return = true;
                        return true;
                    }
                    case oom::Stmt::Kind::ExprStmt: {
                        PipelineValue ignored;
                        if (!eval_expr(st->expr, ignored)) return false;
                        break;
                    }
                    default:
                        return set_error("Unsupported statement inside executable .oom");
                }
            }
            return true;
        }
    };

    ExecState st{this, &req, {}, {}, false};
    st.push_scope();
    for (const auto& p : mod_.main_fn.params) {
        if (p.type_name == "Request") {
            PipelineValue v;
            v.kind = PipelineValue::Kind::RequestHandle;
            st.define(p.name, std::move(v));
        } else if (p.type_name == "State") {
            PipelineValue v;
            v.kind = PipelineValue::Kind::StateHandle;
            st.define(p.name, std::move(v));
        } else if (p.type_name == "Config") {
            PipelineValue v;
            v.kind = PipelineValue::Kind::ConfigHandle;
            st.define(p.name, std::move(v));
        } else if (req.params.contains(p.name)) {
            const auto& jv = req.params[p.name];
            if (jv.is_string())           st.define(p.name, PipelineValue::make_string(jv.get<std::string>()));
            else if (jv.is_boolean())     st.define(p.name, PipelineValue::make_bool(jv.get<bool>()));
            else if (jv.is_number_integer()) st.define(p.name, PipelineValue::make_int(jv.get<int64_t>()));
            else if (jv.is_number())      st.define(p.name, PipelineValue::make_float(jv.get<double>()));
            else                          st.define(p.name, PipelineValue::make_null());
        } else if (p.default_expr) {
            PipelineValue dv;
            if (!st.eval_expr(p.default_expr, dv)) {
                if (out_err) *out_err = st.err;
                return false;
            }
            st.define(p.name, std::move(dv));
        } else {
            st.define(p.name, PipelineValue::make_null());
        }
    }

    PipelineValue ret;
    bool did_return = false;
    if (!st.exec_stmts(mod_.main_fn.body, ret, did_return)) {
        if (out_err) *out_err = st.err;
        return false;
    }

    if (ret.kind == PipelineValue::Kind::ResponseObj || ret.kind == PipelineValue::Kind::Dict) {
        for (const auto& [k, v] : ret.dict_val) {
            if (k == "video_mp4" && v.kind == PipelineValue::Kind::Bytes)       out_resp.video_mp4 = v.bytes_val;
            else if (k == "tail_png" && v.kind == PipelineValue::Kind::Bytes)   out_resp.tail_png  = v.bytes_val;
            else if (k == "audio_wav" && v.kind == PipelineValue::Kind::Bytes)  out_resp.audio_wav = v.bytes_val;
            else if (k == "image_png" && v.kind == PipelineValue::Kind::Bytes)  out_resp.image_png = v.bytes_val;
            else if (k == "text")                                               out_resp.text      = value_to_string(v);
            else if (k == "content_type")                                       out_resp.content_type = value_to_string(v);
            else if (k == "width")                                              out_resp.width     = static_cast<int>(v.as_int());
            else if (k == "height")                                             out_resp.height    = static_cast<int>(v.as_int());
            else if (k == "frames")                                             out_resp.frames    = static_cast<int>(v.as_int());
            else if (k == "fps")                                                out_resp.fps       = static_cast<float>(v.as_double());
            else if (k == "timings")                                            out_resp.timings   = pipeline_value_to_json(v);
            else if (k == "metadata")                                           out_resp.metadata  = pipeline_value_to_json(v);
            else if (k == "state" && v.kind == PipelineValue::Kind::Dict)       out_resp.outgoing_state = v.dict_val;
            else                                                                out_resp.extra_fields[k] = v;
        }
    } else if (ret.kind == PipelineValue::Kind::String) {
        out_resp.text = ret.str_val;
    } else if (ret.kind == PipelineValue::Kind::Bytes) {
        out_resp.extra_fields["output"] = ret;
    } else if (ret.kind != PipelineValue::Kind::Null) {
        out_resp.extra_fields["output"] = ret;
    }
    return true;
}

// ============================================================================
// Generic Bundle & Executable `.oom` Discovery
// ============================================================================

bool OomPipelineRunner::is_executable_oom_file(const std::string& oom_path, PipelineEntry* out_entry) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_regular_file(oom_path, ec)) return false;
    const std::string src = read_text_file(oom_path);
    if (src.empty()) return false;
    oom::OomModule mod;
    std::vector<oom::Diagnostic> diags;
    if (!oom::parse_oom(src, mod, diags) || !mod.is_executable()) return false;
    if (out_entry) {
        out_entry->rel_path     = fs::path(oom_path).filename().string();
        out_entry->source       = src;
        out_entry->base_dir     = fs::path(oom_path).parent_path().string();
        out_entry->names        = mod.pipeline_names;
        out_entry->service_kind = mod.service_decl.present ? mod.service_decl.kind : "";
        out_entry->endpoint     = mod.service_decl.present ? mod.service_decl.endpoint : "";
        out_entry->bundle_globs = mod.bundle_decl.present ? mod.bundle_decl.match_globs : std::vector<std::string>{};
    }
    return true;
}

bool OomPipelineRunner::match_bundle_pipeline(const std::string& bundle_dir,
                                              PipelineEntry&     out_entry,
                                              std::string*       out_oom_disk_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(bundle_dir, ec)) return false;

    // 1. Highest priority: local `<bundle_dir>/model.oom` or `<bundle_dir>/main.oom`
    for (const char* fname : {"model.oom", "main.oom"}) {
        fs::path local_oom = fs::path(bundle_dir) / fname;
        if (is_executable_oom_file(local_oom.string(), &out_entry)) {
            if (out_oom_disk_path) *out_oom_disk_path = local_oom.string();
            return true;
        }
    }

    // 2. External pipelines in `$LLMOO_ARCH` (allows hot-adding pipelines without recompiling!)
    for (const auto& adir : oom::get_llmoo_arch_dirs()) {
        if (!fs::is_directory(adir, ec)) continue;
        for (const auto& it : fs::recursive_directory_iterator(adir, ec)) {
            if (!it.is_regular_file(ec) || it.path().extension() != ".oom") continue;
            PipelineEntry cand;
            if (!is_executable_oom_file(it.path().string(), &cand)) continue;
            if (bundle_matches_globs(bundle_dir, cand.bundle_globs)) {
                out_entry = std::move(cand);
                if (out_oom_disk_path) *out_oom_disk_path = it.path().string();
                return true;
            }
        }
    }

    // 3. Embedded built-in pipelines in `ArchRegistry::instance().list_pipelines()`
    for (const auto& p : ArchRegistry::instance().list_pipelines()) {
        if (bundle_matches_globs(bundle_dir, p.bundle_globs)) {
            out_entry = p;
            if (out_oom_disk_path) out_oom_disk_path->clear();
            return true;
        }
    }

    return false;
}

bool OomPipelineRunner::resolve_bundle_for_path(const std::string& model_arg,
                                                std::string&       out_bundle_dir,
                                                PipelineEntry&     out_entry,
                                                std::string*       out_oom_disk_path) {
    namespace fs = std::filesystem;
    out_bundle_dir.clear();
    if (out_oom_disk_path) out_oom_disk_path->clear();
    std::error_code ec;
    if (model_arg.empty() || !fs::exists(model_arg, ec)) return false;

    const fs::path canon = fs::weakly_canonical(model_arg, ec);
    const fs::path p = ec ? fs::path(model_arg) : canon;

    if (fs::is_directory(p, ec)) {
        if (match_bundle_pipeline(p.string(), out_entry, out_oom_disk_path)) {
            out_bundle_dir = p.string();
            return true;
        }
        return false;
    }

    if (!fs::is_regular_file(p, ec) || is_executable_oom_file(p.string())) {
        return false;
    }

    const fs::path parent = p.parent_path();
    std::vector<fs::path> cand_roots;
    if (!parent.empty()) {
        // Check grandparent bundle root FIRST so `<root>/diffusion_models/<ckpt>` resolves to `<root>`
        // rather than matching a flat fallback glob inside `diffusion_models/`!
        if (parent.has_parent_path() && parent.parent_path() != parent) {
            cand_roots.push_back(parent.parent_path());
        }
        cand_roots.push_back(parent);
    }
    for (size_t ri = 0; ri < cand_roots.size(); ++ri) {
        const fs::path& root = cand_roots[ri];
        const bool is_direct_parent = (root == parent);
        PipelineEntry cand_entry;
        std::string cand_disk;
        if (!match_bundle_pipeline(root.string(), cand_entry, &cand_disk)) continue;

        bool file_matches = false;
        std::error_code rec;
        const std::string rel_str = fs::relative(p, root, rec).generic_string();
        if (!rec && !rel_str.empty()) {
            const fs::path rp(rel_str);
            const std::string r_dir  = rp.parent_path().generic_string();
            const std::string r_file = rp.filename().string();
            for (const auto& g : cand_entry.bundle_globs) {
                size_t pos = 0;
                while (pos <= g.size()) {
                    size_t bar = g.find('|', pos);
                    if (bar == std::string::npos) bar = g.size();
                    const std::string seg = trim_ws(g.substr(pos, bar - pos));
                    if (!seg.empty()) {
                        const fs::path gp(seg);
                        const std::string g_dir  = gp.parent_path().generic_string();
                        const std::string g_file = gp.filename().string();
                        if (g_dir == r_dir && wildcard_match_segment(g_file.c_str(), r_file.c_str(), /*ci=*/true)) {
                            file_matches = true;
                            break;
                        }
                    }
                    if (bar == g.size()) break;
                    pos = bar + 1;
                }
                if (file_matches) break;
            }
        }
        if (!file_matches && is_direct_parent && !cand_disk.empty() && cand_entry.bundle_globs.empty()) {
            std::error_code eec;
            if (fs::equivalent(fs::path(cand_disk).parent_path(), root, eec)) {
                file_matches = true;
            }
        }
        if (file_matches) {
            out_bundle_dir = root.string();
            out_entry      = std::move(cand_entry);
            if (out_oom_disk_path) *out_oom_disk_path = std::move(cand_disk);
            return true;
        }
    }
    return false;
}

} // namespace llmoo
