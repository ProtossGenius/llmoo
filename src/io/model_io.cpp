#include "llmoo/io/model_io.hpp"
#include "llmoo/oom/compiler.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
#include <Accelerate/Accelerate.h>
#endif

namespace llmoo::io {

namespace {

constexpr uint32_t kLlama2CMagicV1V2 = 0x616b3432u; // "ak42" in Karpathy export.py
constexpr char     kLlmooMagic[8]    = {'L', 'L', 'M', 'O', 'O', '0', '0', '1'};
constexpr uint64_t kGgufAlign        = 32;
constexpr uint64_t kLlmooAlign       = 64;

enum class GgufValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

enum class GgmlRawType : uint32_t {
    F32    = 0,
    F16    = 1,
    Q4_0   = 2,
    Q4_1   = 3,
    Q5_0   = 6,
    Q5_1   = 7,
    Q8_0   = 8,
    Q2_K   = 10,
    Q3_K   = 11,
    Q4_K   = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    Q8_K   = 15,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16   = 30,
};

constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

bool is_extra_gguf_quant(uint32_t raw) {
    return raw == static_cast<uint32_t>(GgmlRawType::Q8_K);
}

size_t extra_gguf_quant_nbytes(uint32_t raw, size_t numel) {
    switch (static_cast<GgmlRawType>(raw)) {
        case GgmlRawType::Q5_1: return (numel / 32u)  * 24u;
        case GgmlRawType::Q2_K: return (numel / 256u) * 84u;
        case GgmlRawType::Q3_K: return (numel / 256u) * 110u;
        case GgmlRawType::Q5_K: return (numel / 256u) * 176u;
        case GgmlRawType::Q8_K: return (numel / 256u) * 292u;
        default:                return 0u;
    }
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t exp = (x >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>((x >> 16) | ((x & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

// OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant, no Inf; 0x7F/0xFF = NaN, max = +/-448.0)
float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            float v = 0.0f;
            std::memcpy(&v, &sign, 4);
            return v;
        }
        const float v = std::ldexp(static_cast<float>(mant), -9);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

// IEEE/OCP FP8 E5M2 (1 sign, 5 exp bias=15, 2 mant)
float fp8_e5m2_to_f32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t exp  = (b >> 2) & 0x1Fu;
    const uint32_t mant = b & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) {
            float v = 0.0f;
            std::memcpy(&v, &sign, 4);
            return v;
        }
        const float v = std::ldexp(static_cast<float>(mant), -16);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u)
                              ? (sign | 0x7F800000u | (mant << 21))
                              : (sign | ((exp + 112u) << 23) | (mant << 21));
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

uint16_t f32_to_fp16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - new_exp);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
    }
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(new_exp) << 10) + ((mant + 0x00001000u) >> 13)));
}

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int pad_up_int(int v, int align) {
    return ((v + align - 1) / align) * align;
}

uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return ((x + a - 1) / a) * a;
}

int64_t dims_numel(const std::vector<int64_t>& dims) {
    if (dims.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : dims) {
        if (d <= 0) return 0;
        n *= d;
    }
    return n;
}

DType ggml_type_to_dtype(uint32_t raw) {
    switch (static_cast<GgmlRawType>(raw)) {
        case GgmlRawType::F32:    return DType::F32;
        case GgmlRawType::F16:    return DType::F16;
        case GgmlRawType::BF16:   return DType::BF16;
        case GgmlRawType::Q4_0:   return DType::Q4_0;
        case GgmlRawType::Q4_1:   return DType::Q4_1;
        case GgmlRawType::Q5_0:   return DType::Q5_0;
        case GgmlRawType::Q5_1:   return DType::Q5_1;
        case GgmlRawType::Q8_0:   return DType::Q8_0;
        case GgmlRawType::Q2_K:   return DType::Q2_K;
        case GgmlRawType::Q3_K:   return DType::Q3_K;
        case GgmlRawType::Q4_K:   return DType::Q4_K;
        case GgmlRawType::Q5_K:   return DType::Q5_K;
        case GgmlRawType::Q6_K:   return DType::Q6_K;
        case GgmlRawType::IQ4_NL: return DType::IQ4_NL;
        case GgmlRawType::IQ4_XS: return DType::IQ4_XS;
        default:                  return DType::UNKNOWN;
    }
}

DType parse_dtype_str(const std::string& s) {
    if (s == "F32" || s == "float32")   return DType::F32;
    if (s == "F16" || s == "float16")   return DType::F16;
    if (s == "BF16" || s == "bfloat16") return DType::BF16;
    if (s == "I32" || s == "int32")     return DType::I32;
    if (s == "U32" || s == "uint32")    return DType::I32;
    if (s == "I64" || s == "int64")     return DType::I64;
    if (s == "Q8_0")                    return DType::Q8_0;
    if (s == "Q4_0")                    return DType::Q4_0;
    if (s == "Q4_1")                    return DType::Q4_1;
    if (s == "Q5_0")                    return DType::Q5_0;
    if (s == "Q5_1")                    return DType::Q5_1;
    if (s == "Q2_K")                    return DType::Q2_K;
    if (s == "Q3_K")                    return DType::Q3_K;
    if (s == "Q4_K")                    return DType::Q4_K;
    if (s == "Q5_K")                    return DType::Q5_K;
    if (s == "Q6_K")                    return DType::Q6_K;
    if (s == "IQ4_NL")                  return DType::IQ4_NL;
    if (s == "IQ4_XS")                  return DType::IQ4_XS;
    return DType::UNKNOWN;
}

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) {
            float v = 0.0f;
            std::memcpy(&v, &sign, sizeof(float));
            return v;
        }
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    uint32_t bits = (exp == 31)
                        ? (sign | 0x7F800000u | (mant << 13))
                        : (sign | ((exp + 112u) << 23) | (mant << 13));
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

uint16_t read_u16_le(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

int32_t read_i32_le(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Unified random-access binary reader over in-memory buffer, FILE*, or streaming pread callback
// (with adaptive 16 KiB -> 64 KiB read-ahead cache so header-only inspection reads minimal bytes)
struct DataReader {
    static constexpr size_t kMinReadAhead = 16 * 1024;
    static constexpr size_t kMaxReadAhead = 64 * 1024;

    const uint8_t*       mem            = nullptr;
    size_t               len            = 0;
    size_t               pos            = 0;
    FILE*                fp             = nullptr;
    PreadFn              pread_fn;
    std::vector<uint8_t> cache;
    size_t               cache_off      = 0;
    size_t               cache_len      = 0;
    size_t               next_chunk     = kMinReadAhead;

    static DataReader from_memory(const uint8_t* data, size_t size) {
        DataReader r;
        r.mem = data;
        r.len = size;
        return r;
    }

    static DataReader from_file(FILE* file, size_t file_size) {
        DataReader r;
        r.fp  = file;
        r.len = file_size;
        return r;
    }

    static DataReader from_pread(const PreadFn& pread, size_t total_size) {
        DataReader r;
        r.pread_fn = pread;
        r.len      = total_size;
        return r;
    }

    size_t size() const noexcept { return len; }

    size_t tell() const noexcept { return pos; }

    bool seek(size_t new_pos) {
        if (new_pos > len) return false;
        if (fp) {
#if defined(_WIN32)
            if (_fseeki64(fp, static_cast<long long>(new_pos), SEEK_SET) != 0) return false;
#else
            if (fseeko(fp, static_cast<off_t>(new_pos), SEEK_SET) != 0) return false;
#endif
        }
        pos = new_pos;
        return true;
    }

    bool skip(size_t n) {
        if (n == 0) return true;
        if (n > len - pos) return false;
        // For short skips on FILE*, drain through stdio's userspace buffer instead of calling fseeko()
        // (avoids 300k+ buffer-flushing syscalls when skipping GGUF tokenizer string arrays).
        if (fp && n <= 4096) {
            uint8_t scratch[4096];
            if (std::fread(scratch, 1, n, fp) != n) return false;
            pos += n;
            return true;
        }
        return seek(pos + n);
    }

    bool read_exact(void* dst, size_t n) {
        if (n == 0) return true;
        if (n > len - pos) return false;
        if (pread_fn) {
            uint8_t* out = static_cast<uint8_t*>(dst);
            size_t   rem = n;
            while (rem > 0) {
                if (cache_len > 0 && pos >= cache_off && pos < cache_off + cache_len) {
                    const size_t in_cache = pos - cache_off;
                    const size_t take     = std::min(rem, cache_len - in_cache);
                    std::memcpy(out, cache.data() + in_cache, take);
                    out += take;
                    pos += take;
                    rem -= take;
                    continue;
                }
                // Direct pass-through for large uncached reads (e.g. multi-MB tensor payloads)
                if (rem >= kMaxReadAhead) {
                    if (!pread_fn(pos, out, rem)) return false;
                    pos += rem;
                    rem = 0;
                    break;
                }
                const bool sequential = (cache_len > 0 && pos == cache_off + cache_len);
                const size_t window   = sequential ? std::min(next_chunk, kMaxReadAhead) : kMinReadAhead;
                const size_t to_read  = std::min(window, len - pos);
                if (cache.size() < to_read) cache.resize(to_read);
                if (!pread_fn(pos, cache.data(), to_read)) return false;
                cache_off  = pos;
                cache_len  = to_read;
                next_chunk = sequential ? std::min(window * 2, kMaxReadAhead) : std::min(kMinReadAhead * 2, kMaxReadAhead);
            }
            return true;
        }
        if (fp) {
            if (std::fread(dst, 1, n, fp) != n) return false;
        } else {
            std::memcpy(dst, mem + pos, n);
        }
        pos += n;
        return true;
    }

    template <typename T>
    bool read_pod(T& out) {
        return read_exact(&out, sizeof(T));
    }
};

struct ByteWriter {
    std::vector<uint8_t>& buf;

    void write_bytes(const void* p, size_t n) {
        if (n == 0) return;
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }

    template <typename T>
    void write_pod(const T& v) {
        write_bytes(&v, sizeof(T));
    }

    void write_zeros(size_t n) {
        if (n > 0) buf.insert(buf.end(), n, 0);
    }

    void pad_to(size_t align) {
        if (align <= 1) return;
        const size_t rem = buf.size() % align;
        if (rem != 0) write_zeros(align - rem);
    }
};

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        set_err(err, "Failed to open file: " + path);
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz < 0) {
        set_err(err, "Failed to query size of file: " + path);
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!out.empty() && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        set_err(err, "Failed to read file: " + path);
        return false;
    }
    return true;
}

bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& bytes, std::string* err) {
    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path() && !p.parent_path().empty()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        set_err(err, "Failed to open output file for writing: " + path);
        return false;
    }
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    if (!ofs.good()) {
        set_err(err, "Failed while writing output file: " + path);
        return false;
    }
    return true;
}

// ============================================================================
// Llama2.c format validation helper
// ============================================================================
bool is_valid_llama2c_v0_header(const uint8_t* hdr28, size_t total_size) {
    if (!hdr28 || total_size < 28) return false;
    const int32_t dim        = read_i32_le(hdr28 + 0);
    const int32_t hidden_dim = read_i32_le(hdr28 + 4);
    const int32_t n_layers   = read_i32_le(hdr28 + 8);
    const int32_t n_heads    = read_i32_le(hdr28 + 12);
    const int32_t n_kv_heads = read_i32_le(hdr28 + 16);
    const int32_t raw_vocab  = read_i32_le(hdr28 + 20);
    const int32_t seq_len    = read_i32_le(hdr28 + 24);

    if (dim <= 0 || dim > 65536) return false;
    if (hidden_dim <= 0 || hidden_dim > 262144) return false;
    if (n_layers <= 0 || n_layers > 256) return false;
    if (n_heads <= 0 || n_heads > 256) return false;
    if (n_kv_heads <= 0 || n_kv_heads > n_heads) return false;
    if ((dim % n_heads) != 0 || (n_heads % n_kv_heads) != 0) return false;
    if (raw_vocab == 0 || raw_vocab == std::numeric_limits<int32_t>::min()) return false;
    const int64_t vocab_size = std::abs(static_cast<int64_t>(raw_vocab));
    if (vocab_size <= 0 || vocab_size > 1000000) return false;
    if (seq_len <= 0 || seq_len > 1048576) return false;

    const bool    shared    = raw_vocab > 0;
    const int64_t head_size = dim / n_heads;
    const int64_t kv_dim    = (static_cast<int64_t>(dim) * n_kv_heads) / n_heads;
    const int64_t d         = dim;
    const int64_t hd        = hidden_dim;
    const int64_t nl        = n_layers;

    const uint64_t base_floats =
        static_cast<uint64_t>(vocab_size * d) +
        static_cast<uint64_t>(nl * d) +
        static_cast<uint64_t>(nl * d * d) +
        static_cast<uint64_t>(nl * d * kv_dim) +
        static_cast<uint64_t>(nl * d * kv_dim) +
        static_cast<uint64_t>(nl * d * d) +
        static_cast<uint64_t>(nl * d) +
        static_cast<uint64_t>(nl * d * hd) +
        static_cast<uint64_t>(nl * hd * d) +
        static_cast<uint64_t>(nl * d * hd) +
        static_cast<uint64_t>(d) +
        (shared ? 0ULL : static_cast<uint64_t>(vocab_size * d));

    const uint64_t freq_floats = static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(head_size);
    const uint64_t bytes_no_freq   = 28ULL + base_floats * 4ULL;
    const uint64_t bytes_with_freq = 28ULL + (base_floats + freq_floats) * 4ULL;

    return total_size == bytes_no_freq || total_size == bytes_with_freq;
}

ModelFileFormat detect_from_extension(const std::string& path) {
    if (path.empty()) return ModelFileFormat::Auto;
    std::string ext = to_lower(std::filesystem::path(path).extension().string());
    if (ext == ".gguf")        return ModelFileFormat::GGUF;
    if (ext == ".safetensors") return ModelFileFormat::Safetensors;
    if (ext == ".bin")         return ModelFileFormat::Llama2C;
    if (ext == ".llmoo")       return ModelFileFormat::LlmooNative;
    return ModelFileFormat::Auto;
}

// ============================================================================
// Vocab JSON serialization helpers (for LlmooNative & Safetensors __metadata__)
// ============================================================================
nlohmann::json vocab_to_json(const VocabData& v) {
    nlohmann::json j = nlohmann::json::object();
    j["bos_id"] = v.bos_id;
    j["eos_id"] = v.eos_id;
    if (v.has_add_bos)          j["add_bos"]          = v.add_bos;
    if (v.has_add_space_prefix) j["add_space_prefix"] = v.add_space_prefix;
    if (!v.tokens.empty())      j["tokens"]           = v.tokens;
    if (!v.merges.empty())      j["merges"]           = v.merges;
    if (!v.scores.empty())      j["scores"]           = v.scores;
    if (!v.token_types.empty()) j["token_types"]      = v.token_types;
    return j;
}

void vocab_from_json(const nlohmann::json& j, VocabData& out) {
    out = VocabData{};
    if (!j.is_object()) return;
    out.bos_id = j.value("bos_id", -1);
    out.eos_id = j.value("eos_id", -1);
    if (j.contains("add_bos") && j["add_bos"].is_boolean()) {
        out.has_add_bos = true;
        out.add_bos     = j["add_bos"].get<bool>();
    }
    if (j.contains("add_space_prefix") && j["add_space_prefix"].is_boolean()) {
        out.has_add_space_prefix = true;
        out.add_space_prefix     = j["add_space_prefix"].get<bool>();
    }
    if (j.contains("tokens") && j["tokens"].is_array()) {
        out.tokens = j["tokens"].get<std::vector<std::string>>();
    }
    if (j.contains("merges") && j["merges"].is_array()) {
        out.merges = j["merges"].get<std::vector<std::string>>();
    }
    if (j.contains("scores") && j["scores"].is_array()) {
        out.scores = j["scores"].get<std::vector<float>>();
    }
    if (j.contains("token_types") && j["token_types"].is_array()) {
        out.token_types = j["token_types"].get<std::vector<int32_t>>();
    }
}

void populate_weight_shapes(ParsedModel& m) {
    m.weight_shapes.clear();
    m.weight_shapes.reserve(m.tensors.size());
    for (const auto& t : m.tensors) {
        size_t total_b = t.bytes.size();
        if (t.mlx_affine.enabled) {
            total_b += t.mlx_affine.scales.size() + t.mlx_affine.biases.size();
        }
        if (t.fp8_quant.enabled) {
            total_b += t.fp8_quant.scale_f16.size() * sizeof(uint16_t);
        }
        m.weight_shapes[t.name] = TensorShape{t.dims, t.dtype, total_b};
    }
}

// ============================================================================
// Format 1: GGUF (v2 / v3) Reader & Writer
// ============================================================================
bool read_gguf_string(DataReader& r, std::string& out) {
    uint64_t len = 0;
    if (!r.read_pod(len)) return false;
    if (len > r.size() - r.tell()) return false;
    out.resize(static_cast<size_t>(len));
    return len == 0 || r.read_exact(out.data(), static_cast<size_t>(len));
}

bool skip_gguf_value(DataReader& r, GgufValueType vtype);

bool skip_gguf_array_elements(DataReader& r, GgufValueType etype, uint64_t count) {
    size_t fixed_sz = 0;
    switch (etype) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL:    fixed_sz = 1; break;
        case GgufValueType::UINT16:
        case GgufValueType::INT16:   fixed_sz = 2; break;
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32: fixed_sz = 4; break;
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64: fixed_sz = 8; break;
        default: break;
    }
    if (fixed_sz > 0) {
        if (count > (r.size() - r.tell()) / fixed_sz) return false;
        return r.skip(static_cast<size_t>(count * fixed_sz));
    }
    if (etype == GgufValueType::STRING) {
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t slen = 0;
            if (!r.read_pod(slen)) return false;
            if (slen > r.size() - r.tell()) return false;
            if (!r.skip(static_cast<size_t>(slen))) return false;
        }
        return true;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (!skip_gguf_value(r, etype)) return false;
    }
    return true;
}

bool skip_gguf_value(DataReader& r, GgufValueType vtype) {
    switch (vtype) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL:    return r.skip(1);
        case GgufValueType::UINT16:
        case GgufValueType::INT16:   return r.skip(2);
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32: return r.skip(4);
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64: return r.skip(8);
        case GgufValueType::STRING: {
            uint64_t len = 0;
            if (!r.read_pod(len)) return false;
            if (len > r.size() - r.tell()) return false;
            return r.skip(static_cast<size_t>(len));
        }
        case GgufValueType::ARRAY: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!r.read_pod(etype) || !r.read_pod(count)) return false;
            return skip_gguf_array_elements(r, static_cast<GgufValueType>(etype), count);
        }
    }
    return false;
}

void get_scale_min_k4_local(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

bool dequantize_extra_gguf_to_f16(uint32_t raw_type,
                                  const uint8_t* src,
                                  size_t numel,
                                  std::vector<uint8_t>& out_f16) {
    out_f16.resize(numel * 2u);
    if (numel == 0) return true;
    auto* dst = reinterpret_cast<uint16_t*>(out_f16.data());

    switch (static_cast<GgmlRawType>(raw_type)) {
        case GgmlRawType::Q5_1: {
            if ((numel % 32u) != 0u) return false;
            const size_t nb = numel / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 24u;
                const float d  = fp16_bits_to_f32(read_u16_le(bp + 0));
                const float m  = fp16_bits_to_f32(read_u16_le(bp + 2));
                const uint32_t qh = read_u32_le(bp + 4);
                const uint8_t* qs = bp + 8;
                uint16_t* y = dst + b * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t xh_0 = ((qh >> j) << 4) & 0x10u;
                    const uint32_t xh_1 = (qh >> (j + 12u)) & 0x10u;
                    const uint32_t x0   = (qs[j] & 0x0Fu) | xh_0;
                    const uint32_t x1   = (qs[j] >> 4) | xh_1;
                    y[j]      = f32_to_fp16_bits(static_cast<float>(x0) * d + m);
                    y[j + 16] = f32_to_fp16_bits(static_cast<float>(x1) * d + m);
                }
            }
            return true;
        }
        case GgmlRawType::Q2_K: {
            if ((numel % 256u) != 0u) return false;
            const size_t nb = numel / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 84u;
                const uint8_t* scales = bp;
                const uint8_t* qs     = bp + 16;
                const float d    = fp16_bits_to_f32(read_u16_le(bp + 80));
                const float dmin = fp16_bits_to_f32(read_u16_le(bp + 82));
                uint16_t* y = dst + b * 256u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + n * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = f32_to_fp16_bits(dl * static_cast<float>((q[l] >> shift) & 3u) - ml);
                        }
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = f32_to_fp16_bits(dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml);
                        }
                        shift += 2;
                    }
                }
            }
            return true;
        }
        case GgmlRawType::Q3_K: {
            if ((numel % 256u) != 0u) return false;
            const size_t nb = numel / 256u;
            constexpr uint32_t kmask1 = 0x03030303u;
            constexpr uint32_t kmask2 = 0x0f0f0f0fu;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 110u;
                const uint8_t* hm = bp;
                const uint8_t* qs = bp + 32;
                const uint8_t* sc_raw = bp + 96;
                const float d_all = fp16_bits_to_f32(read_u16_le(bp + 108));
                uint32_t aux[4] = {
                    read_u32_le(sc_raw + 0),
                    read_u32_le(sc_raw + 4),
                    read_u32_le(sc_raw + 8),
                    0u
                };
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                int8_t scales[16];
                std::memcpy(scales, aux, 16);

                uint16_t* y = dst + b * 256u;
                uint8_t m = 1u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + n * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            *y++ = f32_to_fp16_bits(dl * static_cast<float>(qv));
                        }
                        dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            *y++ = f32_to_fp16_bits(dl * static_cast<float>(qv));
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            return true;
        }
        case GgmlRawType::Q5_K: {
            if ((numel % 256u) != 0u) return false;
            const size_t nb = numel / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 176u;
                const float d    = fp16_bits_to_f32(read_u16_le(bp + 0));
                const float dmin = fp16_bits_to_f32(read_u16_le(bp + 2));
                const uint8_t* sc = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* qs = bp + 48;
                uint16_t* y = dst + b * 256u;
                uint8_t u1 = 1u, u2 = 2u;
                int is = 0;
                for (int j = 0; j < 4; ++j) {
                    const uint8_t* ql = qs + j * 32;
                    uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
                    get_scale_min_k4_local(is + 0, sc, s0, m0);
                    get_scale_min_k4_local(is + 1, sc, s1, m1);
                    const float d1 = d * static_cast<float>(s0), min1 = dmin * static_cast<float>(m0);
                    const float d2 = d * static_cast<float>(s1), min2 = dmin * static_cast<float>(m1);
                    for (int l = 0; l < 32; ++l) {
                        const int qv = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        y[j * 64 + l] = f32_to_fp16_bits(d1 * static_cast<float>(qv) - min1);
                    }
                    for (int l = 0; l < 32; ++l) {
                        const int qv = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        y[j * 64 + l + 32] = f32_to_fp16_bits(d2 * static_cast<float>(qv) - min2);
                    }
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return true;
        }
        case GgmlRawType::Q8_K: {
            if ((numel % 256u) != 0u) return false;
            const size_t nb = numel / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 292u;
                float d = 0.0f;
                std::memcpy(&d, bp, 4);
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 4);
                uint16_t* y = dst + b * 256u;
                for (int i = 0; i < 256; ++i) {
                    y[i] = f32_to_fp16_bits(d * static_cast<float>(qs[i]));
                }
            }
            return true;
        }
        default:
            return false;
    }
}

std::string normalize_ltx_tensor_name(const std::string& raw, bool& out_flatten_nd, bool& out_flatten_1d) {
    out_flatten_nd = false;
    out_flatten_1d = false;
    std::string s = raw;
    if (s.compare(0, 22, "model.diffusion_model.") == 0) {
        s.erase(0, 22);
    } else if (s.compare(0, 16, "diffusion_model.") == 0) {
        s.erase(0, 16);
    }
    if (s == "patchify_proj.weight" || s == "proj_in.weight") {
        out_flatten_nd = true;
        return "patchify_proj.weight";
    }
    if (s == "patchify_proj.bias" || s == "proj_in.bias") {
        return "patchify_proj.bias";
    }
    if (s == "audio_patchify_proj.weight" || s == "audio_proj_in.weight") {
        out_flatten_nd = true;
        return "audio_patchify_proj.weight";
    }
    if (s == "audio_patchify_proj.bias" || s == "audio_proj_in.bias") {
        return "audio_patchify_proj.bias";
    }
    if (s.compare(0, 11, "time_embed.") == 0) {
        return "adaln_single." + s.substr(11);
    }
    if (s.compare(0, 17, "audio_time_embed.") == 0) {
        return "audio_adaln_single." + s.substr(17);
    }
    if (s == "scale_shift_table" || s == "audio_scale_shift_table") {
        out_flatten_1d = true;
        return s;
    }
    if (s.compare(0, 19, "transformer_blocks.") == 0) {
        size_t dot = s.find('.', 19);
        if (dot != std::string::npos) {
            const std::string pfx  = s.substr(0, dot + 1);
            const std::string rest = s.substr(dot + 1);
            if (rest == "scale_shift_table" || rest == "audio_scale_shift_table" ||
                rest == "cross_attn_scale_shift_table" ||
                rest.find("scale_shift_table") != std::string::npos) {
                out_flatten_1d = true;
                return pfx + rest;
            }
            if (rest == "attn1.norm_q.weight")               return pfx + "attn1.q_norm.weight";
            if (rest == "attn1.norm_k.weight")               return pfx + "attn1.k_norm.weight";
            if (rest == "attn2.norm_q.weight")               return pfx + "attn2.q_norm.weight";
            if (rest == "attn2.norm_k.weight")               return pfx + "attn2.k_norm.weight";
            if (rest == "audio_attn1.norm_q.weight")         return pfx + "audio_attn1.q_norm.weight";
            if (rest == "audio_attn1.norm_k.weight")         return pfx + "audio_attn1.k_norm.weight";
            if (rest == "audio_attn2.norm_q.weight")         return pfx + "audio_attn2.q_norm.weight";
            if (rest == "audio_attn2.norm_k.weight")         return pfx + "audio_attn2.k_norm.weight";
            if (rest == "audio_to_video_attn.norm_q.weight") return pfx + "audio_to_video_attn.q_norm.weight";
            if (rest == "audio_to_video_attn.norm_k.weight") return pfx + "audio_to_video_attn.k_norm.weight";
            if (rest == "video_to_audio_attn.norm_q.weight") return pfx + "video_to_audio_attn.q_norm.weight";
            if (rest == "video_to_audio_attn.norm_k.weight") return pfx + "video_to_audio_attn.k_norm.weight";
            return s;
        }
    }
    return s;
}

void infer_ltx_video_config(const TensorShapeMap& weight_shapes, ModelConfig& cfg) {
    bool has_audio_stream = false;
    for (const auto& [k, _] : weight_shapes) {
        if (k.find("audio_attn1.to_q.weight") != std::string::npos ||
            k.find("audio_to_video_attn") != std::string::npos ||
            k.find("video_to_audio_attn") != std::string::npos ||
            k.find("audio_patchify_proj.weight") != std::string::npos) {
            has_audio_stream = true;
            break;
        }
    }
    const bool was_ltx2 = (cfg.arch == "ltx2_5" || cfg.arch == "ltx_2_5" ||
                           cfg.arch == "ltx2"   || cfg.arch == "ltx_2"   ||
                           cfg.arch == "ltx-2.5" || cfg.arch == "ltx-2");
    const bool is_ltx2_5 = has_audio_stream || was_ltx2;
    cfg.arch = is_ltx2_5 ? "ltx2_5" : "ltx_video";
    cfg.set("arch", cfg.arch);

    int n_embd          = cfg.get_int("n_embd", 0);
    int patch_in        = cfg.get_int("patch_in_dim", 0);
    int patch_out       = cfg.get_int("patch_out_dim", 0);
    int time_dim        = cfg.get_int("time_dim", 0);
    int text_dim        = cfg.get_int("text_dim", 0);
    int n_ff            = cfg.get_int("n_ff", 0);
    int n_layer         = cfg.get_int("n_layer", 0);
    int audio_embd      = cfg.get_int("audio_embd", 0);
    int audio_n_ff      = cfg.get_int("audio_n_ff", 0);
    int audio_patch_in  = cfg.get_int("audio_patch_in_dim", 0);
    int audio_patch_out = cfg.get_int("audio_patch_out_dim", 0);

    if (auto it = weight_shapes.find("patchify_proj.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2) {
        if (patch_in <= 0) patch_in = static_cast<int>(it->second.dims[0]);
        if (n_embd <= 0)   n_embd   = static_cast<int>(it->second.dims[1]);
    }
    if (auto it = weight_shapes.find("adaln_single.emb.timestep_embedder.linear_1.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && time_dim <= 0) {
        time_dim = static_cast<int>(it->second.dims[0]);
    }
    if (auto it = weight_shapes.find("caption_projection.linear_1.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && text_dim <= 0) {
        text_dim = static_cast<int>(it->second.dims[0]);
    } else if (auto it2 = weight_shapes.find("transformer_blocks.0.attn2.to_k.weight");
               it2 != weight_shapes.end() && it2->second.dims.size() == 2 && text_dim <= 0) {
        text_dim = static_cast<int>(it2->second.dims[0]);
    }
    if (auto it = weight_shapes.find("transformer_blocks.0.ff.net.0.proj.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && n_ff <= 0) {
        n_ff = static_cast<int>(it->second.dims[1]);
        if (n_embd <= 0) n_embd = static_cast<int>(it->second.dims[0]);
    }
    if (auto it = weight_shapes.find("transformer_blocks.0.attn1.to_q.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && n_embd <= 0) {
        n_embd = static_cast<int>(it->second.dims[0]);
    }
    if (auto it = weight_shapes.find("proj_out.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && patch_out <= 0) {
        patch_out = static_cast<int>(it->second.dims[1]);
    }

    // Audio stream shape inference for LTX-2 / LTX-2.5
    if (auto it = weight_shapes.find("audio_patchify_proj.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2) {
        if (audio_patch_in <= 0) audio_patch_in = static_cast<int>(it->second.dims[0]);
        if (audio_embd <= 0)     audio_embd     = static_cast<int>(it->second.dims[1]);
    }
    if (auto it = weight_shapes.find("transformer_blocks.0.audio_attn1.to_q.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && audio_embd <= 0) {
        audio_embd = static_cast<int>(it->second.dims[0]);
    }
    if (auto it = weight_shapes.find("transformer_blocks.0.audio_to_video_attn.to_k.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && audio_embd <= 0) {
        audio_embd = static_cast<int>(it->second.dims[0]);
    }
    for (const char* ak : {"transformer_blocks.0.audio_ff.net.0.proj.weight",
                           "transformer_blocks.0.audio_ffn.0.weight",
                           "transformer_blocks.0.audio_ff.0.weight"}) {
        if (auto it = weight_shapes.find(ak); it != weight_shapes.end() && it->second.dims.size() == 2 && audio_n_ff <= 0) {
            audio_n_ff = static_cast<int>(it->second.dims[1]);
            if (audio_embd <= 0) audio_embd = static_cast<int>(it->second.dims[0]);
            break;
        }
    }
    if (audio_embd > 0 && audio_n_ff <= 0) {
        audio_n_ff = 4 * audio_embd;
    }
    if (auto it = weight_shapes.find("audio_proj_out.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && audio_patch_out <= 0) {
        audio_patch_out = static_cast<int>(it->second.dims[1]);
    }

    if (n_layer <= 0) {
        int max_l = -1;
        for (const auto& [k, _] : weight_shapes) {
            if (k.compare(0, 19, "transformer_blocks.") == 0) {
                size_t dot = k.find('.', 19);
                if (dot != std::string::npos) {
                    max_l = std::max(max_l, std::atoi(k.substr(19, dot - 19).c_str()));
                }
            }
        }
        if (max_l >= 0) n_layer = max_l + 1;
    }
    int head_dim = cfg.get_int("head_dim", 0);
    if (head_dim <= 0 && n_embd > 0) {
        // LTX-2.5 4096-dim uses 32 heads x 128 head_dim; LTX-Video-2B 2048-dim uses 32 heads x 64 head_dim
        if (is_ltx2_5 && n_embd >= 4096 && (n_embd % 128) == 0) {
            head_dim = 128;
        } else {
            for (int cand : {64, 128, 32, 16, 8}) {
                if (n_embd >= cand && (n_embd % cand) == 0) { head_dim = cand; break; }
            }
        }
        if (head_dim <= 0) head_dim = n_embd;
    }
    const int n_head = (n_embd > 0 && head_dim > 0) ? std::max(1, n_embd / head_dim) : 32;
    if (n_embd > 0)          cfg.set("n_embd", n_embd);
    if (n_layer > 0)         cfg.set("n_layer", n_layer);
    if (head_dim > 0)        cfg.set("head_dim", head_dim);
    if (n_head > 0)          cfg.set("n_head", n_head);
    if (n_ff > 0)            cfg.set("n_ff", n_ff);
    if (patch_in > 0)        cfg.set("patch_in_dim", patch_in);
    if (patch_out > 0)       cfg.set("patch_out_dim", patch_out);
    if (time_dim > 0)        cfg.set("time_dim", time_dim);
    if (text_dim > 0)        cfg.set("text_dim", text_dim);
    if (has_audio_stream)    cfg.set("has_audio_stream", true);
    if (audio_embd > 0) {
        cfg.set("audio_embd", audio_embd);
        int a_hd = cfg.get_int("audio_head_dim", 0);
        if (a_hd <= 0) {
            for (int cand : {64, 128, 32, 16, 8}) {
                if (audio_embd >= cand && (audio_embd % cand) == 0) { a_hd = cand; break; }
            }
            if (a_hd <= 0) a_hd = audio_embd;
        }
        cfg.set("audio_head_dim", a_hd);
        cfg.set("audio_n_head", std::max(1, audio_embd / a_hd));
    }
    if (audio_n_ff > 0)      cfg.set("audio_n_ff", audio_n_ff);
    if (audio_patch_in > 0)  cfg.set("audio_patch_in_dim", audio_patch_in);
    if (audio_patch_out > 0) cfg.set("audio_patch_out_dim", audio_patch_out);
    if (!cfg.has("rope_base")) cfg.set("rope_base", 10000.0);
}

void infer_minimax_h3_config(const TensorShapeMap& weight_shapes, ModelConfig& cfg) {
    cfg.arch = "minimax_h3";
    cfg.set("arch", "minimax_h3");
    int n_embd    = cfg.get_int("n_embd", 0);
    int patch_in  = cfg.get_int("patch_in_dim", 0);
    int patch_out = cfg.get_int("patch_out_dim", 0);
    int time_dim  = cfg.get_int("time_dim", 0);
    int text_dim  = cfg.get_int("text_dim", 0);
    int n_ff      = cfg.get_int("n_ff", 0);
    int n_layer   = cfg.get_int("n_layer", 0);

    for (const char* pk : {"video_patch_proj.weight", "patch_embed.weight", "patch_embedding.weight", "patchify_proj.weight"}) {
        if (auto it = weight_shapes.find(pk); it != weight_shapes.end() && it->second.dims.size() == 2) {
            if (patch_in <= 0) patch_in = static_cast<int>(it->second.dims[0]);
            if (n_embd <= 0)   n_embd   = static_cast<int>(it->second.dims[1]);
            break;
        }
    }
    for (const char* tk : {"time_embedder.proj_in.weight", "time_embed.0.weight", "time_embedding.0.weight",
                           "adaln_single.emb.timestep_embedder.linear_1.weight"}) {
        if (auto it = weight_shapes.find(tk); it != weight_shapes.end() && it->second.dims.size() == 2 && time_dim <= 0) {
            time_dim = static_cast<int>(it->second.dims[0]);
            break;
        }
    }
    for (const char* ck : {"condition_proj.weight", "text_proj.0.weight", "context_embedder.weight", "context_proj.weight", "text_embedding.0.weight",
                           "caption_projection.linear_1.weight", "blocks.0.cross_attn.k.weight",
                           "blocks.0.attn2.to_k.weight"}) {
        if (auto it = weight_shapes.find(ck); it != weight_shapes.end() && it->second.dims.size() == 2 && text_dim <= 0) {
            text_dim = static_cast<int>(it->second.dims[0]);
            break;
        }
    }
    if (auto it = weight_shapes.find("blocks.0.mlp.fc1.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2 && n_ff <= 0) {
        // Real MiniMax-H3 fused SwiGLU fc1 has shape [n_embd, 2 * n_ff]
        n_ff = static_cast<int>(it->second.dims[1]) / 2;
        if (n_embd <= 0) n_embd = static_cast<int>(it->second.dims[0]);
    }
    for (const char* fk : {"blocks.0.ffn_gate.weight", "blocks.0.mlp.gate_proj.weight",
                           "blocks.0.ffn.gate_proj.weight", "blocks.0.ffn.w1.weight",
                           "blocks.0.ffn.0.weight", "transformer_blocks.0.ff.net.0.proj.weight"}) {
        if (auto it = weight_shapes.find(fk); it != weight_shapes.end() && it->second.dims.size() == 2 && n_ff <= 0) {
            n_ff = static_cast<int>(it->second.dims[1]);
            if (n_embd <= 0) n_embd = static_cast<int>(it->second.dims[0]);
            break;
        }
    }
    for (const char* ok : {"final_layer.video_out.weight", "proj_out.weight", "head.head.weight", "final_layer.linear.weight"}) {
        if (auto it = weight_shapes.find(ok); it != weight_shapes.end() && it->second.dims.size() == 2 && patch_out <= 0) {
            patch_out = static_cast<int>(it->second.dims[1]);
            break;
        }
    }
    if (n_layer <= 0) {
        int max_l = -1;
        for (const auto& [k, _] : weight_shapes) {
            for (const char* lp : {"blocks.", "transformer_blocks.", "omni_blocks."}) {
                const size_t lplen = std::strlen(lp);
                if (k.compare(0, lplen, lp) == 0) {
                    size_t dot = k.find('.', lplen);
                    if (dot != std::string::npos) {
                        max_l = std::max(max_l, std::atoi(k.substr(lplen, dot - lplen).c_str()));
                    }
                }
            }
        }
        if (max_l >= 0) n_layer = max_l + 1;
    }
    int head_dim = cfg.get_int("head_dim", 0);
    int inner_attn_dim = n_embd;
    if (auto it = weight_shapes.find("blocks.0.attn.q_norm.weight");
        it != weight_shapes.end() && it->second.dims.size() == 1 && head_dim <= 0) {
        head_dim = static_cast<int>(it->second.dims[0]);
    }
    if (auto it = weight_shapes.find("blocks.0.attn.qkv_proj.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2) {
        inner_attn_dim = static_cast<int>(it->second.dims[1]) / 3;
    }
    if (head_dim <= 0 && n_embd > 0) {
        for (int cand : {128, 64, 32, 16, 8}) {
            if (inner_attn_dim >= cand && (inner_attn_dim % cand) == 0) { head_dim = cand; break; }
        }
        if (head_dim <= 0) head_dim = n_embd;
    }
    const int n_head = (inner_attn_dim > 0 && head_dim > 0) ? std::max(1, inner_attn_dim / head_dim) : 56;
    if (n_embd > 0)    cfg.set("n_embd", n_embd);
    if (n_layer > 0)   cfg.set("n_layer", n_layer);
    if (head_dim > 0)  cfg.set("head_dim", head_dim);
    if (n_head > 0)    cfg.set("n_head", n_head);
    if (n_ff > 0)      cfg.set("n_ff", n_ff);
    if (patch_in > 0)  cfg.set("patch_in_dim", patch_in);
    if (patch_out > 0) cfg.set("patch_out_dim", patch_out);
    if (time_dim > 0)  cfg.set("time_dim", time_dim);
    if (text_dim > 0)  cfg.set("text_dim", text_dim);
    else if (n_embd > 0) cfg.set("text_dim", n_embd);
    if (auto it = weight_shapes.find("audio_patch_proj.weight");
        it != weight_shapes.end() && it->second.dims.size() == 2) {
        cfg.set("audio_patch_dim", static_cast<int>(it->second.dims[0]));
        cfg.set("has_audio_stream", true);
    } else if (weight_shapes.count("audio_patch_embed.weight") > 0 ||
               weight_shapes.count("audio_proj_out.weight") > 0 ||
               weight_shapes.count("final_layer.audio_out.weight") > 0) {
        cfg.set("has_audio_stream", true);
    }
    if (!cfg.has("rope_base")) cfg.set("rope_base", 10000.0);
}

bool load_gguf_reader(DataReader&                 r,
                      int                         max_ctx,
                      ParsedModel&                out,
                      std::string*                err,
                      bool                        metadata_only = false,
                      const TensorStreamCallback* stream_cb     = nullptr,
                      bool                        include_vocab = false) {
    out = ParsedModel{};
    out.format = ModelFileFormat::GGUF;

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_exact(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        set_err(err, "Invalid GGUF magic");
        return false;
    }
    if (!r.read_pod(version) || !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
        set_err(err, "Truncated GGUF header");
        return false;
    }
    if (version != 2 && version != 3) {
        set_err(err, "Unsupported GGUF version: " + std::to_string(version));
        return false;
    }

    uint64_t alignment = kGgufAlign;
    size_t   vocab_token_count = 0;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t raw_type = 0;
        if (!read_gguf_string(r, key) || !r.read_pod(raw_type)) {
            set_err(err, "Truncated GGUF KV entry");
            return false;
        }
        const auto vtype = static_cast<GgufValueType>(raw_type);
        switch (vtype) {
            case GgufValueType::UINT8:   { uint8_t  v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); break; }
            case GgufValueType::INT8:    { int8_t   v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); break; }
            case GgufValueType::UINT16:  { uint16_t v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); break; }
            case GgufValueType::INT16:   { int16_t  v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); break; }
            case GgufValueType::UINT32:  { uint32_t v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); if (key == "general.alignment" && v > 0) alignment = v; break; }
            case GgufValueType::INT32:   { int32_t  v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); if (key == "general.alignment" && v > 0) alignment = static_cast<uint64_t>(v); break; }
            case GgufValueType::UINT64:  { uint64_t v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<int64_t>(v)); if (key == "general.alignment" && v > 0) alignment = v; break; }
            case GgufValueType::INT64:   { int64_t  v; if (!r.read_pod(v)) return false; out.cfg.set(key, v); if (key == "general.alignment" && v > 0) alignment = static_cast<uint64_t>(v); break; }
            case GgufValueType::BOOL:    { uint8_t  v; if (!r.read_pod(v)) return false; out.cfg.set(key, v != 0); break; }
            case GgufValueType::FLOAT32: { float    v; if (!r.read_pod(v)) return false; out.cfg.set(key, static_cast<double>(v)); break; }
            case GgufValueType::FLOAT64: { double   v; if (!r.read_pod(v)) return false; out.cfg.set(key, v); break; }
            case GgufValueType::STRING:  { std::string v; if (!read_gguf_string(r, v)) return false; out.cfg.set(key, v); break; }
            case GgufValueType::ARRAY: {
                uint32_t etype_raw = 0;
                uint64_t count     = 0;
                if (!r.read_pod(etype_raw) || !r.read_pod(count)) {
                    set_err(err, "Truncated GGUF array metadata for key: " + key);
                    return false;
                }
                const auto etype = static_cast<GgufValueType>(etype_raw);
                if (metadata_only && !include_vocab) {
                    if (key == "tokenizer.ggml.tokens") {
                        vocab_token_count = static_cast<size_t>(count);
                    }
                    if (!skip_gguf_array_elements(r, etype, count)) return false;
                } else if (key == "tokenizer.ggml.tokens" && etype == GgufValueType::STRING) {
                    out.vocab.tokens.resize(static_cast<size_t>(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!read_gguf_string(r, out.vocab.tokens[static_cast<size_t>(j)])) return false;
                    }
                } else if (key == "tokenizer.ggml.merges" && etype == GgufValueType::STRING) {
                    out.vocab.merges.resize(static_cast<size_t>(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!read_gguf_string(r, out.vocab.merges[static_cast<size_t>(j)])) return false;
                    }
                } else if (key == "tokenizer.ggml.scores" && etype == GgufValueType::FLOAT32) {
                    out.vocab.scores.resize(static_cast<size_t>(count));
                    if (count > 0 && !r.read_exact(out.vocab.scores.data(), static_cast<size_t>(count) * sizeof(float))) return false;
                } else if (key == "tokenizer.ggml.token_type" && etype == GgufValueType::INT32) {
                    out.vocab.token_types.resize(static_cast<size_t>(count));
                    if (count > 0 && !r.read_exact(out.vocab.token_types.data(), static_cast<size_t>(count) * sizeof(int32_t))) return false;
                } else {
                    if (!skip_gguf_array_elements(r, etype, count)) return false;
                }
                break;
            }
            default:
                set_err(err, "Unknown GGUF metadata type: " + std::to_string(raw_type));
                return false;
        }
    }

    const int ctx_padded = (max_ctx > 0) ? pad_up_int(std::max(32, max_ctx), 32) : 0;
    normalize_gguf_config(out.cfg, ctx_padded);
    if (!out.vocab.tokens.empty() && out.cfg.get_int("n_vocab", 0) <= 0) {
        out.cfg.set("n_vocab", static_cast<int>(out.vocab.tokens.size()));
    } else if (vocab_token_count > 0 && out.cfg.get_int("n_vocab", 0) <= 0) {
        out.cfg.set("n_vocab", static_cast<int>(vocab_token_count));
    }
    out.vocab.bos_id = out.cfg.get_int("bos_id", -1);
    out.vocab.eos_id = out.cfg.get_int("eos_id", -1);
    if (out.cfg.has("tokenizer.ggml.add_bos_token")) {
        out.vocab.has_add_bos = true;
        bool bval = false;
        int  ival = 0;
        if (out.cfg.try_get<bool>("tokenizer.ggml.add_bos_token", bval)) {
            out.vocab.add_bos = bval;
        } else if (out.cfg.try_get<int>("tokenizer.ggml.add_bos_token", ival)) {
            out.vocab.add_bos = (ival != 0);
        }
    }
    if (out.cfg.has("tokenizer.ggml.add_space_prefix")) {
        out.vocab.has_add_space_prefix = true;
        bool bval = true;
        int  ival = 1;
        if (out.cfg.try_get<bool>("tokenizer.ggml.add_space_prefix", bval)) {
            out.vocab.add_space_prefix = bval;
        } else if (out.cfg.try_get<int>("tokenizer.ggml.add_space_prefix", ival)) {
            out.vocab.add_space_prefix = (ival != 0);
        }
    }
    if (!out.vocab.tokens.empty()) {
        static const std::unordered_set<std::string> kEotTokens = {
            "<end_of_turn>",
            "<|im_end|>",
            "<|eot_id|>",
            "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
            "<|end|>",
        };
        std::vector<int> eos_ids = out.cfg.get_int_vec("eos_ids");
        if (out.vocab.eos_id >= 0 &&
            std::find(eos_ids.begin(), eos_ids.end(), out.vocab.eos_id) == eos_ids.end()) {
            eos_ids.push_back(out.vocab.eos_id);
        }
        bool added_eot = false;
        for (size_t tid = 0; tid < out.vocab.tokens.size(); ++tid) {
            if (kEotTokens.count(out.vocab.tokens[tid]) > 0) {
                const int id_int = static_cast<int>(tid);
                if (std::find(eos_ids.begin(), eos_ids.end(), id_int) == eos_ids.end()) {
                    eos_ids.push_back(id_int);
                    added_eot = true;
                }
            }
        }
        if (added_eot || (!eos_ids.empty() && !out.cfg.has("eos_ids"))) {
            out.cfg.set("eos_ids", eos_ids);
        }
    }

    struct TensorEntry {
        std::string          name;
        std::vector<int64_t> dims;
        uint32_t             raw_type = 0;
        uint64_t             offset   = 0;
    };
    std::vector<TensorEntry> entries(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& e = entries[static_cast<size_t>(i)];
        uint32_t n_dims = 0;
        if (!read_gguf_string(r, e.name) || !r.read_pod(n_dims) || n_dims > 8) {
            set_err(err, "Corrupt GGUF tensor directory");
            return false;
        }
        e.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!r.read_pod(dim)) return false;
            e.dims[d] = static_cast<int64_t>(dim);
        }
        if (!r.read_pod(e.raw_type) || !r.read_pod(e.offset)) return false;
    }

    const uint64_t data_offset = align_up_u64(r.tell(), alignment);
    out.tensors.reserve(entries.size());
    out.weight_shapes.clear();
    out.weight_shapes.reserve(entries.size());

    bool is_minimax_h3_gguf = (out.cfg.arch == "minimax_h3" || out.cfg.arch == "hailuo_h3" ||
                               out.cfg.arch == "minimax_video" || out.cfg.arch == "h3_video" ||
                               out.cfg.arch == "minimax-h3" || out.cfg.arch == "hailuo-h3");
    bool is_wan_gguf = !is_minimax_h3_gguf &&
                       (out.cfg.arch == "wan" || out.cfg.arch == "wan2.1" ||
                        out.cfg.arch == "wan21" || out.cfg.arch == "wan_t2v");
    if (!is_minimax_h3_gguf && !is_wan_gguf) {
        bool has_patch = false, has_wan_sa = false, has_swiglu_or_audio = false;
        for (const auto& e : entries) {
            if (e.name == "patch_embedding.weight" || e.name == "patch_embed.weight") has_patch = true;
            if (e.name == "blocks.0.self_attn.q.weight") has_wan_sa = true;
            if (e.name == "blocks.0.ffn_gate.weight" || e.name == "blocks.0.mlp.gate_proj.weight" ||
                e.name == "audio_patch_embed.weight") {
                has_swiglu_or_audio = true;
            }
        }
        if (has_patch && has_wan_sa) {
            if (has_swiglu_or_audio) is_minimax_h3_gguf = true;
            else                     is_wan_gguf        = true;
        }
    }
    bool is_ltx_gguf = !is_minimax_h3_gguf && !is_wan_gguf &&
                       (out.cfg.arch == "ltxv" || out.cfg.arch == "ltx" ||
                        out.cfg.arch == "ltx_video" || out.cfg.arch == "ltx-video" ||
                        out.cfg.arch == "ltx2_5" || out.cfg.arch == "ltx_2_5" ||
                        out.cfg.arch == "ltx2" || out.cfg.arch == "ltx_2" ||
                        out.cfg.arch == "ltx-2.5" || out.cfg.arch == "ltx-2");
    if (!is_minimax_h3_gguf && !is_wan_gguf && !is_ltx_gguf) {
        bool has_ltx_in = false, has_ltx_blk = false;
        for (const auto& e : entries) {
            if (e.name == "patchify_proj.weight" ||
                e.name == "model.diffusion_model.patchify_proj.weight" ||
                e.name == "diffusion_model.patchify_proj.weight" ||
                e.name == "audio_patchify_proj.weight" ||
                e.name == "proj_in.weight") {
                has_ltx_in = true;
            }
            if (e.name == "transformer_blocks.0.attn1.to_q.weight" ||
                e.name == "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight" ||
                e.name == "diffusion_model.transformer_blocks.0.attn1.to_q.weight" ||
                e.name == "transformer_blocks.0.audio_attn1.to_q.weight" ||
                e.name == "model.diffusion_model.transformer_blocks.0.audio_attn1.to_q.weight") {
                has_ltx_blk = true;
            }
        }
        if (has_ltx_in && has_ltx_blk) is_ltx_gguf = true;
    }

    for (const auto& e : entries) {
        const DType raw_dt              = ggml_type_to_dtype(e.raw_type);
        const bool  is_1d_compat_quant  = (e.dims.size() == 1u) &&
                                          (raw_dt == DType::Q5_1 || raw_dt == DType::Q5_K ||
                                           raw_dt == DType::Q2_K || raw_dt == DType::Q3_K);
        const bool  is_extra            = is_1d_compat_quant ||
                                          (raw_dt == DType::UNKNOWN && is_extra_gguf_quant(e.raw_type));
        const DType dt                  = is_extra ? DType::F16 : raw_dt;
        if (!metadata_only && dt == DType::UNKNOWN) {
            set_err(err, "Unsupported GGUF tensor type " + std::to_string(e.raw_type) + " for tensor '" + e.name + "'");
            return false;
        }
        const int64_t nel = dims_numel(e.dims);
        const size_t raw_nbytes = (nel > 0)
                                      ? (is_extra ? extra_gguf_quant_nbytes(e.raw_type, static_cast<size_t>(nel))
                                                  : (dt != DType::UNKNOWN ? dtype_nbytes(dt, static_cast<size_t>(nel)) : 0u))
                                      : 0u;

        RawTensorData td;
        td.name  = e.name;
        td.dims  = e.dims;
        td.dtype = dt;
        // Wan2.1 & LTX-Video GGUF normalization (zero dequant/inflation: preserves native Q4_0/Q4_K/Q6_K/Q8_0 payloads!)
        if (is_wan_gguf || is_minimax_h3_gguf) {
            if ((td.name == "patch_embedding.weight" || td.name == "patch_embed.weight") && td.dims.size() >= 3u) {
                int64_t in_d = 1;
                for (size_t d = 0; d + 1 < td.dims.size(); ++d) in_d *= td.dims[d];
                td.dims = {in_d, td.dims.back()};
            } else if ((td.name == "head.modulation" ||
                        (td.name.size() > 11 && td.name.compare(td.name.size() - 11, 11, ".modulation") == 0)) &&
                       td.dims.size() >= 2u) {
                td.dims = {nel};
            }
        } else if (is_ltx_gguf) {
            bool flatten_nd = false;
            bool flatten_1d = false;
            td.name = normalize_ltx_tensor_name(e.name, flatten_nd, flatten_1d);
            if (flatten_nd && td.dims.size() >= 3u) {
                int64_t in_d = 1;
                for (size_t d = 0; d + 1 < td.dims.size(); ++d) in_d *= td.dims[d];
                td.dims = {in_d, td.dims.back()};
            } else if (flatten_1d && td.dims.size() >= 2u) {
                td.dims = {nel};
            }
        }
        size_t shape_bytes = raw_nbytes;
        if (!metadata_only) {
            if (data_offset + e.offset + raw_nbytes > r.size()) {
                set_err(err, "GGUF tensor '" + e.name + "' exceeds file bounds");
                return false;
            }
            if (is_extra) {
                std::vector<uint8_t> qbuf(raw_nbytes);
                if (raw_nbytes > 0) {
                    if (!r.seek(static_cast<size_t>(data_offset + e.offset)) ||
                        !r.read_exact(qbuf.data(), raw_nbytes)) {
                        set_err(err, "Failed to read GGUF tensor payload: " + e.name);
                        return false;
                    }
                }
                if (!dequantize_extra_gguf_to_f16(e.raw_type, qbuf.data(), static_cast<size_t>(nel), td.bytes)) {
                    set_err(err, "Failed to dequantize GGUF type " + std::to_string(e.raw_type) + " for tensor '" + e.name + "'");
                    return false;
                }
                shape_bytes = td.bytes.size();
            } else {
                td.bytes.resize(raw_nbytes);
                if (raw_nbytes > 0) {
                    if (!r.seek(static_cast<size_t>(data_offset + e.offset)) ||
                        !r.read_exact(td.bytes.data(), raw_nbytes)) {
                        set_err(err, "Failed to read GGUF tensor payload: " + e.name);
                        return false;
                    }
                }
            }
        }
        out.weight_shapes[td.name] = TensorShape{td.dims, td.dtype, shape_bytes};
        if (stream_cb && *stream_cb) {
            if (!(*stream_cb)(std::move(td))) {
                set_err(err, "Streaming consumer rejected GGUF tensor: " + e.name);
                return false;
            }
        } else {
            out.tensors.push_back(std::move(td));
        }
    }

    if (out.cfg.get_int("n_vocab", 0) <= 0) {
        if (auto it = out.weight_shapes.find("token_embd.weight");
            it != out.weight_shapes.end() && it->second.dims.size() >= 2 && it->second.dims[1] > 0) {
            out.cfg.set("n_vocab", static_cast<int>(it->second.dims[1]));
        }
    }
    if (is_wan_gguf) {
        out.cfg.arch = "wan_t2v";
        out.cfg.set("arch", "wan_t2v");
        int n_embd = out.cfg.get_int("n_embd", 0);
        int patch_in = out.cfg.get_int("patch_in_dim", 0);
        int patch_out = out.cfg.get_int("patch_out_dim", 0);
        int time_dim = out.cfg.get_int("time_dim", 0);
        int text_dim = out.cfg.get_int("text_dim", 0);
        int n_ff = out.cfg.get_int("n_ff", 0);
        int n_layer = out.cfg.get_int("n_layer", 0);
        if (auto it = out.weight_shapes.find("patch_embedding.weight");
            it != out.weight_shapes.end() && it->second.dims.size() == 2) {
            if (patch_in <= 0) patch_in = static_cast<int>(it->second.dims[0]);
            if (n_embd <= 0)   n_embd   = static_cast<int>(it->second.dims[1]);
        }
        if (auto it = out.weight_shapes.find("time_embedding.0.weight");
            it != out.weight_shapes.end() && it->second.dims.size() == 2 && time_dim <= 0) {
            time_dim = static_cast<int>(it->second.dims[0]);
        }
        if (auto it = out.weight_shapes.find("text_embedding.0.weight");
            it != out.weight_shapes.end() && it->second.dims.size() == 2 && text_dim <= 0) {
            text_dim = static_cast<int>(it->second.dims[0]);
        }
        if (auto it = out.weight_shapes.find("blocks.0.ffn.0.weight");
            it != out.weight_shapes.end() && it->second.dims.size() == 2 && n_ff <= 0) {
            n_ff = static_cast<int>(it->second.dims[1]);
        }
        if (auto it = out.weight_shapes.find("head.head.weight");
            it != out.weight_shapes.end() && it->second.dims.size() == 2 && patch_out <= 0) {
            patch_out = static_cast<int>(it->second.dims[1]);
        }
        if (n_layer <= 0) {
            int max_l = -1;
            for (const auto& [k, _] : out.weight_shapes) {
                if (k.compare(0, 7, "blocks.") == 0) {
                    size_t dot = k.find('.', 7);
                    if (dot != std::string::npos) {
                        max_l = std::max(max_l, std::atoi(k.substr(7, dot - 7).c_str()));
                    }
                }
            }
            if (max_l >= 0) n_layer = max_l + 1;
        }
        int head_dim = out.cfg.get_int("head_dim", 0);
        if (head_dim <= 0 && n_embd > 0) {
            for (int cand : {128, 64, 32, 16, 8}) {
                if (n_embd >= cand && (n_embd % cand) == 0) { head_dim = cand; break; }
            }
            if (head_dim <= 0) head_dim = n_embd;
        }
        const int n_head = (n_embd > 0 && head_dim > 0) ? std::max(1, n_embd / head_dim) : 12;
        if (n_embd > 0)    out.cfg.set("n_embd", n_embd);
        if (n_layer > 0)   out.cfg.set("n_layer", n_layer);
        if (head_dim > 0)  out.cfg.set("head_dim", head_dim);
        if (n_head > 0)    out.cfg.set("n_head", n_head);
        if (n_ff > 0)      out.cfg.set("n_ff", n_ff);
        if (patch_in > 0)  out.cfg.set("patch_in_dim", patch_in);
        if (patch_out > 0) out.cfg.set("patch_out_dim", patch_out);
        if (time_dim > 0)  out.cfg.set("time_dim", time_dim);
        if (text_dim > 0)  out.cfg.set("text_dim", text_dim);
        if (!out.cfg.has("rope_base")) out.cfg.set("rope_base", 10000.0);
    } else if (is_ltx_gguf) {
        infer_ltx_video_config(out.weight_shapes, out.cfg);
    } else if (is_minimax_h3_gguf) {
        infer_minimax_h3_config(out.weight_shapes, out.cfg);
    }
    return true;
}

bool save_gguf_memory(const ModelConfig&                  cfg,
                      const VocabData&                    vocab,
                      const std::vector<ExportTensorF32>& tensors,
                      std::vector<uint8_t>&               out_bytes,
                      std::string*                        err) {
    if (tensors.empty()) {
        set_err(err, "Cannot save empty tensor list to GGUF");
        return false;
    }
    out_bytes.clear();
    ByteWriter w{out_bytes};

    auto write_str = [&](const std::string& s) {
        const uint64_t n = s.size();
        w.write_pod(n);
        w.write_bytes(s.data(), s.size());
    };

    const std::string arch        = cfg.arch.empty() ? "mlp" : cfg.arch;
    const std::string arch_prefix = arch + ".";

    struct KvEntry {
        std::string              key;
        GgufValueType            type = GgufValueType::STRING;
        int64_t                  i64  = 0;
        float                    f32  = 0.0f;
        bool                     b    = false;
        std::string              str;
        GgufValueType            arr_elem_type = GgufValueType::STRING;
        std::vector<std::string> str_arr;
        std::vector<float>       f32_arr;
        std::vector<int32_t>     i32_arr;
    };

    std::vector<KvEntry> kvs;
    std::unordered_set<std::string> seen;

    auto add_str = [&](const std::string& k, const std::string& v) {
        if (!seen.insert(k).second) return;
        KvEntry e; e.key = k; e.type = GgufValueType::STRING; e.str = v;
        kvs.push_back(std::move(e));
    };
    auto add_i64 = [&](const std::string& k, int64_t v) {
        if (!seen.insert(k).second) return;
        KvEntry e; e.key = k; e.type = GgufValueType::INT64; e.i64 = v;
        kvs.push_back(std::move(e));
    };
    auto add_f32 = [&](const std::string& k, float v) {
        if (!seen.insert(k).second) return;
        KvEntry e; e.key = k; e.type = GgufValueType::FLOAT32; e.f32 = v;
        kvs.push_back(std::move(e));
    };
    auto add_bool = [&](const std::string& k, bool v) {
        if (!seen.insert(k).second) return;
        KvEntry e; e.key = k; e.type = GgufValueType::BOOL; e.b = v;
        kvs.push_back(std::move(e));
    };

    add_str("general.architecture", arch);
    add_str("llmoo.config_json", cfg.to_json());

    // Emit canonical GGUF aliases for standard transformer keys if present
    if (cfg.get_int("n_embd", 0) > 0)    add_i64(arch_prefix + "embedding_length", cfg.get_i64("n_embd"));
    if (cfg.get_int("n_ff", 0) > 0)      add_i64(arch_prefix + "feed_forward_length", cfg.get_i64("n_ff"));
    if (cfg.get_int("n_layer", 0) > 0)   add_i64(arch_prefix + "block_count", cfg.get_i64("n_layer"));
    if (cfg.get_int("n_head", 0) > 0)    add_i64(arch_prefix + "attention.head_count", cfg.get_i64("n_head"));
    if (cfg.get_int("n_head_kv", 0) > 0) add_i64(arch_prefix + "attention.head_count_kv", cfg.get_i64("n_head_kv"));
    if (cfg.get_int("head_dim", 0) > 0)  add_i64(arch_prefix + "attention.key_length", cfg.get_i64("head_dim"));
    if (cfg.get_int("n_vocab", 0) > 0)   add_i64(arch_prefix + "vocab_size", cfg.get_i64("n_vocab"));
    if (cfg.has("rms_eps"))              add_f32(arch_prefix + "attention.layer_norm_rms_epsilon", cfg.get_float("rms_eps"));
    if (cfg.has("rope_base"))            add_f32(arch_prefix + "rope.freq_base", cfg.get_float("rope_base"));
    if (cfg.has("bos_id"))               add_i64("tokenizer.ggml.bos_token_id", cfg.get_i64("bos_id"));
    else if (vocab.bos_id >= 0)          add_i64("tokenizer.ggml.bos_token_id", vocab.bos_id);
    if (cfg.has("eos_id"))               add_i64("tokenizer.ggml.eos_token_id", cfg.get_i64("eos_id"));
    else if (vocab.eos_id >= 0)          add_i64("tokenizer.ggml.eos_token_id", vocab.eos_id);

    // Emit remaining scalar config keys
    if (cfg.raw().is_object()) {
        for (auto it = cfg.raw().begin(); it != cfg.raw().end(); ++it) {
            const std::string& k = it.key();
            if (k == "arch" || k == "general.architecture" || k == "llmoo.config_json" || k == "n_ctx") continue;
            const std::string full_k = (k.find('.') != std::string::npos) ? k : (arch_prefix + k);
            const auto& v = it.value();
            if (v.is_boolean())             add_bool(full_k, v.get<bool>());
            else if (v.is_number_integer()) add_i64(full_k, v.get<int64_t>());
            else if (v.is_number_float())   add_f32(full_k, v.get<float>());
            else if (v.is_string())         add_str(full_k, v.get<std::string>());
        }
    }

    // Emit vocab arrays if present
    if (!vocab.tokens.empty() && seen.insert("tokenizer.ggml.tokens").second) {
        KvEntry e;
        e.key = "tokenizer.ggml.tokens";
        e.type = GgufValueType::ARRAY;
        e.arr_elem_type = GgufValueType::STRING;
        e.str_arr = vocab.tokens;
        kvs.push_back(std::move(e));
    }
    if (!vocab.merges.empty() && seen.insert("tokenizer.ggml.merges").second) {
        KvEntry e;
        e.key = "tokenizer.ggml.merges";
        e.type = GgufValueType::ARRAY;
        e.arr_elem_type = GgufValueType::STRING;
        e.str_arr = vocab.merges;
        kvs.push_back(std::move(e));
    }
    if (!vocab.scores.empty() && seen.insert("tokenizer.ggml.scores").second) {
        KvEntry e;
        e.key = "tokenizer.ggml.scores";
        e.type = GgufValueType::ARRAY;
        e.arr_elem_type = GgufValueType::FLOAT32;
        e.f32_arr = vocab.scores;
        kvs.push_back(std::move(e));
    }
    if (!vocab.token_types.empty() && seen.insert("tokenizer.ggml.token_type").second) {
        KvEntry e;
        e.key = "tokenizer.ggml.token_type";
        e.type = GgufValueType::ARRAY;
        e.arr_elem_type = GgufValueType::INT32;
        e.i32_arr = vocab.token_types;
        kvs.push_back(std::move(e));
    }

    // Header
    w.write_bytes("GGUF", 4);
    w.write_pod<uint32_t>(3);
    w.write_pod<uint64_t>(tensors.size());
    w.write_pod<uint64_t>(kvs.size());

    // KV section
    for (const auto& kv : kvs) {
        write_str(kv.key);
        w.write_pod<uint32_t>(static_cast<uint32_t>(kv.type));
        switch (kv.type) {
            case GgufValueType::STRING:  write_str(kv.str); break;
            case GgufValueType::INT64:   w.write_pod<int64_t>(kv.i64); break;
            case GgufValueType::FLOAT32: w.write_pod<float>(kv.f32); break;
            case GgufValueType::BOOL:    w.write_pod<uint8_t>(kv.b ? 1 : 0); break;
            case GgufValueType::ARRAY: {
                w.write_pod<uint32_t>(static_cast<uint32_t>(kv.arr_elem_type));
                if (kv.arr_elem_type == GgufValueType::STRING) {
                    w.write_pod<uint64_t>(kv.str_arr.size());
                    for (const auto& s : kv.str_arr) write_str(s);
                } else if (kv.arr_elem_type == GgufValueType::FLOAT32) {
                    w.write_pod<uint64_t>(kv.f32_arr.size());
                    w.write_bytes(kv.f32_arr.data(), kv.f32_arr.size() * sizeof(float));
                } else if (kv.arr_elem_type == GgufValueType::INT32) {
                    w.write_pod<uint64_t>(kv.i32_arr.size());
                    w.write_bytes(kv.i32_arr.data(), kv.i32_arr.size() * sizeof(int32_t));
                }
                break;
            }
            default: break;
        }
    }

    // Tensor info table
    uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        const int64_t expected_el = dims_numel(t.dims);
        if (expected_el <= 0 || static_cast<size_t>(expected_el) != t.data.size()) {
            set_err(err, "Tensor '" + t.name + "' data size mismatch vs dims");
            return false;
        }
        write_str(t.name);
        w.write_pod<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) w.write_pod<uint64_t>(static_cast<uint64_t>(d));
        w.write_pod<uint32_t>(static_cast<uint32_t>(GgmlRawType::F32));
        w.write_pod<uint64_t>(cur_off);
        cur_off = align_up_u64(cur_off + t.data.size() * sizeof(float), kGgufAlign);
    }

    // Data section aligned to 32 bytes
    w.pad_to(static_cast<size_t>(kGgufAlign));
    for (const auto& t : tensors) {
        const size_t nbytes = t.data.size() * sizeof(float);
        w.write_bytes(t.data.data(), nbytes);
        const size_t pad = static_cast<size_t>(align_up_u64(nbytes, kGgufAlign) - nbytes);
        w.write_zeros(pad);
    }

    return true;
}

// ============================================================================
// Format 2: Safetensors Reader & Writer
// ============================================================================
bool should_normalize_hf_names(const std::string& arch) {
    if (arch == "hunyuan_v1_dense" || arch == "hunyuan" ||
        arch == "qwen3_5" || arch == "qwen3_5_text" ||
        arch == "qwen4_moe" || arch == "qwen4_moe_text" || arch == "qwen4_exp") {
        return false;
    }
    static const std::unordered_set<std::string> kHfNormArchs = {
        "",
        // Classic & Dense LLMs
        "llama", "llama2c", "llama4", "mistral", "ministral", "qwen2", "qwen3",
        "gemma2", "gemma3", "gemma4",
        "phi", "phi2", "phi3", "phi4",
        "command-r", "cohere", "cohere2",
        "chatglm", "glm4", "glm4_0414",
        "internlm2", "internlm3", "baichuan", "yi",
        "starcoder2", "granite", "granite_hybrid", "nemotron", "falcon", "stablelm", "orion",
        "olmo", "olmo2", "olmo3", "exaone", "exaone4", "smollm3",
        "deepseek2", "deepseek3", "deepseek_v3",
        // Sparse-MoE, MLA & Hybrid LLMs
        "deepseek_v3_moe", "deepseek_r1", "deepseek_v3_2", "kimi_k2", "kimi_vl_text",
        "llama4_moe", "llama4_text", "llama4_maverick", "llama4_scout",
        "mixtral", "dbrx", "arctic", "olmoe", "phimoe", "qwen2moe", "qwen2_moe", "qwen3_moe", "hunyuan_moe",
        "glm4_moe", "glm_moe_dsa", "glm4_5", "ernie4_5_moe", "dots1", "bailingmoe2",
        "minimax", "minimax_text_01", "minimax_m1", "minimax_m2", "qwen3_next",
        "gpt_oss", "gpt_oss_moe",
        // VLM Language Backbones
        "qwen3_vl", "qwen3_vl_text", "qwen2_5_vl", "qwen2_vl", "pixtral", "llava",
        // LLM-based Neural Codec TTS Backbones
        "outetts", "llama_tts", "cosyvoice", "cosyvoice2", "spark_tts", "llasa",
        "orpheus_tts", "fish_speech", "indextts",
    };
    return kHfNormArchs.count(arch) > 0;
}

bool parse_hf_llm_layer_prefix(const std::string& name, std::string& out_layer, std::string& out_rest) {
    static const char* const kPrefixes[] = {
        "model.layers.",
        "model.language_model.layers.",
        "language_model.model.layers.",
        "language_model.layers.",
        "transformer.encoder.layers.",
        "transformer.blocks.",
        "transformer.h.",
        "backbone.layers.",
        "gpt_neox.layers.",
    };
    for (const char* pfx : kPrefixes) {
        const size_t plen = std::strlen(pfx);
        if (name.size() > plen && name.compare(0, plen, pfx) == 0) {
            const size_t dot = name.find('.', plen);
            if (dot != std::string::npos && dot > plen) {
                bool all_digits = true;
                for (size_t i = plen; i < dot; ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                        all_digits = false;
                        break;
                    }
                }
                if (all_digits) {
                    out_layer = name.substr(plen, dot - plen);
                    out_rest  = name.substr(dot + 1);
                    return true;
                }
            }
        }
    }
    return false;
}

// proj_kind: 0 = ffn_gate_exps, 1 = ffn_up_exps, 2 = ffn_down_exps
bool parse_hf_expert_2d_entry(const std::string& raw_name,
                              int&               out_layer,
                              int&               out_exp_idx,
                              int&               out_proj_kind) {
    std::string layer_str, rest;
    if (!parse_hf_llm_layer_prefix(raw_name, layer_str, rest)) return false;

    static const char* const kExpContainers[] = {
        "mlp.experts.",
        "block_sparse_moe.experts.",
        "feed_forward.experts.",
        "moe.experts.",
        "ffn.experts.mlp.",
        "experts.",
    };
    std::string after_exp;
    bool matched_container = false;
    for (const char* c : kExpContainers) {
        const size_t clen = std::strlen(c);
        if (rest.size() > clen && rest.compare(0, clen, c) == 0) {
            after_exp = rest.substr(clen);
            matched_container = true;
            break;
        }
    }
    if (!matched_container) return false;

    const size_t dot = after_exp.find('.');
    if (dot == std::string::npos || dot == 0) return false;
    int exp_val = 0;
    for (size_t i = 0; i < dot; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(after_exp[i]))) return false;
        exp_val = exp_val * 10 + (after_exp[i] - '0');
    }
    const std::string tail = after_exp.substr(dot + 1);
    if (tail == "gate_proj.weight" || tail == "w1.weight" || tail == "gate.weight" || tail == "c_fc_0.weight") {
        out_proj_kind = 0;
    } else if (tail == "up_proj.weight" || tail == "w3.weight" || tail == "v1.weight" ||
               tail == "up.weight" || tail == "c_fc_1.weight") {
        out_proj_kind = 1;
    } else if (tail == "down_proj.weight" || tail == "w2.weight" || tail == "down.weight" || tail == "c_proj.weight") {
        out_proj_kind = 2;
    } else {
        return false;
    }
    out_layer   = std::atoi(layer_str.c_str());
    out_exp_idx = exp_val;
    return true;
}

std::string normalize_hf_tensor_name(const std::string& name,
                                     const std::string& arch           = "",
                                     bool               has_input_ln   = true,
                                     bool               has_pre_ffw_ln = false) {
    // 1. Top-level token embedding, final norm, and LM head (including VLM language_model.* wrappers)
    if (name == "model.embed_tokens.weight" ||
        name == "model.language_model.embed_tokens.weight" ||
        name == "language_model.model.embed_tokens.weight" ||
        name == "language_model.embed_tokens.weight" ||
        name == "model.tok_embeddings.weight" ||
        name == "transformer.wte.weight" ||
        name == "transformer.embd.wte.weight" ||
        name == "transformer.word_embeddings.weight" ||
        name == "transformer.embedding.word_embeddings.weight" ||
        name == "backbone.embeddings.weight") {
        return "token_embd.weight";
    }
    if (name == "model.norm.weight" ||
        name == "model.language_model.norm.weight" ||
        name == "language_model.model.norm.weight" ||
        name == "language_model.norm.weight" ||
        name == "model.final_layernorm.weight" ||
        name == "transformer.ln_f.weight" ||
        name == "transformer.norm_f.weight" ||
        name == "transformer.encoder.final_layernorm.weight" ||
        name == "backbone.norm_f.weight" ||
        name == "lm_head.ln.weight") {
        return "output_norm.weight";
    }
    if (name == "model.norm.bias" ||
        name == "model.language_model.norm.bias" ||
        name == "language_model.model.norm.bias" ||
        name == "model.final_layernorm.bias" ||
        name == "transformer.ln_f.bias" ||
        name == "transformer.norm_f.bias" ||
        name == "lm_head.ln.bias") {
        return "output_norm.bias";
    }
    if (name == "lm_head.weight" ||
        name == "lm_head.linear.weight" ||
        name == "model.language_model.lm_head.weight" ||
        name == "language_model.lm_head.weight" ||
        name == "transformer.output_layer.weight") {
        return "output.weight";
    }
    if (name == "lm_head.bias" ||
        name == "lm_head.linear.bias" ||
        name == "language_model.lm_head.bias") {
        return "output.bias";
    }

    // 2. Per-layer weights -> blk.{l}.*
    std::string layer, rest;
    if (parse_hf_llm_layer_prefix(name, layer, rest)) {
        const std::string blk = "blk." + layer + ".";

        // Layer norms (disambiguating Gemma 4-norm, GLM-4 4-norm sandwich, OLMo-2 pure post-norm, and standard pre-norm)
        const bool pure_post_norm = (!has_input_ln && !has_pre_ffw_ln) ||
                                    arch == "olmo2" || arch == "olmo3";
        if (rest == "input_layernorm.weight" || rest == "attention_norm.weight" ||
            rest == "ln_1.weight" || rest == "ln.weight" || rest == "operator_norm.weight" ||
            rest == "norm_attn_norm.norm_1.weight") {
            return blk + "attn_norm.weight";
        }
        if (rest == "input_layernorm.bias" || rest == "attention_norm.bias" ||
            rest == "ln_1.bias" || rest == "ln.bias" || rest == "norm_attn_norm.norm_1.bias") {
            return blk + "attn_norm.bias";
        }
        if (rest == "post_self_attn_layernorm.weight") return blk + "attn_post_norm.weight";
        if (rest == "post_self_attn_layernorm.bias")   return blk + "attn_post_norm.bias";
        if (rest == "post_attention_layernorm.weight") {
            if (has_pre_ffw_ln) return blk + "post_attention_norm.weight";
            if (pure_post_norm) return blk + "attn_post_norm.weight";
            return blk + "ffn_norm.weight";
        }
        if (rest == "post_attention_layernorm.bias") {
            if (has_pre_ffw_ln) return blk + "post_attention_norm.bias";
            if (pure_post_norm) return blk + "attn_post_norm.bias";
            return blk + "ffn_norm.bias";
        }
        if (rest == "pre_feedforward_layernorm.weight" || rest == "pre_ff_layernorm.weight" ||
            rest == "ffn_norm.weight" || rest == "ln_2.weight" ||
            rest == "norm_attn_norm.norm_2.weight") {
            return blk + "ffn_norm.weight";
        }
        if (rest == "pre_feedforward_layernorm.bias" || rest == "pre_ff_layernorm.bias" ||
            rest == "ffn_norm.bias" || rest == "ln_2.bias" ||
            rest == "norm_attn_norm.norm_2.bias") {
            return blk + "ffn_norm.bias";
        }
        if (rest == "post_feedforward_layernorm.weight" || rest == "post_mlp_layernorm.weight") {
            return blk + (has_pre_ffw_ln ? "post_ffw_norm.weight" : "ffn_post_norm.weight");
        }
        if (rest == "post_feedforward_layernorm.bias" || rest == "post_mlp_layernorm.bias") {
            return blk + (has_pre_ffw_ln ? "post_ffw_norm.bias" : "ffn_post_norm.bias");
        }

        // Standard & Fused GQA / MHA Attention
        if (rest == "self_attn.q_proj.weight" || rest == "attention.wq.weight" ||
            rest == "attn.q_proj.weight" || rest == "attn.attention.q_proj.weight") {
            return blk + "attn_q.weight";
        }
        if (rest == "self_attn.q_proj.bias" || rest == "attention.wq.bias" ||
            rest == "attn.q_proj.bias" || rest == "attn.attention.q_proj.bias") {
            return blk + "attn_q.bias";
        }
        if (rest == "self_attn.k_proj.weight" || rest == "attention.wk.weight" ||
            rest == "attn.k_proj.weight" || rest == "attn.attention.k_proj.weight") {
            return blk + "attn_k.weight";
        }
        if (rest == "self_attn.k_proj.bias" || rest == "attention.wk.bias" ||
            rest == "attn.k_proj.bias" || rest == "attn.attention.k_proj.bias") {
            return blk + "attn_k.bias";
        }
        if (rest == "self_attn.v_proj.weight" || rest == "attention.wv.weight" ||
            rest == "attn.v_proj.weight" || rest == "attn.attention.v_proj.weight") {
            return blk + "attn_v.weight";
        }
        if (rest == "self_attn.v_proj.bias" || rest == "attention.wv.bias" ||
            rest == "attn.v_proj.bias" || rest == "attn.attention.v_proj.bias") {
            return blk + "attn_v.bias";
        }
        if (rest == "self_attn.qkv_proj.weight" || rest == "self_attn.W_pack.weight" ||
            rest == "self_attn.query_key_value.weight" || rest == "self_attention.query_key_value.weight" ||
            rest == "attention.wqkv.weight" || rest == "attention.query_key_value.weight" ||
            rest == "attn.c_attn.weight" || rest == "mixer.Wqkv.weight" ||
            rest == "norm_attn_norm.attn.Wqkv.weight") {
            return blk + "attn_qkv.weight";
        }
        if (rest == "self_attn.qkv_proj.bias" || rest == "self_attn.W_pack.bias" ||
            rest == "self_attn.query_key_value.bias" || rest == "self_attention.query_key_value.bias" ||
            rest == "attention.wqkv.bias" || rest == "attention.query_key_value.bias" ||
            rest == "attn.c_attn.bias" || rest == "mixer.Wqkv.bias") {
            return blk + "attn_qkv.bias";
        }
        if (rest == "self_attn.o_proj.weight" || rest == "self_attn.out_proj.weight" ||
            rest == "self_attn.dense.weight" || rest == "self_attention.dense.weight" ||
            rest == "attention.wo.weight" || rest == "attention.o_proj.weight" ||
            rest == "attention.dense.weight" || rest == "attn.c_proj.weight" ||
            rest == "attn.out_proj.weight" || rest == "attn.attention.out_proj.weight" ||
            rest == "mixer.out_proj.weight" || rest == "norm_attn_norm.attn.out_proj.weight") {
            return blk + "attn_output.weight";
        }
        if (rest == "self_attn.o_proj.bias" || rest == "self_attn.out_proj.bias" ||
            rest == "self_attn.dense.bias" || rest == "self_attention.dense.bias" ||
            rest == "attention.wo.bias" || rest == "attention.o_proj.bias" ||
            rest == "attention.dense.bias" || rest == "attn.c_proj.bias" ||
            rest == "attn.out_proj.bias" || rest == "attn.attention.out_proj.bias" ||
            rest == "mixer.out_proj.bias" || rest == "norm_attn_norm.attn.out_proj.bias") {
            return blk + "attn_output.bias";
        }
        if (rest == "self_attn.q_norm.weight" || rest == "self_attn.q_layernorm.weight" ||
            rest == "attn.q_norm.weight" || rest == "attention.q_norm.weight") {
            return blk + "attn_q_norm.weight";
        }
        if (rest == "self_attn.q_norm.bias" || rest == "self_attn.q_layernorm.bias") {
            return blk + "attn_q_norm.bias";
        }
        if (rest == "self_attn.k_norm.weight" || rest == "self_attn.k_layernorm.weight" ||
            rest == "attn.k_norm.weight" || rest == "attention.k_norm.weight") {
            return blk + "attn_k_norm.weight";
        }
        if (rest == "self_attn.k_norm.bias" || rest == "self_attn.k_layernorm.bias") {
            return blk + "attn_k_norm.bias";
        }
        if (rest == "self_attn.sinks" || rest == "self_attn.sinks.weight") {
            return blk + "attn_sinks.weight";
        }

        // DeepSeek-V2 / V3 / R1 / Kimi-K2 Multi-head Latent Attention (MLA)
        if (rest == "self_attn.q_a_proj.weight")          return blk + "attn_q_a.weight";
        if (rest == "self_attn.q_a_proj.bias")            return blk + "attn_q_a.bias";
        if (rest == "self_attn.q_a_layernorm.weight")     return blk + "attn_q_a_norm.weight";
        if (rest == "self_attn.q_a_layernorm.bias")       return blk + "attn_q_a_norm.bias";
        if (rest == "self_attn.q_b_proj.weight")          return blk + "attn_q_b.weight";
        if (rest == "self_attn.q_b_proj.bias")            return blk + "attn_q_b.bias";
        if (rest == "self_attn.kv_a_proj_with_mqa.weight") return blk + "attn_kv_a_mqa.weight";
        if (rest == "self_attn.kv_a_proj_with_mqa.bias")   return blk + "attn_kv_a_mqa.bias";
        if (rest == "self_attn.kv_a_layernorm.weight")    return blk + "attn_kv_a_norm.weight";
        if (rest == "self_attn.kv_a_layernorm.bias")      return blk + "attn_kv_a_norm.bias";
        if (rest == "self_attn.kv_b_proj.weight")         return blk + "attn_kv_b.weight";
        if (rest == "self_attn.kv_b_proj.bias")           return blk + "attn_kv_b.bias";
        if (rest == "self_attn.k_b_proj.weight")          return blk + "attn_k_b.weight";
        if (rest == "self_attn.v_b_proj.weight")          return blk + "attn_v_b.weight";

        // Dense FFN (SwiGLU / GeGLU / GELU / fused gate_up_proj)
        if (rest == "mlp.gate_proj.weight" || rest == "feed_forward.gate_proj.weight" ||
            rest == "feed_forward.w1.weight" || rest == "mlp.c_fc_0.weight") {
            return blk + "ffn_gate.weight";
        }
        if (rest == "mlp.gate_proj.bias" || rest == "feed_forward.gate_proj.bias" ||
            rest == "feed_forward.w1.bias") {
            return blk + "ffn_gate.bias";
        }
        if (rest == "mlp.up_proj.weight" || rest == "mlp.gate_up_proj.weight" ||
            rest == "feed_forward.up_proj.weight" || rest == "feed_forward.w3.weight" ||
            rest == "mlp.fc1.weight" || rest == "mlp.c_fc.weight" || rest == "mlp.c_fc_1.weight" ||
            rest == "mlp.dense_h_to_4h.weight") {
            return blk + "ffn_up.weight";
        }
        if (rest == "mlp.up_proj.bias" || rest == "mlp.gate_up_proj.bias" ||
            rest == "feed_forward.up_proj.bias" || rest == "feed_forward.w3.bias" ||
            rest == "mlp.fc1.bias" || rest == "mlp.c_fc.bias" || rest == "mlp.dense_h_to_4h.bias") {
            return blk + "ffn_up.bias";
        }
        if (rest == "mlp.down_proj.weight" || rest == "feed_forward.down_proj.weight" ||
            rest == "feed_forward.w2.weight" || rest == "mlp.fc2.weight" ||
            rest == "mlp.c_proj.weight" || rest == "mlp.dense_4h_to_h.weight") {
            return blk + "ffn_down.weight";
        }
        if (rest == "mlp.down_proj.bias" || rest == "feed_forward.down_proj.bias" ||
            rest == "feed_forward.w2.bias" || rest == "mlp.fc2.bias" ||
            rest == "mlp.c_proj.bias" || rest == "mlp.dense_4h_to_h.bias") {
            return blk + "ffn_down.bias";
        }

        // Sparse-MoE Router, Bias, Shared Experts & Pre-packed 3D Experts
        if (rest == "mlp.gate.weight" || rest == "mlp.router.weight" ||
            rest == "block_sparse_moe.gate.weight" || rest == "block_sparse_moe.router.weight" ||
            rest == "block_sparse_moe.router.layer.weight" || rest == "feed_forward.router.weight" ||
            rest == "feed_forward.router.layer.weight" || rest == "feed_forward.gate.weight" ||
            rest == "ffn.router.layer.weight" || rest == "moe.gate.weight") {
            return blk + "ffn_gate_inp.weight";
        }
        if (rest == "mlp.gate.bias" || rest == "mlp.router.bias" ||
            rest == "block_sparse_moe.gate.bias" || rest == "feed_forward.router.bias") {
            return blk + "ffn_gate_inp.bias";
        }
        if (rest == "mlp.gate.e_score_correction_bias" || rest == "mlp.gate.e_score_correction" ||
            rest == "mlp.e_score_correction" || rest == "block_sparse_moe.e_score_correction" ||
            rest == "block_sparse_moe.gate.e_score_correction" || rest == "mlp.gate.expert_bias") {
            return blk + "exp_probs_b.bias";
        }
        if (rest == "mlp.shared_expert_gate.weight") return blk + "ffn_gate_inp_shexp.weight";
        if (rest == "mlp.shared_expert_gate.bias")   return blk + "ffn_gate_inp_shexp.bias";

        if (rest == "mlp.shared_experts.gate_proj.weight" || rest == "mlp.shared_expert.gate_proj.weight" ||
            rest == "feed_forward.shared_expert.gate_proj.weight" || rest == "mlp.shared_mlp.gate_proj.weight" ||
            rest == "block_sparse_moe.shared_experts.gate_proj.weight") {
            return blk + "ffn_gate_shexp.weight";
        }
        if (rest == "mlp.shared_experts.up_proj.weight" || rest == "mlp.shared_expert.up_proj.weight" ||
            rest == "feed_forward.shared_expert.up_proj.weight" || rest == "mlp.shared_mlp.up_proj.weight" ||
            rest == "block_sparse_moe.shared_experts.up_proj.weight") {
            return blk + "ffn_up_shexp.weight";
        }
        if (rest == "mlp.shared_experts.down_proj.weight" || rest == "mlp.shared_expert.down_proj.weight" ||
            rest == "feed_forward.shared_expert.down_proj.weight" || rest == "mlp.shared_mlp.down_proj.weight" ||
            rest == "block_sparse_moe.shared_experts.down_proj.weight") {
            return blk + "ffn_down_shexp.weight";
        }

        if (rest == "mlp.experts.gate_up_proj" || rest == "mlp.experts.gate_up_proj.weight" ||
            rest == "feed_forward.experts.gate_up_proj" || rest == "feed_forward.experts.gate_up_proj.weight" ||
            rest == "experts.gate_up_proj.weight") {
            return blk + "ffn_gate_up_exps.weight";
        }
        if (rest == "mlp.experts.gate_up_proj_bias" || rest == "mlp.experts.gate_up_proj.bias") {
            return blk + "ffn_gate_up_exps.bias";
        }
        if (rest == "mlp.experts.gate_proj" || rest == "mlp.experts.gate_proj.weight" ||
            rest == "feed_forward.experts.gate_proj" || rest == "feed_forward.experts.gate_proj.weight") {
            return blk + "ffn_gate_exps.weight";
        }
        if (rest == "mlp.experts.up_proj" || rest == "mlp.experts.up_proj.weight" ||
            rest == "feed_forward.experts.up_proj" || rest == "feed_forward.experts.up_proj.weight") {
            return blk + "ffn_up_exps.weight";
        }
        if (rest == "mlp.experts.down_proj" || rest == "mlp.experts.down_proj.weight" ||
            rest == "feed_forward.experts.down_proj" || rest == "feed_forward.experts.down_proj.weight" ||
            rest == "experts.down_proj.weight") {
            return blk + "ffn_down_exps.weight";
        }
        if (rest == "mlp.experts.down_proj_bias" || rest == "mlp.experts.down_proj.bias") {
            return blk + "ffn_down_exps.bias";
        }

        // Fallback per-expert 2D names when split across multi-file shards
        int l_tmp = -1, e_idx = -1, p_kind = -1;
        if (parse_hf_expert_2d_entry(name, l_tmp, e_idx, p_kind)) {
            const char* p_str = (p_kind == 0) ? "ffn_gate." : ((p_kind == 1) ? "ffn_up." : "ffn_down.");
            return blk + p_str + std::to_string(e_idx) + ".weight";
        }

        return blk + rest;
    }
    return name;
}

bool ends_with_str(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

std::string strip_suffix_str(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    if (s.size() > slen && s.compare(s.size() - slen, slen, suffix) == 0) {
        return s.substr(0, s.size() - slen);
    }
    return s;
}

bool resolve_mlx_affine_params(const nlohmann::json&       quant_cfg,
                               const std::string&          base,
                               const std::vector<int64_t>& w_st_shape,
                               const std::vector<int64_t>& s_st_shape,
                               int&                        out_bits,
                               int&                        out_gs) {
    int def_bits = 0;
    int def_gs   = 0;
    std::string mode = "affine";
    if (quant_cfg.is_object()) {
        if (quant_cfg.contains("bits") && quant_cfg["bits"].is_number_integer()) {
            def_bits = quant_cfg["bits"].get<int>();
        }
        if (quant_cfg.contains("group_size") && quant_cfg["group_size"].is_number_integer()) {
            def_gs = quant_cfg["group_size"].get<int>();
        }
        if (quant_cfg.contains("mode") && quant_cfg["mode"].is_string()) {
            mode = quant_cfg["mode"].get<std::string>();
        }
        if (quant_cfg.contains(base) && quant_cfg[base].is_object()) {
            const auto& tq = quant_cfg[base];
            if (tq.contains("bits") && tq["bits"].is_number_integer()) def_bits = tq["bits"].get<int>();
            if (tq.contains("group_size") && tq["group_size"].is_number_integer()) def_gs = tq["group_size"].get<int>();
            if (tq.contains("mode") && tq["mode"].is_string()) mode = tq["mode"].get<std::string>();
        }
    }
    if (mode != "affine") return false;
    if (w_st_shape.size() < 2 || s_st_shape.size() != w_st_shape.size()) return false;
    const size_t nd = w_st_shape.size();
    for (size_t d = 0; d + 1 < nd; ++d) {
        if (w_st_shape[d] != s_st_shape[d]) return false;
    }
    const int64_t packed_cols = w_st_shape[nd - 1];
    const int64_t n_groups    = s_st_shape[nd - 1];
    if (packed_cols <= 0 || n_groups <= 0) return false;

    int gs = def_gs;
    int bits = def_bits;
    if (gs <= 0) {
        if (bits == 4 || bits == 8) {
            const int64_t num = packed_cols * 32;
            const int64_t den = n_groups * bits;
            if (den > 0 && (num % den) == 0) gs = static_cast<int>(num / den);
        } else {
            for (int cand_gs : {64, 32, 128}) {
                const int64_t in_f = n_groups * cand_gs;
                if (in_f > 0 && ((packed_cols * 32) % in_f) == 0) {
                    const int cand_b = static_cast<int>((packed_cols * 32) / in_f);
                    if (cand_b == 4 || cand_b == 8) {
                        gs = cand_gs;
                        bits = cand_b;
                        break;
                    }
                }
            }
        }
    }
    if (gs <= 0) gs = 64;
    const int64_t in_f = n_groups * gs;
    if (bits <= 0 && in_f > 0 && ((packed_cols * 32) % in_f) == 0) {
        bits = static_cast<int>((packed_cols * 32) / in_f);
    }
    if ((bits != 4 && bits != 8) || (packed_cols * 32 != in_f * bits)) return false;
    out_bits = bits;
    out_gs   = gs;
    return true;
}

bool parse_layer_prefix(const std::string& name, const char* prefix, int& out_layer, std::string& out_rest) {
    const size_t plen = std::strlen(prefix);
    if (name.size() <= plen || name.compare(0, plen, prefix) != 0) return false;
    const size_t dot = name.find('.', plen);
    if (dot == std::string::npos || dot == plen) return false;
    int val = 0;
    for (size_t i = plen; i < dot; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
        val = val * 10 + (name[i] - '0');
    }
    out_layer = val;
    out_rest  = name.substr(dot + 1);
    return true;
}

std::string normalize_hf_whisper_name(const std::string& raw) {
    if (raw == "model.encoder.conv1.weight")      return "encoder.conv1.weight";
    if (raw == "model.encoder.conv1.bias")        return "encoder.conv1.bias";
    if (raw == "model.encoder.conv2.weight")      return "encoder.conv2.weight";
    if (raw == "model.encoder.conv2.bias")        return "encoder.conv2.bias";
    if (raw == "model.encoder.layer_norm.weight") return "encoder.ln_post.weight";
    if (raw == "model.encoder.layer_norm.bias")   return "encoder.ln_post.bias";
    if (raw == "model.decoder.layer_norm.weight") return "decoder.ln.weight";
    if (raw == "model.decoder.layer_norm.bias")   return "decoder.ln.bias";
    if (raw == "proj_out.weight")                 return "decoder.proj_out.weight";

    int layer = -1;
    std::string rest;
    if (parse_layer_prefix(raw, "model.encoder.layers.", layer, rest)) {
        const std::string pfx = "encoder.blocks." + std::to_string(layer) + ".";
        if (rest == "self_attn.out_proj.weight")     return pfx + "attn.out.weight";
        if (rest == "self_attn.out_proj.bias")       return pfx + "attn.out.bias";
        if (rest == "self_attn_layer_norm.weight")   return pfx + "attn_ln.weight";
        if (rest == "self_attn_layer_norm.bias")     return pfx + "attn_ln.bias";
        if (rest == "final_layer_norm.weight")       return pfx + "mlp_ln.weight";
        if (rest == "final_layer_norm.bias")         return pfx + "mlp_ln.bias";
        if (rest == "fc1.weight")                    return pfx + "mlp.0.weight";
        if (rest == "fc1.bias")                      return pfx + "mlp.0.bias";
        if (rest == "fc2.weight")                    return pfx + "mlp.2.weight";
        if (rest == "fc2.bias")                      return pfx + "mlp.2.bias";
        return pfx + rest;
    }
    if (parse_layer_prefix(raw, "model.decoder.layers.", layer, rest)) {
        const std::string pfx = "decoder.blocks." + std::to_string(layer) + ".";
        if (rest == "encoder_attn_layer_norm.weight") return pfx + "cross_attn_ln.weight";
        if (rest == "encoder_attn_layer_norm.bias")   return pfx + "cross_attn_ln.bias";
        if (rest == "encoder_attn.q_proj.weight")     return pfx + "cross_attn.q.weight";
        if (rest == "encoder_attn.q_proj.bias")       return pfx + "cross_attn.q.bias";
        if (rest == "encoder_attn.k_proj.weight")     return pfx + "cross_attn.k.weight";
        if (rest == "encoder_attn.k_proj.bias")       return pfx + "cross_attn.k.bias";
        if (rest == "encoder_attn.v_proj.weight")     return pfx + "cross_attn.v.weight";
        if (rest == "encoder_attn.v_proj.bias")       return pfx + "cross_attn.v.bias";
        if (rest == "encoder_attn.out_proj.weight")   return pfx + "cross_attn.out.weight";
        if (rest == "encoder_attn.out_proj.bias")     return pfx + "cross_attn.out.bias";
        if (rest == "final_layer_norm.weight")        return pfx + "mlp_ln.weight";
        if (rest == "final_layer_norm.bias")          return pfx + "mlp_ln.bias";
        if (rest == "fc1.weight")                     return pfx + "mlp.0.weight";
        if (rest == "fc1.bias")                       return pfx + "mlp.0.bias";
        if (rest == "fc2.weight")                     return pfx + "mlp.2.weight";
        if (rest == "fc2.bias")                       return pfx + "mlp.2.bias";
        return pfx + rest;
    }
    if (raw.compare(0, 14, "model.encoder.") == 0) return "encoder." + raw.substr(14);
    if (raw.compare(0, 14, "model.decoder.") == 0) return "decoder." + raw.substr(14);
    return raw;
}

std::string normalize_hf_wan_name(const std::string& raw, bool& out_flatten_nd, bool& out_flatten_1d) {
    out_flatten_nd = false;
    out_flatten_1d = false;
    if (raw == "patch_embedding.weight") {
        out_flatten_nd = true;
        return raw;
    }
    if (raw == "patch_embedding.bias") return raw;
    if (raw == "condition_embedder.time_embedder.linear_1.weight") return "time_embedding.0.weight";
    if (raw == "condition_embedder.time_embedder.linear_1.bias")   return "time_embedding.0.bias";
    if (raw == "condition_embedder.time_embedder.linear_2.weight") return "time_embedding.2.weight";
    if (raw == "condition_embedder.time_embedder.linear_2.bias")   return "time_embedding.2.bias";
    if (raw == "condition_embedder.time_proj.weight")              return "time_projection.1.weight";
    if (raw == "condition_embedder.time_proj.bias")                return "time_projection.1.bias";
    if (raw == "condition_embedder.text_embedder.linear_1.weight") return "text_embedding.0.weight";
    if (raw == "condition_embedder.text_embedder.linear_1.bias")   return "text_embedding.0.bias";
    if (raw == "condition_embedder.text_embedder.linear_2.weight") return "text_embedding.2.weight";
    if (raw == "condition_embedder.text_embedder.linear_2.bias")   return "text_embedding.2.bias";
    if (raw == "scale_shift_table" || raw == "head.modulation") {
        out_flatten_1d = true;
        return "head.modulation";
    }
    if (raw == "proj_out.weight" || raw == "head.head.weight") return "head.head.weight";
    if (raw == "proj_out.bias"   || raw == "head.head.bias")   return "head.head.bias";

    int layer = -1;
    std::string rest;
    if (parse_layer_prefix(raw, "blocks.", layer, rest)) {
        const std::string pfx = "blocks." + std::to_string(layer) + ".";
        if (rest == "scale_shift_table" || rest == "modulation") {
            out_flatten_1d = true;
            return pfx + "modulation";
        }
        if (rest == "attn1.to_q.weight")     return pfx + "self_attn.q.weight";
        if (rest == "attn1.to_q.bias")       return pfx + "self_attn.q.bias";
        if (rest == "attn1.to_k.weight")     return pfx + "self_attn.k.weight";
        if (rest == "attn1.to_k.bias")       return pfx + "self_attn.k.bias";
        if (rest == "attn1.to_v.weight")     return pfx + "self_attn.v.weight";
        if (rest == "attn1.to_v.bias")       return pfx + "self_attn.v.bias";
        if (rest == "attn1.to_out.0.weight") return pfx + "self_attn.o.weight";
        if (rest == "attn1.to_out.0.bias")   return pfx + "self_attn.o.bias";
        if (rest == "attn1.norm_q.weight")   return pfx + "self_attn.norm_q.weight";
        if (rest == "attn1.norm_k.weight")   return pfx + "self_attn.norm_k.weight";
        if (rest == "norm2.weight")          return pfx + "norm3.weight";
        if (rest == "norm2.bias")            return pfx + "norm3.bias";
        if (rest == "attn2.to_q.weight")     return pfx + "cross_attn.q.weight";
        if (rest == "attn2.to_q.bias")       return pfx + "cross_attn.q.bias";
        if (rest == "attn2.to_k.weight")     return pfx + "cross_attn.k.weight";
        if (rest == "attn2.to_k.bias")       return pfx + "cross_attn.k.bias";
        if (rest == "attn2.to_v.weight")     return pfx + "cross_attn.v.weight";
        if (rest == "attn2.to_v.bias")       return pfx + "cross_attn.v.bias";
        if (rest == "attn2.to_out.0.weight") return pfx + "cross_attn.o.weight";
        if (rest == "attn2.to_out.0.bias")   return pfx + "cross_attn.o.bias";
        if (rest == "attn2.norm_q.weight")   return pfx + "cross_attn.norm_q.weight";
        if (rest == "attn2.norm_k.weight")   return pfx + "cross_attn.norm_k.weight";
        if (rest == "ffn.net.0.proj.weight") return pfx + "ffn.0.weight";
        if (rest == "ffn.net.0.proj.bias")   return pfx + "ffn.0.bias";
        if (rest == "ffn.net.2.weight")      return pfx + "ffn.2.weight";
        if (rest == "ffn.net.2.bias")        return pfx + "ffn.2.bias";
        return pfx + rest;
    }
    return raw;
}

std::string normalize_hf_dit_name(const std::string& raw, bool& out_flatten_4d) {
    out_flatten_4d = false;
    if (raw == "patch_embed.proj.weight" || raw == "x_embedder.proj.weight" ||
        raw == "pos_embed.proj.weight") {
        out_flatten_4d = true;
        return "patch_embed.weight";
    }
    if (raw == "patch_embed.proj.bias" || raw == "x_embedder.proj.bias" ||
        raw == "pos_embed.proj.bias") {
        return "patch_embed.bias";
    }
    if (raw == "norm_out.weight" || raw == "final_layer.norm_final.weight") return "final_ln.weight";
    if (raw == "norm_out.bias"   || raw == "final_layer.norm_final.bias")   return "final_ln.bias";
    if (raw == "proj_out.weight" || raw == "final_layer.linear.weight")     return "unpatch.weight";
    if (raw == "proj_out.bias"   || raw == "final_layer.linear.bias")       return "unpatch.bias";

    int layer = -1;
    std::string rest;
    if (parse_layer_prefix(raw, "blocks.", layer, rest) ||
        parse_layer_prefix(raw, "transformer_blocks.", layer, rest)) {
        const std::string pfx = "dit.blk." + std::to_string(layer) + ".";
        if (rest == "norm1.weight" || rest == "ln1.weight") return pfx + "ln1.weight";
        if (rest == "norm1.bias"   || rest == "ln1.bias")   return pfx + "ln1.bias";
        if (rest == "norm2.weight" || rest == "ln2.weight") return pfx + "ln2.weight";
        if (rest == "norm2.bias"   || rest == "ln2.bias")   return pfx + "ln2.bias";
        if (rest == "attn.qkv.weight")                      return pfx + "attn.qkv.weight";
        if (rest == "attn.qkv.bias")                        return pfx + "attn.qkv.bias";
        if (rest == "attn.proj.weight" || rest == "attn1.to_out.0.weight") return pfx + "attn.out.weight";
        if (rest == "attn.proj.bias"   || rest == "attn1.to_out.0.bias")   return pfx + "attn.out.bias";
        if (rest == "mlp.fc1.weight" || rest == "ff.net.0.proj.weight" || rest == "ffn.conv_inverted.weight") {
            out_flatten_4d = true;
            return pfx + "mlp.fc1.weight";
        }
        if (rest == "mlp.fc1.bias" || rest == "ff.net.0.proj.bias" || rest == "ffn.conv_inverted.bias") {
            return pfx + "mlp.fc1.bias";
        }
        if (rest == "mlp.fc2.weight" || rest == "ff.net.2.weight" || rest == "ffn.conv_point.weight") {
            out_flatten_4d = true;
            return pfx + "mlp.fc2.weight";
        }
        if (rest == "mlp.fc2.bias" || rest == "ff.net.2.bias" || rest == "ffn.conv_point.bias") {
            return pfx + "mlp.fc2.bias";
        }
        return pfx + rest;
    }
    return raw;
}

void transpose_conv1d_cin_k_bytes(std::vector<uint8_t>& bytes, DType dt, int64_t cout_c, int64_t cin_c, int64_t k_sz) {
    const size_t esz = (dt == DType::F32) ? 4u : ((dt == DType::F16 || dt == DType::BF16) ? 2u : 0u);
    if (esz == 0u || cout_c <= 0 || cin_c <= 0 || k_sz <= 0) return;
    const size_t expected = static_cast<size_t>(cout_c * cin_c * k_sz) * esz;
    if (bytes.size() < expected) return;
    std::vector<uint8_t> tmp(bytes.size());
    for (int64_t co = 0; co < cout_c; ++co) {
        for (int64_t ic = 0; ic < cin_c; ++ic) {
            for (int64_t k = 0; k < k_sz; ++k) {
                const size_t src_off = static_cast<size_t>((co * cin_c + ic) * k_sz + k) * esz;
                const size_t dst_off = static_cast<size_t>((co * k_sz + k) * cin_c + ic) * esz;
                std::memcpy(tmp.data() + dst_off, bytes.data() + src_off, esz);
            }
        }
    }
    bytes.swap(tmp);
}

// PyTorch ConvTranspose1d [C_in, C_out, K] -> channels-last [C_out, K, C_in]
void transpose_conv_transpose1d_iok_to_oki_bytes(std::vector<uint8_t>& bytes, DType dt, int64_t cin_c, int64_t cout_c, int64_t k_sz) {
    const size_t esz = (dt == DType::F32) ? 4u : ((dt == DType::F16 || dt == DType::BF16) ? 2u : 0u);
    if (esz == 0u || cout_c <= 0 || cin_c <= 0 || k_sz <= 0) return;
    const size_t expected = static_cast<size_t>(cin_c * cout_c * k_sz) * esz;
    if (bytes.size() < expected) return;
    std::vector<uint8_t> tmp(bytes.size());
    for (int64_t ic = 0; ic < cin_c; ++ic) {
        for (int64_t co = 0; co < cout_c; ++co) {
            for (int64_t k = 0; k < k_sz; ++k) {
                const size_t src_off = static_cast<size_t>((ic * cout_c + co) * k_sz + k) * esz;
                const size_t dst_off = static_cast<size_t>((co * k_sz + k) * cin_c + ic) * esz;
                std::memcpy(tmp.data() + dst_off, bytes.data() + src_off, esz);
            }
        }
    }
    bytes.swap(tmp);
}

} // namespace

nlohmann::json WeightLoadHints::to_json() const {
    nlohmann::json j = nlohmann::json::object();
    j["arch_name"]          = arch_name;
    j["preserve_raw_names"] = preserve_raw_names;
    nlohmann::json jr = nlohmann::json::array();
    for (const auto& r : rules) {
        nlohmann::json obj = {
            {"pattern", r.pattern},
            {"layout", static_cast<int>(r.layout)},
            {"declared_rank", r.declared_rank},
            {"is_optional", r.is_optional},
        };
        if (!r.dim_cfg_keys.empty()) obj["dim_cfg_keys"] = r.dim_cfg_keys;
        jr.push_back(std::move(obj));
    }
    j["rules"] = std::move(jr);
    nlohmann::json jl = nlohmann::json::array();
    for (const auto& lr : layer_rules) {
        jl.push_back({{"prefix_before_idx", lr.prefix_before_idx}, {"cfg_key", lr.cfg_key}});
    }
    j["layer_rules"] = std::move(jl);
    return j;
}

WeightLoadHints WeightLoadHints::from_json(const nlohmann::json& j) {
    WeightLoadHints h;
    if (!j.is_object()) return h;
    h.arch_name          = j.value("arch_name", std::string());
    h.preserve_raw_names = j.value("preserve_raw_names", false);
    if (j.contains("rules") && j["rules"].is_array()) {
        for (const auto& item : j["rules"]) {
            if (!item.is_object()) continue;
            WeightPatternRule r;
            r.pattern       = item.value("pattern", std::string());
            r.layout        = static_cast<WeightLayoutHint>(item.value("layout", 0));
            r.declared_rank = item.value("declared_rank", 0);
            r.is_optional   = item.value("is_optional", false);
            if (item.contains("dim_cfg_keys") && item["dim_cfg_keys"].is_array()) {
                for (const auto& dk : item["dim_cfg_keys"]) {
                    r.dim_cfg_keys.push_back(dk.is_string() ? dk.get<std::string>() : std::string());
                }
            }
            if (!r.pattern.empty()) h.rules.push_back(std::move(r));
        }
    }
    if (j.contains("layer_rules") && j["layer_rules"].is_array()) {
        for (const auto& item : j["layer_rules"]) {
            if (!item.is_object()) continue;
            LayerCountRule lr;
            lr.prefix_before_idx = item.value("prefix_before_idx", std::string());
            lr.cfg_key           = item.value("cfg_key", std::string());
            if (!lr.prefix_before_idx.empty() && !lr.cfg_key.empty()) h.layer_rules.push_back(std::move(lr));
        }
    }
    return h;
}

void WeightLoadHints::merge_from(const WeightLoadHints& other) {
    if (arch_name.empty() && !other.arch_name.empty()) arch_name = other.arch_name;
    if (other.preserve_raw_names) preserve_raw_names = true;
    std::unordered_set<std::string> seen_pat;
    for (const auto& r : rules) seen_pat.insert(r.pattern);
    for (const auto& r : other.rules) {
        if (seen_pat.insert(r.pattern).second) rules.push_back(r);
    }
    std::unordered_set<std::string> seen_lr;
    for (const auto& lr : layer_rules) seen_lr.insert(lr.prefix_before_idx + "\n" + lr.cfg_key);
    for (const auto& lr : other.layer_rules) {
        if (seen_lr.insert(lr.prefix_before_idx + "\n" + lr.cfg_key).second) layer_rules.push_back(lr);
    }
}

namespace {

std::string strip_generic_safetensors_wrapper(const std::string& raw) {
    if (raw.compare(0, 22, "model.diffusion_model.") == 0) return raw.substr(22);
    if (raw.compare(0, 16, "diffusion_model.") == 0)       return raw.substr(16);
    return raw;
}

const WeightPatternRule* find_matching_hint_rule(const WeightLoadHints& hints,
                                                 const std::string&     raw_name,
                                                 std::string&           out_matched_name) {
    if (hints.rules.empty()) return nullptr;
    for (const auto& r : hints.rules) {
        if (oom::match_oom_weight_pattern(r.pattern, raw_name)) {
            out_matched_name = raw_name;
            return &r;
        }
    }
    const std::string stripped = strip_generic_safetensors_wrapper(raw_name);
    if (stripped != raw_name) {
        for (const auto& r : hints.rules) {
            if (oom::match_oom_weight_pattern(r.pattern, stripped)) {
                out_matched_name = stripped;
                return &r;
            }
        }
    }
    return nullptr;
}

bool load_safetensors_reader(DataReader&                 r,
                             int                         max_ctx,
                             ParsedModel&                out,
                             std::string*                err,
                             const std::string&          sibling_dir   = "",
                             bool                        metadata_only = false,
                             const TensorStreamCallback* stream_cb     = nullptr,
                             const WeightLoadHints*      explicit_hints = nullptr) {
    out = ParsedModel{};
    out.format = ModelFileFormat::Safetensors;

    uint64_t header_len = 0;
    if (!r.read_pod(header_len) || header_len < 2 || header_len > 256ULL * 1024ULL * 1024ULL ||
        8ULL + header_len > r.size()) {
        set_err(err, "Invalid Safetensors header length");
        return false;
    }

    std::string hdr_str(static_cast<size_t>(header_len), '\0');
    if (!r.read_exact(hdr_str.data(), static_cast<size_t>(header_len))) {
        set_err(err, "Failed to read Safetensors JSON header");
        return false;
    }

    nlohmann::json hdr;
    try {
        hdr = nlohmann::json::parse(hdr_str);
    } catch (const std::exception& ex) {
        set_err(err, std::string("Invalid Safetensors JSON header: ") + ex.what());
        return false;
    }
    if (!hdr.is_object()) {
        set_err(err, "Safetensors header is not a JSON object");
        return false;
    }

    bool has_llmoo_meta = false;
    nlohmann::json meta_quant_cfg = nlohmann::json::object();
    if (hdr.contains("__metadata__") && hdr["__metadata__"].is_object()) {
        const auto& meta = hdr["__metadata__"];
        if (meta.contains("llmoo.config_json") && meta["llmoo.config_json"].is_string()) {
            try {
                out.cfg = ModelConfig::parse_json(meta["llmoo.config_json"].get<std::string>());
                has_llmoo_meta = true;
            } catch (...) {
            }
        }
        if (meta.contains("llmoo.arch") && meta["llmoo.arch"].is_string() && out.cfg.arch.empty()) {
            out.cfg.arch = meta["llmoo.arch"].get<std::string>();
            out.cfg.set("arch", out.cfg.arch);
        }
        if (out.cfg.arch.empty()) {
            for (const char* mk : {"model_type", "arch", "_class_name"}) {
                if (meta.contains(mk) && meta[mk].is_string() && !meta[mk].get<std::string>().empty()) {
                    nlohmann::json mj = nlohmann::json::object();
                    mj[mk] = meta[mk];
                    ModelConfig mcfg;
                    normalize_hf_config(mcfg, mj);
                    if (!mcfg.arch.empty()) {
                        out.cfg.arch = mcfg.arch;
                        out.cfg.set("arch", out.cfg.arch);
                        break;
                    }
                }
            }
        }
        if (meta.contains("llmoo.vocab_json") && meta["llmoo.vocab_json"].is_string()) {
            try {
                vocab_from_json(nlohmann::json::parse(meta["llmoo.vocab_json"].get<std::string>()), out.vocab);
            } catch (...) {
            }
        }
        if (meta.contains("quantization") && meta["quantization"].is_string()) {
            try {
                meta_quant_cfg = nlohmann::json::parse(meta["quantization"].get<std::string>());
            } catch (...) {
            }
        }
    }

    // Optional sibling HuggingFace config.json if no llmoo metadata embedded
    if (!has_llmoo_meta && !sibling_dir.empty()) {
        std::filesystem::path cfg_path = std::filesystem::path(sibling_dir) / "config.json";
        std::error_code ec;
        if (std::filesystem::exists(cfg_path, ec)) {
            std::ifstream ifs(cfg_path);
            if (ifs.is_open()) {
                try {
                    nlohmann::json j = nlohmann::json::parse(ifs);
                    const int ctx_pad = (max_ctx > 0) ? pad_up_int(std::max(32, max_ctx), 32) : 0;
                    normalize_hf_config(out.cfg, j, ctx_pad);
                } catch (...) {
                }
            }
        }
    }

    if (max_ctx > 0) {
        out.cfg.set("n_ctx", pad_up_int(std::max(32, max_ctx), 32));
    } else if (!out.cfg.has("n_ctx")) {
        out.cfg.set("n_ctx", 512);
    }

    nlohmann::json quant_cfg = meta_quant_cfg;
    if (out.cfg.raw().is_object()) {
        if (out.cfg.raw().contains("quantization") && out.cfg.raw()["quantization"].is_object()) {
            quant_cfg = out.cfg.raw()["quantization"];
        } else if (out.cfg.raw().contains("quantization_config") && out.cfg.raw()["quantization_config"].is_object()) {
            quant_cfg = out.cfg.raw()["quantization_config"];
        }
    }

    // Collect raw tensor names from header for `.oom`-schema-driven WeightLoadHints matching
    std::vector<std::string> hdr_tensor_names;
    std::unordered_set<std::string> hdr_name_set;
    hdr_tensor_names.reserve(hdr.size());
    hdr_name_set.reserve(hdr.size());
    bool hdr_has_ltx_audio = false;
    bool hdr_has_dit_blocks0 = false;
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        hdr_tensor_names.push_back(it.key());
        hdr_name_set.insert(it.key());
        if (it.key().find("audio_patchify_proj.weight") != std::string::npos ||
            it.key().find("audio_attn1.to_q.weight") != std::string::npos) {
            hdr_has_ltx_audio = true;
        }
        if (it.key().compare(0, 9, "blocks.0.") == 0 ||
            it.key().compare(0, 21, "transformer_blocks.0.") == 0) {
            hdr_has_dit_blocks0 = true;
        }
    }

    // Legacy Diffusers / QKV-concat standalone HuggingFace checkpoints (only when no explicit `.oom` hints supplied)
    const bool hints_explicit = (explicit_hints && !explicit_hints->empty());
    const bool is_hf_whisper = !has_llmoo_meta && !hints_explicit &&
                               hdr_name_set.count("model.encoder.conv1.weight") > 0 &&
                               hdr_name_set.count("model.encoder.layers.0.self_attn.q_proj.weight") > 0;
    const bool is_hf_wan = !has_llmoo_meta && !hints_explicit && !is_hf_whisper &&
                           (out.cfg.arch.empty() || out.cfg.arch == "wan_t2v" || out.cfg.arch == "wan") &&
                           hdr_name_set.count("patch_embedding.weight") > 0 &&
                           (hdr_name_set.count("blocks.0.self_attn.q.weight") > 0 ||
                            hdr_name_set.count("blocks.0.attn1.to_q.weight") > 0);
    const bool is_hf_ltx = !has_llmoo_meta && !hints_explicit && !is_hf_whisper && !is_hf_wan && !hdr_has_ltx_audio &&
                           (out.cfg.arch == "ltx_video" ||
                            (hdr_name_set.count("patchify_proj.weight") > 0 &&
                             hdr_name_set.count("transformer_blocks.0.attn1.to_q.weight") > 0) ||
                            (hdr_name_set.count("model.diffusion_model.patchify_proj.weight") > 0 &&
                             hdr_name_set.count("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight") > 0) ||
                            (hdr_name_set.count("diffusion_model.patchify_proj.weight") > 0 &&
                             hdr_name_set.count("diffusion_model.transformer_blocks.0.attn1.to_q.weight") > 0) ||
                            (hdr_name_set.count("proj_in.weight") > 0 &&
                             hdr_name_set.count("transformer_blocks.0.attn1.to_q.weight") > 0 &&
                             (hdr_name_set.count("caption_projection.linear_1.weight") > 0 ||
                              hdr_name_set.count("time_embed.linear.weight") > 0 ||
                              hdr_name_set.count("adaln_single.linear.weight") > 0)));
    const bool is_hf_dit = !has_llmoo_meta && !hints_explicit && !is_hf_whisper && !is_hf_wan && !is_hf_ltx &&
                           hdr_has_dit_blocks0 &&
                           (out.cfg.arch.empty() || out.cfg.arch == "image_gen" || out.cfg.arch == "dit") &&
                           (hdr_name_set.count("patch_embed.proj.weight") > 0 ||
                            hdr_name_set.count("x_embedder.proj.weight") > 0 ||
                            hdr_name_set.count("pos_embed.proj.weight") > 0);

    WeightLoadHints active_hints;
    bool            has_oom_hints = false;
    if (hints_explicit) {
        active_hints  = *explicit_hints;
        has_oom_hints = true;
        if (out.cfg.arch.empty() && !active_hints.arch_name.empty()) {
            out.cfg.arch = active_hints.arch_name;
            out.cfg.set("arch", out.cfg.arch);
        }
    } else if (!has_llmoo_meta && !is_hf_whisper && !is_hf_wan && !is_hf_ltx && !is_hf_dit) {
        std::string matched_arch = out.cfg.arch;
        if (oom::auto_match_oom_weight_load_hints(hdr_tensor_names, matched_arch, active_hints)) {
            has_oom_hints = true;
            if (out.cfg.arch.empty() && !matched_arch.empty()) {
                out.cfg.arch = matched_arch;
                out.cfg.set("arch", out.cfg.arch);
            }
        }
    }

    const bool do_hf_norm = !has_llmoo_meta &&
                            !is_hf_whisper && !is_hf_wan && !is_hf_ltx && !is_hf_dit &&
                            !(has_oom_hints && active_hints.preserve_raw_names) &&
                            should_normalize_hf_names(out.cfg.arch);
    bool hf_has_input_ln   = false;
    bool hf_has_pre_ffw_ln = false;
    if (do_hf_norm) {
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            if (it.key().find(".input_layernorm.") != std::string::npos ||
                it.key().find(".attention_norm.") != std::string::npos ||
                it.key().find(".ln_1.") != std::string::npos) {
                hf_has_input_ln = true;
            }
            if (it.key().find(".pre_feedforward_layernorm.") != std::string::npos) {
                hf_has_pre_ffw_ln = true;
            }
        }
    }
    const uint64_t data_base = 8ULL + header_len;

    struct StEntry {
        std::string          raw_name;
        std::string          name;
        DType                dtype       = DType::F32;
        bool                 is_u32      = false;
        bool                 is_i32      = false;
        bool                 is_fp8_e4m3 = false;
        bool                 is_fp8_e5m2 = false;
        std::vector<int64_t> st_shape;
        std::vector<int64_t> dims;
        uint64_t             begin = 0;
        uint64_t             end   = 0;
    };
    std::vector<StEntry> entries;
    std::unordered_map<std::string, size_t> raw_name_to_idx;

    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& obj = it.value();
        if (!obj.is_object() || !obj.contains("dtype") || !obj.contains("shape") || !obj.contains("data_offsets")) {
            set_err(err, "Malformed Safetensors entry for '" + it.key() + "'");
            return false;
        }
        const std::string dt_str = obj["dtype"].get<std::string>();
        // Skip embedded byte/bool asset blobs (e.g., tokenizer_json / hf_asset__* U8 tensors in LTX-2.5 TE)
        if (dt_str == "U8" || dt_str == "uint8" || dt_str == "I8" || dt_str == "int8" ||
            dt_str == "BOOL" || dt_str == "bool") {
            continue;
        }
        const bool is_u32      = (dt_str == "U32" || dt_str == "uint32");
        const bool is_i32      = (dt_str == "I32" || dt_str == "int32");
        const bool is_fp8_e4m3 = (dt_str == "F8_E4M3" || dt_str == "F8_E4M3FN" || dt_str == "float8_e4m3fn");
        const bool is_fp8_e5m2 = (dt_str == "F8_E5M2" || dt_str == "float8_e5m2");
        const DType dt         = (is_fp8_e4m3 || is_fp8_e5m2) ? DType::F16 : parse_dtype_str(dt_str);
        if (dt == DType::UNKNOWN) {
            set_err(err, "Unsupported Safetensors dtype '" + dt_str + "' for tensor '" + it.key() + "'");
            return false;
        }
        std::vector<int64_t> st_shape;
        for (const auto& d : obj["shape"]) st_shape.push_back(d.get<int64_t>());
        // Convert PyTorch/Safetensors row-major shape [out, in] -> llmoo convention [in, out]
        std::vector<int64_t> llmoo_dims = st_shape;
        if (llmoo_dims.empty()) {
            llmoo_dims.push_back(1);
        } else if (llmoo_dims.size() >= 2) {
            std::reverse(llmoo_dims.begin(), llmoo_dims.end());
        }
        const auto& offs = obj["data_offsets"];
        if (!offs.is_array() || offs.size() != 2) {
            set_err(err, "Invalid data_offsets for Safetensors tensor '" + it.key() + "'");
            return false;
        }
        const uint64_t beg = offs[0].get<uint64_t>();
        const uint64_t end = offs[1].get<uint64_t>();
        if (end < beg || data_base + end > r.size()) {
            set_err(err, "Out-of-bounds Safetensors offsets for '" + it.key() + "'");
            return false;
        }
        StEntry e;
        e.raw_name    = it.key();
        e.name        = do_hf_norm ? normalize_hf_tensor_name(it.key(), out.cfg.arch, hf_has_input_ln, hf_has_pre_ffw_ln)
                                   : it.key();
        e.dtype       = dt;
        e.is_u32      = is_u32;
        e.is_i32      = is_i32;
        e.is_fp8_e4m3 = is_fp8_e4m3;
        e.is_fp8_e5m2 = is_fp8_e5m2;
        e.st_shape    = std::move(st_shape);
        e.dims        = std::move(llmoo_dims);
        e.begin       = beg;
        e.end         = end;
        raw_name_to_idx[e.raw_name] = entries.size();
        entries.push_back(std::move(e));
    }

    // Detect MLX affine, GPTQ/AWQ, Per-Expert 3D MoE Packing, FP8 scale-inv, & Whisper/DiT QKV concat groups
    struct PairedWorkItem {
        enum class Kind : uint8_t {
            Plain, MlxAffine, GptqAwq, PackExperts3D, Fp8Dequant, ConcatQkv,
            WhisperConv1d, Flatten4D, FlattenNDTo2D, FlattenTo1D,
            Conv3dChannelsLast, Conv2dChannelsLast, Conv1dChannelsLast, ConvTranspose1dChannelsLast
        };
        Kind                kind          = Kind::Plain;
        size_t              w_idx         = 0;
        size_t              s_idx         = 0;
        size_t              b_idx         = 0;
        int                 z_idx         = -1; // optional qzeros (GPTQ/AWQ) or weight_scale_inv (FP8)
        int                 g_idx         = -1; // optional g_idx (GPTQ desc_act)
        int                 q_idx         = -1;
        int                 k_idx         = -1;
        int                 v_idx         = -1;
        std::vector<size_t> exp_indices;        // PackExperts3D: [e_0, ..., e_{E-1}] entry indices
        std::vector<int>    exp_scale_indices;  // PackExperts3D (optional FP8 scale entry index per expert)
        std::string         out_name;
        int                 bits          = 8;
        int                 group_size    = 64;
        bool                is_awq        = false;
        bool                gptq_plus_one = true;
        uint64_t            sort_off      = 0;
    };
    std::vector<bool> consumed(entries.size(), false);
    std::vector<PairedWorkItem> work;
    work.reserve(entries.size() + 8);

    // 1. MLX affine triplets: (base.weight [U32], base.scales, base.biases)
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (!e.is_u32 || !ends_with_str(e.raw_name, ".weight")) continue;
        const std::string base = strip_suffix_str(e.raw_name, ".weight");
        auto sit = raw_name_to_idx.find(base + ".scales");
        auto bit = raw_name_to_idx.find(base + ".biases");
        if (sit == raw_name_to_idx.end() || bit == raw_name_to_idx.end()) continue;
        const auto& se = entries[sit->second];
        const auto& be = entries[bit->second];
        if (se.dtype != DType::BF16 && se.dtype != DType::F16 && se.dtype != DType::F32) continue;
        if (be.dtype != se.dtype) continue;
        int bits = 0, gs = 0;
        if (!resolve_mlx_affine_params(quant_cfg, base, e.st_shape, se.st_shape, bits, gs)) continue;

        consumed[i]           = true;
        consumed[sit->second] = true;
        consumed[bit->second] = true;
        PairedWorkItem item;
        item.kind       = PairedWorkItem::Kind::MlxAffine;
        item.w_idx      = i;
        item.s_idx      = sit->second;
        item.b_idx      = bit->second;
        item.out_name   = e.name;
        item.bits       = bits;
        item.group_size = gs;
        item.sort_off   = e.begin;
        work.push_back(std::move(item));
    }

    // 1b. GPTQ / AWQ 4-bit / 8-bit packed Safetensors:
    //     (base.qweight [I32/U32], base.scales [F16/BF16/F32], optional base.qzeros [I32/U32], optional base.g_idx [I32])
    {
        std::string q_method;
        int cfg_bits = 0;
        int cfg_gs   = 0;
        bool cfg_gptq_v2 = false;
        if (quant_cfg.is_object()) {
            if (quant_cfg.contains("quant_method") && quant_cfg["quant_method"].is_string()) {
                q_method = to_lower(quant_cfg["quant_method"].get<std::string>());
            }
            if (quant_cfg.contains("bits") && quant_cfg["bits"].is_number_integer()) {
                cfg_bits = quant_cfg["bits"].get<int>();
            } else if (quant_cfg.contains("w_bit") && quant_cfg["w_bit"].is_number_integer()) {
                cfg_bits = quant_cfg["w_bit"].get<int>();
            }
            if (quant_cfg.contains("group_size") && quant_cfg["group_size"].is_number_integer()) {
                cfg_gs = quant_cfg["group_size"].get<int>();
            } else if (quant_cfg.contains("q_group_size") && quant_cfg["q_group_size"].is_number_integer()) {
                cfg_gs = quant_cfg["q_group_size"].get<int>();
            }
            if (quant_cfg.contains("checkpoint_format") && quant_cfg["checkpoint_format"].is_string()) {
                cfg_gptq_v2 = (to_lower(quant_cfg["checkpoint_format"].get<std::string>()) == "gptq_v2");
            }
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            if (consumed[i]) continue;
            const auto& e = entries[i];
            if (!(e.is_i32 || e.is_u32) || e.st_shape.size() != 2 || !ends_with_str(e.raw_name, ".qweight")) continue;
            const std::string base = strip_suffix_str(e.raw_name, ".qweight");
            auto sit = raw_name_to_idx.find(base + ".scales");
            if (sit == raw_name_to_idx.end() || consumed[sit->second]) continue;
            const auto& se = entries[sit->second];
            if (se.st_shape.size() != 2) continue;
            if (se.dtype != DType::F16 && se.dtype != DType::BF16 && se.dtype != DType::F32) continue;

            const int64_t n_groups = se.st_shape[0];
            const int64_t out_f    = se.st_shape[1];
            const int64_t qw0      = e.st_shape[0];
            const int64_t qw1      = e.st_shape[1];
            if (n_groups <= 0 || out_f <= 0 || qw0 <= 0 || qw1 <= 0) continue;

            auto zit = raw_name_to_idx.find(base + ".qzeros");
            const bool has_z = (zit != raw_name_to_idx.end() && !consumed[zit->second] &&
                                (entries[zit->second].is_i32 || entries[zit->second].is_u32) &&
                                entries[zit->second].st_shape.size() == 2 &&
                                entries[zit->second].st_shape[0] == n_groups);
            auto git = raw_name_to_idx.find(base + ".g_idx");
            const bool has_g = (git != raw_name_to_idx.end() && !consumed[git->second] &&
                                (entries[git->second].is_i32 || entries[git->second].is_u32) &&
                                entries[git->second].st_shape.size() == 1);

            bool is_awq = false;
            int  bits   = cfg_bits;
            int64_t in_f = 0;

            if (qw1 == out_f && q_method != "awq") {
                // GPTQ: qweight [in_f / pack_factor, out_f]
                is_awq = false;
                if (bits != 4 && bits != 8) {
                    if (has_z && entries[zit->second].st_shape[1] > 0 &&
                        (out_f % entries[zit->second].st_shape[1]) == 0) {
                        const int64_t pf = out_f / entries[zit->second].st_shape[1];
                        if (pf == 8) bits = 4;
                        else if (pf == 4) bits = 8;
                    }
                    if (bits != 4 && bits != 8 && has_g && entries[git->second].st_shape[0] > 0 &&
                        (entries[git->second].st_shape[0] % qw0) == 0) {
                        const int64_t pf = entries[git->second].st_shape[0] / qw0;
                        if (pf == 8) bits = 4;
                        else if (pf == 4) bits = 8;
                    }
                    if (bits != 4 && bits != 8) bits = 4;
                }
                const int64_t pf = 32 / bits;
                in_f = qw0 * pf;
            } else if ((out_f % qw1) == 0 && (out_f / qw1 == 8 || out_f / qw1 == 4)) {
                // AWQ: qweight [in_f, out_f / pack_factor]
                is_awq = true;
                const int64_t pf = out_f / qw1;
                bits = static_cast<int>(32 / pf);
                in_f = qw0;
            } else {
                continue;
            }

            if ((bits != 4 && bits != 8) || in_f <= 0 || (in_f % n_groups) != 0) continue;
            const int gs = static_cast<int>(in_f / n_groups);
            if (cfg_gs > 0 && cfg_gs != gs) continue;
            if (has_z) {
                const int64_t pf = 32 / bits;
                if (entries[zit->second].st_shape[1] * pf != out_f) continue;
            }
            if (has_g && entries[git->second].st_shape[0] != in_f) continue;

            consumed[i]           = true;
            consumed[sit->second] = true;
            if (has_z) consumed[zit->second] = true;
            if (has_g) consumed[git->second] = true;

            const std::string raw_w_name = base + ".weight";
            PairedWorkItem item;
            item.kind          = PairedWorkItem::Kind::GptqAwq;
            item.w_idx         = i;
            item.s_idx         = sit->second;
            item.z_idx         = has_z ? static_cast<int>(zit->second) : -1;
            item.g_idx         = has_g ? static_cast<int>(git->second) : -1;
            item.out_name      = do_hf_norm
                                     ? normalize_hf_tensor_name(raw_w_name, out.cfg.arch, hf_has_input_ln, hf_has_pre_ffw_ln)
                                     : raw_w_name;
            item.bits          = bits;
            item.group_size    = gs;
            item.is_awq        = is_awq;
            item.gptq_plus_one = (!is_awq && !cfg_gptq_v2);
            item.sort_off      = e.begin;
            work.push_back(std::move(item));
        }
    }

    // 1b-2. Pack per-expert 2D HF weights (mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight,
    //       block_sparse_moe.experts.{e}.{w1,w3,w2}.weight, etc.) into 3D [n_experts, in, out]
    //       blk.{l}.ffn_{gate,up,down}_exps.weight!
    if (do_hf_norm) {
        std::map<std::pair<int, int>, std::vector<std::pair<int, size_t>>> exp_groups;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (consumed[i]) continue;
            const auto& e = entries[i];
            if (e.is_u32 || e.is_i32 || e.st_shape.size() != 2) continue;
            if (!e.is_fp8_e4m3 && !e.is_fp8_e5m2 &&
                e.dtype != DType::F32 && e.dtype != DType::F16 && e.dtype != DType::BF16) {
                continue;
            }
            int l_idx = -1, exp_idx = -1, proj_kind = -1;
            if (parse_hf_expert_2d_entry(e.raw_name, l_idx, exp_idx, proj_kind)) {
                exp_groups[{l_idx, proj_kind}].push_back({exp_idx, i});
            }
        }
        const int cfg_n_exp = out.cfg.get_int("n_experts", 0);
        for (auto& [lk, vec] : exp_groups) {
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            const int n_exp = static_cast<int>(vec.size());
            if (cfg_n_exp > 0 && n_exp != cfg_n_exp) continue;
            bool valid = true;
            const auto& e0 = entries[vec[0].second];
            const bool e0_fp8 = (e0.is_fp8_e4m3 || e0.is_fp8_e5m2);
            if (e0.st_shape[0] <= 0 || e0.st_shape[1] <= 0) continue;
            for (int k = 0; k < n_exp; ++k) {
                if (vec[static_cast<size_t>(k)].first != k) { valid = false; break; }
                const auto& ek = entries[vec[static_cast<size_t>(k)].second];
                const bool ek_fp8 = (ek.is_fp8_e4m3 || ek.is_fp8_e5m2);
                if (ek.st_shape != e0.st_shape || ek_fp8 != e0_fp8 ||
                    (!e0_fp8 && ek.dtype != e0.dtype) ||
                    (e0_fp8 && ek.is_fp8_e5m2 != e0.is_fp8_e5m2)) {
                    valid = false;
                    break;
                }
            }
            if (!valid) continue;

            PairedWorkItem item;
            item.kind = PairedWorkItem::Kind::PackExperts3D;
            item.exp_indices.reserve(static_cast<size_t>(n_exp));
            if (e0_fp8) item.exp_scale_indices.assign(static_cast<size_t>(n_exp), -1);
            for (int k = 0; k < n_exp; ++k) {
                const size_t idx_k = vec[static_cast<size_t>(k)].second;
                consumed[idx_k] = true;
                item.exp_indices.push_back(idx_k);
                if (e0_fp8 && ends_with_str(entries[idx_k].raw_name, ".weight")) {
                    const std::string base = strip_suffix_str(entries[idx_k].raw_name, ".weight");
                    for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale_inv"}) {
                        auto sit = raw_name_to_idx.find(base + suf);
                        if (sit != raw_name_to_idx.end() && !consumed[sit->second] &&
                            !entries[sit->second].is_fp8_e4m3 && !entries[sit->second].is_fp8_e5m2 &&
                            (entries[sit->second].dtype == DType::F32 ||
                             entries[sit->second].dtype == DType::F16 ||
                             entries[sit->second].dtype == DType::BF16)) {
                            consumed[sit->second] = true;
                            item.exp_scale_indices[static_cast<size_t>(k)] = static_cast<int>(sit->second);
                            break;
                        }
                    }
                }
            }
            const char* proj_suf = (lk.second == 0) ? "ffn_gate_exps.weight"
                                 : ((lk.second == 1) ? "ffn_up_exps.weight" : "ffn_down_exps.weight");
            item.out_name = "blk." + std::to_string(lk.first) + "." + proj_suf;
            item.sort_off = e0.begin;
            work.push_back(std::move(item));
        }
    }

    // 1c. FP8 (F8_E4M3 / F8_E5M2) weights with optional weight_scale_inv / weight_scale -> clean F16
    for (size_t i = 0; i < entries.size(); ++i) {
        if (consumed[i]) continue;
        const auto& e = entries[i];
        if (!e.is_fp8_e4m3 && !e.is_fp8_e5m2) continue;

        int sc_idx = -1;
        if (ends_with_str(e.raw_name, ".weight")) {
            const std::string base = strip_suffix_str(e.raw_name, ".weight");
            for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale_inv"}) {
                auto sit = raw_name_to_idx.find(base + suf);
                if (sit != raw_name_to_idx.end() && !consumed[sit->second] &&
                    !entries[sit->second].is_fp8_e4m3 && !entries[sit->second].is_fp8_e5m2 &&
                    (entries[sit->second].dtype == DType::F32 ||
                     entries[sit->second].dtype == DType::F16 ||
                     entries[sit->second].dtype == DType::BF16)) {
                    sc_idx = static_cast<int>(sit->second);
                    break;
                }
            }
        }
        consumed[i] = true;
        if (sc_idx >= 0) consumed[static_cast<size_t>(sc_idx)] = true;

        PairedWorkItem item;
        item.kind     = PairedWorkItem::Kind::Fp8Dequant;
        item.w_idx    = i;
        item.z_idx    = sc_idx;
        item.out_name = e.name;
        item.sort_off = e.begin;
        work.push_back(std::move(item));
    }

    // 2. HF Whisper encoder self_attn.{q,k,v}_proj -> encoder.blocks.{l}.attn.qkv.{weight,bias}
    if (is_hf_whisper) {
        int max_enc_l = -1;
        for (const auto& e : entries) {
            int l = -1;
            std::string rest;
            if (parse_layer_prefix(e.raw_name, "model.encoder.layers.", l, rest)) {
                max_enc_l = std::max(max_enc_l, l);
            }
        }
        for (int l = 0; l <= max_enc_l; ++l) {
            const std::string src_pfx = "model.encoder.layers." + std::to_string(l) + ".self_attn.";
            const std::string dst_pfx = "encoder.blocks." + std::to_string(l) + ".attn.qkv.";
            auto iq = raw_name_to_idx.find(src_pfx + "q_proj.weight");
            auto ik = raw_name_to_idx.find(src_pfx + "k_proj.weight");
            auto iv = raw_name_to_idx.find(src_pfx + "v_proj.weight");
            if (iq != raw_name_to_idx.end() && ik != raw_name_to_idx.end() && iv != raw_name_to_idx.end() &&
                !consumed[iq->second] && !consumed[ik->second] && !consumed[iv->second] &&
                entries[iq->second].dtype == entries[ik->second].dtype &&
                entries[iq->second].dtype == entries[iv->second].dtype) {
                consumed[iq->second] = consumed[ik->second] = consumed[iv->second] = true;
                PairedWorkItem item;
                item.kind     = PairedWorkItem::Kind::ConcatQkv;
                item.q_idx    = static_cast<int>(iq->second);
                item.k_idx    = static_cast<int>(ik->second);
                item.v_idx    = static_cast<int>(iv->second);
                item.out_name = dst_pfx + "weight";
                item.sort_off = entries[iq->second].begin;
                work.push_back(std::move(item));
            }
            auto bq = raw_name_to_idx.find(src_pfx + "q_proj.bias");
            auto bk = raw_name_to_idx.find(src_pfx + "k_proj.bias");
            auto bv = raw_name_to_idx.find(src_pfx + "v_proj.bias");
            if (bq != raw_name_to_idx.end() && bv != raw_name_to_idx.end() &&
                !consumed[bq->second] && !consumed[bv->second]) {
                consumed[bq->second] = true;
                consumed[bv->second] = true;
                int k_i = -1;
                if (bk != raw_name_to_idx.end() && !consumed[bk->second]) {
                    consumed[bk->second] = true;
                    k_i = static_cast<int>(bk->second);
                }
                PairedWorkItem item;
                item.kind     = PairedWorkItem::Kind::ConcatQkv;
                item.q_idx    = static_cast<int>(bq->second);
                item.k_idx    = k_i; // -1 => zero-fill K bias (OpenAI Whisper omits k_proj.bias)
                item.v_idx    = static_cast<int>(bv->second);
                item.out_name = dst_pfx + "bias";
                item.sort_off = entries[bq->second].begin;
                work.push_back(std::move(item));
            }
        }
    }

    // 3. HF DiT / Sana / PixArt separate attn1.{to_q,to_k,to_v} -> dit.blk.{l}.attn.qkv.{weight,bias}
    if (is_hf_dit) {
        int max_blk = -1;
        const char* blk_pfx = "blocks.";
        for (const auto& e : entries) {
            int l = -1;
            std::string rest;
            if (parse_layer_prefix(e.raw_name, "transformer_blocks.", l, rest)) {
                blk_pfx = "transformer_blocks.";
                max_blk = std::max(max_blk, l);
            } else if (parse_layer_prefix(e.raw_name, "blocks.", l, rest)) {
                max_blk = std::max(max_blk, l);
            }
        }
        for (int l = 0; l <= max_blk; ++l) {
            const std::string src_pfx = std::string(blk_pfx) + std::to_string(l) + ".attn1.";
            const std::string dst_pfx = "dit.blk." + std::to_string(l) + ".attn.qkv.";
            for (const char* suf : {"weight", "bias"}) {
                auto iq = raw_name_to_idx.find(src_pfx + "to_q." + suf);
                auto ik = raw_name_to_idx.find(src_pfx + "to_k." + suf);
                auto iv = raw_name_to_idx.find(src_pfx + "to_v." + suf);
                if (iq != raw_name_to_idx.end() && ik != raw_name_to_idx.end() && iv != raw_name_to_idx.end() &&
                    !consumed[iq->second] && !consumed[ik->second] && !consumed[iv->second] &&
                    entries[iq->second].dtype == entries[ik->second].dtype &&
                    entries[iq->second].dtype == entries[iv->second].dtype) {
                    consumed[iq->second] = consumed[ik->second] = consumed[iv->second] = true;
                    PairedWorkItem item;
                    item.kind     = PairedWorkItem::Kind::ConcatQkv;
                    item.q_idx    = static_cast<int>(iq->second);
                    item.k_idx    = static_cast<int>(ik->second);
                    item.v_idx    = static_cast<int>(iv->second);
                    item.out_name = dst_pfx + suf;
                    item.sort_off = entries[iq->second].begin;
                    work.push_back(std::move(item));
                }
            }
        }
    }

    // 4. Remaining individual tensors (applying Whisper / DiT normalization when active)
    bool has_whisper_proj_out = false;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (consumed[i]) continue;
        const auto& e = entries[i];
        PairedWorkItem item;
        item.w_idx    = i;
        item.sort_off = e.begin;
        if (is_hf_whisper) {
            item.out_name = normalize_hf_whisper_name(e.raw_name);
            if (item.out_name == "decoder.proj_out.weight") has_whisper_proj_out = true;
            if ((item.out_name == "encoder.conv1.weight" || item.out_name == "encoder.conv2.weight") &&
                e.st_shape.size() == 3) {
                item.kind = PairedWorkItem::Kind::WhisperConv1d;
            }
        } else if (is_hf_wan) {
            bool flatten_nd = false;
            bool flatten_1d = false;
            item.out_name = normalize_hf_wan_name(e.raw_name, flatten_nd, flatten_1d);
            if (flatten_nd && e.st_shape.size() >= 3u) {
                item.kind = PairedWorkItem::Kind::FlattenNDTo2D;
            } else if (flatten_1d && e.st_shape.size() >= 2u) {
                item.kind = PairedWorkItem::Kind::FlattenTo1D;
            }
        } else if (is_hf_ltx) {
            bool flatten_nd = false;
            bool flatten_1d = false;
            item.out_name = normalize_ltx_tensor_name(e.raw_name, flatten_nd, flatten_1d);
            if (flatten_nd && e.st_shape.size() >= 3u) {
                item.kind = PairedWorkItem::Kind::FlattenNDTo2D;
            } else if (flatten_1d && e.st_shape.size() >= 2u) {
                item.kind = PairedWorkItem::Kind::FlattenTo1D;
            }
        } else if (is_hf_dit) {
            bool flatten4d = false;
            item.out_name = normalize_hf_dit_name(e.raw_name, flatten4d);
            if (flatten4d && e.st_shape.size() == 4) {
                item.kind = PairedWorkItem::Kind::Flatten4D;
            }
        } else {
            item.out_name = e.name;
            // `.oom`-schema-driven layout selection (zero model-name or tensor-substring hardcoding!)
            std::string matched_name;
            const WeightPatternRule* rule = has_oom_hints
                                                ? find_matching_hint_rule(active_hints, e.raw_name, matched_name)
                                                : nullptr;
            if (rule) {
                if (!do_hf_norm) item.out_name = matched_name;
                if (!has_llmoo_meta && !e.is_u32 && !e.is_i32 &&
                    (e.dtype == DType::F32 || e.dtype == DType::F16 || e.dtype == DType::BF16)) {
                    switch (rule->layout) {
                        case WeightLayoutHint::Conv3D:
                            if (e.st_shape.size() == 5u) item.kind = PairedWorkItem::Kind::Conv3dChannelsLast;
                            break;
                        case WeightLayoutHint::Conv2D:
                            if (e.st_shape.size() == 4u) item.kind = PairedWorkItem::Kind::Conv2dChannelsLast;
                            break;
                        case WeightLayoutHint::Conv1D:
                            if (e.st_shape.size() == 3u) item.kind = PairedWorkItem::Kind::Conv1dChannelsLast;
                            break;
                        case WeightLayoutHint::ConvTranspose1D:
                            if (e.st_shape.size() == 3u) item.kind = PairedWorkItem::Kind::ConvTranspose1dChannelsLast;
                            break;
                        case WeightLayoutHint::Rank2FlattenND:
                            if (e.st_shape.size() >= 3u) item.kind = PairedWorkItem::Kind::FlattenNDTo2D;
                            break;
                        case WeightLayoutHint::Rank1Flatten:
                            if (e.st_shape.size() >= 2u) item.kind = PairedWorkItem::Kind::FlattenTo1D;
                            break;
                        case WeightLayoutHint::Plain:
                        case WeightLayoutHint::Auto:
                        default:
                            break;
                    }
                }
            } else {
                // Also strip generic wrapper prefix for auxiliary tensors in wrapper-prefixed checkpoints
                if (has_oom_hints && active_hints.preserve_raw_names && !do_hf_norm) {
                    const std::string st = strip_generic_safetensors_wrapper(e.raw_name);
                    if (st != e.raw_name) item.out_name = st;
                }
                // Pure rank-based fallback when no `.oom` schema rule matched (5D->Conv3D, 4D->Conv2D)
                if (!has_llmoo_meta && !e.is_u32 && !e.is_i32 &&
                    (e.dtype == DType::F32 || e.dtype == DType::F16 || e.dtype == DType::BF16) &&
                    ends_with_str(e.raw_name, ".weight")) {
                    if (e.st_shape.size() == 5u) {
                        item.kind = PairedWorkItem::Kind::Conv3dChannelsLast;
                    } else if (e.st_shape.size() == 4u) {
                        item.kind = PairedWorkItem::Kind::Conv2dChannelsLast;
                    }
                }
            }
        }
        work.push_back(std::move(item));
    }

    // OpenAI Whisper ties proj_out.weight to model.decoder.embed_tokens.weight when absent
    if (is_hf_whisper && !has_whisper_proj_out) {
        auto eit = raw_name_to_idx.find("model.decoder.embed_tokens.weight");
        if (eit != raw_name_to_idx.end()) {
            PairedWorkItem item;
            item.kind     = PairedWorkItem::Kind::Plain;
            item.w_idx    = eit->second;
            item.out_name = "decoder.proj_out.weight";
            item.sort_off = entries[eit->second].begin;
            work.push_back(std::move(item));
        }
    }

    // Preserve file data order for sequential disk reads
    std::sort(work.begin(), work.end(),
              [](const PairedWorkItem& a, const PairedWorkItem& b) { return a.sort_off < b.sort_off; });

    auto read_slice = [&](const StEntry& e, std::vector<uint8_t>& dst) -> bool {
        const size_t nbytes = static_cast<size_t>(e.end - e.begin);
        dst.resize(nbytes);
        if (nbytes == 0) return true;
        if (!r.seek(static_cast<size_t>(data_base + e.begin)) ||
            !r.read_exact(dst.data(), nbytes)) {
            set_err(err, "Failed to read Safetensors payload for '" + e.raw_name + "'");
            return false;
        }
        return true;
    };

    if (!stream_cb) out.tensors.reserve(work.size());
    out.weight_shapes.clear();
    out.weight_shapes.reserve(work.size());

    for (const auto& item : work) {
        RawTensorData td;
        td.name = item.out_name;
        size_t total_storage_bytes = 0;

        if (item.kind == PairedWorkItem::Kind::MlxAffine) {
            const auto& we = entries[item.w_idx];
            const auto& se = entries[item.s_idx];
            const auto& be = entries[item.b_idx];
            const size_t nd = we.st_shape.size();
            const int64_t out_f = we.st_shape[nd - 2];
            const int64_t in_f  = se.st_shape[nd - 1] * static_cast<int64_t>(item.group_size);
            if (nd == 2) {
                td.dims = {in_f, out_f};
            } else {
                td.dims.reserve(nd);
                td.dims.push_back(in_f);
                td.dims.push_back(out_f);
                for (int d = static_cast<int>(nd) - 3; d >= 0; --d) {
                    td.dims.push_back(we.st_shape[static_cast<size_t>(d)]);
                }
            }
            td.dtype                  = (item.bits <= 4) ? DType::Q4_0 : DType::Q8_0;
            td.mlx_affine.enabled     = true;
            td.mlx_affine.bits        = item.bits;
            td.mlx_affine.group_size  = item.group_size;
            td.mlx_affine.scale_dtype = se.dtype;

            const size_t w_bytes = static_cast<size_t>(we.end - we.begin);
            const size_t s_bytes = static_cast<size_t>(se.end - se.begin);
            const size_t b_bytes = static_cast<size_t>(be.end - be.begin);
            total_storage_bytes  = w_bytes + s_bytes + b_bytes;

            if (!metadata_only) {
                if (!read_slice(we, td.bytes) ||
                    !read_slice(se, td.mlx_affine.scales) ||
                    !read_slice(be, td.mlx_affine.biases)) {
                    return false;
                }
            }
        } else if (item.kind == PairedWorkItem::Kind::GptqAwq) {
            const auto& we = entries[item.w_idx];
            const auto& se = entries[item.s_idx];
            const int64_t n_groups    = se.st_shape[0];
            const int64_t out_f       = se.st_shape[1];
            const int64_t in_f        = n_groups * static_cast<int64_t>(item.group_size);
            const int     bits        = item.bits;
            const int     pf          = 32 / bits;
            const uint32_t qmask      = (bits == 4) ? 0x0Fu : 0xFFu;
            const size_t  u32_per_row = static_cast<size_t>(in_f / pf);
            const size_t  sc_elem_b   = (se.dtype == DType::F32) ? 4u : 2u;
            const size_t  w_bytes     = static_cast<size_t>(out_f) * u32_per_row * sizeof(uint32_t);
            const size_t  sc_bytes    = static_cast<size_t>(out_f * n_groups) * sc_elem_b;

            td.dims                   = {in_f, out_f};
            td.dtype                  = (bits <= 4) ? DType::Q4_0 : DType::Q8_0;
            td.mlx_affine.enabled     = true;
            td.mlx_affine.bits        = bits;
            td.mlx_affine.group_size  = item.group_size;
            td.mlx_affine.scale_dtype = se.dtype;
            total_storage_bytes       = w_bytes + sc_bytes + sc_bytes;

            if (!metadata_only) {
                std::vector<uint8_t> qw_raw, sc_raw, qz_raw, gidx_raw;
                if (!read_slice(we, qw_raw) || !read_slice(se, sc_raw)) return false;
                if (item.z_idx >= 0 && !read_slice(entries[static_cast<size_t>(item.z_idx)], qz_raw)) return false;
                if (item.g_idx >= 0 && !read_slice(entries[static_cast<size_t>(item.g_idx)], gidx_raw)) return false;

                auto read_scalar = [](const uint8_t* ptr, size_t idx, DType sdt) -> float {
                    if (sdt == DType::F16)  return fp16_bits_to_f32(read_u16_le(ptr + idx * 2u));
                    if (sdt == DType::BF16) return bf16_bits_to_f32(read_u16_le(ptr + idx * 2u));
                    float v = 0.0f;
                    std::memcpy(&v, ptr + idx * 4u, 4u);
                    return v;
                };
                auto write_scalar = [](uint8_t* ptr, size_t idx, DType sdt, float val) {
                    if (sdt == DType::F16) {
                        const uint16_t h = f32_to_fp16_bits(val);
                        std::memcpy(ptr + idx * 2u, &h, 2u);
                    } else if (sdt == DType::BF16) {
                        const uint16_t h = f32_to_bf16_bits(val);
                        std::memcpy(ptr + idx * 2u, &h, 2u);
                    } else {
                        std::memcpy(ptr + idx * 4u, &val, 4u);
                    }
                };

                static constexpr int kAwqUnpack4[8] = {0, 4, 1, 5, 2, 6, 3, 7};
                auto unpack_q = [&](int64_t o, int64_t k) -> uint32_t {
                    if (item.is_awq) {
                        const size_t w_idx_u = static_cast<size_t>(k * (out_f / pf) + (o / pf));
                        const uint32_t word  = read_u32_le(qw_raw.data() + w_idx_u * 4u);
                        const int sub        = static_cast<int>(o % pf);
                        const int sh         = (bits == 4) ? (kAwqUnpack4[sub] * 4) : (sub * 8);
                        return (word >> static_cast<uint32_t>(sh)) & qmask;
                    }
                    const size_t w_idx_u = static_cast<size_t>((k / pf) * out_f + o);
                    const uint32_t word  = read_u32_le(qw_raw.data() + w_idx_u * 4u);
                    const int sh         = static_cast<int>((k % pf) * bits);
                    return (word >> static_cast<uint32_t>(sh)) & qmask;
                };
                auto unpack_zero = [&](int64_t g, int64_t o) -> uint32_t {
                    if (qz_raw.empty()) return static_cast<uint32_t>(1u << (bits - 1));
                    const size_t z_idx_u = static_cast<size_t>(g * (out_f / pf) + (o / pf));
                    const uint32_t word  = read_u32_le(qz_raw.data() + z_idx_u * 4u);
                    const int sub        = static_cast<int>(o % pf);
                    const int sh         = (item.is_awq && bits == 4) ? (kAwqUnpack4[sub] * 4) : (sub * bits);
                    const uint32_t raw_z = (word >> static_cast<uint32_t>(sh)) & qmask;
                    return raw_z + (item.gptq_plus_one ? 1u : 0u);
                };

                bool non_trivial_gidx = false;
                std::vector<int32_t> gidx_vec;
                if (!gidx_raw.empty() && gidx_raw.size() >= static_cast<size_t>(in_f) * 4u) {
                    gidx_vec.resize(static_cast<size_t>(in_f));
                    for (int64_t k = 0; k < in_f; ++k) {
                        gidx_vec[static_cast<size_t>(k)] = read_i32_le(gidx_raw.data() + static_cast<size_t>(k) * 4u);
                        if (gidx_vec[static_cast<size_t>(k)] != static_cast<int32_t>(k / item.group_size)) {
                            non_trivial_gidx = true;
                        }
                    }
                }

                if (non_trivial_gidx) {
                    // GPTQ desc_act=true permutation: dequantize directly with g_idx[k] to clean F16
                    td.mlx_affine        = MlxAffineQuantMeta{};
                    td.dtype             = DType::F16;
                    total_storage_bytes  = static_cast<size_t>(out_f * in_f) * 2u;
                    td.bytes.resize(total_storage_bytes);
                    auto* dst_f16 = reinterpret_cast<uint16_t*>(td.bytes.data());
                    for (int64_t o = 0; o < out_f; ++o) {
                        for (int64_t k = 0; k < in_f; ++k) {
                            const int64_t g = std::clamp<int64_t>(gidx_vec[static_cast<size_t>(k)], 0, n_groups - 1);
                            const float sc  = read_scalar(sc_raw.data(), static_cast<size_t>(g * out_f + o), se.dtype);
                            const float qv  = static_cast<float>(unpack_q(o, k));
                            const float zv  = static_cast<float>(unpack_zero(g, o));
                            dst_f16[static_cast<size_t>(o * in_f + k)] = f32_to_fp16_bits(sc * (qv - zv));
                        }
                    }
                } else {
                    // Lossless repack to MLX affine [out_f, in_f / pf] + scales/biases [out_f, n_groups]
                    td.bytes.assign(w_bytes, 0u);
                    td.mlx_affine.scales.resize(sc_bytes);
                    td.mlx_affine.biases.resize(sc_bytes);
                    auto* dst_u32 = reinterpret_cast<uint32_t*>(td.bytes.data());
                    for (int64_t o = 0; o < out_f; ++o) {
                        uint32_t* row_u32 = dst_u32 + static_cast<size_t>(o) * u32_per_row;
                        for (int64_t k = 0; k < in_f; ++k) {
                            const uint32_t qv = unpack_q(o, k);
                            row_u32[static_cast<size_t>(k / pf)] |= (qv << static_cast<uint32_t>((k % pf) * bits));
                        }
                        for (int64_t g = 0; g < n_groups; ++g) {
                            const size_t src_idx = static_cast<size_t>(g * out_f + o);
                            const size_t dst_idx = static_cast<size_t>(o * n_groups + g);
                            std::memcpy(td.mlx_affine.scales.data() + dst_idx * sc_elem_b,
                                        sc_raw.data() + src_idx * sc_elem_b, sc_elem_b);
                            const float sc = read_scalar(sc_raw.data(), src_idx, se.dtype);
                            const float zv = static_cast<float>(unpack_zero(g, o));
                            write_scalar(td.mlx_affine.biases.data(), dst_idx, se.dtype, -sc * zv);
                        }
                    }
                }
            }
        } else if (item.kind == PairedWorkItem::Kind::PackExperts3D) {
            const int64_t n_exp = static_cast<int64_t>(item.exp_indices.size());
            const auto&   e0    = entries[item.exp_indices[0]];
            const int64_t out_f = e0.st_shape[0];
            const int64_t in_f  = e0.st_shape[1];
            const bool    e0_fp8 = (e0.is_fp8_e4m3 || e0.is_fp8_e5m2);
            const DType   out_dt = e0_fp8 ? DType::F16 : e0.dtype;
            const size_t  elem_b = (out_dt == DType::F32) ? 4u : 2u;
            const size_t  plane_elems = static_cast<size_t>(out_f * in_f);

            // 3D Leading-E shape [n_experts, in, out] (llmoo reversed row-major storage [out, in, n_experts])
            td.dims             = {n_exp, in_f, out_f};
            td.dtype            = out_dt;
            total_storage_bytes = static_cast<size_t>(n_exp) * plane_elems * elem_b;

            if (!metadata_only && total_storage_bytes > 0) {
                td.bytes.resize(total_storage_bytes);
                std::vector<uint8_t> exp_raw;
                for (size_t e_i = 0; e_i < static_cast<size_t>(n_exp); ++e_i) {
                    const auto& ee = entries[item.exp_indices[e_i]];
                    if (!read_slice(ee, exp_raw)) return false;
                    if (e0_fp8) {
                        if (exp_raw.size() < plane_elems) {
                            set_err(err, "Truncated FP8 expert payload for '" + ee.raw_name + "'");
                            return false;
                        }
                        std::vector<float> sc_vals(1u, 1.0f);
                        int64_t sb_out = 1, sb_in = 1, blk_r = out_f, blk_c = in_f;
                        if (e_i < item.exp_scale_indices.size() && item.exp_scale_indices[e_i] >= 0) {
                            const auto& se = entries[static_cast<size_t>(item.exp_scale_indices[e_i])];
                            std::vector<uint8_t> sc_raw;
                            if (!read_slice(se, sc_raw)) return false;
                            const int64_t s_nel = std::max<int64_t>(1, dims_numel(se.dims));
                            if (se.st_shape.size() >= 2) {
                                sb_out = std::max<int64_t>(1, se.st_shape[0]);
                                sb_in  = std::max<int64_t>(1, se.st_shape[1]);
                            } else if (se.st_shape.size() == 1 && se.st_shape[0] > 1) {
                                if (se.st_shape[0] == out_f) { sb_out = out_f; sb_in = 1; }
                                else                         { sb_out = 1;     sb_in = se.st_shape[0]; }
                            }
                            blk_r = std::max<int64_t>(1, (out_f + sb_out - 1) / sb_out);
                            blk_c = std::max<int64_t>(1, (in_f  + sb_in  - 1) / sb_in);
                            sc_vals.resize(static_cast<size_t>(s_nel), 1.0f);
                            for (int64_t sk = 0; sk < s_nel; ++sk) {
                                if (se.dtype == DType::F16) {
                                    sc_vals[static_cast<size_t>(sk)] = fp16_bits_to_f32(read_u16_le(sc_raw.data() + static_cast<size_t>(sk) * 2u));
                                } else if (se.dtype == DType::BF16) {
                                    sc_vals[static_cast<size_t>(sk)] = bf16_bits_to_f32(read_u16_le(sc_raw.data() + static_cast<size_t>(sk) * 2u));
                                } else {
                                    std::memcpy(&sc_vals[static_cast<size_t>(sk)], sc_raw.data() + static_cast<size_t>(sk) * 4u, 4u);
                                }
                            }
                        }
                        auto* dst16 = reinterpret_cast<uint16_t*>(td.bytes.data());
                        for (int64_t r_o = 0; r_o < out_f; ++r_o) {
                            const int64_t sr = (sb_out <= 1) ? 0 : std::min(sb_out - 1, r_o / blk_r);
                            for (int64_t c_i = 0; c_i < in_f; ++c_i) {
                                const size_t p   = static_cast<size_t>(r_o * in_f + c_i);
                                const int64_t sc = (sb_in <= 1) ? 0 : std::min(sb_in - 1, c_i / blk_c);
                                const float   sv = sc_vals[std::min(static_cast<size_t>(sr * sb_in + sc), sc_vals.size() - 1u)];
                                const float   fv = (ee.is_fp8_e5m2 ? fp8_e5m2_to_f32(exp_raw[p]) : fp8_e4m3_to_f32(exp_raw[p])) * sv;
                                dst16[p * static_cast<size_t>(n_exp) + e_i] = f32_to_fp16_bits(fv);
                            }
                        }
                    } else if (elem_b == 4u) {
                        if (exp_raw.size() < plane_elems * 4u) {
                            set_err(err, "Truncated F32 expert payload for '" + ee.raw_name + "'");
                            return false;
                        }
                        const auto* src32 = reinterpret_cast<const uint32_t*>(exp_raw.data());
                        auto*       dst32 = reinterpret_cast<uint32_t*>(td.bytes.data());
                        for (size_t p = 0; p < plane_elems; ++p) {
                            dst32[p * static_cast<size_t>(n_exp) + e_i] = src32[p];
                        }
                    } else {
                        if (exp_raw.size() < plane_elems * 2u) {
                            set_err(err, "Truncated F16/BF16 expert payload for '" + ee.raw_name + "'");
                            return false;
                        }
                        const auto* src16 = reinterpret_cast<const uint16_t*>(exp_raw.data());
                        auto*       dst16 = reinterpret_cast<uint16_t*>(td.bytes.data());
                        for (size_t p = 0; p < plane_elems; ++p) {
                            dst16[p * static_cast<size_t>(n_exp) + e_i] = src16[p];
                        }
                    }
                }
            }
        } else if (item.kind == PairedWorkItem::Kind::Fp8Dequant) {
            // Zero-inflation FP8 storage: keep raw 1-byte FP8 payload in td.bytes + compact FP16 scales in td.fp8_quant
            // (zero host RAM FP16 inflation; decode_tensor_f32 handles CPU/MLX/WGPU fallback cleanly).
            const auto& we = entries[item.w_idx];
            td.dims               = we.dims;
            td.dtype              = DType::F16;
            const int64_t nel     = dims_numel(we.dims);
            const int64_t out_f   = (we.st_shape.size() >= 2) ? we.st_shape[0] : 1;
            const int64_t in_f    = (we.st_shape.size() >= 2) ? (nel / std::max<int64_t>(1, out_f)) : nel;

            int64_t sb_out = 1, sb_in = 1;
            int64_t blk_r  = std::max<int64_t>(1, out_f);
            int64_t blk_c  = std::max<int64_t>(1, in_f);
            int64_t s_nel  = 1;

            if (item.z_idx >= 0) {
                const auto& se = entries[static_cast<size_t>(item.z_idx)];
                s_nel = std::max<int64_t>(1, dims_numel(se.dims));
                if (se.st_shape.size() >= 2) {
                    sb_out = std::max<int64_t>(1, se.st_shape[0]);
                    sb_in  = std::max<int64_t>(1, se.st_shape[1]);
                } else if (se.st_shape.size() == 1 && se.st_shape[0] > 1) {
                    if (se.st_shape[0] == out_f) { sb_out = out_f; sb_in = 1; }
                    else                         { sb_out = 1;     sb_in = se.st_shape[0]; }
                }
                blk_r = (out_f + sb_out - 1) / sb_out;
                blk_c = (in_f  + sb_in  - 1) / sb_in;
                if (quant_cfg.is_object() && quant_cfg.contains("weight_block_size") &&
                    quant_cfg["weight_block_size"].is_array() && quant_cfg["weight_block_size"].size() == 2) {
                    const int64_t cfg_br = quant_cfg["weight_block_size"][0].get<int64_t>();
                    const int64_t cfg_bc = quant_cfg["weight_block_size"][1].get<int64_t>();
                    if (cfg_br > 0 && (out_f + cfg_br - 1) / cfg_br == sb_out) blk_r = cfg_br;
                    if (cfg_bc > 0 && (in_f  + cfg_bc - 1) / cfg_bc == sb_in)  blk_c = cfg_bc;
                }
            }

            td.fp8_quant.enabled    = true;
            td.fp8_quant.is_e5m2    = we.is_fp8_e5m2;
            td.fp8_quant.scale_rows = static_cast<int>(sb_out);
            td.fp8_quant.scale_cols = static_cast<int>(sb_in);
            td.fp8_quant.blk_r      = static_cast<int>(std::max<int64_t>(1, blk_r));
            td.fp8_quant.blk_c      = static_cast<int>(std::max<int64_t>(1, blk_c));

            if (!metadata_only && nel > 0) {
                if (!read_slice(we, td.bytes)) return false;

                if (item.z_idx >= 0) {
                    const auto& se = entries[static_cast<size_t>(item.z_idx)];
                    std::vector<uint8_t> sc_raw;
                    if (!read_slice(se, sc_raw)) return false;
                    td.fp8_quant.scale_f16.resize(static_cast<size_t>(s_nel));
                    for (int64_t k = 0; k < s_nel; ++k) {
                        if (se.dtype == DType::F16) {
                            td.fp8_quant.scale_f16[static_cast<size_t>(k)] =
                                read_u16_le(sc_raw.data() + static_cast<size_t>(k) * 2u);
                        } else if (se.dtype == DType::BF16) {
                            td.fp8_quant.scale_f16[static_cast<size_t>(k)] =
                                f32_to_fp16_bits(bf16_bits_to_f32(read_u16_le(sc_raw.data() + static_cast<size_t>(k) * 2u)));
                        } else {
                            float sv = 1.0f;
                            std::memcpy(&sv, sc_raw.data() + static_cast<size_t>(k) * 4u, 4u);
                            td.fp8_quant.scale_f16[static_cast<size_t>(k)] = f32_to_fp16_bits(sv);
                        }
                    }
                } else {
                    td.fp8_quant.scale_f16.assign(1u, f32_to_fp16_bits(1.0f));
                }
                total_storage_bytes = static_cast<size_t>(nel) + td.fp8_quant.scale_f16.size() * sizeof(uint16_t);
            } else {
                total_storage_bytes = (nel > 0)
                                          ? (static_cast<size_t>(nel) + static_cast<size_t>(s_nel) * sizeof(uint16_t))
                                          : 0u;
            }
        } else if (item.kind == PairedWorkItem::Kind::ConcatQkv) {
            const auto& qe = entries[static_cast<size_t>(item.q_idx)];
            const auto& ve = entries[static_cast<size_t>(item.v_idx)];
            const StEntry* ke = (item.k_idx >= 0) ? &entries[static_cast<size_t>(item.k_idx)] : nullptr;
            td.dtype = qe.dtype;
            const size_t qb = static_cast<size_t>(qe.end - qe.begin);
            const size_t kb = ke ? static_cast<size_t>(ke->end - ke->begin) : qb;
            const size_t vb = static_cast<size_t>(ve.end - ve.begin);
            total_storage_bytes = qb + kb + vb;
            if (qe.dims.size() == 2) {
                const int64_t k_out = ke ? ke->dims[1] : qe.dims[1];
                td.dims = {qe.dims[0], qe.dims[1] + k_out + ve.dims[1]};
            } else {
                const int64_t k_out = ke ? ke->dims[0] : qe.dims[0];
                td.dims = {qe.dims[0] + k_out + ve.dims[0]};
            }
            if (!metadata_only) {
                std::vector<uint8_t> qd, kd, vd;
                if (!read_slice(qe, qd) || !read_slice(ve, vd)) return false;
                if (ke) {
                    if (!read_slice(*ke, kd)) return false;
                } else {
                    kd.assign(kb, 0u);
                }
                td.bytes.reserve(qd.size() + kd.size() + vd.size());
                td.bytes.insert(td.bytes.end(), qd.begin(), qd.end());
                td.bytes.insert(td.bytes.end(), kd.begin(), kd.end());
                td.bytes.insert(td.bytes.end(), vd.begin(), vd.end());
            }
        } else if (item.kind == PairedWorkItem::Kind::WhisperConv1d) {
            const auto& we = entries[item.w_idx];
            // PyTorch Conv1d [Cout, Cin, K] -> llmoo [Cin, K, Cout]
            const int64_t cout_c = we.st_shape[0];
            const int64_t cin_c  = we.st_shape[1];
            const int64_t k_sz   = we.st_shape[2];
            td.dims              = {cin_c, k_sz, cout_c};
            td.dtype             = we.dtype;
            total_storage_bytes  = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
                transpose_conv1d_cin_k_bytes(td.bytes, td.dtype, cout_c, cin_c, k_sz);
            }
        } else if (item.kind == PairedWorkItem::Kind::Flatten4D) {
            const auto& we = entries[item.w_idx];
            // PyTorch Conv2d [Cout, Cin, kH, kW] -> llmoo 2D [Cin * kH * kW, Cout]
            const int64_t cout_c = we.st_shape[0];
            const int64_t in_dim = we.st_shape[1] * we.st_shape[2] * we.st_shape[3];
            td.dims              = {in_dim, cout_c};
            td.dtype             = we.dtype;
            total_storage_bytes  = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
            }
        } else if (item.kind == PairedWorkItem::Kind::FlattenNDTo2D) {
            const auto& we = entries[item.w_idx];
            // PyTorch Conv3d/Conv2d [Cout, Cin, kT, kH, kW] -> llmoo 2D [Cin*kT*kH*kW, Cout]
            const int64_t cout_c = we.st_shape[0];
            int64_t in_dim = 1;
            for (size_t d = 1; d < we.st_shape.size(); ++d) in_dim *= we.st_shape[d];
            td.dims              = {in_dim, cout_c};
            td.dtype             = we.dtype;
            total_storage_bytes  = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
            }
        } else if (item.kind == PairedWorkItem::Kind::Conv3dChannelsLast) {
            const auto& we = entries[item.w_idx];
            // PyTorch Conv3d [O, I, kT, kH, kW] -> channels-last [O, kT, kH, kW, I], dims = {I, kW, kH, kT, O}
            const int64_t o_c = we.st_shape[0];
            const int64_t i_c = we.st_shape[1];
            const int64_t kt  = we.st_shape[2];
            const int64_t kh  = we.st_shape[3];
            const int64_t kw  = we.st_shape[4];
            td.dims             = {i_c, kw, kh, kt, o_c};
            td.dtype            = we.dtype;
            total_storage_bytes = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
                transpose_conv1d_cin_k_bytes(td.bytes, td.dtype, o_c, i_c, kt * kh * kw);
            }
        } else if (item.kind == PairedWorkItem::Kind::Conv2dChannelsLast) {
            const auto& we = entries[item.w_idx];
            // PyTorch Conv2d [O, I, kH, kW] -> channels-last [O, kH, kW, I], dims = {I, kW, kH, O}
            const int64_t o_c = we.st_shape[0];
            const int64_t i_c = we.st_shape[1];
            const int64_t kh  = we.st_shape[2];
            const int64_t kw  = we.st_shape[3];
            td.dims             = {i_c, kw, kh, o_c};
            td.dtype            = we.dtype;
            total_storage_bytes = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
                transpose_conv1d_cin_k_bytes(td.bytes, td.dtype, o_c, i_c, kh * kw);
            }
        } else if (item.kind == PairedWorkItem::Kind::Conv1dChannelsLast) {
            const auto& we = entries[item.w_idx];
            // PyTorch Conv1d [O, I, K] -> channels-last [O, K, I], dims = {I, K, O}
            const int64_t o_c = we.st_shape[0];
            const int64_t i_c = we.st_shape[1];
            const int64_t k_s = we.st_shape[2];
            td.dims             = {i_c, k_s, o_c};
            td.dtype            = we.dtype;
            total_storage_bytes = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
                transpose_conv1d_cin_k_bytes(td.bytes, td.dtype, o_c, i_c, k_s);
            }
        } else if (item.kind == PairedWorkItem::Kind::ConvTranspose1dChannelsLast) {
            const auto& we = entries[item.w_idx];
            // PyTorch ConvTranspose1d [I, O, K] -> channels-last [O, K, I], dims = {I, K, O}
            const int64_t i_c = we.st_shape[0];
            const int64_t o_c = we.st_shape[1];
            const int64_t k_s = we.st_shape[2];
            td.dims             = {i_c, k_s, o_c};
            td.dtype            = we.dtype;
            total_storage_bytes = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
                transpose_conv_transpose1d_iok_to_oki_bytes(td.bytes, td.dtype, i_c, o_c, k_s);
            }
        } else if (item.kind == PairedWorkItem::Kind::FlattenTo1D) {
            const auto& we = entries[item.w_idx];
            const int64_t nel    = dims_numel(we.st_shape);
            td.dims              = {nel};
            td.dtype             = we.dtype;
            total_storage_bytes  = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
            }
        } else {
            const auto& we = entries[item.w_idx];
            td.dims             = we.dims;
            td.dtype            = we.dtype;
            total_storage_bytes = static_cast<size_t>(we.end - we.begin);
            if (!metadata_only) {
                if (!read_slice(we, td.bytes)) return false;
            }
        }

        out.weight_shapes[td.name] = TensorShape{td.dims, td.dtype, total_storage_bytes};
        if (stream_cb && *stream_cb) {
            if (!(*stream_cb)(std::move(td))) {
                set_err(err, "Streaming consumer rejected Safetensors tensor: " + td.name);
                return false;
            }
        } else {
            out.tensors.push_back(std::move(td));
        }
    }

    // Standalone single-file HuggingFace Safetensors config inference (no sibling config.json)
    if (!has_llmoo_meta) {
        if (is_hf_whisper) {
            out.cfg.arch = "whisper";
            out.cfg.set("arch", "whisper");
            int n_embd = 0, n_mels = 0, n_ff = 0, n_vocab = 0, n_layer = 0;
            if (auto it = out.weight_shapes.find("encoder.conv1.weight"); it != out.weight_shapes.end() && it->second.dims.size() == 3) {
                n_mels = static_cast<int>(it->second.dims[0]);
                n_embd = static_cast<int>(it->second.dims[2]);
            }
            if (auto it = out.weight_shapes.find("encoder.blocks.0.mlp.0.weight"); it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                n_ff = static_cast<int>(it->second.dims[1]);
                if (n_embd <= 0) n_embd = static_cast<int>(it->second.dims[0]);
            }
            if (auto it = out.weight_shapes.find("decoder.proj_out.weight"); it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                n_vocab = static_cast<int>(it->second.dims[1]);
            }
            for (const auto& [k, _] : out.weight_shapes) {
                int l = -1;
                std::string rest;
                if (parse_layer_prefix(k, "encoder.blocks.", l, rest)) {
                    n_layer = std::max(n_layer, l + 1);
                }
            }
            const int head_dim = (n_embd >= 64 && (n_embd % 64) == 0) ? 64
                               : ((n_embd >= 16 && (n_embd % 16) == 0) ? 16 : std::max(1, n_embd));
            const int n_head   = std::max(1, n_embd / std::max(1, head_dim));
            if (n_embd > 0)  out.cfg.set("n_embd", n_embd);
            if (n_layer > 0) out.cfg.set("n_layer", n_layer);
            if (n_head > 0)  out.cfg.set("n_head", n_head);
            if (head_dim > 0) out.cfg.set("head_dim", head_dim);
            if (n_ff > 0)    out.cfg.set("n_ff", n_ff);
            if (n_mels > 0)  out.cfg.set("n_mels", n_mels);
            if (n_vocab > 0) out.cfg.set("n_vocab", n_vocab);
        } else if (is_hf_wan) {
            out.cfg.arch = "wan_t2v";
            out.cfg.set("arch", "wan_t2v");
            int n_embd = 0, patch_in = 0, patch_out = 0, time_dim = 0, text_dim = 0, n_ff = 0, n_layer = 0;
            if (auto it = out.weight_shapes.find("patch_embedding.weight");
                it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                patch_in = static_cast<int>(it->second.dims[0]);
                n_embd   = static_cast<int>(it->second.dims[1]);
            }
            if (auto it = out.weight_shapes.find("time_embedding.0.weight");
                it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                time_dim = static_cast<int>(it->second.dims[0]);
            }
            if (auto it = out.weight_shapes.find("text_embedding.0.weight");
                it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                text_dim = static_cast<int>(it->second.dims[0]);
            }
            if (auto it = out.weight_shapes.find("blocks.0.ffn.0.weight");
                it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                n_ff = static_cast<int>(it->second.dims[1]);
                if (n_embd <= 0) n_embd = static_cast<int>(it->second.dims[0]);
            }
            if (auto it = out.weight_shapes.find("head.head.weight");
                it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                patch_out = static_cast<int>(it->second.dims[1]);
            }
            for (const auto& [k, _] : out.weight_shapes) {
                int l = -1;
                std::string rest;
                if (parse_layer_prefix(k, "blocks.", l, rest)) {
                    n_layer = std::max(n_layer, l + 1);
                }
            }
            int head_dim = 128;
            if (n_embd > 0) {
                head_dim = n_embd;
                for (int cand : {128, 64, 32, 16, 8}) {
                    if (n_embd >= cand && (n_embd % cand) == 0) { head_dim = cand; break; }
                }
            }
            const int n_head = (n_embd > 0 && head_dim > 0) ? std::max(1, n_embd / head_dim) : 12;
            if (n_embd > 0)    out.cfg.set("n_embd", n_embd);
            if (n_layer > 0)   out.cfg.set("n_layer", n_layer);
            if (head_dim > 0)  out.cfg.set("head_dim", head_dim);
            if (n_head > 0)    out.cfg.set("n_head", n_head);
            if (n_ff > 0)      out.cfg.set("n_ff", n_ff);
            if (patch_in > 0)  out.cfg.set("patch_in_dim", patch_in);
            if (patch_out > 0) out.cfg.set("patch_out_dim", patch_out);
            if (time_dim > 0)  out.cfg.set("time_dim", time_dim);
            if (text_dim > 0)  out.cfg.set("text_dim", text_dim);
            out.cfg.set("rope_base", 10000.0);
        } else if (is_hf_ltx) {
            infer_ltx_video_config(out.weight_shapes, out.cfg);
        } else if (has_oom_hints && active_hints.preserve_raw_names) {
            // Generic `.oom`-schema-driven config inference (layer counts & symbolic weight dims)
            if (!active_hints.arch_name.empty() && out.cfg.arch.empty()) {
                out.cfg.arch = active_hints.arch_name;
                out.cfg.set("arch", active_hints.arch_name);
            }
            for (const auto& lr : active_hints.layer_rules) {
                int max_idx = -1;
                for (const auto& [k, _] : out.weight_shapes) {
                    int l = -1;
                    std::string rest;
                    if (parse_layer_prefix(k, lr.prefix_before_idx.c_str(), l, rest)) {
                        max_idx = std::max(max_idx, l);
                    }
                }
                if (max_idx >= 0 && !out.cfg.has(lr.cfg_key)) {
                    out.cfg.set(lr.cfg_key, max_idx + 1);
                }
            }
            for (const auto& r : active_hints.rules) {
                if (r.dim_cfg_keys.empty() || r.pattern.find('{') != std::string::npos) continue;
                auto wit = out.weight_shapes.find(r.pattern);
                if (wit == out.weight_shapes.end()) continue;
                const auto& dims = wit->second.dims;
                for (size_t di = 0; di < std::min(dims.size(), r.dim_cfg_keys.size()); ++di) {
                    if (!r.dim_cfg_keys[di].empty() && dims[di] > 0 && !out.cfg.has(r.dim_cfg_keys[di])) {
                        out.cfg.set(r.dim_cfg_keys[di], static_cast<int>(dims[di]));
                    }
                }
            }
        } else if (is_hf_dit) {
            out.cfg.arch = "image_gen";
            out.cfg.set("arch", "image_gen");
            int n_embd = 0, input_dim = 0, n_ff = 0, patch_dim = 0, n_layer = 0;
            if (auto it = out.weight_shapes.find("patch_embed.weight"); it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                input_dim = static_cast<int>(it->second.dims[0]);
                n_embd    = static_cast<int>(it->second.dims[1]);
            }
            if (auto it = out.weight_shapes.find("dit.blk.0.mlp.fc1.weight"); it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                n_ff = static_cast<int>(it->second.dims[1]);
                if (n_embd <= 0) n_embd = static_cast<int>(it->second.dims[0]);
            }
            if (auto it = out.weight_shapes.find("unpatch.weight"); it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                patch_dim = static_cast<int>(it->second.dims[1]);
            }
            for (const auto& [k, _] : out.weight_shapes) {
                int l = -1;
                std::string rest;
                if (parse_layer_prefix(k, "dit.blk.", l, rest)) {
                    n_layer = std::max(n_layer, l + 1);
                }
            }
            int head_dim = 64;
            if (n_embd > 0) {
                if ((n_embd % 64) == 0 && n_embd >= 64)      head_dim = 64;
                else if ((n_embd % 32) == 0 && n_embd >= 32) head_dim = 32;
                else if ((n_embd % 16) == 0 && n_embd >= 16) head_dim = 16;
                else                                         head_dim = n_embd;
            }
            const int n_head = (n_embd > 0) ? std::max(1, n_embd / std::max(1, head_dim)) : 1;
            if (n_embd > 0)    out.cfg.set("n_embd", n_embd);
            if (n_layer > 0)   out.cfg.set("n_layer", n_layer);
            if (n_head > 0)    out.cfg.set("n_head", n_head);
            if (head_dim > 0)  out.cfg.set("head_dim", head_dim);
            if (n_ff > 0)      out.cfg.set("n_ff", n_ff);
            if (input_dim > 0) out.cfg.set("input_dim", input_dim);
            if (patch_dim > 0) out.cfg.set("patch_dim", patch_dim);
            else if (input_dim > 0) out.cfg.set("patch_dim", input_dim);

            // Synthesize unit-1.0f F32[n_embd] LayerNorm weights for Diffusers DiT / PixArt checkpoints
            // that use parameterless AdaLN LayerNorm (elementwise_affine=False: no norm1/norm2/norm_out).
            if (n_embd > 0 && n_layer > 0) {
                const size_t ln_bytes = static_cast<size_t>(n_embd) * sizeof(float);
                auto ensure_unit_ln = [&](const std::string& wname) -> bool {
                    if (out.weight_shapes.count(wname) > 0) return true;
                    out.weight_shapes[wname] = TensorShape{{n_embd}, DType::F32, ln_bytes};
                    RawTensorData td;
                    td.name  = wname;
                    td.dims  = {n_embd};
                    td.dtype = DType::F32;
                    if (!metadata_only) {
                        td.bytes.resize(ln_bytes);
                        auto* fp = reinterpret_cast<float*>(td.bytes.data());
                        for (int c = 0; c < n_embd; ++c) fp[c] = 1.0f;
                    }
                    if (stream_cb && *stream_cb) {
                        if (!(*stream_cb)(std::move(td))) {
                            set_err(err, "Streaming consumer rejected synthesized DiT LayerNorm weight: " + wname);
                            return false;
                        }
                    } else {
                        out.tensors.push_back(std::move(td));
                    }
                    return true;
                };
                for (int l = 0; l < n_layer; ++l) {
                    const std::string pfx = "dit.blk." + std::to_string(l) + ".";
                    if (!ensure_unit_ln(pfx + "ln1.weight")) return false;
                    if (!ensure_unit_ln(pfx + "ln2.weight")) return false;
                }
                if (!ensure_unit_ln("final_ln.weight")) return false;
            }
        } else {
            // Standalone HF LLM .safetensors without config.json: infer core dims from tensor shapes
            if (out.cfg.get_int("n_embd", 0) <= 0 || out.cfg.get_int("n_vocab", 0) <= 0) {
                auto eit = out.weight_shapes.find("token_embd.weight");
                if (eit == out.weight_shapes.end()) eit = out.weight_shapes.find("model.embed_tokens.weight");
                if (eit != out.weight_shapes.end() && eit->second.dims.size() == 2) {
                    if (out.cfg.get_int("n_embd", 0) <= 0)  out.cfg.set("n_embd", static_cast<int>(eit->second.dims[0]));
                    if (out.cfg.get_int("n_vocab", 0) <= 0) out.cfg.set("n_vocab", static_cast<int>(eit->second.dims[1]));
                }
            }
            if (out.cfg.get_int("n_layer", 0) <= 0) {
                int max_l = -1;
                for (const auto& [k, _] : out.weight_shapes) {
                    int l = -1;
                    std::string rest;
                    if (parse_layer_prefix(k, "blk.", l, rest) ||
                        parse_layer_prefix(k, "model.layers.", l, rest)) {
                        max_l = std::max(max_l, l);
                    }
                }
                if (max_l >= 0) out.cfg.set("n_layer", max_l + 1);
            }
            if (out.cfg.get_int("n_ff", 0) <= 0) {
                for (const char* k : {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                                      "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight"}) {
                    auto it = out.weight_shapes.find(k);
                    if (it != out.weight_shapes.end() && it->second.dims.size() == 2) {
                        out.cfg.set("n_ff", static_cast<int>(it->second.dims[1]));
                        break;
                    }
                }
            }
            if (out.cfg.get_int("n_head", 0) <= 0 || out.cfg.get_int("n_head_kv", 0) <= 0) {
                auto qit = out.weight_shapes.find("blk.0.attn_q.weight");
                if (qit == out.weight_shapes.end()) qit = out.weight_shapes.find("model.layers.0.self_attn.q_proj.weight");
                auto kit = out.weight_shapes.find("blk.0.attn_k.weight");
                if (kit == out.weight_shapes.end()) kit = out.weight_shapes.find("model.layers.0.self_attn.k_proj.weight");
                if (qit != out.weight_shapes.end() && qit->second.dims.size() == 2) {
                    const int q_dim  = static_cast<int>(qit->second.dims[1]);
                    const int kv_dim = (kit != out.weight_shapes.end() && kit->second.dims.size() == 2)
                                           ? static_cast<int>(kit->second.dims[1]) : q_dim;
                    int hd = out.cfg.get_int("head_dim", 0);
                    if (hd <= 0) {
                        for (int cand : {128, 64, 96, 32, 16}) {
                            if (q_dim >= cand && kv_dim >= cand && (q_dim % cand) == 0 && (kv_dim % cand) == 0) {
                                hd = cand;
                                break;
                            }
                        }
                        if (hd <= 0) hd = std::max(1, std::min(q_dim, kv_dim));
                        out.cfg.set("head_dim", hd);
                    }
                    if (out.cfg.get_int("n_head", 0) <= 0)    out.cfg.set("n_head", std::max(1, q_dim / hd));
                    if (out.cfg.get_int("n_head_kv", 0) <= 0) out.cfg.set("n_head_kv", std::max(1, kv_dim / hd));
                }
            }
            if (out.cfg.get_int("n_experts", 0) <= 0 || out.cfg.get_int("n_ff_exp", 0) <= 0) {
                for (const auto& [k, sh] : out.weight_shapes) {
                    if (sh.dims.size() == 3 && ends_with_str(k, ".ffn_gate_exps.weight")) {
                        if (out.cfg.get_int("n_experts", 0) <= 0) out.cfg.set("n_experts", static_cast<int>(sh.dims[0]));
                        if (out.cfg.get_int("n_ff_exp", 0) <= 0)  out.cfg.set("n_ff_exp", static_cast<int>(sh.dims[2]));
                        if (out.cfg.get_int("n_ff", 0) <= 0)      out.cfg.set("n_ff", static_cast<int>(sh.dims[2]));
                        break;
                    }
                }
            }
            if (out.cfg.arch.empty() && out.weight_shapes.count("blk.0.attn_q.weight") > 0) {
                out.cfg.arch = out.weight_shapes.count("blk.0.attn_q.bias") > 0 ? "qwen2" : "llama";
                out.cfg.set("arch", out.cfg.arch);
            }
        }
    }

    if (out.vocab.bos_id < 0 && out.cfg.has("bos_id")) out.vocab.bos_id = out.cfg.get_int("bos_id", -1);
    if (out.vocab.eos_id < 0 && out.cfg.has("eos_id")) out.vocab.eos_id = out.cfg.get_int("eos_id", -1);
    return true;
}

bool save_safetensors_memory(const ModelConfig&                  cfg,
                             const VocabData&                    vocab,
                             const std::vector<ExportTensorF32>& tensors,
                             std::vector<uint8_t>&               out_bytes,
                             std::string*                        err) {
    if (tensors.empty()) {
        set_err(err, "Cannot save empty tensor list to Safetensors");
        return false;
    }

    nlohmann::json hdr = nlohmann::json::object();
    nlohmann::json meta = nlohmann::json::object();
    meta["format"]            = "pt";
    meta["llmoo.arch"]        = cfg.arch;
    meta["llmoo.config_json"] = cfg.to_json();
    if (!vocab.tokens.empty() || !vocab.merges.empty() || !vocab.scores.empty()) {
        meta["llmoo.vocab_json"] = vocab_to_json(vocab).dump();
    }
    hdr["__metadata__"] = std::move(meta);

    uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        const int64_t expected_el = dims_numel(t.dims);
        if (expected_el <= 0 || static_cast<size_t>(expected_el) != t.data.size()) {
            set_err(err, "Tensor '" + t.name + "' data size mismatch vs dims");
            return false;
        }
        // Convert llmoo [in, out] -> Safetensors/PyTorch row-major [out, in]
        std::vector<int64_t> st_shape = t.dims;
        if (st_shape.size() >= 2) {
            std::reverse(st_shape.begin(), st_shape.end());
        }
        const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        hdr[t.name] = {
            {"dtype", "F32"},
            {"shape", st_shape},
            {"data_offsets", {cur_off, cur_off + nbytes}},
        };
        cur_off += nbytes;
    }

    std::string hdr_str = hdr.dump();
    // Pad JSON header with trailing spaces so data payload starts 8-byte aligned
    const size_t pad = (8 - (hdr_str.size() % 8)) % 8;
    hdr_str.append(pad, ' ');

    out_bytes.clear();
    out_bytes.reserve(8 + hdr_str.size() + static_cast<size_t>(cur_off));
    ByteWriter w{out_bytes};
    w.write_pod<uint64_t>(hdr_str.size());
    w.write_bytes(hdr_str.data(), hdr_str.size());
    for (const auto& t : tensors) {
        w.write_bytes(t.data.data(), t.data.size() * sizeof(float));
    }
    return true;
}

// ============================================================================
// Format 3: Llama2.c (.bin + tokenizer.bin) Reader & Writer
// ============================================================================
bool parse_llama2c_tokenizer_bytes(const uint8_t* tok_data,
                                   size_t         tok_size,
                                   int            vocab_size,
                                   VocabData&     out_vocab,
                                   std::string*   err) {
    if (!tok_data || tok_size < 4 || vocab_size <= 0) {
        set_err(err, "Invalid llama2.c tokenizer.bin buffer");
        return false;
    }
    size_t off = 0;
    int32_t max_tok_len = read_i32_le(tok_data + off);
    off += 4;
    if (max_tok_len <= 0 || max_tok_len > 65536) {
        set_err(err, "Invalid max_token_length in tokenizer.bin");
        return false;
    }

    out_vocab = VocabData{};
    out_vocab.bos_id = 1;
    out_vocab.eos_id = 2;
    out_vocab.tokens.resize(static_cast<size_t>(vocab_size));
    out_vocab.scores.resize(static_cast<size_t>(vocab_size));
    out_vocab.token_types.assign(static_cast<size_t>(vocab_size), 1);

    for (int i = 0; i < vocab_size; ++i) {
        if (off + 8 > tok_size) {
            set_err(err, "Truncated llama2.c tokenizer.bin at token " + std::to_string(i));
            return false;
        }
        float score = 0.0f;
        std::memcpy(&score, tok_data + off, 4);
        off += 4;
        const int32_t len = read_i32_le(tok_data + off);
        off += 4;
        if (len < 0 || off + static_cast<size_t>(len) > tok_size) {
            set_err(err, "Invalid token piece length in tokenizer.bin at token " + std::to_string(i));
            return false;
        }
        std::string piece(reinterpret_cast<const char*>(tok_data + off), static_cast<size_t>(len));
        off += static_cast<size_t>(len);

        out_vocab.scores[static_cast<size_t>(i)] = score;

        if (i == 0 && (piece == "<unk>" || piece.empty())) {
            out_vocab.tokens[0]      = "<unk>";
            out_vocab.token_types[0] = 2; // UNKNOWN
        } else if (i == 1 && (piece == "\n<s>\n" || piece == "<s>")) {
            out_vocab.tokens[1]      = "<s>";
            out_vocab.token_types[1] = 3; // CONTROL
        } else if (i == 2 && (piece == "\n</s>\n" || piece == "</s>")) {
            out_vocab.tokens[2]      = "</s>";
            out_vocab.token_types[2] = 3; // CONTROL
        } else if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
            out_vocab.tokens[static_cast<size_t>(i)]      = piece;
            out_vocab.token_types[static_cast<size_t>(i)] = 6; // BYTE
        } else {
            // Convert llama2.c literal space ' ' back to SentencePiece U+2581 (▁) so tokenizer.cpp & GGUF are unified
            std::string spm;
            spm.reserve(piece.size() + 4);
            for (char c : piece) {
                if (c == ' ') spm.append("\xe2\x96\x81");
                else          spm.push_back(c);
            }
            out_vocab.tokens[static_cast<size_t>(i)]      = std::move(spm);
            out_vocab.token_types[static_cast<size_t>(i)] = 1; // NORMAL
        }
    }
    return true;
}

bool read_f32_tensor(DataReader& r, const std::string& name, std::vector<int64_t> dims, std::vector<RawTensorData>& out) {
    const int64_t nel = dims_numel(dims);
    if (nel <= 0) return false;
    const size_t nbytes = static_cast<size_t>(nel) * sizeof(float);
    RawTensorData td;
    td.name  = name;
    td.dims  = std::move(dims);
    td.dtype = DType::F32;
    td.bytes.resize(nbytes);
    if (!r.read_exact(td.bytes.data(), nbytes)) return false;
    out.push_back(std::move(td));
    return true;
}

bool read_llama2c_v2_q80_tensor(DataReader&                 r,
                                const std::string&          name,
                                std::vector<int64_t>        dims,
                                int32_t                     group_size,
                                std::vector<RawTensorData>& out) {
    const int64_t nel = dims_numel(dims);
    if (nel <= 0 || group_size <= 0 || (nel % group_size) != 0) return false;
    const size_t n = static_cast<size_t>(nel);
    const size_t n_groups = n / static_cast<size_t>(group_size);
    std::vector<int8_t> qs(n);
    std::vector<float>  sc(n_groups);
    if (!r.read_exact(qs.data(), n) || !r.read_exact(sc.data(), n_groups * sizeof(float))) {
        return false;
    }
    RawTensorData td;
    td.name  = name;
    td.dims  = std::move(dims);
    td.dtype = DType::F32;
    td.bytes.resize(n * sizeof(float));
    float* dst = reinterpret_cast<float*>(td.bytes.data());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<float>(qs[i]) * sc[i / static_cast<size_t>(group_size)];
    }
    out.push_back(std::move(td));
    return true;
}

bool load_llama2c_reader(DataReader&    r,
                         int            max_ctx,
                         ParsedModel&   out,
                         std::string*   err,
                         const uint8_t* tok_data,
                         size_t         tok_size,
                         bool           metadata_only = false) {
    out = ParsedModel{};
    out.format = ModelFileFormat::Llama2C;

    if (r.size() < 28) {
        set_err(err, "Llama2.c file too small (< 28 bytes)");
        return false;
    }

    uint32_t first_u32 = 0;
    if (!r.read_pod(first_u32)) return false;

    int32_t version = 0;
    int32_t dim = 0, hidden_dim = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, vocab_size = 0, seq_len = 0;
    bool    shared_weights = true;
    int32_t group_size = 64;

    if (first_u32 == kLlama2CMagicV1V2) {
        if (r.size() < 256) {
            set_err(err, "Truncated Llama2.c ak42 header (< 256 bytes)");
            return false;
        }
        uint8_t shared_flag = 1;
        if (!r.read_pod(version) ||
            !r.read_pod(dim) || !r.read_pod(hidden_dim) || !r.read_pod(n_layers) ||
            !r.read_pod(n_heads) || !r.read_pod(n_kv_heads) || !r.read_pod(vocab_size) ||
            !r.read_pod(seq_len) || !r.read_pod(shared_flag)) {
            set_err(err, "Failed to read Llama2.c v1/v2 header fields");
            return false;
        }
        shared_weights = (shared_flag != 0);
        if (version == 2) {
            if (!r.read_pod(group_size)) return false;
        } else if (version != 1) {
            set_err(err, "Unsupported Llama2.c ak42 version: " + std::to_string(version));
            return false;
        }
        if (!r.seek(256)) return false;
    } else {
        // Legacy v0 header: 7 int32s starting at byte 0
        dim = static_cast<int32_t>(first_u32);
        int32_t raw_vocab = 0;
        if (!r.read_pod(hidden_dim) || !r.read_pod(n_layers) || !r.read_pod(n_heads) ||
            !r.read_pod(n_kv_heads) || !r.read_pod(raw_vocab) || !r.read_pod(seq_len)) {
            set_err(err, "Failed to read Llama2.c v0 header");
            return false;
        }
        shared_weights = (raw_vocab > 0);
        vocab_size     = std::abs(raw_vocab);
        version        = 0;
    }

    if (dim <= 0 || hidden_dim <= 0 || n_layers <= 0 || n_heads <= 0 ||
        n_kv_heads <= 0 || vocab_size <= 0 || seq_len <= 0 ||
        (dim % n_heads) != 0 || (n_heads % n_kv_heads) != 0) {
        set_err(err, "Invalid Llama2.c model dimensions in header");
        return false;
    }

    const int head_size = dim / n_heads;
    const int kv_dim    = (dim * n_kv_heads) / n_heads;

    // Populate ModelConfig
    out.cfg.clear();
    out.cfg.arch = "llama2c";
    out.cfg.set("arch", std::string("llama2c"));
    out.cfg.set("n_embd", dim);
    out.cfg.set("n_ff", hidden_dim);
    out.cfg.set("n_layer", n_layers);
    out.cfg.set("n_head", n_heads);
    out.cfg.set("n_head_kv", n_kv_heads);
    out.cfg.set("head_dim", head_size);
    out.cfg.set("n_vocab", vocab_size);
    out.cfg.set("seq_len", seq_len);
    out.cfg.set("context_length", seq_len);
    const int effective_ctx = (max_ctx > 0) ? pad_up_int(std::max(32, max_ctx), 32) : seq_len;
    out.cfg.set("n_ctx", effective_ctx);
    out.cfg.set("rope_base", 10000.0f);
    out.cfg.set("rope_freq_base", 10000.0f);
    out.cfg.set("rms_eps", 1e-5f);
    out.cfg.set("rms_norm_eps", 1e-5f);
    out.cfg.set("tie_word_embeddings", shared_weights);
    out.cfg.set("bos_id", 1);
    out.cfg.set("eos_id", 2);
    out.cfg.set("eos_ids", std::vector<int>{2});
    out.cfg.set("tokenizer.ggml.add_bos_token", 1);
    out.cfg.set("tokenizer.ggml.model", std::string("llama"));

    auto L = [](int l, const char* suffix) {
        return "blk." + std::to_string(l) + "." + suffix;
    };

    out.tensors.reserve(static_cast<size_t>(n_layers) * 9 + 3);

    if (metadata_only) {
        auto add_meta = [&](const std::string& name, std::vector<int64_t> dims, DType dt = DType::F32) {
            const int64_t nel = dims_numel(dims);
            const size_t nbytes = (nel > 0) ? dtype_nbytes(dt, static_cast<size_t>(nel)) : 0;
            RawTensorData td;
            td.name  = name;
            td.dims  = dims;
            td.dtype = dt;
            out.weight_shapes[td.name] = TensorShape{td.dims, td.dtype, nbytes};
            out.tensors.push_back(std::move(td));
        };
        add_meta("token_embd.weight", {dim, vocab_size});
        for (int l = 0; l < n_layers; ++l) {
            add_meta(L(l, "attn_norm.weight"), {dim});
            add_meta(L(l, "attn_q.weight"), {dim, dim});
            add_meta(L(l, "attn_k.weight"), {dim, kv_dim});
            add_meta(L(l, "attn_v.weight"), {dim, kv_dim});
            add_meta(L(l, "attn_output.weight"), {dim, dim});
            add_meta(L(l, "ffn_norm.weight"), {dim});
            add_meta(L(l, "ffn_gate.weight"), {dim, hidden_dim});
            add_meta(L(l, "ffn_down.weight"), {hidden_dim, dim});
            add_meta(L(l, "ffn_up.weight"), {dim, hidden_dim});
        }
        add_meta("output_norm.weight", {dim});
        if (!shared_weights) {
            add_meta("output.weight", {dim, vocab_size});
        }
        out.vocab = VocabData{};
        out.vocab.bos_id = 1;
        out.vocab.eos_id = 2;
        return true;
    }

    if (version == 0) {
        // Legacy v0 contiguous block order:
        // token_embd, rms_att[L], wq[L], wk[L], wv[L], wo[L], rms_ffn[L], w1[L], w2[L], w3[L], rms_final, [freq_cis], [wcls]
        if (!read_f32_tensor(r, "token_embd.weight", {dim, vocab_size}, out.tensors)) {
            set_err(err, "Truncated llama2.c v0 token_embd.weight");
            return false;
        }
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_norm.weight"), {dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_q.weight"), {dim, dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_k.weight"), {dim, kv_dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_v.weight"), {dim, kv_dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_output.weight"), {dim, dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_norm.weight"), {dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_gate.weight"), {dim, hidden_dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_down.weight"), {hidden_dim, dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_up.weight"), {dim, hidden_dim}, out.tensors)) return false;
        if (!read_f32_tensor(r, "output_norm.weight", {dim}, out.tensors)) return false;

        if (!shared_weights) {
            const size_t rem        = r.size() - r.tell();
            const size_t freq_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(head_size) * sizeof(float);
            const size_t wcls_bytes = static_cast<size_t>(vocab_size) * static_cast<size_t>(dim) * sizeof(float);
            if (rem >= freq_bytes + wcls_bytes) {
                if (!r.skip(freq_bytes)) return false;
            }
            if (!read_f32_tensor(r, "output.weight", {dim, vocab_size}, out.tensors)) {
                set_err(err, "Truncated llama2.c v0 untied output.weight");
                return false;
            }
        }
    } else if (version == 1) {
        // v1 (ak42) F32 order:
        // rms_att[L], rms_ffn[L], rms_final, token_embd, wq[L], wk[L], wv[L], wo[L], w1[L], w2[L], w3[L], [wcls]
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_norm.weight"), {dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_norm.weight"), {dim}, out.tensors)) return false;
        if (!read_f32_tensor(r, "output_norm.weight", {dim}, out.tensors)) return false;
        if (!read_f32_tensor(r, "token_embd.weight", {dim, vocab_size}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_q.weight"), {dim, dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_k.weight"), {dim, kv_dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_v.weight"), {dim, kv_dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_output.weight"), {dim, dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_gate.weight"), {dim, hidden_dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_down.weight"), {hidden_dim, dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_up.weight"), {dim, hidden_dim}, out.tensors)) return false;
        if (!shared_weights) {
            if (!read_f32_tensor(r, "output.weight", {dim, vocab_size}, out.tensors)) return false;
        }
    } else if (version == 2) {
        // v2 (ak42) Q8_0 per-group quantized order:
        // FP32 norms first, then per-tensor (int8 q + float32 scales)
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "attn_norm.weight"), {dim}, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_f32_tensor(r, L(l, "ffn_norm.weight"), {dim}, out.tensors)) return false;
        if (!read_f32_tensor(r, "output_norm.weight", {dim}, out.tensors)) return false;
        if (!read_llama2c_v2_q80_tensor(r, "token_embd.weight", {dim, vocab_size}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "attn_q.weight"), {dim, dim}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "attn_k.weight"), {dim, kv_dim}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "attn_v.weight"), {dim, kv_dim}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "attn_output.weight"), {dim, dim}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "ffn_gate.weight"), {dim, hidden_dim}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "ffn_down.weight"), {hidden_dim, dim}, group_size, out.tensors)) return false;
        for (int l = 0; l < n_layers; ++l)
            if (!read_llama2c_v2_q80_tensor(r, L(l, "ffn_up.weight"), {dim, hidden_dim}, group_size, out.tensors)) return false;
        if (!shared_weights) {
            if (!read_llama2c_v2_q80_tensor(r, "output.weight", {dim, vocab_size}, group_size, out.tensors)) return false;
        }
    }

    // Parse tokenizer.bin if provided
    out.vocab = VocabData{};
    out.vocab.bos_id = 1;
    out.vocab.eos_id = 2;
    if (tok_data && tok_size > 0) {
        if (!parse_llama2c_tokenizer_bytes(tok_data, tok_size, vocab_size, out.vocab, err)) {
            return false;
        }
    }

    populate_weight_shapes(out);
    return true;
}

bool save_llama2c_memory(const ModelConfig&                  cfg,
                         const std::vector<ExportTensorF32>& tensors,
                         std::vector<uint8_t>&               out_bytes,
                         std::string*                        err) {
    std::unordered_map<std::string, const ExportTensorF32*> tmap;
    tmap.reserve(tensors.size());
    for (const auto& t : tensors) tmap[t.name] = &t;

    auto find_req = [&](const std::string& name) -> const ExportTensorF32* {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            set_err(err, "Llama2C export missing required tensor '" + name + "'");
            return nullptr;
        }
        return it->second;
    };

    const ExportTensorF32* emb  = find_req("token_embd.weight");
    const ExportTensorF32* norm = find_req("output_norm.weight");
    if (!emb || !norm) return false;
    if (emb->dims.size() != 2) {
        set_err(err, "Llama2C export requires 2D token_embd.weight [dim, vocab_size]");
        return false;
    }

    const int32_t dim        = static_cast<int32_t>(emb->dims[0]);
    const int32_t vocab_size = static_cast<int32_t>(emb->dims[1]);
    int32_t n_layers         = cfg.get_int("n_layer", 0);
    if (n_layers <= 0) {
        while (tmap.count("blk." + std::to_string(n_layers) + ".attn_norm.weight")) ++n_layers;
    }
    if (n_layers <= 0) {
        set_err(err, "Llama2C export requires at least 1 transformer layer");
        return false;
    }

    const ExportTensorF32* l0_gate = find_req("blk.0.ffn_gate.weight");
    const ExportTensorF32* l0_k    = find_req("blk.0.attn_k.weight");
    if (!l0_gate || !l0_k || l0_gate->dims.size() != 2 || l0_k->dims.size() != 2) {
        set_err(err, "Llama2C export invalid blk.0 weight shapes");
        return false;
    }

    const int32_t hidden_dim = static_cast<int32_t>(l0_gate->dims[1]);
    const int32_t kv_dim     = static_cast<int32_t>(l0_k->dims[1]);
    const int32_t n_heads    = cfg.get_int("n_head", std::max(1, dim / std::max(1, cfg.get_int("head_dim", 8))));
    const int32_t head_size  = dim / std::max<int32_t>(1, n_heads);
    const int32_t n_kv_heads = cfg.get_int("n_head_kv", std::max<int32_t>(1, kv_dim / std::max<int32_t>(1, head_size)));
    const int32_t seq_len    = cfg.get_any_or<int>({"seq_len", "context_length", "n_ctx"}, 512);

    const ExportTensorF32* wcls = nullptr;
    if (auto it = tmap.find("output.weight"); it != tmap.end()) {
        wcls = it->second;
    }
    bool shared = (wcls == nullptr);
    if (wcls && wcls->data.size() == emb->data.size() &&
        std::memcmp(wcls->data.data(), emb->data.data(), emb->data.size() * sizeof(float)) == 0) {
        shared = true;
    }

    auto L = [](int l, const char* s) { return "blk." + std::to_string(l) + "." + s; };

    // Validate all layer tensors before writing
    auto check_t = [&](const std::string& name, size_t expected_el) -> const ExportTensorF32* {
        const ExportTensorF32* t = find_req(name);
        if (!t) return nullptr;
        if (t->data.size() != expected_el) {
            set_err(err, "Llama2C export size mismatch for '" + name + "'");
            return nullptr;
        }
        return t;
    };

    out_bytes.clear();
    ByteWriter w{out_bytes};

    // Write legacy v0 7-int32 header (directly runnable by Karpathy llama2.c run.c!)
    w.write_pod<int32_t>(dim);
    w.write_pod<int32_t>(hidden_dim);
    w.write_pod<int32_t>(n_layers);
    w.write_pod<int32_t>(n_heads);
    w.write_pod<int32_t>(n_kv_heads);
    w.write_pod<int32_t>(shared ? vocab_size : -vocab_size);
    w.write_pod<int32_t>(seq_len);

    auto write_t = [&](const ExportTensorF32* t) {
        w.write_bytes(t->data.data(), t->data.size() * sizeof(float));
    };

    const size_t d  = static_cast<size_t>(dim);
    const size_t hd = static_cast<size_t>(hidden_dim);
    const size_t kv = static_cast<size_t>(kv_dim);
    const size_t vs = static_cast<size_t>(vocab_size);

    if (emb->data.size() != vs * d || norm->data.size() != d) {
        set_err(err, "Llama2C export token_embd/output_norm size mismatch");
        return false;
    }

    write_t(emb);
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "attn_norm.weight"), d);     if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "attn_q.weight"), d * d);    if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "attn_k.weight"), d * kv);   if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "attn_v.weight"), d * kv);   if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "attn_output.weight"), d*d); if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "ffn_norm.weight"), d);      if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "ffn_gate.weight"), d * hd); if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "ffn_down.weight"), hd * d); if (!t) return false; write_t(t); }
    for (int l = 0; l < n_layers; ++l) { auto* t = check_t(L(l, "ffn_up.weight"), d * hd);   if (!t) return false; write_t(t); }
    write_t(norm);

    // Emit v0 freq_cis_real + freq_cis_imag so official llama2.c run.c seeks wcls cleanly
    const int half = head_size / 2;
    const double rope_base = static_cast<double>(cfg.get_any_or<float>({"rope_base", "rope_freq_base"}, 10000.0f));
    std::vector<float> freq_real(static_cast<size_t>(seq_len) * static_cast<size_t>(half));
    std::vector<float> freq_imag(static_cast<size_t>(seq_len) * static_cast<size_t>(half));
    for (int p = 0; p < seq_len; ++p) {
        for (int i = 0; i < half; ++i) {
            const double freq = 1.0 / std::pow(rope_base, (2.0 * i) / static_cast<double>(head_size));
            const double val  = static_cast<double>(p) * freq;
            freq_real[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] = static_cast<float>(std::cos(val));
            freq_imag[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] = static_cast<float>(std::sin(val));
        }
    }
    w.write_bytes(freq_real.data(), freq_real.size() * sizeof(float));
    w.write_bytes(freq_imag.data(), freq_imag.size() * sizeof(float));

    if (!shared && wcls) {
        if (wcls->data.size() != vs * d) {
            set_err(err, "Llama2C export untied output.weight size mismatch");
            return false;
        }
        write_t(wcls);
    }

    return true;
}

// ============================================================================
// Format 4: LlmooNative (.llmoo) Reader & Writer
// ============================================================================
bool load_llmoo_native_reader(DataReader& r, int max_ctx, ParsedModel& out, std::string* err, bool metadata_only = false) {
    out = ParsedModel{};
    out.format = ModelFileFormat::LlmooNative;

    char magic[8] = {};
    uint32_t version = 0;
    uint32_t flags   = 0;
    uint64_t hdr_len = 0;
    if (!r.read_exact(magic, 8) || std::memcmp(magic, kLlmooMagic, 8) != 0) {
        set_err(err, "Invalid LlmooNative magic (expected LLMOO001)");
        return false;
    }
    if (!r.read_pod(version) || !r.read_pod(flags) || !r.read_pod(hdr_len)) {
        set_err(err, "Truncated LlmooNative header");
        return false;
    }
    (void)flags;
    if (version != 1) {
        set_err(err, "Unsupported LlmooNative version: " + std::to_string(version));
        return false;
    }
    if (hdr_len < 2 || 24ULL + hdr_len > r.size()) {
        set_err(err, "Invalid LlmooNative JSON header length");
        return false;
    }

    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    if (!r.read_exact(hdr_str.data(), static_cast<size_t>(hdr_len))) {
        set_err(err, "Failed to read LlmooNative header JSON");
        return false;
    }

    nlohmann::json hdr;
    try {
        hdr = nlohmann::json::parse(hdr_str);
    } catch (const std::exception& ex) {
        set_err(err, std::string("Invalid LlmooNative header JSON: ") + ex.what());
        return false;
    }

    if (hdr.contains("config") && hdr["config"].is_object()) {
        out.cfg = ModelConfig::from_json(hdr["config"]);
    }
    if (max_ctx > 0) {
        out.cfg.set("n_ctx", pad_up_int(std::max(32, max_ctx), 32));
    } else if (!out.cfg.has("n_ctx")) {
        out.cfg.set("n_ctx", 512);
    }
    if (hdr.contains("vocab") && hdr["vocab"].is_object()) {
        vocab_from_json(hdr["vocab"], out.vocab);
    }

    const uint64_t data_base = align_up_u64(24ULL + hdr_len, kLlmooAlign);
    if (!hdr.contains("tensors") || !hdr["tensors"].is_array()) {
        set_err(err, "LlmooNative header missing 'tensors' array");
        return false;
    }

    out.tensors.reserve(hdr["tensors"].size());
    out.weight_shapes.clear();
    out.weight_shapes.reserve(hdr["tensors"].size());
    for (const auto& jt : hdr["tensors"]) {
        if (!jt.is_object()) return false;
        RawTensorData td;
        td.name  = jt.value("name", "");
        td.dtype = parse_dtype_str(jt.value("dtype", "F32"));
        if (td.name.empty() || (!metadata_only && td.dtype == DType::UNKNOWN)) {
            set_err(err, "Invalid tensor descriptor in LlmooNative header");
            return false;
        }
        if (jt.contains("dims") && jt["dims"].is_array()) {
            for (const auto& d : jt["dims"]) td.dims.push_back(d.get<int64_t>());
        }
        const uint64_t offset = jt.value("offset", uint64_t{0});
        const uint64_t nbytes = jt.value("nbytes", uint64_t{0});
        if (!metadata_only) {
            if (data_base + offset + nbytes > r.size()) {
                set_err(err, "LlmooNative tensor '" + td.name + "' exceeds file bounds");
                return false;
            }
            td.bytes.resize(static_cast<size_t>(nbytes));
            if (nbytes > 0) {
                if (!r.seek(static_cast<size_t>(data_base + offset)) ||
                    !r.read_exact(td.bytes.data(), static_cast<size_t>(nbytes))) {
                    set_err(err, "Failed to read LlmooNative tensor '" + td.name + "'");
                    return false;
                }
            }
        }
        out.weight_shapes[td.name] = TensorShape{td.dims, td.dtype, static_cast<size_t>(nbytes)};
        out.tensors.push_back(std::move(td));
    }

    return true;
}

bool save_llmoo_native_memory(const ModelConfig&                  cfg,
                              const VocabData&                    vocab,
                              const std::vector<ExportTensorF32>& tensors,
                              std::vector<uint8_t>&               out_bytes,
                              std::string*                        err) {
    if (tensors.empty()) {
        set_err(err, "Cannot save empty tensor list to LlmooNative");
        return false;
    }

    nlohmann::json hdr = nlohmann::json::object();
    hdr["format_version"] = 1;
    hdr["config"]         = nlohmann::json::parse(cfg.to_json());
    hdr["vocab"]          = vocab_to_json(vocab);

    nlohmann::json jt_arr = nlohmann::json::array();
    uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        const int64_t expected_el = dims_numel(t.dims);
        if (expected_el <= 0 || static_cast<size_t>(expected_el) != t.data.size()) {
            set_err(err, "Tensor '" + t.name + "' data size mismatch vs dims");
            return false;
        }
        const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        jt_arr.push_back({
            {"name", t.name},
            {"dtype", "F32"},
            {"dims", t.dims},
            {"offset", cur_off},
            {"nbytes", nbytes},
        });
        cur_off = align_up_u64(cur_off + nbytes, kLlmooAlign);
    }
    hdr["tensors"] = std::move(jt_arr);

    const std::string hdr_str = hdr.dump();
    out_bytes.clear();
    out_bytes.reserve(static_cast<size_t>(align_up_u64(24ULL + hdr_str.size(), kLlmooAlign) + cur_off));
    ByteWriter w{out_bytes};

    w.write_bytes(kLlmooMagic, 8);
    w.write_pod<uint32_t>(1); // version
    w.write_pod<uint32_t>(0); // flags
    w.write_pod<uint64_t>(hdr_str.size());
    w.write_bytes(hdr_str.data(), hdr_str.size());
    w.pad_to(static_cast<size_t>(kLlmooAlign));

    for (const auto& t : tensors) {
        const size_t nbytes = t.data.size() * sizeof(float);
        w.write_bytes(t.data.data(), nbytes);
        const size_t pad = static_cast<size_t>(align_up_u64(nbytes, kLlmooAlign) - nbytes);
        w.write_zeros(pad);
    }

    return true;
}

// ============================================================================
// Auto-discover llama2.c tokenizer.bin beside model file
// ============================================================================
std::string discover_llama2c_tokenizer(const std::string& model_path, int vocab_size) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path mp(model_path);
    fs::path dir = mp.parent_path();
    std::vector<fs::path> candidates;
    candidates.push_back(dir / (mp.stem().string() + ".tokenizer.bin"));
    candidates.push_back(dir / "tokenizer.bin");
    if (vocab_size > 0) {
        candidates.push_back(dir / ("tok" + std::to_string(vocab_size) + ".bin"));
    }
    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec)) return c.string();
    }
    return {};
}

// ============================================================================
// Q4_K scale/min unpacking helper (matches GGML & cuda_kernels.cuh)
// ============================================================================
void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

} // namespace

// ============================================================================
// Public API
// ============================================================================

ModelFileFormat parse_model_format(const std::string& s) {
    const std::string low = to_lower(s);
    if (low == "gguf")                                        return ModelFileFormat::GGUF;
    if (low == "safetensors" || low == "st")                  return ModelFileFormat::Safetensors;
    if (low == "llama2c" || low == "bin" || low == "llama2.c") return ModelFileFormat::Llama2C;
    if (low == "llmoo" || low == "llmoo_native" || low == "native") return ModelFileFormat::LlmooNative;
    return ModelFileFormat::Auto;
}

const char* model_format_name(ModelFileFormat fmt) {
    switch (fmt) {
        case ModelFileFormat::Auto:        return "auto";
        case ModelFileFormat::GGUF:        return "gguf";
        case ModelFileFormat::Safetensors: return "safetensors";
        case ModelFileFormat::Llama2C:     return "llama2c";
        case ModelFileFormat::LlmooNative: return "llmoo";
    }
    return "auto";
}

const char* model_format_extension(ModelFileFormat fmt) {
    switch (fmt) {
        case ModelFileFormat::GGUF:        return ".gguf";
        case ModelFileFormat::Safetensors: return ".safetensors";
        case ModelFileFormat::Llama2C:     return ".bin";
        case ModelFileFormat::LlmooNative: return ".llmoo";
        case ModelFileFormat::Auto:        return ".gguf";
    }
    return ".gguf";
}

ModelFileFormat detect_model_format_from_bytes(const uint8_t* data, size_t size, const std::string& hint_path) {
    if (data && size >= 4) {
        if (std::memcmp(data, "GGUF", 4) == 0) {
            return ModelFileFormat::GGUF;
        }
        if (size >= 8 && std::memcmp(data, kLlmooMagic, 8) == 0) {
            return ModelFileFormat::LlmooNative;
        }
        if (read_u32_le(data) == kLlama2CMagicV1V2) {
            return ModelFileFormat::Llama2C;
        }
        if (size >= 10) {
            const uint64_t hdr_len = read_u64_le(data);
            if (hdr_len >= 2 && hdr_len <= 256ULL * 1024ULL * 1024ULL && 8ULL + hdr_len <= size) {
                size_t a = 8;
                while (a < 8 + hdr_len && std::isspace(data[a])) ++a;
                size_t b = 8 + static_cast<size_t>(hdr_len);
                while (b > a && std::isspace(data[b - 1])) --b;
                if (a < b && data[a] == '{' && data[b - 1] == '}') {
                    return ModelFileFormat::Safetensors;
                }
            }
        }
        if (size >= 28 && is_valid_llama2c_v0_header(data, size)) {
            return ModelFileFormat::Llama2C;
        }
    }
    return detect_from_extension(hint_path);
}

ModelFileFormat detect_model_format_from_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        if (fs::exists(fs::path(path) / "model.safetensors", ec) ||
            fs::exists(fs::path(path) / "model.safetensors.index.json", ec)) {
            return ModelFileFormat::Safetensors;
        }
    }
    if (fs::is_regular_file(path, ec)) {
        const uint64_t fsz = fs::file_size(path, ec);
        if (!ec && fsz >= 4) {
            std::ifstream ifs(path, std::ios::binary);
            if (ifs.is_open()) {
                uint8_t probe[64] = {};
                const size_t nread = static_cast<size_t>(std::min<uint64_t>(sizeof(probe), fsz));
                ifs.read(reinterpret_cast<char*>(probe), static_cast<std::streamsize>(nread));
                if (ifs.gcount() >= 4) {
                    if (std::memcmp(probe, "GGUF", 4) == 0) return ModelFileFormat::GGUF;
                    if (nread >= 8 && std::memcmp(probe, kLlmooMagic, 8) == 0) return ModelFileFormat::LlmooNative;
                    if (read_u32_le(probe) == kLlama2CMagicV1V2) return ModelFileFormat::Llama2C;
                    if (nread >= 10) {
                        const uint64_t hdr_len = read_u64_le(probe);
                        if (hdr_len >= 2 && hdr_len <= 256ULL * 1024ULL * 1024ULL && 8ULL + hdr_len <= fsz) {
                            // Check first non-space byte in probe is '{'
                            size_t a = 8;
                            while (a < nread && std::isspace(probe[a])) ++a;
                            if (a < nread && probe[a] == '{') {
                                return ModelFileFormat::Safetensors;
                            }
                        }
                    }
                    if (nread >= 28 && is_valid_llama2c_v0_header(probe, static_cast<size_t>(fsz))) {
                        return ModelFileFormat::Llama2C;
                    }
                }
            }
        }
    }
    return detect_from_extension(path);
}

bool load_model_memory(const uint8_t*         data,
                       size_t                 size,
                       int                    max_ctx,
                       ParsedModel&           out,
                       std::string*           err,
                       const uint8_t*         tok_data,
                       size_t                 tok_size,
                       const std::string&     hint_path,
                       const WeightLoadHints* hints) {
    if (!data || size == 0) {
        set_err(err, "Empty model memory buffer");
        return false;
    }

    const ModelFileFormat fmt = detect_model_format_from_bytes(data, size, hint_path);
    DataReader r = DataReader::from_memory(data, size);

    switch (fmt) {
        case ModelFileFormat::GGUF:
            return load_gguf_reader(r, max_ctx, out, err);
        case ModelFileFormat::Safetensors:
            return load_safetensors_reader(r, max_ctx, out, err, "", false, nullptr, hints);
        case ModelFileFormat::Llama2C:
            return load_llama2c_reader(r, max_ctx, out, err, tok_data, tok_size);
        case ModelFileFormat::LlmooNative:
            return load_llmoo_native_reader(r, max_ctx, out, err);
        case ModelFileFormat::Auto:
        default:
            set_err(err, "Unable to detect model format from memory buffer");
            return false;
    }
}

bool load_model_file(const std::string&     path,
                     int                    max_ctx,
                     ParsedModel&           out,
                     std::string*           err,
                     const std::string&     tokenizer_path,
                     const WeightLoadHints* hints) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        set_err(err, "Model path does not exist: " + path);
        return false;
    }

    // Handle HuggingFace Safetensors directory (single model.safetensors or sharded index)
    if (fs::is_directory(path, ec)) {
        fs::path dir(path);
        fs::path single = dir / "model.safetensors";
        if (fs::is_regular_file(single, ec)) {
            return load_model_file(single.string(), max_ctx, out, err, tokenizer_path, hints);
        }
        fs::path index = dir / "model.safetensors.index.json";
        if (fs::is_regular_file(index, ec)) {
            std::ifstream ifs(index);
            if (!ifs.is_open()) {
                set_err(err, "Failed to open safetensors index: " + index.string());
                return false;
            }
            nlohmann::json idx_json;
            try {
                idx_json = nlohmann::json::parse(ifs);
            } catch (const std::exception& ex) {
                set_err(err, std::string("Invalid safetensors index JSON: ") + ex.what());
                return false;
            }
            std::vector<std::string> shards;
            std::unordered_set<std::string> seen;
            if (idx_json.contains("weight_map") && idx_json["weight_map"].is_object()) {
                for (auto it = idx_json["weight_map"].begin(); it != idx_json["weight_map"].end(); ++it) {
                    if (it.value().is_string()) {
                        const std::string sf = it.value().get<std::string>();
                        if (seen.insert(sf).second) shards.push_back(sf);
                    }
                }
            }
            std::sort(shards.begin(), shards.end());
            if (shards.empty()) {
                set_err(err, "No shard files listed in " + index.string());
                return false;
            }
            out = ParsedModel{};
            out.format = ModelFileFormat::Safetensors;
            for (const auto& sf : shards) {
                ParsedModel shard_m;
                if (!load_model_file((dir / sf).string(), max_ctx, shard_m, err, tokenizer_path, hints)) {
                    return false;
                }
                if (out.cfg.arch.empty()) out.cfg = shard_m.cfg;
                if (out.vocab.tokens.empty() && !shard_m.vocab.tokens.empty()) out.vocab = shard_m.vocab;
                for (auto& t : shard_m.tensors) out.tensors.push_back(std::move(t));
            }
            populate_weight_shapes(out);
            return true;
        }
        set_err(err, "Directory does not contain model.safetensors or model.safetensors.index.json: " + path);
        return false;
    }

    const ModelFileFormat fmt = detect_model_format_from_path(path);
    if (fmt == ModelFileFormat::Auto) {
        set_err(err, "Unable to detect model format for file: " + path);
        return false;
    }

    const uint64_t fsz = fs::file_size(path, ec);
    if (ec || fsz == 0) {
        set_err(err, "Failed to read file size (or empty file): " + path);
        return false;
    }

    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        set_err(err, "Failed to open model file: " + path);
        return false;
    }
    DataReader r = DataReader::from_file(fp, static_cast<size_t>(fsz));

    bool ok = false;
    switch (fmt) {
        case ModelFileFormat::GGUF:
            ok = load_gguf_reader(r, max_ctx, out, err);
            break;
        case ModelFileFormat::Safetensors:
            ok = load_safetensors_reader(r, max_ctx, out, err, fs::path(path).parent_path().string(),
                                         false, nullptr, hints);
            break;
        case ModelFileFormat::Llama2C: {
            // Peek vocab_size first for tokenizer auto-discovery if needed
            std::vector<uint8_t> tok_buf;
            std::string tok_file = tokenizer_path;
            if (!tok_file.empty()) {
                if (!read_file_bytes(tok_file, tok_buf, err)) {
                    std::fclose(fp);
                    return false;
                }
            } else {
                // Peek header to know vocab_size for tok<V>.bin discovery
                uint8_t hdr[40] = {};
                const size_t npeek = std::min<size_t>(sizeof(hdr), static_cast<size_t>(fsz));
                int peek_vocab = 0;
                if (npeek >= 28 && r.read_exact(hdr, npeek)) {
                    if (read_u32_le(hdr) == kLlama2CMagicV1V2 && npeek >= 32) {
                        peek_vocab = std::abs(read_i32_le(hdr + 28));
                    } else {
                        peek_vocab = std::abs(read_i32_le(hdr + 20));
                    }
                    r.seek(0);
                }
                tok_file = discover_llama2c_tokenizer(path, peek_vocab);
                if (!tok_file.empty()) {
                    std::string tok_err;
                    (void)read_file_bytes(tok_file, tok_buf, &tok_err);
                }
            }
            ok = load_llama2c_reader(r, max_ctx, out, err,
                                     tok_buf.empty() ? nullptr : tok_buf.data(),
                                     tok_buf.size());
            break;
        }
        case ModelFileFormat::LlmooNative:
            ok = load_llmoo_native_reader(r, max_ctx, out, err);
            break;
        case ModelFileFormat::Auto:
            ok = false;
            break;
    }

    std::fclose(fp);
    return ok;
}

bool load_model_file_streaming(const std::string&          path,
                               int                         max_ctx,
                               ModelConfig&                out_cfg,
                               VocabData&                  out_vocab,
                               TensorShapeMap&             out_weight_shapes,
                               const TensorStreamCallback& on_tensor,
                               std::string*                err,
                               const std::string&          tokenizer_path,
                               const WeightLoadHints*      hints) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        set_err(err, "Model path does not exist: " + path);
        return false;
    }

    out_cfg.clear();
    out_vocab = VocabData{};
    out_weight_shapes.clear();

    // Directory of Safetensors (single or sharded): stream shard-by-shard, tensor-by-tensor!
    if (fs::is_directory(path, ec)) {
        fs::path dir(path);
        fs::path single = dir / "model.safetensors";
        if (fs::is_regular_file(single, ec)) {
            return load_model_file_streaming(single.string(), max_ctx, out_cfg, out_vocab,
                                             out_weight_shapes, on_tensor, err, tokenizer_path, hints);
        }
        fs::path index = dir / "model.safetensors.index.json";
        if (!fs::is_regular_file(index, ec)) {
            set_err(err, "Directory does not contain model.safetensors or model.safetensors.index.json: " + path);
            return false;
        }
        std::ifstream ifs(index);
        if (!ifs.is_open()) {
            set_err(err, "Failed to open safetensors index: " + index.string());
            return false;
        }
        nlohmann::json idx_json;
        try {
            idx_json = nlohmann::json::parse(ifs);
        } catch (const std::exception& ex) {
            set_err(err, std::string("Invalid safetensors index JSON: ") + ex.what());
            return false;
        }
        std::vector<std::string> shards;
        std::unordered_set<std::string> seen;
        if (idx_json.contains("weight_map") && idx_json["weight_map"].is_object()) {
            for (auto it = idx_json["weight_map"].begin(); it != idx_json["weight_map"].end(); ++it) {
                if (it.value().is_string()) {
                    const std::string sf = it.value().get<std::string>();
                    if (seen.insert(sf).second) shards.push_back(sf);
                }
            }
        }
        std::sort(shards.begin(), shards.end());
        if (shards.empty()) {
            set_err(err, "No shard files listed in " + index.string());
            return false;
        }

        // Stream each shard directly to consumer (freeing each tensor's host bytes immediately!)
        for (const auto& sf : shards) {
            const std::string shard_path = (dir / sf).string();
            const uint64_t fsz = fs::file_size(shard_path, ec);
            if (ec || fsz == 0) {
                set_err(err, "Failed to read shard size: " + shard_path);
                return false;
            }
            FILE* fp = std::fopen(shard_path.c_str(), "rb");
            if (!fp) {
                set_err(err, "Failed to open shard file: " + shard_path);
                return false;
            }
            DataReader r = DataReader::from_file(fp, static_cast<size_t>(fsz));
            ParsedModel shard_meta;
            const bool ok = load_safetensors_reader(r, max_ctx, shard_meta, err, dir.string(),
                                                    /*metadata_only=*/false, &on_tensor, hints);
            std::fclose(fp);
            if (!ok) return false;
            if (out_cfg.arch.empty()) out_cfg = std::move(shard_meta.cfg);
            if (out_vocab.tokens.empty() && !shard_meta.vocab.tokens.empty()) {
                out_vocab = std::move(shard_meta.vocab);
            } else if (out_vocab.bos_id < 0 && shard_meta.vocab.bos_id >= 0) {
                out_vocab.bos_id = shard_meta.vocab.bos_id;
                out_vocab.eos_id = shard_meta.vocab.eos_id;
            }
            for (auto& [k, sh] : shard_meta.weight_shapes) {
                out_weight_shapes[k] = std::move(sh);
            }
        }
        return true;
    }

    const ModelFileFormat fmt = detect_model_format_from_path(path);
    if (fmt == ModelFileFormat::GGUF || fmt == ModelFileFormat::Safetensors) {
        const uint64_t fsz = fs::file_size(path, ec);
        if (ec || fsz == 0) {
            set_err(err, "Failed to read file size: " + path);
            return false;
        }
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            set_err(err, "Failed to open model file: " + path);
            return false;
        }
        DataReader r = DataReader::from_file(fp, static_cast<size_t>(fsz));
        ParsedModel meta;
        bool ok = false;
        if (fmt == ModelFileFormat::GGUF) {
            ok = load_gguf_reader(r, max_ctx, meta, err, /*metadata_only=*/false, &on_tensor);
        } else {
            ok = load_safetensors_reader(r, max_ctx, meta, err, fs::path(path).parent_path().string(),
                                         /*metadata_only=*/false, &on_tensor, hints);
        }
        std::fclose(fp);
        if (!ok) return false;
        out_cfg           = std::move(meta.cfg);
        out_vocab         = std::move(meta.vocab);
        out_weight_shapes = std::move(meta.weight_shapes);
        return true;
    }

    // Fallback for smaller formats (Llama2C / LlmooNative)
    ParsedModel parsed;
    if (!load_model_file(path, max_ctx, parsed, err, tokenizer_path, hints)) return false;
    out_cfg           = std::move(parsed.cfg);
    out_vocab         = std::move(parsed.vocab);
    out_weight_shapes = std::move(parsed.weight_shapes);
    for (auto& t : parsed.tensors) {
        if (on_tensor && !on_tensor(std::move(t))) {
            set_err(err, "Streaming consumer rejected tensor");
            return false;
        }
    }
    return true;
}

namespace {

std::string strip_lora_base_prefix(const std::string& raw) {
    if (raw.compare(0, 22, "model.diffusion_model.") == 0) return raw.substr(22);
    if (raw.compare(0, 16, "diffusion_model.") == 0)       return raw.substr(16);
    if (raw.compare(0, 12, "transformer.") == 0)           return raw.substr(12);
    return raw;
}

struct LoraDeltaPair {
    int                rank    = 0;
    int                in_dim  = 0;
    int                out_dim = 0;
    float              scale   = 1.0f;
    std::vector<float> a_rk; // [rank, in_dim] row-major
    std::vector<float> b_or; // [out_dim, rank] row-major
};

void sgemm_accum_delta(int out_dim, int in_dim, int rank, float scale,
                       const float* b_or, const float* a_rk, float* w_oi) {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out_dim, in_dim, rank,
                scale,
                b_or, rank,
                a_rk, in_dim,
                1.0f,
                w_oi, in_dim);
#else
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned n_thr = (out_dim >= 256) ? std::min<unsigned>(hw, 16u) : 1u;
    auto worker = [&](int r0, int r1) {
        for (int o = r0; o < r1; ++o) {
            const float* br = b_or + static_cast<size_t>(o) * rank;
            float*       wr = w_oi + static_cast<size_t>(o) * in_dim;
            for (int r = 0; r < rank; ++r) {
                const float s = scale * br[r];
                const float* ar = a_rk + static_cast<size_t>(r) * in_dim;
                for (int k = 0; k < in_dim; ++k) wr[k] += s * ar[k];
            }
        }
    };
    if (n_thr <= 1u) {
        worker(0, out_dim);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        const int chunk = (out_dim + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
        for (unsigned t = 0; t < n_thr; ++t) {
            const int r0 = static_cast<int>(t) * chunk;
            const int r1 = std::min(out_dim, r0 + chunk);
            if (r0 < r1) threads.emplace_back(worker, r0, r1);
        }
        for (auto& th : threads) th.join();
    }
#endif
}

bool build_lora_delta_map(const std::vector<LoraLoadSpec>&                                   loras,
                          std::unordered_map<std::string, std::vector<LoraDeltaPair>>&       out_map,
                          std::string*                                                       err) {
    out_map.clear();
    for (const auto& spec : loras) {
        if (spec.path.empty() || std::fabs(spec.strength) < 1e-9f) continue;
        ParsedModel lpm;
        if (!load_model_file(spec.path, /*max_ctx=*/0, lpm, err)) return false;

        struct RawPair {
            const RawTensorData* a = nullptr;
            const RawTensorData* b = nullptr;
            const RawTensorData* alpha = nullptr;
        };
        std::unordered_map<std::string, RawPair> grouped;
        for (const auto& t : lpm.tensors) {
            const std::string k = strip_lora_base_prefix(t.name);
            if (ends_with_str(k, ".lora_A.weight")) {
                grouped[strip_suffix_str(k, ".lora_A.weight") + ".weight"].a = &t;
            } else if (ends_with_str(k, ".lora_down.weight")) {
                grouped[strip_suffix_str(k, ".lora_down.weight") + ".weight"].a = &t;
            } else if (ends_with_str(k, ".lora_B.weight")) {
                grouped[strip_suffix_str(k, ".lora_B.weight") + ".weight"].b = &t;
            } else if (ends_with_str(k, ".lora_up.weight")) {
                grouped[strip_suffix_str(k, ".lora_up.weight") + ".weight"].b = &t;
            } else if (ends_with_str(k, ".alpha")) {
                grouped[strip_suffix_str(k, ".alpha") + ".weight"].alpha = &t;
            } else if (ends_with_str(k, ".lora_alpha")) {
                grouped[strip_suffix_str(k, ".lora_alpha") + ".weight"].alpha = &t;
            }
        }

        for (const auto& [base_w, rp] : grouped) {
            if (!rp.a || !rp.b || rp.a->dims.size() != 2u || rp.b->dims.size() != 2u) continue;
            // llmoo 2D dims are [in, out]: A has st_shape [rank, in] -> dims {in, rank}; B has st_shape [out, rank] -> dims {rank, out}
            const int in_d  = static_cast<int>(rp.a->dims[0]);
            const int rank  = static_cast<int>(rp.a->dims[1]);
            const int b_rk  = static_cast<int>(rp.b->dims[0]);
            const int out_d = static_cast<int>(rp.b->dims[1]);
            if (rank <= 0 || rank != b_rk || in_d <= 0 || out_d <= 0) continue;

            LoraDeltaPair pair;
            pair.rank    = rank;
            pair.in_dim  = in_d;
            pair.out_dim = out_d;
            if (!decode_tensor_f32(*rp.a, pair.a_rk, err)) return false;
            if (!decode_tensor_f32(*rp.b, pair.b_or, err)) return false;
            float alpha = static_cast<float>(rank);
            if (rp.alpha) {
                std::vector<float> av;
                if (decode_tensor_f32(*rp.alpha, av, nullptr) && !av.empty()) alpha = av[0];
            }
            pair.scale = spec.strength * (alpha / static_cast<float>(std::max(1, rank)));
            out_map[base_w].push_back(std::move(pair));
        }
    }
    return true;
}

void apply_lora_deltas_inplace(RawTensorData& td,
                               const std::unordered_map<std::string, std::vector<LoraDeltaPair>>& lora_map) {
    if (lora_map.empty() || td.dims.size() != 2u || td.mlx_affine.enabled || td.fp8_quant.enabled) return;
    if (td.dtype != DType::F32 && td.dtype != DType::F16 && td.dtype != DType::BF16) return;

    const std::string key = strip_lora_base_prefix(td.name);
    auto it = lora_map.find(key);
    if (it == lora_map.end()) return;

    const int in_d  = static_cast<int>(td.dims[0]);
    const int out_d = static_cast<int>(td.dims[1]);
    std::vector<float> w_f32;
    if (!decode_tensor_f32(td, w_f32, nullptr)) return;
    if (w_f32.size() != static_cast<size_t>(out_d) * static_cast<size_t>(in_d)) return;

    bool any_applied = false;
    for (const auto& pair : it->second) {
        if (pair.in_dim != in_d || pair.out_dim != out_d) continue;
        sgemm_accum_delta(out_d, in_d, pair.rank, pair.scale, pair.b_or.data(), pair.a_rk.data(), w_f32.data());
        any_applied = true;
    }
    if (!any_applied) return;

    const size_t nel = w_f32.size();
    if (td.dtype == DType::F32) {
        td.bytes.resize(nel * 4u);
        std::memcpy(td.bytes.data(), w_f32.data(), nel * 4u);
    } else if (td.dtype == DType::BF16) {
        td.bytes.resize(nel * 2u);
        auto* dst = reinterpret_cast<uint16_t*>(td.bytes.data());
        for (size_t i = 0; i < nel; ++i) dst[i] = f32_to_bf16_bits(w_f32[i]);
    } else if (td.dtype == DType::F16) {
        td.bytes.resize(nel * 2u);
        auto* dst = reinterpret_cast<uint16_t*>(td.bytes.data());
        for (size_t i = 0; i < nel; ++i) dst[i] = f32_to_fp16_bits(w_f32[i]);
    }
}

} // namespace

bool load_model_file_streaming_with_lora(const std::string&               path,
                                         int                              max_ctx,
                                         const std::vector<LoraLoadSpec>& loras,
                                         ModelConfig&                     out_cfg,
                                         VocabData&                       out_vocab,
                                         TensorShapeMap&                  out_weight_shapes,
                                         const TensorStreamCallback&      on_tensor,
                                         std::string*                     err,
                                         const std::string&               tokenizer_path,
                                         const WeightLoadHints*           hints) {
    bool has_active = false;
    for (const auto& s : loras) {
        if (!s.path.empty() && std::fabs(s.strength) >= 1e-9f) { has_active = true; break; }
    }
    if (!has_active) {
        return load_model_file_streaming(path, max_ctx, out_cfg, out_vocab, out_weight_shapes,
                                         on_tensor, err, tokenizer_path, hints);
    }
    std::unordered_map<std::string, std::vector<LoraDeltaPair>> lora_map;
    if (!build_lora_delta_map(loras, lora_map, err)) return false;

    TensorStreamCallback wrapped = [&](RawTensorData&& td) -> bool {
        apply_lora_deltas_inplace(td, lora_map);
        return on_tensor ? on_tensor(std::move(td)) : true;
    };
    return load_model_file_streaming(path, max_ctx, out_cfg, out_vocab, out_weight_shapes,
                                     wrapped, err, tokenizer_path, hints);
}

bool load_model_file_with_lora(const std::string&               path,
                               int                              max_ctx,
                               const std::vector<LoraLoadSpec>& loras,
                               ParsedModel&                     out,
                               std::string*                     err,
                               const std::string&               tokenizer_path,
                               const WeightLoadHints*           hints) {
    out = ParsedModel{};
    out.format = detect_model_format_from_path(path);
    return load_model_file_streaming_with_lora(
        path, max_ctx, loras, out.cfg, out.vocab, out.weight_shapes,
        [&](RawTensorData&& td) {
            out.tensors.push_back(std::move(td));
            return true;
        },
        err, tokenizer_path, hints);
}

bool inspect_model_metadata_memory(const uint8_t*     data,
                                   size_t             size,
                                   ParsedModel&       out_meta,
                                   std::string*       err,
                                   const std::string& hint_path) {
    if (!data || size == 0) {
        set_err(err, "Empty model memory buffer");
        return false;
    }

    const ModelFileFormat fmt = detect_model_format_from_bytes(data, size, hint_path);
    DataReader r = DataReader::from_memory(data, size);

    switch (fmt) {
        case ModelFileFormat::GGUF:
            return load_gguf_reader(r, /*max_ctx=*/0, out_meta, err, /*metadata_only=*/true);
        case ModelFileFormat::Safetensors:
            return load_safetensors_reader(r, /*max_ctx=*/0, out_meta, err, /*sibling_dir=*/"", /*metadata_only=*/true);
        case ModelFileFormat::Llama2C:
            return load_llama2c_reader(r, /*max_ctx=*/0, out_meta, err, nullptr, 0, /*metadata_only=*/true);
        case ModelFileFormat::LlmooNative:
            return load_llmoo_native_reader(r, /*max_ctx=*/0, out_meta, err, /*metadata_only=*/true);
        case ModelFileFormat::Auto:
        default:
            set_err(err, "Unable to detect model format from memory buffer");
            return false;
    }
}

bool inspect_model_metadata_file(const std::string& path,
                                 ParsedModel&       out_meta,
                                 std::string*       err,
                                 bool               include_vocab) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        set_err(err, "Model path does not exist: " + path);
        return false;
    }

    if (fs::is_directory(path, ec)) {
        fs::path dir(path);
        fs::path single = dir / "model.safetensors";
        if (fs::is_regular_file(single, ec)) {
            return inspect_model_metadata_file(single.string(), out_meta, err, include_vocab);
        }
        fs::path index = dir / "model.safetensors.index.json";
        if (fs::is_regular_file(index, ec)) {
            std::ifstream ifs(index);
            if (!ifs.is_open()) {
                set_err(err, "Failed to open safetensors index: " + index.string());
                return false;
            }
            nlohmann::json idx_json;
            try {
                idx_json = nlohmann::json::parse(ifs);
            } catch (const std::exception& ex) {
                set_err(err, std::string("Invalid safetensors index JSON: ") + ex.what());
                return false;
            }
            std::vector<std::string> shards;
            std::unordered_set<std::string> seen;
            if (idx_json.contains("weight_map") && idx_json["weight_map"].is_object()) {
                for (auto it = idx_json["weight_map"].begin(); it != idx_json["weight_map"].end(); ++it) {
                    if (it.value().is_string()) {
                        const std::string sf = it.value().get<std::string>();
                        if (seen.insert(sf).second) shards.push_back(sf);
                    }
                }
            }
            std::sort(shards.begin(), shards.end());
            if (shards.empty()) {
                set_err(err, "No shard files listed in " + index.string());
                return false;
            }
            out_meta = ParsedModel{};
            out_meta.format = ModelFileFormat::Safetensors;
            for (const auto& sf : shards) {
                ParsedModel shard_m;
                if (!inspect_model_metadata_file((dir / sf).string(), shard_m, err)) {
                    return false;
                }
                if (out_meta.cfg.arch.empty()) out_meta.cfg = shard_m.cfg;
                for (auto& t : shard_m.tensors) {
                    out_meta.weight_shapes[t.name] = shard_m.weight_shapes[t.name];
                    out_meta.tensors.push_back(std::move(t));
                }
            }
            return true;
        }
        set_err(err, "Directory does not contain model.safetensors or model.safetensors.index.json: " + path);
        return false;
    }

    const ModelFileFormat fmt = detect_model_format_from_path(path);
    if (fmt == ModelFileFormat::Auto) {
        set_err(err, "Unable to detect model format for file: " + path);
        return false;
    }

    const uint64_t fsz = fs::file_size(path, ec);
    if (ec || fsz == 0) {
        set_err(err, "Failed to read file size (or empty file): " + path);
        return false;
    }

    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        set_err(err, "Failed to open model file: " + path);
        return false;
    }
    DataReader r = DataReader::from_file(fp, static_cast<size_t>(fsz));

    bool ok = false;
    switch (fmt) {
        case ModelFileFormat::GGUF:
            ok = load_gguf_reader(r, /*max_ctx=*/0, out_meta, err, /*metadata_only=*/true, nullptr, include_vocab);
            break;
        case ModelFileFormat::Safetensors:
            ok = load_safetensors_reader(r, /*max_ctx=*/0, out_meta, err,
                                         fs::path(path).parent_path().string(), /*metadata_only=*/true);
            break;
        case ModelFileFormat::Llama2C:
            ok = load_llama2c_reader(r, /*max_ctx=*/0, out_meta, err, nullptr, 0, /*metadata_only=*/true);
            break;
        case ModelFileFormat::LlmooNative:
            ok = load_llmoo_native_reader(r, /*max_ctx=*/0, out_meta, err, /*metadata_only=*/true);
            break;
        case ModelFileFormat::Auto:
            ok = false;
            break;
    }

    std::fclose(fp);
    return ok;
}

namespace {

ModelFileFormat detect_model_format_from_reader(DataReader& r, const std::string& hint_path) {
    if (r.size() >= 4) {
        uint8_t probe[64] = {};
        const size_t nread = std::min<size_t>(sizeof(probe), r.size());
        if (r.seek(0) && r.read_exact(probe, nread)) {
            r.seek(0);
            if (std::memcmp(probe, "GGUF", 4) == 0) return ModelFileFormat::GGUF;
            if (nread >= 8 && std::memcmp(probe, kLlmooMagic, 8) == 0) return ModelFileFormat::LlmooNative;
            if (read_u32_le(probe) == kLlama2CMagicV1V2) return ModelFileFormat::Llama2C;
            if (nread >= 10) {
                const uint64_t hdr_len = read_u64_le(probe);
                if (hdr_len >= 2 && hdr_len <= 256ULL * 1024ULL * 1024ULL && 8ULL + hdr_len <= r.size()) {
                    size_t a = 8;
                    while (a < nread && std::isspace(probe[a])) ++a;
                    if (a < nread && probe[a] == '{') {
                        return ModelFileFormat::Safetensors;
                    }
                }
            }
            if (nread >= 28 && is_valid_llama2c_v0_header(probe, r.size())) {
                return ModelFileFormat::Llama2C;
            }
        }
        r.seek(0);
    }
    return detect_from_extension(hint_path);
}

} // namespace

bool inspect_model_metadata_pread(const PreadFn&     pread,
                                  size_t             total_size,
                                  ParsedModel&       out_meta,
                                  std::string*       err,
                                  const std::string& hint_path) {
    if (!pread || total_size == 0) {
        set_err(err, "Empty pread stream");
        return false;
    }

    DataReader r = DataReader::from_pread(pread, total_size);
    const ModelFileFormat fmt = detect_model_format_from_reader(r, hint_path);

    switch (fmt) {
        case ModelFileFormat::GGUF:
            return load_gguf_reader(r, /*max_ctx=*/0, out_meta, err, /*metadata_only=*/true);
        case ModelFileFormat::Safetensors:
            return load_safetensors_reader(r, /*max_ctx=*/0, out_meta, err, /*sibling_dir=*/"", /*metadata_only=*/true);
        case ModelFileFormat::Llama2C:
            return load_llama2c_reader(r, /*max_ctx=*/0, out_meta, err, nullptr, 0, /*metadata_only=*/true);
        case ModelFileFormat::LlmooNative:
            return load_llmoo_native_reader(r, /*max_ctx=*/0, out_meta, err, /*metadata_only=*/true);
        case ModelFileFormat::Auto:
        default:
            set_err(err, "Unable to detect model format from pread stream");
            return false;
    }
}

bool load_model_pread(const PreadFn&         pread,
                      size_t                 total_size,
                      int                    max_ctx,
                      ParsedModel&           out,
                      std::string*           err,
                      const uint8_t*         tok_data,
                      size_t                 tok_size,
                      const std::string&     hint_path,
                      const WeightLoadHints* hints) {
    if (!pread || total_size == 0) {
        set_err(err, "Empty pread stream");
        return false;
    }

    DataReader r = DataReader::from_pread(pread, total_size);
    const ModelFileFormat fmt = detect_model_format_from_reader(r, hint_path);

    switch (fmt) {
        case ModelFileFormat::GGUF:
            return load_gguf_reader(r, max_ctx, out, err, /*metadata_only=*/false);
        case ModelFileFormat::Safetensors:
            return load_safetensors_reader(r, max_ctx, out, err, /*sibling_dir=*/"", /*metadata_only=*/false, nullptr, hints);
        case ModelFileFormat::Llama2C:
            return load_llama2c_reader(r, max_ctx, out, err, tok_data, tok_size, /*metadata_only=*/false);
        case ModelFileFormat::LlmooNative:
            return load_llmoo_native_reader(r, max_ctx, out, err, /*metadata_only=*/false);
        case ModelFileFormat::Auto:
        default:
            set_err(err, "Unable to detect model format from pread stream");
            return false;
    }
}

bool load_model_pread_streaming(const PreadFn&              pread,
                                size_t                      total_size,
                                int                         max_ctx,
                                ModelConfig&                out_cfg,
                                VocabData&                  out_vocab,
                                TensorShapeMap&             out_weight_shapes,
                                const TensorStreamCallback& on_tensor,
                                std::string*                err,
                                const uint8_t*              tok_data,
                                size_t                      tok_size,
                                const std::string&          hint_path,
                                const WeightLoadHints*      hints) {
    if (!pread || total_size == 0) {
        set_err(err, "Empty pread stream");
        return false;
    }
    out_cfg.clear();
    out_vocab = VocabData{};
    out_weight_shapes.clear();

    DataReader r = DataReader::from_pread(pread, total_size);
    const ModelFileFormat fmt = detect_model_format_from_reader(r, hint_path);

    if (fmt == ModelFileFormat::GGUF || fmt == ModelFileFormat::Safetensors) {
        ParsedModel meta;
        const bool ok = (fmt == ModelFileFormat::GGUF)
                            ? load_gguf_reader(r, max_ctx, meta, err, /*metadata_only=*/false, &on_tensor)
                            : load_safetensors_reader(r, max_ctx, meta, err, /*sibling_dir=*/"",
                                                      /*metadata_only=*/false, &on_tensor, hints);
        if (!ok) return false;
        out_cfg           = std::move(meta.cfg);
        out_vocab         = std::move(meta.vocab);
        out_weight_shapes = std::move(meta.weight_shapes);
        return true;
    }

    ParsedModel parsed;
    bool ok = false;
    if (fmt == ModelFileFormat::Llama2C) {
        ok = load_llama2c_reader(r, max_ctx, parsed, err, tok_data, tok_size, /*metadata_only=*/false);
    } else if (fmt == ModelFileFormat::LlmooNative) {
        ok = load_llmoo_native_reader(r, max_ctx, parsed, err, /*metadata_only=*/false);
    } else {
        set_err(err, "Unable to detect model format from pread stream");
        return false;
    }
    if (!ok) return false;
    out_cfg           = std::move(parsed.cfg);
    out_vocab         = std::move(parsed.vocab);
    out_weight_shapes = std::move(parsed.weight_shapes);
    for (auto& t : parsed.tensors) {
        if (on_tensor && !on_tensor(std::move(t))) {
            set_err(err, "Streaming consumer rejected tensor");
            return false;
        }
    }
    return true;
}

bool save_model_memory(ModelFileFormat                     fmt,
                       const ModelConfig&                  cfg,
                       const VocabData&                    vocab,
                       const std::vector<ExportTensorF32>& tensors,
                       std::vector<uint8_t>&               out_bytes,
                       std::string*                        err) {
    if (fmt == ModelFileFormat::Auto) {
        fmt = ModelFileFormat::GGUF;
    }
    switch (fmt) {
        case ModelFileFormat::GGUF:
            return save_gguf_memory(cfg, vocab, tensors, out_bytes, err);
        case ModelFileFormat::Safetensors:
            return save_safetensors_memory(cfg, vocab, tensors, out_bytes, err);
        case ModelFileFormat::Llama2C:
            return save_llama2c_memory(cfg, tensors, out_bytes, err);
        case ModelFileFormat::LlmooNative:
            return save_llmoo_native_memory(cfg, vocab, tensors, out_bytes, err);
        case ModelFileFormat::Auto:
        default:
            set_err(err, "Unsupported save format");
            return false;
    }
}

bool save_model_file(const std::string&                  path,
                     ModelFileFormat                     fmt,
                     const ModelConfig&                  cfg,
                     const VocabData&                    vocab,
                     const std::vector<ExportTensorF32>& tensors,
                     std::string*                        err) {
    if (path.empty()) {
        set_err(err, "Output model path is empty");
        return false;
    }
    if (fmt == ModelFileFormat::Auto) {
        fmt = detect_from_extension(path);
        if (fmt == ModelFileFormat::Auto) fmt = ModelFileFormat::GGUF;
    }
    std::vector<uint8_t> bytes;
    if (!save_model_memory(fmt, cfg, vocab, tensors, bytes, err)) {
        return false;
    }
    return write_file_bytes(path, bytes, err);
}

bool decode_tensor_f32(const RawTensorData& t, std::vector<float>& out, std::string* err) {
    const int64_t nel_i64 = dims_numel(t.dims);
    if (nel_i64 <= 0) {
        out.clear();
        return true;
    }
    const size_t n = static_cast<size_t>(nel_i64);

    if (t.mlx_affine.enabled) {
        if (t.dims.size() < 2) {
            set_err(err, "MLX affine tensor '" + t.name + "' requires >= 2D dims");
            return false;
        }
        const int bits = t.mlx_affine.bits;
        const int gs   = t.mlx_affine.group_size;
        if ((bits != 4 && bits != 8) || gs <= 0) {
            set_err(err, "Unsupported MLX affine bits/group_size for '" + t.name + "'");
            return false;
        }
        const size_t in_f = static_cast<size_t>(t.dims[0]);
        if (in_f == 0 || (in_f % static_cast<size_t>(gs)) != 0 || ((in_f * static_cast<size_t>(bits)) % 32) != 0) {
            set_err(err, "Invalid MLX affine shape for '" + t.name + "'");
            return false;
        }
        const size_t total_rows = n / in_f;
        const size_t n_groups   = in_f / static_cast<size_t>(gs);
        const size_t u32_per_row = (in_f * static_cast<size_t>(bits)) / 32;
        const size_t need_w_bytes = total_rows * u32_per_row * sizeof(uint32_t);
        const size_t sc_elem_b = (t.mlx_affine.scale_dtype == DType::F32) ? 4u : 2u;
        const size_t need_sc_bytes = total_rows * n_groups * sc_elem_b;
        if (t.bytes.size() < need_w_bytes ||
            t.mlx_affine.scales.size() < need_sc_bytes ||
            t.mlx_affine.biases.size() < need_sc_bytes) {
            set_err(err, "MLX affine tensor '" + t.name + "' payload too small");
            return false;
        }
        auto read_sb = [&](const uint8_t* ptr, size_t idx) -> float {
            if (t.mlx_affine.scale_dtype == DType::BF16) return bf16_bits_to_f32(read_u16_le(ptr + idx * 2));
            if (t.mlx_affine.scale_dtype == DType::F16)  return fp16_bits_to_f32(read_u16_le(ptr + idx * 2));
            float v = 0.0f;
            std::memcpy(&v, ptr + idx * 4, 4);
            return v;
        };

        out.resize(n);
        const uint8_t* w_base = t.bytes.data();
        const uint8_t* s_base = t.mlx_affine.scales.data();
        const uint8_t* b_base = t.mlx_affine.biases.data();

        for (size_t r = 0; r < total_rows; ++r) {
            const uint8_t* w_row = w_base + r * u32_per_row * 4;
            float* dst_row = out.data() + r * in_f;
            for (size_t g = 0; g < n_groups; ++g) {
                const float sc = read_sb(s_base, r * n_groups + g);
                const float bi = read_sb(b_base, r * n_groups + g);
                const size_t k0 = g * static_cast<size_t>(gs);
                if (bits == 8) {
                    const uint8_t* wg = w_row + k0;
                    for (int j = 0; j < gs; ++j) {
                        dst_row[k0 + static_cast<size_t>(j)] = static_cast<float>(wg[j]) * sc + bi;
                    }
                } else {
                    const uint8_t* wg = w_row + (k0 >> 1);
                    for (int j = 0; j < gs; j += 2) {
                        const uint8_t bv = wg[j >> 1];
                        dst_row[k0 + static_cast<size_t>(j)]     = static_cast<float>(bv & 0x0Fu) * sc + bi;
                        dst_row[k0 + static_cast<size_t>(j + 1)] = static_cast<float>(bv >> 4) * sc + bi;
                    }
                }
            }
        }
        return true;
    }

    if (t.fp8_quant.enabled) {
        if (t.bytes.size() < n) {
            set_err(err, "FP8 tensor '" + t.name + "' payload too small");
            return false;
        }
        const size_t out_f = (t.dims.size() >= 2) ? static_cast<size_t>(t.dims.back()) : 1u;
        const size_t in_f  = (out_f > 0u) ? (n / out_f) : n;
        const int    sr    = std::max(1, t.fp8_quant.scale_rows);
        const int    sc    = std::max(1, t.fp8_quant.scale_cols);
        const int    br    = std::max(1, t.fp8_quant.blk_r);
        const int    bc    = std::max(1, t.fp8_quant.blk_c);
        const bool   e5m2  = t.fp8_quant.is_e5m2;
        const auto&  sf16  = t.fp8_quant.scale_f16;

        out.resize(n);
        for (size_t r_i = 0; r_i < out_f; ++r_i) {
            const int s_r = (sr <= 1) ? 0 : std::min(sr - 1, static_cast<int>(r_i) / br);
            for (size_t c_i = 0; c_i < in_f; ++c_i) {
                const size_t idx = r_i * in_f + c_i;
                const float  v   = e5m2 ? fp8_e5m2_to_f32(t.bytes[idx]) : fp8_e4m3_to_f32(t.bytes[idx]);
                float sv = 1.0f;
                if (!sf16.empty()) {
                    const int    s_c  = (sc <= 1) ? 0 : std::min(sc - 1, static_cast<int>(c_i) / bc);
                    const size_t spos = static_cast<size_t>(s_r * sc + s_c);
                    sv = fp16_bits_to_f32(sf16[std::min(spos, sf16.size() - 1u)]);
                }
                out[idx] = v * sv;
            }
        }
        return true;
    }

    const size_t expected_bytes = dtype_nbytes(t.dtype, n);
    if (t.bytes.size() < expected_bytes) {
        set_err(err, "Tensor '" + t.name + "' payload too small for dtype " + dtype_name(t.dtype));
        return false;
    }

    out.resize(n);
    const uint8_t* src = t.bytes.data();

    switch (t.dtype) {
        case DType::F32:
            std::memcpy(out.data(), src, n * sizeof(float));
            return true;

        case DType::F16:
            for (size_t i = 0; i < n; ++i) {
                out[i] = fp16_bits_to_f32(read_u16_le(src + i * 2));
            }
            return true;

        case DType::BF16:
            for (size_t i = 0; i < n; ++i) {
                out[i] = bf16_bits_to_f32(read_u16_le(src + i * 2));
            }
            return true;

        case DType::Q8_0: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 34;
                const float d = fp16_bits_to_f32(read_u16_le(bp));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (size_t i = 0; i < 32; ++i) {
                    out[b * 32 + i] = static_cast<float>(qs[i]) * d;
                }
            }
            return true;
        }

        case DType::Q4_0: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18;
                const float d = fp16_bits_to_f32(read_u16_le(bp));
                const uint8_t* qs = bp + 2;
                for (size_t j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
                    const int x1 = static_cast<int>(qs[j] >> 4) - 8;
                    out[b * 32 + j]      = static_cast<float>(x0) * d;
                    out[b * 32 + j + 16] = static_cast<float>(x1) * d;
                }
            }
            return true;
        }

        case DType::Q4_1: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 20;
                const float d = fp16_bits_to_f32(read_u16_le(bp));
                const float m = fp16_bits_to_f32(read_u16_le(bp + 2));
                const uint8_t* qs = bp + 4;
                for (size_t j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu);
                    const int x1 = static_cast<int>(qs[j] >> 4);
                    out[b * 32 + j]      = static_cast<float>(x0) * d + m;
                    out[b * 32 + j + 16] = static_cast<float>(x1) * d + m;
                }
            }
            return true;
        }

        case DType::Q5_0: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 22;
                const float d = fp16_bits_to_f32(read_u16_le(bp));
                const uint32_t qh = read_u32_le(bp + 2);
                const uint8_t* qs = bp + 6;
                for (size_t j = 0; j < 16; ++j) {
                    const uint8_t xh_0 = ((qh >> j) & 1u) << 4;
                    const uint8_t xh_1 = ((qh >> (j + 16)) & 1u) << 4;
                    const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh_0) - 16;
                    const int x1 = static_cast<int>((qs[j] >> 4) | xh_1) - 16;
                    out[b * 32 + j]      = static_cast<float>(x0) * d;
                    out[b * 32 + j + 16] = static_cast<float>(x1) * d;
                }
            }
            return true;
        }

        case DType::Q5_1: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 24;
                const float d = fp16_bits_to_f32(read_u16_le(bp));
                const float m = fp16_bits_to_f32(read_u16_le(bp + 2));
                const uint32_t qh = read_u32_le(bp + 4);
                const uint8_t* qs = bp + 8;
                for (size_t j = 0; j < 16; ++j) {
                    const uint32_t xh_0 = ((qh >> j) & 1u) << 4;
                    const uint32_t xh_1 = ((qh >> (j + 16)) & 1u) << 4;
                    const uint32_t x0 = (qs[j] & 0x0Fu) | xh_0;
                    const uint32_t x1 = (qs[j] >> 4) | xh_1;
                    out[b * 32 + j]      = static_cast<float>(x0) * d + m;
                    out[b * 32 + j + 16] = static_cast<float>(x1) * d + m;
                }
            }
            return true;
        }

        case DType::Q4_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp     = src + b * 144;
                const float    d      = fp16_bits_to_f32(read_u16_le(bp));
                const float    dmin   = fp16_bits_to_f32(read_u16_le(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qs     = bp + 16;
                float* dst = out.data() + b * 256;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * g + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * g + 1, scales, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = qs[g * 32 + l];
                        dst[(2 * g + 0) * 32 + l] = d0 * static_cast<float>(q & 0x0Fu) - min0;
                        dst[(2 * g + 1) * 32 + l] = d1 * static_cast<float>(q >> 4)    - min1;
                    }
                }
            }
            return true;
        }

        case DType::Q5_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp     = src + b * 176;
                const float    d      = fp16_bits_to_f32(read_u16_le(bp));
                const float    dmin   = fp16_bits_to_f32(read_u16_le(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qh     = bp + 16;
                const uint8_t* qs     = bp + 48;
                float* dst = out.data() + b * 256;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * g + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * g + 1, scales, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
                    const uint8_t u2 = static_cast<uint8_t>(1u << (2 * g + 1));
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q  = qs[g * 32 + l];
                        const uint32_t q0 = static_cast<uint32_t>(q & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u);
                        const uint32_t q1 = static_cast<uint32_t>(q >> 4)    + ((qh[l] & u2) ? 16u : 0u);
                        dst[(2 * g + 0) * 32 + l] = d0 * static_cast<float>(q0) - min0;
                        dst[(2 * g + 1) * 32 + l] = d1 * static_cast<float>(q1) - min1;
                    }
                }
            }
            return true;
        }

        case DType::Q6_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 210;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float    d  = fp16_bits_to_f32(read_u16_le(bp + 208));
                float* dst = out.data() + b * 256;
                for (int blk = 0; blk < 2; ++blk) {
                    const uint8_t* ql_p = ql + blk * 64;
                    const uint8_t* qh_p = qh + blk * 32;
                    const int8_t*  sc_p = sc + blk * 8;
                    float* on = dst + blk * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4;
                        const uint8_t qlo0 = ql_p[l];
                        const uint8_t qlo1 = ql_p[l + 32];
                        const uint8_t qhi  = qh_p[l];
                        const int q1 = static_cast<int>((qlo0 & 0x0Fu) | (((qhi >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((qlo1 & 0x0Fu) | (((qhi >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((qlo0 >> 4)    | (((qhi >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((qlo1 >> 4)    | (((qhi >> 6) & 3u) << 4)) - 32;
                        on[l +  0] = d * static_cast<float>(sc_p[is + 0]) * static_cast<float>(q1);
                        on[l + 32] = d * static_cast<float>(sc_p[is + 2]) * static_cast<float>(q2);
                        on[l + 64] = d * static_cast<float>(sc_p[is + 4]) * static_cast<float>(q3);
                        on[l + 96] = d * static_cast<float>(sc_p[is + 6]) * static_cast<float>(q4);
                    }
                }
            }
            return true;
        }

        case DType::Q2_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp     = src + b * 84;
                const uint8_t* scales = bp;
                const uint8_t* qs     = bp + 16;
                const float    d      = fp16_bits_to_f32(read_u16_le(bp + 80));
                const float    dmin   = fp16_bits_to_f32(read_u16_le(bp + 82));
                float* y = out.data() + b * 256;
                int is = 0;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t* q = qs + n_half * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        }
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        }
                        shift += 2;
                    }
                }
            }
            return true;
        }

        case DType::Q3_K: {
            const size_t nb = n / 256;
            constexpr uint32_t kmask1 = 0x03030303u;
            constexpr uint32_t kmask2 = 0x0f0f0f0fu;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp     = src + b * 110;
                const uint8_t* hm     = bp;
                const uint8_t* qs     = bp + 32;
                const uint8_t* sc_raw = bp + 96;
                const float    d_all  = fp16_bits_to_f32(read_u16_le(bp + 108));
                uint32_t aux[4] = {
                    read_u32_le(sc_raw + 0),
                    read_u32_le(sc_raw + 4),
                    read_u32_le(sc_raw + 8),
                    0u,
                };
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                uint8_t scales[16];
                std::memcpy(scales, aux, 16);

                float* y = out.data() + b * 256;
                uint8_t m = 1u;
                int is = 0;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t* q = qs + n_half * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            *y++ = dl * static_cast<float>(qv);
                        }
                        dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            *y++ = dl * static_cast<float>(qv);
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            return true;
        }

        case DType::IQ4_NL: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18;
                const float    d  = fp16_bits_to_f32(read_u16_le(bp));
                const uint8_t* qs = bp + 2;
                float* y = out.data() + b * 32;
                for (size_t j = 0; j < 16; ++j) {
                    y[j]      = d * static_cast<float>(kValuesIq4Nl[qs[j] & 0x0Fu]);
                    y[j + 16] = d * static_cast<float>(kValuesIq4Nl[qs[j] >> 4]);
                }
            }
            return true;
        }

        case DType::IQ4_XS: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp       = src + b * 136;
                const float    d        = fp16_bits_to_f32(read_u16_le(bp + 0));
                const uint16_t scales_h = read_u16_le(bp + 2);
                const uint8_t* scales_l = bp + 4;
                const uint8_t* qs       = bp + 8;
                float* y = out.data() + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                   static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
                    const float    dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q  = qs + ib * 16;
                    float*         yb = y + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        yb[j]      = dl * static_cast<float>(kValuesIq4Nl[q[j] & 0x0Fu]);
                        yb[j + 16] = dl * static_cast<float>(kValuesIq4Nl[q[j] >> 4]);
                    }
                }
            }
            return true;
        }

        default:
            set_err(err, std::string("decode_tensor_f32 unsupported dtype: ") + dtype_name(t.dtype));
            return false;
    }
}

} // namespace llmoo::io
