#pragma once

#include "llmoo/core/json.hpp"
#include "llmoo/core/types.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace llmoo::mlx_detail {

namespace mx = mlx::core;

inline float bf16_bits_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    // Round-to-nearest-even to BF16
    uint32_t rounding_bias = ((u >> 16) & 1U) + 0x7FFFU;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// ============================================================================
// Qwen4 Per-Layer N-gram Embedding (PLE) 128-shard 查表引擎
//
// 支持两种模式（均无需在 GPU 图中触发中途 host sync）：
// - SSD/PageCache 按需 pread 模式（默认）：不将 21.5 GiB N-gram 表常驻 GPU 显存，
//   仅索引每个 shard 在 safetensors 中的精确字节偏移，每 token 仅读取 16 行（~2.3 KB）
//   并在 CPU 端微秒级反量化为 BF16 张量；依赖 macOS 统一页缓存自动缓存热行。
// - 内存常驻模式（LLMOO_PLE_SSD_OFFLOAD=0）：将 128 shard 原样载入 host 内存直接切片读取。
// ============================================================================
class Qwen4PleTable {
public:
    struct ShardMeta {
        int      fd          = -1;
        uint64_t w_offset    = 0;
        uint64_t s_offset    = 0;
        uint64_t b_offset    = 0;
        int64_t  n_rows      = 0;
        int      row_w_bytes = 0; // packed uint32 bytes per row
        int      row_s_bytes = 0; // bf16 scales bytes per row
        int      row_b_bytes = 0; // bf16 biases bytes per row
        int      bits        = 8;
        int      group_size  = 32;
        bool     scales_f16  = false;
        // 仅在 resident 模式下填充
        std::vector<uint8_t> w_ram;
        std::vector<uint8_t> s_ram;
        std::vector<uint8_t> b_ram;
    };

    Qwen4PleTable() = default;
    ~Qwen4PleTable() { clear(); }

    Qwen4PleTable(const Qwen4PleTable&)            = delete;
    Qwen4PleTable& operator=(const Qwen4PleTable&) = delete;
    Qwen4PleTable(Qwen4PleTable&& other) noexcept { *this = std::move(other); }
    Qwen4PleTable& operator=(Qwen4PleTable&& other) noexcept {
        if (this != &other) {
            clear();
            fds_              = std::move(other.fds_);
            shards_           = std::move(other.shards_);
            shard_offsets_    = std::move(other.shard_offsets_);
            multipliers_      = std::move(other.multipliers_);
            head_vocab_sizes_ = std::move(other.head_vocab_sizes_);
            head_offsets_     = std::move(other.head_offsets_);
            token_history_    = std::move(other.token_history_);
            ngram_size_       = other.ngram_size_;
            context_len_      = other.context_len_;
            heads_per_ngram_  = other.heads_per_ngram_;
            ngram_heads_      = other.ngram_heads_;
            embed_dim_        = other.embed_dim_;
            row_dim_          = other.row_dim_;
            eos_token_id_     = other.eos_token_id_;
            ssd_offload_      = other.ssd_offload_;
            initialized_      = other.initialized_;
            other.initialized_ = false;
        }
        return *this;
    }

    void clear() {
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
        fds_.clear();
        shards_.clear();
        shard_offsets_.clear();
        multipliers_.clear();
        head_vocab_sizes_.clear();
        head_offsets_.clear();
        token_history_.clear();
        initialized_ = false;
    }

    bool init(const std::string& model_dir,
              const ModelConfig& cfg,
              const std::string& ple_prefix, // e.g. "language_model.model.layers.1.ple"
              int                ple_layer_index,
              const std::unordered_map<std::string, std::string>& weight_map,
              const JsonValue&   quant_cfg,
              bool               ssd_offload) {
        clear();
        ssd_offload_     = ssd_offload;
        ngram_size_      = cfg.get_int("ngram_size", 3);
        context_len_     = std::max(1, ngram_size_ - 1);
        heads_per_ngram_ = cfg.get_int("heads_per_ngram", 8);
        ngram_heads_     = context_len_ * heads_per_ngram_;
        const int ple_dim = cfg.get_int("ple_embed_dim", 0);
        embed_dim_       = ple_dim > 0 ? ple_dim : cfg.get_int("n_embd", 2048);
        row_dim_         = embed_dim_ / std::max(1, ngram_heads_);
        eos_token_id_    = cfg.get_int("eos_id", 248044);

        // 1. 计算精确的 splitmix64 multipliers 与素数词表大小（与 qwen4_exp/language.py 逐比特一致）
        build_multipliers(cfg.get_int("n_vocab", 248320), ngram_size_, ple_layer_index, cfg.get_int("ple_seed", 1234));

        int64_t total_vocab = 0;
        head_vocab_sizes_.resize(static_cast<size_t>(ngram_heads_));
        head_offsets_.resize(static_cast<size_t>(ngram_heads_));
        const int64_t ngram_vocab_base = cfg.get_i64("ngram_vocab_size_base", 10000000);
        for (int h = 0; h < ngram_heads_; ++h) {
            int global_h = ple_layer_index * ngram_heads_ + h;
            int64_t sz   = find_nth_prime_after(ngram_vocab_base - 1, global_h + 1);
            head_vocab_sizes_[static_cast<size_t>(h)] = sz;
            head_offsets_[static_cast<size_t>(h)]     = total_vocab;
            total_vocab += sz;
        }

        const int64_t div = std::max<int64_t>(1, cfg.get_i64("make_ngram_vocab_size_divisible_by", 512));
        const int64_t padded_vocab = ((total_vocab + div - 1) / div) * div;
        const int num_shards = std::max(1, cfg.get_int("split_ngram_parts", 128));
        const int64_t base_rows = padded_vocab / num_shards;
        const int64_t rem_rows  = padded_vocab % num_shards;

        shard_offsets_.resize(static_cast<size_t>(num_shards) + 1, 0);
        for (int s = 0; s < num_shards; ++s) {
            shard_offsets_[static_cast<size_t>(s + 1)] =
                shard_offsets_[static_cast<size_t>(s)] + base_rows + (s < rem_rows ? 1 : 0);
        }

        // 2. 缓存打开涉及的 safetensors 分片文件及 header JSON
        struct OpenedShardFile {
            int       fd = -1;
            uint64_t  data_base = 0;
            JsonValue header;
        };
        std::unordered_map<std::string, OpenedShardFile> open_files;

        auto get_file = [&](const std::string& filename) -> OpenedShardFile* {
            auto it = open_files.find(filename);
            if (it != open_files.end()) return &it->second;
            std::string full = (std::filesystem::path(model_dir) / filename).string();
            int fd = ::open(full.c_str(), O_RDONLY);
            if (fd < 0) return nullptr;
            uint64_t hlen = 0;
            if (::pread(fd, &hlen, 8, 0) != 8) { ::close(fd); return nullptr; }
            std::string hjson(static_cast<size_t>(hlen), '\0');
            if (::pread(fd, hjson.data(), hlen, 8) != static_cast<ssize_t>(hlen)) { ::close(fd); return nullptr; }
            OpenedShardFile sf;
            sf.fd        = fd;
            sf.data_base = 8 + hlen;
            sf.header    = JsonValue::parse(hjson);
            fds_.push_back(fd);
            auto [ins_it, _] = open_files.emplace(filename, std::move(sf));
            return &ins_it->second;
        };

        const int default_bits = static_cast<int>(quant_cfg["bits"].as_int(8));
        const int default_gs   = static_cast<int>(quant_cfg["group_size"].as_int(64));

        shards_.resize(static_cast<size_t>(num_shards));
        const std::string base_prefix = ple_prefix + ".ple_embedding.ngram_embedding.shards.";

        for (int s = 0; s < num_shards; ++s) {
            std::string sp = base_prefix + std::to_string(s);
            std::string wk = sp + ".weight";
            std::string sk = sp + ".scales";
            std::string bk = sp + ".biases";

            auto wit = weight_map.find(wk);
            auto sit = weight_map.find(sk);
            auto bit = weight_map.find(bk);
            if (wit == weight_map.end() || sit == weight_map.end() || bit == weight_map.end()) {
                std::fprintf(stderr, "[llmoo/qwen4] Missing PLE shard tensor: %s\n", wk.c_str());
                return false;
            }
            if (wit->second != sit->second || wit->second != bit->second) {
                std::fprintf(stderr, "[llmoo/qwen4] PLE shard %d split across files\n", s);
                return false;
            }

            OpenedShardFile* sf = get_file(wit->second);
            if (!sf) return false;

            const auto& wm = sf->header[wk];
            const auto& sm = sf->header[sk];
            const auto& bm = sf->header[bk];
            if (!wm.is_object() || !sm.is_object() || !bm.is_object()) return false;

            ShardMeta meta;
            meta.fd     = sf->fd;
            meta.n_rows = wm["shape"].as_array()[0].as_int();

            int bits = default_bits;
            int gs   = default_gs;
            if (quant_cfg.contains(sp)) {
                const auto& sq = quant_cfg[sp];
                bits = static_cast<int>(sq["bits"].as_int(bits));
                gs   = static_cast<int>(sq["group_size"].as_int(gs));
            }
            meta.bits       = bits;
            meta.group_size = gs;
            meta.scales_f16 = (sm["dtype"].as_string() == "F16");

            const auto& woff = wm["data_offsets"].as_array();
            const auto& soff = sm["data_offsets"].as_array();
            const auto& boff = bm["data_offsets"].as_array();
            meta.w_offset = sf->data_base + static_cast<uint64_t>(woff[0].as_int());
            meta.s_offset = sf->data_base + static_cast<uint64_t>(soff[0].as_int());
            meta.b_offset = sf->data_base + static_cast<uint64_t>(boff[0].as_int());

            uint64_t w_bytes = static_cast<uint64_t>(woff[1].as_int() - woff[0].as_int());
            uint64_t s_bytes = static_cast<uint64_t>(soff[1].as_int() - soff[0].as_int());
            uint64_t b_bytes = static_cast<uint64_t>(boff[1].as_int() - boff[0].as_int());
            meta.row_w_bytes = static_cast<int>(w_bytes / static_cast<uint64_t>(meta.n_rows));
            meta.row_s_bytes = static_cast<int>(s_bytes / static_cast<uint64_t>(meta.n_rows));
            meta.row_b_bytes = static_cast<int>(b_bytes / static_cast<uint64_t>(meta.n_rows));

            if (!ssd_offload_) {
                meta.w_ram.resize(static_cast<size_t>(w_bytes));
                meta.s_ram.resize(static_cast<size_t>(s_bytes));
                meta.b_ram.resize(static_cast<size_t>(b_bytes));
                if (!pread_all(sf->fd, meta.w_ram.data(), w_bytes, meta.w_offset) ||
                    !pread_all(sf->fd, meta.s_ram.data(), s_bytes, meta.s_offset) ||
                    !pread_all(sf->fd, meta.b_ram.data(), b_bytes, meta.b_offset)) {
                    return false;
                }
            }
            shards_[static_cast<size_t>(s)] = std::move(meta);
        }

        if (!ssd_offload_) {
            // 内存常驻模式加载完即可关闭文件句柄
            for (int fd : fds_) {
                if (fd >= 0) ::close(fd);
            }
            fds_.clear();
            for (auto& sm : shards_) sm.fd = -1;
        }

        reset();
        initialized_ = true;
        return true;
    }

    void reset() {
        token_history_.assign(static_cast<size_t>(context_len_), static_cast<int64_t>(eos_token_id_));
    }

    std::vector<int64_t> save_history() const { return token_history_; }
    void restore_history(const std::vector<int64_t>& h) { token_history_ = h; }
    void advance_history(const int32_t* toks, size_t n) {
        if (n == 0) return;
        const size_t H = static_cast<size_t>(context_len_);
        if (n >= H) {
            for (size_t i = 0; i < H; ++i) {
                token_history_[i] = static_cast<int64_t>(toks[n - H + i]);
            }
        } else {
            for (size_t i = 0; i + n < H; ++i) {
                token_history_[i] = token_history_[i + n];
            }
            for (size_t i = 0; i < n; ++i) {
                token_history_[H - n + i] = static_cast<int64_t>(toks[i]);
            }
        }
    }

    bool is_initialized() const noexcept { return initialized_; }
    bool is_ssd_offload() const noexcept { return ssd_offload_; }

    // 根据本步输入 token_ids [L]，更新历史窗口并直接输出 [1, L, embed_dim] BF16 N-gram 嵌入
    mx::array lookup_and_update(const std::vector<int32_t>& token_ids) {
        const size_t L = token_ids.size();
        const size_t H = static_cast<size_t>(context_len_);
        const size_t T = H + L;

        int64_t hist_stack[32];
        int64_t seg_stack[32];
        std::vector<int64_t> hist_heap;
        std::vector<int64_t> seg_heap;
        int64_t* hist          = hist_stack;
        int64_t* segment_start = seg_stack;
        if (T > 32) {
            hist_heap.resize(T);
            seg_heap.resize(T);
            hist          = hist_heap.data();
            segment_start = seg_heap.data();
        }
        for (size_t i = 0; i < H; ++i) hist[i] = token_history_[i];
        for (size_t i = 0; i < L; ++i) hist[H + i] = static_cast<int64_t>(token_ids[i]);

        // 更新滚动窗口（保留最后 context_len 个 token）
        for (size_t i = 0; i < H; ++i) {
            token_history_[i] = hist[T - H + i];
        }

        // 计算 _shift_right_ignore_eos(hist, shift) for shift = 0 .. ngram_size-1
        int64_t last_eos = -1;
        for (size_t i = 0; i < T; ++i) {
            segment_start[i] = last_eos + 1;
            if (hist[i] == eos_token_id_) {
                last_eos = static_cast<int64_t>(i);
            }
        }

        auto shifted = [&](size_t pos, int shift) -> int64_t {
            if (shift == 0) return hist[pos];
            int64_t pos_in_seg = static_cast<int64_t>(pos) - segment_start[pos];
            int64_t src_pos    = static_cast<int64_t>(pos) - shift;
            if (pos_in_seg >= shift && src_pos >= 0) {
                return hist[static_cast<size_t>(src_pos)];
            }
            return eos_token_id_;
        };

        const size_t total_jobs = L * static_cast<size_t>(ngram_heads_);
        int64_t jobs_stack[64];
        std::vector<int64_t> jobs_heap;
        int64_t* global_rows = jobs_stack;
        if (total_jobs > 64) {
            jobs_heap.resize(total_jobs);
            global_rows = jobs_heap.data();
        }

        for (size_t t = 0; t < L; ++t) {
            const size_t hist_pos = H + t;
            int64_t* tok_rows = global_rows + t * static_cast<size_t>(ngram_heads_);
            for (int ngram = 2; ngram <= ngram_size_; ++ngram) {
                const int h_start = (ngram - 2) * heads_per_ngram_;
                int64_t mixed = shifted(hist_pos, 0) * multipliers_[0];
                for (int p = 1; p < ngram; ++p) {
                    mixed ^= (shifted(hist_pos, p) * multipliers_[static_cast<size_t>(p)]);
                }
                for (int j = 0; j < heads_per_ngram_; ++j) {
                    const int h = h_start + j;
                    const int64_t vsz = head_vocab_sizes_[static_cast<size_t>(h)];
                    int64_t rem = mixed % vsz;
                    if (rem < 0) rem += vsz;
                    tok_rows[static_cast<size_t>(h)] = rem + head_offsets_[static_cast<size_t>(h)];
                }
            }
        }

        std::vector<uint16_t> out_bf16(L * static_cast<size_t>(embed_dim_), 0);
#ifdef __APPLE__
        if (ssd_offload_ && total_jobs >= 4) {
            // macOS GCD 并行 pread（固定 <=16 并发任务，Decode QD=16 消除 SSD 串行延迟，Prefill 避免细粒度调度开销）
            const size_t n_workers = std::min<size_t>(total_jobs, 16);
            struct PleJobCtx {
                const Qwen4PleTable* self;
                const int64_t*       rows;
                uint16_t*            out;
                size_t               row_dim;
                size_t               total_jobs;
                size_t               n_workers;
            };
            PleJobCtx jctx{this, global_rows, out_bf16.data(), static_cast<size_t>(row_dim_), total_jobs, n_workers};
            dispatch_apply_f(
                n_workers,
                dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                &jctx,
                [](void* raw, size_t w) {
                    const auto* c = static_cast<const PleJobCtx*>(raw);
                    const size_t begin = (w * c->total_jobs) / c->n_workers;
                    const size_t end   = ((w + 1) * c->total_jobs) / c->n_workers;
                    for (size_t idx = begin; idx < end; ++idx) {
                        c->self->read_and_dequant_row_stack(c->rows[idx], c->out + idx * c->row_dim);
                    }
                });
        } else
#endif
        {
            for (size_t idx = 0; idx < total_jobs; ++idx) {
                read_and_dequant_row_stack(global_rows[idx], out_bf16.data() + idx * static_cast<size_t>(row_dim_));
            }
        }

        return mx::array(reinterpret_cast<const mx::bfloat16_t*>(out_bf16.data()),
                         {1, static_cast<int>(L), embed_dim_}, mx::bfloat16);
    }

private:
    static constexpr uint64_t kGamma  = 0x9E3779B97F4A7C15ULL;
    static constexpr uint64_t kM1     = 0xBF58476D1CE4E5B9ULL;
    static constexpr uint64_t kM2     = 0x94D049BB133111EBULL;
    static constexpr uint64_t kPrime1 = 10007ULL;

    static uint64_t splitmix64(uint64_t v) noexcept {
        v += kGamma;
        v = (v ^ (v >> 30)) * kM1;
        v = (v ^ (v >> 27)) * kM2;
        return v ^ (v >> 31);
    }

    static bool is_prime(int64_t v) noexcept {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2) {
            if (v % d == 0) return false;
        }
        return true;
    }

    static int64_t find_nth_prime_after(int64_t start, int count) noexcept {
        int64_t p = start;
        for (int i = 0; i < count; ++i) {
            ++p;
            while (!is_prime(p)) ++p;
        }
        return p;
    }

    static bool pread_all(int fd, void* dst, uint64_t nbytes, uint64_t offset) noexcept {
        uint8_t* ptr = static_cast<uint8_t*>(dst);
        uint64_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, ptr + done, static_cast<size_t>(nbytes - done),
                                static_cast<off_t>(offset + done));
            if (r <= 0) return false;
            done += static_cast<uint64_t>(r);
        }
        return true;
    }

    void build_multipliers(int vocab_size, int ngram_size, int ple_layer_index, int seed) {
        const uint64_t max_long       = (1ULL << 63) - 1ULL;
        const uint64_t multiplier_max = max_long / static_cast<uint64_t>(std::max(1, vocab_size));
        const uint64_t half_bound     = std::max<uint64_t>(1, multiplier_max / 2ULL);
        const uint64_t base_seed      = static_cast<uint64_t>(seed) + kPrime1 * static_cast<uint64_t>(ple_layer_index);

        multipliers_.resize(static_cast<size_t>(ngram_size));
        for (int i = 0; i < ngram_size; ++i) {
            uint64_t val = base_seed + kGamma * static_cast<uint64_t>(i + 1);
            multipliers_[static_cast<size_t>(i)] = static_cast<int64_t>(2ULL * (splitmix64(val) % half_bound) + 1ULL);
        }
    }

    void read_and_dequant_row_stack(int64_t global_row, uint16_t* dst_bf16) const {
        auto it = std::upper_bound(shard_offsets_.begin(), shard_offsets_.end(), global_row);
        const size_t sidx = static_cast<size_t>(std::max<std::ptrdiff_t>(0, (it - shard_offsets_.begin()) - 1));
        const ShardMeta& sm = shards_[sidx];
        const uint64_t local_row = static_cast<uint64_t>(global_row - shard_offsets_[sidx]);

        uint8_t w_stack[256];
        uint8_t s_stack[32];
        uint8_t b_stack[32];
        std::vector<uint8_t> w_heap, s_heap, b_heap;

        const uint8_t* wptr = nullptr;
        const uint8_t* sptr = nullptr;
        const uint8_t* bptr = nullptr;

        if (ssd_offload_) {
            uint8_t* wd = w_stack;
            uint8_t* sd = s_stack;
            uint8_t* bd = b_stack;
            if (sm.row_w_bytes > 256) { w_heap.resize(static_cast<size_t>(sm.row_w_bytes)); wd = w_heap.data(); }
            if (sm.row_s_bytes > 32)  { s_heap.resize(static_cast<size_t>(sm.row_s_bytes)); sd = s_heap.data(); }
            if (sm.row_b_bytes > 32)  { b_heap.resize(static_cast<size_t>(sm.row_b_bytes)); bd = b_heap.data(); }
            pread_all(sm.fd, wd, static_cast<uint64_t>(sm.row_w_bytes),
                      sm.w_offset + local_row * static_cast<uint64_t>(sm.row_w_bytes));
            pread_all(sm.fd, sd, static_cast<uint64_t>(sm.row_s_bytes),
                      sm.s_offset + local_row * static_cast<uint64_t>(sm.row_s_bytes));
            pread_all(sm.fd, bd, static_cast<uint64_t>(sm.row_b_bytes),
                      sm.b_offset + local_row * static_cast<uint64_t>(sm.row_b_bytes));
            wptr = wd;
            sptr = sd;
            bptr = bd;
        } else {
            wptr = sm.w_ram.data() + local_row * static_cast<uint64_t>(sm.row_w_bytes);
            sptr = sm.s_ram.data() + local_row * static_cast<uint64_t>(sm.row_s_bytes);
            bptr = sm.b_ram.data() + local_row * static_cast<uint64_t>(sm.row_b_bytes);
        }

        const int gs       = sm.group_size;
        const int n_groups = row_dim_ / gs;
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sptr);
        const uint16_t* bi16 = reinterpret_cast<const uint16_t*>(bptr);

        if (sm.bits == 8) {
            for (int g = 0; g < n_groups; ++g) {
                const float scale = bf16_bits_to_f32(sc16[g]);
                const float bias  = bf16_bits_to_f32(bi16[g]);
                const uint8_t* wg = wptr + g * gs;
                uint16_t*      dg = dst_bf16 + g * gs;
                for (int j = 0; j < gs; ++j) {
                    dg[j] = f32_to_bf16_bits(static_cast<float>(wg[j]) * scale + bias);
                }
            }
        } else if (sm.bits == 4) {
            for (int g = 0; g < n_groups; ++g) {
                const float scale = bf16_bits_to_f32(sc16[g]);
                const float bias  = bf16_bits_to_f32(bi16[g]);
                const uint8_t* wg = wptr + (g * gs) / 2;
                uint16_t*      dg = dst_bf16 + g * gs;
                for (int j = 0; j < gs; j += 2) {
                    uint8_t byte = wg[j / 2];
                    dg[j]     = f32_to_bf16_bits(static_cast<float>(byte & 0x0FU) * scale + bias);
                    dg[j + 1] = f32_to_bf16_bits(static_cast<float>(byte >> 4) * scale + bias);
                }
            }
        }
    }

    std::vector<int>       fds_;
    std::vector<ShardMeta> shards_;
    std::vector<int64_t>   shard_offsets_;
    std::vector<int64_t>   multipliers_;
    std::vector<int64_t>   head_vocab_sizes_;
    std::vector<int64_t>   head_offsets_;
    std::vector<int64_t>   token_history_;

    int  ngram_size_      = 3;
    int  context_len_     = 2;
    int  heads_per_ngram_ = 8;
    int  ngram_heads_     = 16;
    int  embed_dim_       = 2048;
    int  row_dim_         = 128;
    int  eos_token_id_    = 248044;
    bool ssd_offload_     = true;
    bool initialized_     = false;
};

} // namespace llmoo::mlx_detail
