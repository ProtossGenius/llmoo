#include "llmoo/ir/kernel_tuner.hpp"

#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/hw_prober.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace llmoo {

namespace {

// 跨进程文件建议锁：防止并发测试/多进程服务同时对同一后端缓存重复调优并产生线程池抢占与写覆盖
class ScopedCacheFileLock {
public:
    explicit ScopedCacheFileLock(const std::string& lock_path) noexcept {
#if !defined(_WIN32)
        if (lock_path.empty()) return;
        std::error_code ec;
        const std::filesystem::path lp(lock_path);
        if (lp.has_parent_path()) std::filesystem::create_directories(lp.parent_path(), ec);
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
        if (fd_ >= 0) (void)::flock(fd_, LOCK_EX);
#else
        (void)lock_path;
#endif
    }
    ~ScopedCacheFileLock() noexcept {
#if !defined(_WIN32)
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            (void)::close(fd_);
        }
#endif
    }
    ScopedCacheFileLock(const ScopedCacheFileLock&)            = delete;
    ScopedCacheFileLock& operator=(const ScopedCacheFileLock&) = delete;

private:
#if !defined(_WIN32)
    int fd_ = -1;
#endif
};

constexpr const char* kTuneEpoch = "kt2"; // 内核实现语义变化时递增，使旧缓存自然失效

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex16(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

std::string llmoo_home_dir() {
    if (const char* env_home = std::getenv("LLMOO_HOME"); env_home && env_home[0] != '\0') {
        return std::string(env_home);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.llmoo";
    }
    return ".llmoo";
}

// 目录中去重后的 id 列表（保持声明顺序）
std::vector<std::string> unique_catalog_ids(const std::vector<KernelVariantDesc>& catalog) {
    std::vector<std::string> ids;
    for (const auto& d : catalog) {
        if (d.id.empty() || d.id == KernelTuneCache::kDefaultId) continue;
        if (std::find(ids.begin(), ids.end(), d.id) == ids.end()) ids.push_back(d.id);
    }
    return ids;
}

bool id_applies(const std::vector<KernelVariantDesc>& catalog,
                const std::string&                    id,
                KernelOpClass                         oc,
                DType                                 dt,
                int                                   M,
                int                                   K) {
    for (const auto& d : catalog) {
        if (d.id == id && d.applies(oc, dt, M, K)) return true;
    }
    return false;
}

bool id_applies_shape(const std::vector<KernelVariantDesc>& catalog,
                      const std::string&                    id,
                      const LinearShapeKey&                 s,
                      int                                   M) {
    if (s.part_dtypes.empty()) return id_applies(catalog, id, s.op_class, s.dtype, M, s.K);
    for (DType dt : s.part_dtypes) {
        if (!id_applies(catalog, id, s.op_class, dt, M, s.K)) return false;
    }
    return true;
}

bool any_id_applies(const std::vector<KernelVariantDesc>& catalog, KernelOpClass oc, DType dt, int K) {
    for (const auto& d : catalog) {
        if ((d.op_class_mask & kernel_op_class_bit(oc)) == 0u) continue;
        if (d.dtype_mask != 0u && (dt == DType::UNKNOWN || (d.dtype_mask & dtype_bit(dt)) == 0u)) continue;
        if (d.k_align > 1 && (K <= 0 || (K % d.k_align) != 0)) continue;
        return true;
    }
    return false;
}

bool any_id_applies_shape(const std::vector<KernelVariantDesc>& catalog, const LinearShapeKey& s) {
    if (s.part_dtypes.empty()) return any_id_applies(catalog, s.op_class, s.dtype, s.K);
    for (const auto& d : catalog) {
        if ((d.op_class_mask & kernel_op_class_bit(s.op_class)) == 0u) continue;
        if (d.k_align > 1 && (s.K <= 0 || (s.K % d.k_align) != 0)) continue;
        bool all_dt_ok = true;
        for (DType dt : s.part_dtypes) {
            if (!id_applies(catalog, d.id, s.op_class, dt, d.m_min, s.K)) {
                all_dt_ok = false;
                break;
            }
        }
        if (all_dt_ok) return true;
    }
    return false;
}

std::vector<int> sanitized_m_points(const KernelTuneOptions& opts) {
    std::vector<int> pts;
    for (int p : opts.m_points) {
        if (p >= 1) pts.push_back(p);
    }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    if (pts.empty() || pts.front() != 1) pts.insert(pts.begin(), 1);
    return pts;
}

// 测量点 i 覆盖的最大 M：M=1 单独成桶；其余按相邻测量点几何中点划分
int bucket_upper_bound(const std::vector<int>& pts, size_t i) {
    if (i + 1 >= pts.size()) return INT_MAX;
    if (pts[i] == 1) return 1;
    const double mid = std::sqrt(static_cast<double>(pts[i]) * static_cast<double>(pts[i + 1]));
    return std::max(pts[i], static_cast<int>(std::floor(mid)));
}

std::mutex                                       g_cache_mu;
std::unordered_map<std::string, KernelTuneCache> g_cache_memo; // path -> cache

KernelTuneCache& memo_cache_locked(const std::string& path, const std::string& fingerprint) {
    auto it = g_cache_memo.find(path);
    if (it == g_cache_memo.end()) {
        KernelTuneCache c;
        c.fingerprint = fingerprint;
        (void)c.load(path);
        if (c.fingerprint != fingerprint) {
            c.entries.clear();
            c.fingerprint = fingerprint;
        }
        it = g_cache_memo.emplace(path, std::move(c)).first;
    }
    return it->second;
}

} // namespace

// ============================================================================
// Mode
// ============================================================================
KernelAutotuneMode kernel_autotune_mode_from_env() noexcept {
    const char* v = std::getenv("LLMOO_AUTOTUNE");
    if (!v || v[0] == '\0') return KernelAutotuneMode::Auto;
    const std::string s = to_lower(v);
    if (s == "0" || s == "off" || s == "false" || s == "no") return KernelAutotuneMode::Off;
    if (s == "cache" || s == "cache_only" || s == "readonly") return KernelAutotuneMode::CacheOnly;
    if (s == "force" || s == "retune") return KernelAutotuneMode::Force;
    return KernelAutotuneMode::Auto;
}

const char* kernel_autotune_mode_name(KernelAutotuneMode m) noexcept {
    switch (m) {
        case KernelAutotuneMode::Off:       return "off";
        case KernelAutotuneMode::CacheOnly: return "cache";
        case KernelAutotuneMode::Auto:      return "auto";
        case KernelAutotuneMode::Force:     return "force";
    }
    return "auto";
}

// ============================================================================
// KernelTuneCache
// ============================================================================
std::string KernelTuneCache::default_dir() {
    if (const char* d = std::getenv("LLMOO_KERNEL_CACHE_DIR"); d && d[0] != '\0') return std::string(d);
    return llmoo_home_dir() + "/kernel_cache";
}

std::string KernelTuneCache::device_fingerprint(const std::string&        backend_id,
                                                const TargetCapabilities& caps,
                                                const HardwareSpec&       hw) {
    std::ostringstream s;
    s << kTuneEpoch << "|" << backend_id << "|" << caps.target_name << "|" << hw.device_name << "|"
      << caps.compute_major << "." << caps.compute_minor << "|";
    for (const auto& d : caps.kernel_catalog) {
        s << d.id << ":" << d.op_class_mask << ":" << d.dtype_mask << ":" << d.m_min << ":" << d.m_max << ":"
          << d.k_align << ";";
    }
    return hex16(fnv1a64(s.str()));
}

std::string KernelTuneCache::path_for(const std::string& backend_id, const std::string& fingerprint) {
    std::string bid = backend_id.empty() ? std::string("backend") : backend_id;
    for (char& c : bid) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') c = '_';
    }
    return default_dir() + "/" + bid + "-" + fingerprint + ".json";
}

std::string LinearShapeKey::dtype_tag() const {
    if (part_dtypes.empty()) return dtype_name(dtype);
    std::string t;
    for (size_t i = 0; i < part_dtypes.size(); ++i) {
        if (i) t += '+';
        t += dtype_name(part_dtypes[i]);
    }
    return t;
}

std::string LinearShapeKey::tag() const {
    std::string t = kernel_op_class_name(op_class);
    t += '|';
    t += dtype_tag();
    t += '|';
    t += std::to_string(K);
    t += '|';
    for (size_t i = 0; i < N.size(); ++i) {
        if (i) t += ',';
        t += std::to_string(N[i]);
    }
    return t;
}

std::string KernelTuneCache::make_key(const std::string& id, const LinearShapeKey& shape, int M) {
    return id + "|" + shape.tag() + "|M=" + std::to_string(M);
}

bool KernelTuneCache::load(const std::string& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return false;
    try {
        std::ifstream in(path);
        if (!in) return false;
        nlohmann::json j = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/true);
        if (!j.is_object()) return false;
        const std::string fp = j.value("fingerprint", std::string());
        if (!fingerprint.empty() && fp != fingerprint) return false;
        fingerprint = fp;
        entries.clear();
        if (j.contains("entries") && j.at("entries").is_object()) {
            for (auto it = j.at("entries").begin(); it != j.at("entries").end(); ++it) {
                if (it.value().is_number()) entries[it.key()] = it.value().get<double>();
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool KernelTuneCache::save(const std::string& path) const {
    if (path.empty()) return false;
    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    nlohmann::json j;
    j["version"]     = 1;
    j["fingerprint"] = fingerprint;
    nlohmann::json e = nlohmann::json::object();
    // 稳定输出顺序，便于 diff
    std::map<std::string, double> sorted(entries.begin(), entries.end());
    for (const auto& [k, v] : sorted) e[k] = v;
    j["entries"] = std::move(e);
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(
                                                  std::chrono::steady_clock::now().time_since_epoch().count()));
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return false;
        out << j.dump(1);
        if (!out) return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

void KernelTuneCache::put(const std::string& id, const LinearShapeKey& shape, int M, double us) {
    entries[make_key(id, shape, M)] = us;
}

std::optional<double> KernelTuneCache::get(const std::string& id, const LinearShapeKey& shape, int M) const {
    auto it = entries.find(make_key(id, shape, M));
    if (it == entries.end() || !(it->second > 0.0) || !std::isfinite(it->second)) return std::nullopt;
    return it->second;
}

bool KernelTuneCache::has(const std::string& id, const LinearShapeKey& shape, int M) const {
    return entries.find(make_key(id, shape, M)) != entries.end();
}

// ============================================================================
// JSON helpers
// ============================================================================
nlohmann::json kernel_catalog_to_json(const std::vector<KernelVariantDesc>& catalog) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& d : catalog) {
        arr.push_back(nlohmann::json{
            {"id", d.id},
            {"op_class_mask", d.op_class_mask},
            {"dtype_mask", d.dtype_mask},
            {"m_min", d.m_min},
            {"m_max", d.m_max},
            {"k_align", d.k_align},
        });
    }
    return arr;
}

std::vector<KernelVariantDesc> kernel_catalog_from_json(const nlohmann::json& j) {
    std::vector<KernelVariantDesc> out;
    if (!j.is_array()) return out;
    for (const auto& e : j) {
        if (!e.is_object()) continue;
        KernelVariantDesc d;
        d.id            = e.value("id", std::string());
        d.op_class_mask = e.value("op_class_mask", kernel_op_class_bit(KernelOpClass::Linear));
        d.dtype_mask    = e.value("dtype_mask", uint32_t{0});
        d.m_min         = e.value("m_min", 1);
        d.m_max         = e.value("m_max", INT_MAX);
        d.k_align       = e.value("k_align", 1);
        if (!d.id.empty()) out.push_back(std::move(d));
    }
    return out;
}

nlohmann::json kernel_choices_to_json(const std::vector<KernelChoice>& choices) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& c : choices) {
        arr.push_back(nlohmann::json{{"m_max", c.m_max}, {"id", c.id}});
    }
    return arr;
}

std::vector<KernelChoice> kernel_choices_from_json(const nlohmann::json& j) {
    std::vector<KernelChoice> out;
    if (!j.is_array()) return out;
    for (const auto& e : j) {
        if (!e.is_object()) continue;
        KernelChoice c;
        c.m_max = e.value("m_max", INT_MAX);
        c.id    = e.value("id", std::string());
        out.push_back(std::move(c));
    }
    return out;
}

// ============================================================================
// Step classification & shape collection
// ============================================================================
bool kernel_shape_for_step(const CompiledIR& compiled, const FusedExecStep& step, LinearShapeKey& out) {
    const auto& ops = compiled.ir.ops;
    const int   n   = static_cast<int>(ops.size());
    if (step.op_begin < 0 || step.op_begin >= n || step.op_end <= step.op_begin || step.op_end > n) return false;
    if (static_cast<size_t>(n) != compiled.op_shapes.size()) return false;

    auto op_dt = [&](int i) -> DType {
        const DType d = compiled.op_shapes[static_cast<size_t>(i)].weight_dtype;
        return (d != DType::UNKNOWN) ? d : step.weight_dtype;
    };
    auto lin_ok = [&](int i) {
        return i >= 0 && i < n && ops[static_cast<size_t>(i)].op == OpType::LINEAR &&
               !ops[static_cast<size_t>(i)].weight.empty() &&
               compiled.op_shapes[static_cast<size_t>(i)].in0_dim > 0 &&
               compiled.op_shapes[static_cast<size_t>(i)].out_dim > 0;
    };
    out = LinearShapeKey{};
    switch (step.kind) {
        case FusedStepKind::SingleOp: {
            const auto& op0 = ops[static_cast<size_t>(step.op_begin)];
            const auto& sh0 = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
            if ((op0.op == OpType::BIDIR_ATTENTION || op0.op == OpType::CROSS_ATTENTION) && sh0.head_dim > 0) {
                const int nh  = std::max(1, sh0.n_head);
                const int nkv = (sh0.n_head_kv > 0) ? sh0.n_head_kv : nh;
                out.op_class  = KernelOpClass::Attention;
                out.K         = sh0.head_dim;
                out.N         = {nh, nkv};
                out.dtype     = DType::F16;
                return true;
            }
            if (!lin_ok(step.op_begin)) return false;
            out.dtype = op_dt(step.op_begin);
            if (out.dtype == DType::UNKNOWN) return false;
            out.op_class = KernelOpClass::Linear;
            out.K        = sh0.in0_dim;
            out.N        = {sh0.out_dim};
            return true;
        }
        case FusedStepKind::FusedLinearResidual: {
            for (int i = step.op_begin; i < step.op_end; ++i) {
                if (!lin_ok(i)) continue;
                out.dtype = op_dt(i);
                if (out.dtype == DType::UNKNOWN) return false;
                out.op_class = KernelOpClass::Linear;
                out.K        = compiled.op_shapes[static_cast<size_t>(i)].in0_dim;
                out.N        = {compiled.op_shapes[static_cast<size_t>(i)].out_dim};
                return true;
            }
            return false;
        }
        case FusedStepKind::FusedQKV: {
            if (step.op_end - step.op_begin != 3) return false;
            out.op_class = KernelOpClass::QKV;
            out.K        = compiled.op_shapes[static_cast<size_t>(step.op_begin)].in0_dim;
            bool het     = false;
            for (int i = step.op_begin; i < step.op_end; ++i) {
                if (!lin_ok(i)) return false;
                const DType d = op_dt(i);
                if (d == DType::UNKNOWN) return false;
                if (i == step.op_begin) out.dtype = d;
                else if (d != out.dtype) het = true;
                out.part_dtypes.push_back(d);
                out.N.push_back(compiled.op_shapes[static_cast<size_t>(i)].out_dim);
            }
            if (!het) out.part_dtypes.clear();
            return true;
        }
        case FusedStepKind::FusedGateUpSwiGLU:
        case FusedStepKind::FusedGateUpGeGLU: {
            const int g = (step.gate_op_idx >= step.op_begin && step.gate_op_idx < step.op_end) ? step.gate_op_idx
                                                                                               : step.op_begin;
            const int u = (step.up_op_idx >= step.op_begin && step.up_op_idx < step.op_end) ? step.up_op_idx
                                                                                             : (step.op_begin + 1);
            if (!lin_ok(g) || !lin_ok(u)) return false;
            const DType dg = op_dt(g);
            const DType du = op_dt(u);
            if (dg == DType::UNKNOWN || du == DType::UNKNOWN) return false;
            out.op_class = KernelOpClass::GateUp;
            out.dtype    = dg;
            if (dg != du) out.part_dtypes = {dg, du};
            out.K = compiled.op_shapes[static_cast<size_t>(g)].in0_dim;
            out.N = {compiled.op_shapes[static_cast<size_t>(g)].out_dim};
            return true;
        }
        default:
            return false;
    }
}

std::vector<LinearShapeKey> collect_tunable_linear_shapes(const CompiledIR&                     compiled,
                                                          const std::vector<KernelVariantDesc>& catalog) {
    std::vector<LinearShapeKey> out;
    if (catalog.empty()) return out;
    for (const auto& st : compiled.exec_plan) {
        LinearShapeKey k;
        if (!kernel_shape_for_step(compiled, st, k)) continue;
        if (!any_id_applies_shape(catalog, k)) continue;
        if (std::find(out.begin(), out.end(), k) == out.end()) out.push_back(std::move(k));
    }
    return out;
}

// ============================================================================
// Pass 7: selection
// ============================================================================
int select_kernels_from_cache(CompiledIR&                           compiled,
                              const std::vector<KernelVariantDesc>& catalog,
                              const KernelTuneCache&                cache,
                              const KernelTuneOptions&              opts) {
    for (auto& st : compiled.exec_plan) st.kernel_choices.clear();
    if (catalog.empty() || cache.entries.empty()) return 0;

    const std::vector<int>         pts        = sanitized_m_points(opts);
    const std::vector<std::string> ids        = unique_catalog_ids(catalog);
    const double                   keep_ratio = 1.0 - std::clamp(opts.min_gain, 0.0, 0.9);

    int annotated = 0;
    for (auto& st : compiled.exec_plan) {
        LinearShapeKey shape;
        if (!kernel_shape_for_step(compiled, st, shape)) continue;

        std::vector<KernelChoice> raw;
        raw.reserve(pts.size());
        bool any_non_default = false;
        for (size_t pi = 0; pi < pts.size(); ++pi) {
            const int   p  = pts[pi];
            const int   ub = bucket_upper_bound(pts, pi);
            const int   lb = (pi == 0) ? 1 : (bucket_upper_bound(pts, pi - 1) + 1);
            std::string pick;
            if (const auto t_def = cache.get(KernelTuneCache::kDefaultId, shape, p)) {
                double best_t = *t_def;
                for (const auto& id : ids) {
                    // 选中的实现必须覆盖本桶内的所有 M（下界、测量点、上界）
                    if (!id_applies_shape(catalog, id, shape, p) ||
                        !id_applies_shape(catalog, id, shape, lb) ||
                        !id_applies_shape(catalog, id, shape, std::min(ub, 1 << 20))) {
                        continue;
                    }
                    const auto t = cache.get(id, shape, p);
                    if (t && *t < best_t) {
                        best_t = *t;
                        pick   = id;
                    }
                }
                if (!pick.empty() && !(best_t <= (*t_def) * keep_ratio)) pick.clear();
            }
            if (!pick.empty()) any_non_default = true;
            if (!raw.empty() && raw.back().id == pick) {
                raw.back().m_max = ub;
            } else {
                raw.push_back(KernelChoice{ub, pick});
            }
        }
        if (any_non_default) {
            st.kernel_choices = std::move(raw);
            ++annotated;
        }
    }
    return annotated;
}

// ============================================================================
// Autotune
// ============================================================================
int autotune_linear_kernels(Backend&                              be,
                            const std::vector<LinearShapeKey>&    shapes,
                            const std::vector<KernelVariantDesc>& catalog,
                            KernelTuneCache&                      cache,
                            const KernelTuneOptions&              opts,
                            std::string*                          out_log) {
    if (shapes.empty() || catalog.empty()) return 0;
    const std::vector<int>         pts   = sanitized_m_points(opts);
    const std::vector<std::string> ids   = unique_catalog_ids(catalog);
    const int                      max_m = pts.back();
    std::ostringstream             log;

    using clock = std::chrono::steady_clock;
    int written = 0;

    auto mark_failed = [&](const LinearShapeKey& s, const char* why) {
        log << "  [skip] " << s.tag() << ": " << why << "\n";
        for (int p : pts) cache.put(KernelTuneCache::kDefaultId, s, p, -1.0);
        ++written;
    };

    // 逐形状加载（峰值显存 = 单形状 R 个副本 <= rep_budget_bytes），避免与已驻留的大模型争抢显存
    for (const auto& s : shapes) {
        if (s.K <= 0 || s.N.empty() || s.dtype == DType::UNKNOWN) continue;
        const bool is_attn = (s.op_class == KernelOpClass::Attention);
        const int  attn_nh = is_attn ? std::max(1, s.N[0]) : 1;
        const int  attn_hd = is_attn ? s.K : 0;
        const int  K       = is_attn ? (attn_nh * attn_hd) : s.K;

        // 每个 rep 内的权重矩阵（Linear: 1 个；GateUp: gate+up；QKV: q,k,v；Attention: 无额外线性权重）及各自分支 dtype
        std::vector<DType> part_dt;
        std::vector<int>   part_n;
        int                reps = 1;
        if (is_attn) {
            reps = std::clamp(opts.max_reps, 1, 4);
        } else {
            if (s.op_class == KernelOpClass::GateUp) {
                part_dt = (s.part_dtypes.size() == 2) ? s.part_dtypes : std::vector<DType>{s.dtype, s.dtype};
            } else {
                part_dt = (s.part_dtypes.size() == s.N.size()) ? s.part_dtypes : std::vector<DType>(s.N.size(), s.dtype);
            }
            size_t max_row_b = 1;
            for (DType dt : part_dt) max_row_b = std::max(max_row_b, dtype_nbytes(dt, static_cast<size_t>(K)));
            const size_t per_part_budget = opts.max_weight_bytes / std::max<size_t>(1, part_dt.size());
            int n_cap = static_cast<int>(std::max<size_t>(64, per_part_budget / max_row_b));
            n_cap     = (n_cap >= 128) ? (n_cap / 64) * 64 : n_cap;

            if (s.op_class == KernelOpClass::GateUp) {
                part_n = {std::min(s.N[0], n_cap), std::min(s.N[0], n_cap)};
            } else {
                for (int n : s.N) part_n.push_back(std::min(n, n_cap));
            }
            size_t rep_bytes = 0;
            for (size_t j = 0; j < part_n.size(); ++j) {
                rep_bytes += std::max<size_t>(1, dtype_nbytes(part_dt[j], static_cast<size_t>(K))) *
                             static_cast<size_t>(part_n[j]);
            }
            reps = static_cast<int>(std::clamp<size_t>(opts.rep_budget_bytes / std::max<size_t>(1, rep_bytes), 1,
                                                       static_cast<size_t>(std::max(1, opts.max_reps))));
        }
        auto wname = [](int r, size_t j) {
            return "tune.w" + std::to_string(r) + "_" + std::to_string(j) + ".weight";
        };

        const int  tail_dim   = is_attn ? K : part_n.back();
        const bool use_lmhead = ((tail_dim % 32) == 0);
        constexpr int kTuneVocab = 64;

        ModelConfig    cfg;
        VocabData      vocab;
        TensorShapeMap loaded;
        {
            io::ParsedModel pm;
            pm.format = io::ModelFileFormat::GGUF;
            pm.cfg.set("arch", "kernel_tune")
                .set("n_ctx", std::max(64, max_m * 2))
                .set("n_vocab", use_lmhead ? kTuneVocab : tail_dim)
                .set("n_embd", K);
            if (is_attn) {
                pm.cfg.set("n_head", attn_nh).set("n_head_kv", attn_nh).set("head_dim", attn_hd);
            }
            auto ert = make_synthetic_weight_matrix("tune.embd.weight", K, 16, DType::F32);
            pm.weight_shapes["tune.embd.weight"] = TensorShape{{K, 16}, DType::F32, ert.bytes.size()};
            pm.tensors.push_back(std::move(ert));
            if (!is_attn) {
                for (int r = 0; r < reps; ++r) {
                    for (size_t j = 0; j < part_n.size(); ++j) {
                        auto rt = make_synthetic_weight_matrix(wname(r, j), K, part_n[j], part_dt[j]);
                        pm.weight_shapes[wname(r, j)] = TensorShape{{K, part_n[j]}, part_dt[j], rt.bytes.size()};
                        pm.tensors.push_back(std::move(rt));
                    }
                }
            }
            if (use_lmhead) {
                auto lrt = make_synthetic_weight_matrix("tune.lm_head.weight", tail_dim, kTuneVocab, DType::Q8_0);
                pm.weight_shapes["tune.lm_head.weight"] =
                    TensorShape{{tail_dim, kTuneVocab}, DType::Q8_0, lrt.bytes.size()};
                pm.tensors.push_back(std::move(lrt));
            }
            if (!be.load_parsed_model(pm, cfg, vocab, loaded)) {
                mark_failed(s, "backend failed to load synthetic weights");
                continue;
            }
        }

        // 仅启用与目标类别对应的融合，保证测量的就是生产中会执行的 step 形态
        TargetCapabilities caps   = be.capabilities();
        caps.fuse_qkv             = (s.op_class == KernelOpClass::QKV);
        caps.fuse_parallel_linear = false;
        caps.fuse_gate_up_swiglu  = (s.op_class == KernelOpClass::GateUp);
        caps.fuse_gate_up_geglu   = false;
        caps.fuse_residual_norm   = false;
        caps.fuse_rope_cache      = false;
        caps.fuse_linear_residual = false;
        caps.fuse_elem_chain      = false;
        caps.fuse_moe_router_topk = false;

        // 单次 EMBEDDING + 每 rep 独立 layer_idx（防止跨层合并，且兼容 MLX FastDecode/FastPrefill 单嵌入约束）
        // + 轻量末端 lm_head（使所有 rep 均走真实隐藏层算子，不将最后一个 rep 误判为 LMHeadArgmax；TPU/XLA 链式求和防 HLO DCE）
        const bool   chain_outputs = (caps.target_name == "TPU");
        GraphBuilder gb("kernel_tune");
        Slot         x0 = gb.tokens >> embedding("tune.embd.weight") >> gb.var("tune.x0");
        Slot         last_out{};
        for (int r = 0; r < reps; ++r) {
            gb.current_layer = r;
            const bool last  = (r + 1 == reps);
            const auto rs    = std::to_string(r);
            Slot       rep_y{};
            if (is_attn) {
                OpAttr a{};
                a.n_head   = attn_nh;
                a.head_dim = attn_hd;
                a.scale    = 1.0f / std::sqrt(static_cast<float>(std::max(1, attn_hd)));
                rep_y      = x0 >> bidir_attention(x0, x0, a) >>
                             ((!use_lmhead && !chain_outputs && last) ? gb.logits : gb.var("tune.y" + rs));
            } else if (s.op_class == KernelOpClass::GateUp) {
                Slot g = x0 >> linear(wname(r, 0)) >> gb.var("tune.g" + rs);
                Slot u = x0 >> linear(wname(r, 1)) >> gb.var("tune.u" + rs);
                rep_y  = u >> swiglu(g) >> ((!use_lmhead && !chain_outputs && last) ? gb.logits : gb.var("tune.y" + rs));
            } else if (s.op_class == KernelOpClass::QKV) {
                for (size_t j = 0; j < part_n.size(); ++j) {
                    const bool tail = last && (j + 1 == part_n.size());
                    Slot yj = x0 >> linear(wname(r, j)) >>
                              ((!use_lmhead && !chain_outputs && tail) ? gb.logits
                                                                       : gb.var("tune.y" + rs + "_" + std::to_string(j)));
                    if (j + 1 == part_n.size()) rep_y = yj;
                }
            } else {
                rep_y = x0 >> linear(wname(r, 0)) >>
                        ((!use_lmhead && !chain_outputs && last) ? gb.logits : gb.var("tune.y" + rs));
            }
            if (chain_outputs) {
                if (r == 0) {
                    last_out = rep_y;
                } else {
                    last_out = last_out >> ew_add(rep_y) >>
                               ((!use_lmhead && last) ? gb.logits : gb.var("tune.acc" + rs));
                }
            } else {
                last_out = rep_y;
            }
        }
        gb.current_layer = -1;
        if (use_lmhead) {
            last_out >> linear("tune.lm_head.weight") >> gb.logits;
            gb.ir.output_feature_dim = kTuneVocab;
        } else {
            gb.ir.output_feature_dim = tail_dim;
        }

        CompiledIR  cir;
        std::string err;
        if (!compile_ir(gb.build(), cfg, loaded, caps, cir, &err) || !be.init_caches(cir)) {
            mark_failed(s, err.empty() ? "compile/init failed" : err.c_str());
            continue;
        }
        cir.prefill_last_token_slice_op = -1;
        cir.slice_live_slots.clear();
        std::vector<size_t> tgt_steps;
        for (size_t si = 0; si < cir.exec_plan.size(); ++si) {
            const auto& st = cir.exec_plan[si];
            const auto& op0 = cir.ir.ops[static_cast<size_t>(st.op_begin)];
            if (op0.layer_idx < 0) continue; // 排除首尾 EMBEDDING 与 tune.lm_head
            const bool match =
                (s.op_class == KernelOpClass::Linear && st.kind == FusedStepKind::SingleOp &&
                 op0.op == OpType::LINEAR) ||
                (s.op_class == KernelOpClass::Attention && st.kind == FusedStepKind::SingleOp &&
                 op0.op == OpType::BIDIR_ATTENTION) ||
                (s.op_class == KernelOpClass::GateUp && st.kind == FusedStepKind::FusedGateUpSwiGLU) ||
                (s.op_class == KernelOpClass::QKV && st.kind == FusedStepKind::FusedQKV);
            if (match) tgt_steps.push_back(si);
        }
        if (static_cast<int>(tgt_steps.size()) != reps) {
            mark_failed(s, "step pattern not formed on this backend");
            continue;
        }

        std::vector<float> logits;
        auto set_variant = [&](const std::string& id) {
            for (size_t si : tgt_steps) {
                auto& step = cir.exec_plan[si];
                step.kernel_choices.clear();
                if (!id.empty()) step.kernel_choices.push_back(KernelChoice{INT_MAX, id});
            }
        };
        auto time_call = [&](const std::vector<int32_t>& toks) -> double {
            const auto t0 = clock::now();
            if (!be.execute(cir, toks, 0, logits)) return -1.0;
            return std::chrono::duration<double, std::micro>(clock::now() - t0).count();
        };

        double prev_def_us = 0.0; // 单次调用（含 R 个 rep）的默认耗时
        int    prev_m      = 1;
        for (int p : pts) {
            std::vector<std::string> cands;
            for (const auto& id : ids) {
                if (id_applies_shape(catalog, id, s, p)) cands.push_back(id);
            }
            bool complete = cache.has(KernelTuneCache::kDefaultId, s, p);
            for (const auto& id : cands) complete = complete && cache.has(id, s, p);
            if (complete) {
                if (auto t = cache.get(KernelTuneCache::kDefaultId, s, p)) {
                    prev_def_us = *t * reps;
                    prev_m      = p;
                }
                continue;
            }
            const double m_scale = static_cast<double>(p) / static_cast<double>(std::max(prev_m, 16));
            const double est_ms  = (prev_def_us > 0.0) ? (prev_def_us / 1000.0) * std::max(1.0, m_scale) : 0.0;
            if (est_ms > opts.max_call_ms) {
                cache.put(KernelTuneCache::kDefaultId, s, p, -1.0);
                for (const auto& id : cands) cache.put(id, s, p, -1.0);
                written += 1 + static_cast<int>(cands.size());
                continue;
            }
            std::vector<int32_t> toks(static_cast<size_t>(p));
            for (int t = 0; t < p; ++t) toks[static_cast<size_t>(t)] = t % 16;

            // 候选 0 = 默认启发式（空 id）。逐轮交错计时（正反交替 + 循环移位），使时钟漂移与缓存状态对所有候选等同；
            // 同时跟踪最小值 best 与次小值 best2，收敛条件要求两者接近以剔除多进程 OS 线程调度抢占尖峰与单次孤立极值。
            std::vector<std::string> all{std::string()};
            all.insert(all.end(), cands.begin(), cands.end());
            std::vector<double> best(all.size(), 1e30), best2(all.size(), 1e30), total(all.size(), 0.0);
            std::vector<bool>   ok(all.size(), true);
            for (size_t ci = 0; ci < all.size(); ++ci) { // 预热（含管线/融合权重懒构建）+ 有效性检查
                set_variant(all[ci]);
                if (time_call(toks) < 0.0) ok[ci] = false;
            }
            if (ok[0]) {
                const size_t C = all.size();
                for (int it = 0; it < std::max(1, opts.max_iters); ++it) {
                    bool done = (it + 1 >= opts.min_iters);
                    // 正反交替 + 循环移位，消除前序候选（如反量化写满大 L2）造成的固定冷/热缓存偏置
                    const size_t shift = static_cast<size_t>(it / 2) % C;
                    const bool   rev   = ((it & 1) != 0);
                    for (size_t k = 0; k < C; ++k) {
                        const size_t ci = rev ? ((C - 1 - k + shift) % C) : ((k + shift) % C);
                        if (!ok[ci]) continue;
                        set_variant(all[ci]);
                        const double us = time_call(toks);
                        if (us < 0.0) {
                            ok[ci] = false;
                            continue;
                        }
                        if (us < best[ci]) {
                            best2[ci] = best[ci];
                            best[ci]  = us;
                        } else if (us < best2[ci]) {
                            best2[ci] = us;
                        }
                        total[ci] += us;
                        if (best[ci] <= opts.max_call_ms * 1000.0 &&
                            (total[ci] < opts.target_ms * 1000.0 || (it >= 1 && best2[ci] > best[ci] * 1.20))) {
                            done = false;
                        }
                    }
                    if (done) break;
                }
            }
            set_variant(std::string());
            auto chosen_us = [&](size_t ci) -> double {
                return (best2[ci] < 1e29) ? best2[ci] : best[ci];
            };
            for (size_t ci = 0; ci < all.size(); ++ci) {
                const double cu       = chosen_us(ci);
                const double per_step = (ok[0] && ok[ci] && cu < 1e29) ? cu / reps : -1.0;
                cache.put(ci == 0 ? std::string(KernelTuneCache::kDefaultId) : all[ci], s, p, per_step);
                ++written;
            }
            if (opts.verbose) {
                log << "  " << s.tag() << " (meas x" << reps << ") M=" << p << std::fixed << std::setprecision(1);
                for (size_t ci = 0; ci < all.size(); ++ci) {
                    const double cu = chosen_us(ci);
                    log << " " << (ci == 0 ? "default" : all[ci].c_str()) << "="
                        << ((ok[0] && ok[ci] && cu < 1e29) ? cu / reps : -1.0) << "us";
                }
                log << "\n";
            }
            if (ok[0] && chosen_us(0) < 1e29) {
                prev_def_us = chosen_us(0);
                prev_m      = p;
            }
        }
    }
    if (out_log) *out_log += log.str();
    return written;
}

// ============================================================================
// Integration helpers
// ============================================================================
KernelTuneCache load_kernel_tune_cache(const std::string&        backend_id,
                                       const TargetCapabilities& caps,
                                       const HardwareSpec&       hw) {
    const std::string fp   = KernelTuneCache::device_fingerprint(backend_id, caps, hw);
    const std::string path = KernelTuneCache::path_for(backend_id, fp);
    std::lock_guard<std::mutex> lk(g_cache_mu);
    return memo_cache_locked(path, fp);
}

int apply_kernel_selection_from_cache(CompiledIR&               compiled,
                                      const std::string&        backend_id,
                                      const TargetCapabilities& caps,
                                      const HardwareSpec&       hw,
                                      const KernelTuneOptions&  opts) {
    if (caps.kernel_catalog.empty() || kernel_autotune_mode_from_env() == KernelAutotuneMode::Off) {
        for (auto& st : compiled.exec_plan) st.kernel_choices.clear();
        return 0;
    }
    const KernelTuneCache cache = load_kernel_tune_cache(backend_id, caps, hw);
    return select_kernels_from_cache(compiled, caps.kernel_catalog, cache, opts);
}

KernelSelectReport apply_kernel_selection(Backend&                 backend,
                                          CompiledIR&              compiled,
                                          KernelAutotuneMode       mode,
                                          const KernelTuneOptions& opts_in) {
    KernelSelectReport rep;
    for (auto& st : compiled.exec_plan) st.kernel_choices.clear();
    if (mode == KernelAutotuneMode::Off) return rep;

    const TargetCapabilities caps = backend.capabilities();
    if (caps.kernel_catalog.empty()) return rep;

    KernelTuneOptions opts = opts_in;
    if (const char* v = std::getenv("LLMOO_AUTOTUNE_VERBOSE"); v && v[0] != '\0' && v[0] != '0') opts.verbose = true;

    const std::string bid  = normalize_backend_name(backend.name() ? backend.name() : "");
    const HardwareSpec hw  = backend.hardware_spec();
    const std::string fp   = KernelTuneCache::device_fingerprint(bid, caps, hw);
    const std::string path = KernelTuneCache::path_for(bid, fp);
    rep.cache_path         = path;

    const auto shapes    = collect_tunable_linear_shapes(compiled, caps.kernel_catalog);
    rep.candidate_shapes = static_cast<int>(shapes.size());

    std::lock_guard<std::mutex> lk(g_cache_mu);
    KernelTuneCache& cache = memo_cache_locked(path, fp);

    if (!shapes.empty() && (mode == KernelAutotuneMode::Auto || mode == KernelAutotuneMode::Force)) {
        const std::vector<int>         pts = sanitized_m_points(opts);
        const std::vector<std::string> ids = unique_catalog_ids(caps.kernel_catalog);
        auto collect_missing = [&]() {
            std::vector<LinearShapeKey> out;
            for (const auto& s : shapes) {
                bool complete = (mode != KernelAutotuneMode::Force);
                for (int p : pts) {
                    if (!complete) break;
                    complete = cache.has(KernelTuneCache::kDefaultId, s, p);
                    for (const auto& id : ids) {
                        if (!complete) break;
                        if (id_applies_shape(caps.kernel_catalog, id, s, p)) complete = cache.has(id, s, p);
                    }
                }
                if (!complete) out.push_back(s);
            }
            return out;
        };
        std::vector<LinearShapeKey> missing = collect_missing();
        if (!missing.empty()) {
            ScopedCacheFileLock file_lk(path + ".lock");
            // 获锁后重新合并磁盘上可能已由其他并发进程写入的条目，避免重复调优与覆盖丢失
            KernelTuneCache disk_cache;
            disk_cache.fingerprint = fp;
            if (disk_cache.load(path) && disk_cache.fingerprint == fp) {
                for (const auto& [k, v] : disk_cache.entries) cache.entries[k] = v;
            }
            if (mode != KernelAutotuneMode::Force) missing = collect_missing();
            if (!missing.empty()) {
                if (mode == KernelAutotuneMode::Force) {
                    for (const auto& s : missing) {
                        for (int p : pts) {
                            cache.entries.erase(KernelTuneCache::make_key(KernelTuneCache::kDefaultId, s, p));
                            for (const auto& id : ids) cache.entries.erase(KernelTuneCache::make_key(id, s, p));
                        }
                    }
                }
                const auto t0      = std::chrono::steady_clock::now();
                auto       scratch = create_scratch_backend(bid);
                if (scratch && normalize_backend_name(scratch->name() ? scratch->name() : "") == bid) {
                    rep.measurements =
                        autotune_linear_kernels(*scratch, missing, caps.kernel_catalog, cache, opts, &rep.log);
                    rep.tuned_shapes = static_cast<int>(missing.size());
                } else {
                    rep.log += "  [skip] could not create scratch backend '" + bid + "'\n";
                }
                scratch.reset();
                rep.tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep.measurements > 0) (void)cache.save(path);
                std::fprintf(stderr,
                             "[llmoo] kernel autotune (%s): measured %d step shapes x %zu variants in %.0f ms -> %s\n",
                             bid.c_str(), rep.tuned_shapes, ids.size() + 1, rep.tune_ms, path.c_str());
                if (opts.verbose && !rep.log.empty()) std::fprintf(stderr, "%s", rep.log.c_str());
            }
        }
    }

    rep.annotated_steps = select_kernels_from_cache(compiled, caps.kernel_catalog, cache, opts);
    if (opts.verbose) {
        std::fprintf(stderr, "[llmoo] kernel select (%s): %d/%zu steps annotated (mode=%s)\n", bid.c_str(),
                     rep.annotated_steps, compiled.exec_plan.size(), kernel_autotune_mode_name(mode));
        for (size_t si = 0; si < compiled.exec_plan.size(); ++si) {
            const auto& st = compiled.exec_plan[si];
            if (st.kernel_choices.empty()) continue;
            LinearShapeKey sk;
            const std::string dt_lbl = kernel_shape_for_step(compiled, st, sk) ? sk.dtype_tag() : std::string(dtype_name(st.weight_dtype));
            std::fprintf(stderr, "  step %zu ops[%d,%d) %s:", si, st.op_begin, st.op_end, dt_lbl.c_str());
            for (const auto& c : st.kernel_choices) {
                std::fprintf(stderr, " M<=%s:%s", c.m_max == INT_MAX ? "inf" : std::to_string(c.m_max).c_str(),
                             c.id.empty() ? "default" : c.id.c_str());
            }
            std::fprintf(stderr, "\n");
        }
    }
    return rep;
}

} // namespace llmoo
