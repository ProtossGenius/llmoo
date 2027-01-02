#include "llmoo/server/model_pool.hpp"
#include "llmoo/server/remote_client.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/oom/compiler.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#ifndef _WIN32
#include <csignal>
#include <unistd.h>
#endif

namespace llmoo {

namespace {

int64_t unix_now_sec() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

bool is_pid_dead_local(int64_t pid) {
    if (pid <= 0) return false;
#ifndef _WIN32
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return false;
    return errno == ESRCH;
#else
    return false;
#endif
}

std::string compile_time_backend_label() {
#if defined(LLMOO_BACKEND_MLX)
    return "MLX";
#elif defined(LLMOO_BACKEND_CUDA)
    return "CUDA";
#elif defined(LLMOO_BACKEND_ROCM)
    return "ROCM";
#elif defined(LLMOO_BACKEND_TPU)
    return "TPU";
#elif defined(LLMOO_BACKEND_WGPU)
    return "WGPU";
#elif defined(LLMOO_BACKEND_CPU)
    return "CPU";
#else
    std::string pref;
    if (const char* env_b = std::getenv("LLMOO_BACKEND"); env_b && env_b[0] != '\0') {
        pref = env_b;
        for (char& c : pref) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const auto plugins = list_backend_plugins();
    if (!pref.empty() && pref != "auto") {
        for (const auto& p : plugins) {
            if (p.id == pref && p.available) return p.display_name.empty() ? p.id : p.display_name;
        }
    }
    const BackendPluginInfo* best = nullptr;
    for (const auto& p : plugins) {
        if (!p.available) continue;
        if (!best || p.priority > best->priority) best = &p;
    }
    if (best) return best->display_name.empty() ? best->id : best->display_name;
    return "AUTO";
#endif
}

bool apply_oom_use_file(const std::string& oom_path, const std::string& model_path, std::string* out_err) {
    namespace fs = std::filesystem;
    std::string target = oom_path;
    if (target.empty() && !model_path.empty()) {
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            fs::path local = fs::path(model_path) / "model.oom";
            if (fs::exists(local, ec)) target = local.string();
        }
    }
    if (target.empty()) return true;

    std::ifstream ifs(target);
    if (!ifs.is_open()) {
        if (out_err) *out_err = "--apply-use failed to open " + target;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string base_dir = fs::path(target).parent_path().string();
    auto sync = oom::sync_oom_use_directive(oss.str(), /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        if (out_err) *out_err = "--apply-use failed: " + sync.error_message;
        return false;
    }
    if (sync.changed) {
        std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(sync.new_source.data(), static_cast<std::streamsize>(sync.new_source.size()))) {
            if (out_err) *out_err = "--apply-use failed writing " + target;
            return false;
        }
    }
    return true;
}

std::vector<std::string> get_arch_dirs_compat() {
#ifdef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    return oom::get_llmoo_arch_dirs();
#else
    std::vector<std::string> dirs;
    const char* env = std::getenv("LLMOO_ARCH");
    if (!env || env[0] == '\0') return dirs;
    std::string raw(env);
    size_t start = 0;
    while (start <= raw.size()) {
        size_t pos = raw.find(':', start);
        std::string item = (pos == std::string::npos) ? raw.substr(start) : raw.substr(start, pos - start);
        if (!item.empty()) {
            dirs.push_back(canonicalize_model_path(item));
        }
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return dirs;
#endif
}

struct ScopedThreadLocalLoad {
    ScopedThreadLocalLoad()  { set_thread_disable_server_proxy(true); }
    ~ScopedThreadLocalLoad() { set_thread_disable_server_proxy(false); }
};

} // namespace

ServerModelPool::ServerModelPool(int default_ttl_seconds, bool start_sweeper_now)
    : default_ttl_seconds_(std::max(1, default_ttl_seconds)),
      detected_backend_(compile_time_backend_label()),
      started_at_(unix_now_sec()) {
    if (start_sweeper_now) {
        start_sweeper();
    }
}

ServerModelPool::~ServerModelPool() {
    stop_sweeper();
    std::vector<std::shared_ptr<ManagedModelEntry>> to_release;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : by_id_) to_release.push_back(std::move(kv.second));
        by_id_.clear();
        key_to_id_.clear();
        session_to_id_.clear();
        default_model_id_.clear();
    }
    for (auto& e : to_release) {
        if (!e) continue;
        std::lock_guard<std::mutex> elk(e->exec_mu);
        if (e->model) {
            e->model->release_unused_cache();
            e->model.reset();
        }
        if (e->pipeline) {
            e->pipeline->release();
            e->pipeline.reset();
        }
    }
}

void ServerModelPool::set_server_info(const std::string& host, int port) {
    std::lock_guard<std::mutex> lk(mu_);
    server_host_ = host;
    server_port_ = port;
}

void ServerModelPool::start_sweeper() {
    std::lock_guard<std::mutex> lk(sweeper_mu_);
    if (sweeper_thread_.joinable()) return;
    sweeper_stop_ = false;
    sweeper_thread_ = std::thread([this]() { sweeper_loop(); });
}

void ServerModelPool::stop_sweeper() {
    {
        std::lock_guard<std::mutex> lk(sweeper_mu_);
        sweeper_stop_ = true;
    }
    sweeper_cv_.notify_all();
    if (sweeper_thread_.joinable()) {
        sweeper_thread_.join();
    }
}

void ServerModelPool::sweeper_loop() {
    std::unique_lock<std::mutex> lk(sweeper_mu_);
    while (!sweeper_stop_) {
        sweeper_cv_.wait_for(lk, std::chrono::milliseconds(500), [this]() { return sweeper_stop_; });
        if (sweeper_stop_) break;
        lk.unlock();
        (void)sweep_once();
        lk.lock();
    }
}

int ServerModelPool::default_ttl_seconds() const {
    std::lock_guard<std::mutex> lk(mu_);
    return default_ttl_seconds_;
}

void ServerModelPool::set_default_ttl_seconds(int ttl_seconds) {
    std::lock_guard<std::mutex> lk(mu_);
    default_ttl_seconds_ = std::max(1, ttl_seconds);
}

std::string ServerModelPool::default_kv_cache_dir() const {
    std::lock_guard<std::mutex> lk(mu_);
    return default_kv_cache_dir_;
}

void ServerModelPool::apply_kv_cache_dir(const std::string& dir) {
    std::vector<std::shared_ptr<ManagedModelEntry>> entries;
    {
        std::lock_guard<std::mutex> lk(mu_);
        default_kv_cache_dir_ = dir;
        entries.reserve(by_id_.size());
        for (const auto& kv : by_id_) {
            if (kv.second) entries.push_back(kv.second);
        }
    }
    for (auto& e : entries) {
        if (!e || !e->model) continue;
        std::lock_guard<std::mutex> elk(e->exec_mu);
        e->model->set_kv_cache_dir(dir);
        if (dir.empty()) {
            e->model->reset_caches();
        }
    }
}

std::string ServerModelPool::make_canonical_key(const std::string& canon_model, const std::string& canon_oom) {
    return canon_model + "\n" + canon_oom;
}

std::string ServerModelPool::derive_base_model_id(const std::string& model_path) {
    namespace fs = std::filesystem;
    if (model_path.empty()) return "llmoo-model";
    fs::path p(model_path);
    std::string id = p.filename().empty() ? p.parent_path().filename().string() : p.filename().string();
    if (id.empty()) id = "llmoo-model";
    return id;
}

std::string ServerModelPool::allocate_unique_model_id_locked(const std::string& base_id) const {
    std::string candidate = base_id.empty() ? "llmoo-model" : base_id;
    if (by_id_.find(candidate) == by_id_.end()) return candidate;
    for (int idx = 2; idx < 10000; ++idx) {
        std::string alt = candidate + "#" + std::to_string(idx);
        if (by_id_.find(alt) == by_id_.end()) return alt;
    }
    return candidate + "#" + std::to_string(unix_now_sec());
}

std::string ServerModelPool::next_session_id() {
    static std::atomic<uint64_t> seq{1};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "sess-%lld-%llu",
                  static_cast<long long>(unix_now_sec()),
                  static_cast<unsigned long long>(seq.fetch_add(1, std::memory_order_relaxed)));
    return std::string(buf);
}

size_t ServerModelPool::compute_weight_bytes(const Model& m) {
    size_t total = 0;
    for (const auto& kv : m.weight_shapes()) {
        total += kv.second.byte_size();
    }
    return total;
}

bool ServerModelPool::load_model(const ModelLoadRequest& req,
                                 std::string&            out_model_id,
                                 bool&                   out_reused,
                                 std::string*            out_err) {
    out_model_id.clear();
    out_reused = false;
    if (req.model_path.empty()) {
        if (out_err) *out_err = "model_path must not be empty";
        return false;
    }

    const std::string canon_model = canonicalize_model_path(req.model_path);
    const std::string canon_oom   = req.oom_path.empty() ? std::string() : canonicalize_model_path(req.oom_path);
    const std::string key         = make_canonical_key(canon_model, canon_oom);

    // Serialize loads so concurrent callers requesting the same uncached model never double-load VRAM.
    std::lock_guard<std::mutex> load_lk(load_mu_);

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto kit = key_to_id_.find(key);
        if (kit != key_to_id_.end()) {
            auto eit = by_id_.find(kit->second);
            if (eit != by_id_.end() && eit->second) {
                auto& e = eit->second;
                if (req.pin) e->pinned = true;
                if (req.ttl_seconds > 0) e->ttl_seconds = req.ttl_seconds;
                e->last_used_at = unix_now_sec();
                if (e->leases.empty()) {
                    e->has_idle_since    = true;
                    e->idle_since_steady = std::chrono::steady_clock::now();
                    e->idle_since        = e->last_used_at;
                }
                out_model_id = e->model_id;
                out_reused   = true;
                return true;
            }
        }
    }

    if (req.apply_use && !apply_oom_use_file(canon_oom, canon_model, out_err)) {
        return false;
    }

    // Generic Executable `.oom` Pipeline / Multi-File Bundle Dispatch (zero model hardcoding!)
    {
        std::string pipe_oom_disk;
        std::string pipe_bundle_dir;
        PipelineEntry pipe_entry;
        bool is_exec_pipeline = false;
        bool init_from_disk   = false;

        if (!canon_oom.empty() && OomPipelineRunner::is_executable_oom_file(canon_oom, &pipe_entry)) {
            is_exec_pipeline = true;
            init_from_disk   = true;
            pipe_oom_disk    = canon_oom;
            std::error_code ec;
            pipe_bundle_dir  = std::filesystem::is_directory(canon_model, ec)
                                   ? canon_model
                                   : std::filesystem::path(canon_model).parent_path().string();
        } else if (canon_oom.empty() && OomPipelineRunner::is_executable_oom_file(canon_model, &pipe_entry)) {
            is_exec_pipeline = true;
            init_from_disk   = true;
            pipe_oom_disk    = canon_model;
            pipe_bundle_dir  = std::filesystem::path(canon_model).parent_path().string();
        } else if (canon_oom.empty() &&
                   OomPipelineRunner::resolve_bundle_for_path(canon_model, pipe_bundle_dir, pipe_entry, &pipe_oom_disk)) {
            is_exec_pipeline = true;
            init_from_disk   = !pipe_oom_disk.empty();
        }

        if (is_exec_pipeline) {
            auto runner = std::make_unique<OomPipelineRunner>();
            const bool init_ok = init_from_disk
                                     ? runner->init_from_file(pipe_oom_disk, pipe_bundle_dir, req.preferred_backend, {}, out_err)
                                     : runner->init_from_source(pipe_entry.source, pipe_entry.base_dir, pipe_bundle_dir,
                                                                req.preferred_backend, {}, out_err);
            if (!init_ok) {
                return false;
            }

            size_t total_wbytes = 0;
            for (const auto& wp : runner->resolved_weight_paths()) {
                std::error_code fec;
                const auto fsz = std::filesystem::file_size(wp, fec);
                if (!fec) total_wbytes += static_cast<size_t>(fsz);
            }

            auto entry = std::make_shared<ManagedModelEntry>();
            entry->canonical_key     = key;
            entry->model_path        = canon_model;
            entry->oom_path          = !pipe_oom_disk.empty() ? pipe_oom_disk : pipe_entry.rel_path;
            entry->max_ctx           = 0;
            entry->pinned            = req.pin;
            entry->loaded_at         = unix_now_sec();
            entry->last_used_at      = entry->loaded_at;
            entry->idle_since        = entry->loaded_at;
            entry->idle_since_steady = std::chrono::steady_clock::now();
            entry->has_idle_since    = true;
            entry->weight_bytes      = total_wbytes;
            entry->cache_bytes       = 0;
            const std::string backend_lbl = runner->backend_name();
            const std::string pipe_name   = runner->pipeline_name();
            const std::string svc_kind    = runner->service_kind();
            entry->pipeline       = std::move(runner);
            entry->snapshot_store = std::make_unique<PipelineSnapshotStore>();

            {
                std::lock_guard<std::mutex> lk(mu_);
                entry->ttl_seconds = (req.ttl_seconds > 0) ? req.ttl_seconds : default_ttl_seconds_;
                const std::string desired_id =
                    !req.model_id.empty() ? req.model_id
                                          : (!pipe_name.empty() ? pipe_name : derive_base_model_id(canon_model));
                entry->model_id        = allocate_unique_model_id_locked(desired_id);
                by_id_[entry->model_id] = entry;
                key_to_id_[key]         = entry->model_id;
                if (!backend_lbl.empty() && backend_lbl != "NONE") detected_backend_ = backend_lbl;
                out_model_id = entry->model_id;
            }

            std::printf("[llmoo_server] Loaded executable .oom pipeline '%s' (pipeline=%s, service=%s, backend=%s, weights=%.2f MB, ttl=%ds, pinned=%s)\n",
                        out_model_id.c_str(),
                        pipe_name.c_str(),
                        svc_kind.empty() ? "generic" : svc_kind.c_str(),
                        backend_lbl.empty() ? "NONE" : backend_lbl.c_str(),
                        static_cast<double>(entry->weight_bytes) / (1024.0 * 1024.0),
                        entry->ttl_seconds,
                        entry->pinned ? "true" : "false");
            std::fflush(stdout);
            return true;
        }
    }

    ScopedThreadLocalLoad local_guard;
    auto model = std::make_unique<Model>();
    if (req.use_mtp) model->set_mtp_enabled(true, req.n_drafts);
    const std::string eff_kv_dir = !req.kv_cache_dir.empty() ? req.kv_cache_dir : default_kv_cache_dir();
    if (!eff_kv_dir.empty()) model->set_kv_cache_dir(eff_kv_dir);

    const int max_ctx = (req.max_ctx > 0) ? req.max_ctx : 4096;
    const bool ok = canon_oom.empty()
                        ? model->init(canon_model.c_str(), max_ctx)
                        : model->init_from_oom(canon_model.c_str(), canon_oom.c_str(), max_ctx);
    if (!ok) {
        if (out_err) *out_err = "Failed to load model '" + canon_model + "'";
        return false;
    }

    auto entry = std::make_shared<ManagedModelEntry>();
    entry->canonical_key = key;
    entry->model_path    = canon_model;
    entry->oom_path      = canon_oom;
    entry->max_ctx       = max_ctx;
    entry->pinned        = req.pin;
    entry->loaded_at     = unix_now_sec();
    entry->last_used_at  = entry->loaded_at;
    entry->idle_since    = entry->loaded_at;
    entry->idle_since_steady = std::chrono::steady_clock::now();
    entry->has_idle_since = true; // Idle cached immediately until a client session acquires it
    entry->weight_bytes  = compute_weight_bytes(*model);
    entry->cache_bytes   = model->compiled_ir().total_cache_bytes;
    const std::string backend_lbl = model->backend_name();
#ifdef LLMOO_HAS_SERVING_SCHEDULE
    if (model->has_serving_schedule()) {
        entry->paged_kv_pool = std::make_unique<PagedKvPool>();
    }
#endif
    entry->model = std::move(model);

    {
        std::lock_guard<std::mutex> lk(mu_);
        entry->ttl_seconds = (req.ttl_seconds > 0) ? req.ttl_seconds : default_ttl_seconds_;
        const std::string desired_id = req.model_id.empty() ? derive_base_model_id(canon_model) : req.model_id;
        entry->model_id = allocate_unique_model_id_locked(desired_id);
        by_id_[entry->model_id] = entry;
        key_to_id_[key]         = entry->model_id;
        if (default_model_id_.empty()) default_model_id_ = entry->model_id;
        if (!backend_lbl.empty() && backend_lbl != "NONE") detected_backend_ = backend_lbl;
        out_model_id = entry->model_id;
    }

    std::printf("[llmoo_server] Loaded model '%s' (arch=%s, backend=%s, weights=%.2f MB, cache=%.2f MB, ttl=%ds, pinned=%s)\n",
                out_model_id.c_str(),
                entry->model->config().arch.c_str(),
                entry->model->backend_name(),
                static_cast<double>(entry->weight_bytes) / (1024.0 * 1024.0),
                static_cast<double>(entry->cache_bytes) / (1024.0 * 1024.0),
                entry->ttl_seconds,
                entry->pinned ? "true" : "false");
    std::fflush(stdout);
    return true;
}

std::string ServerModelPool::register_preloaded_model(std::unique_ptr<Model> model,
                                                      const std::string&     model_id,
                                                      const std::string&     model_path,
                                                      const std::string&     oom_path,
                                                      bool                   pin,
                                                      int                    ttl_sec) {
    if (!model) return {};
    const std::string canon_model = model_path.empty() ? std::string() : canonicalize_model_path(model_path);
    const std::string canon_oom   = oom_path.empty() ? std::string() : canonicalize_model_path(oom_path);

    auto entry = std::make_shared<ManagedModelEntry>();
    entry->model_path        = canon_model;
    entry->oom_path          = canon_oom;
    entry->canonical_key     = canon_model.empty() ? std::string() : make_canonical_key(canon_model, canon_oom);
    entry->max_ctx           = model->config().get_int("n_ctx", 512);
    entry->pinned            = pin;
    entry->loaded_at         = unix_now_sec();
    entry->last_used_at      = entry->loaded_at;
    entry->idle_since        = entry->loaded_at;
    entry->idle_since_steady = std::chrono::steady_clock::now();
    entry->has_idle_since    = true;
    entry->weight_bytes      = compute_weight_bytes(*model);
    entry->cache_bytes       = model->compiled_ir().total_cache_bytes;
    const std::string backend_lbl = model->backend_name();
    entry->model = std::move(model);

    std::lock_guard<std::mutex> lk(mu_);
    entry->ttl_seconds = (ttl_sec > 0) ? ttl_sec : default_ttl_seconds_;
    entry->model_id    = allocate_unique_model_id_locked(model_id.empty() ? derive_base_model_id(canon_model) : model_id);
    by_id_[entry->model_id] = entry;
    if (!entry->canonical_key.empty()) {
        key_to_id_[entry->canonical_key] = entry->model_id;
    }
    if (default_model_id_.empty()) default_model_id_ = entry->model_id;
    if (!backend_lbl.empty() && backend_lbl != "NONE") detected_backend_ = backend_lbl;
    return entry->model_id;
}

SessionAcquireResult ServerModelPool::acquire_session(const SessionAcquireRequest& req) {
    SessionAcquireResult res;
    if (req.model_path.empty()) {
        res.error = "model_path is required";
        return res;
    }

    const std::string canon_model = canonicalize_model_path(req.model_path);
    const std::string canon_oom   = req.oom_path.empty() ? std::string() : canonicalize_model_path(req.oom_path);
    const std::string key         = make_canonical_key(canon_model, canon_oom);

    auto attach_lease_locked = [&](const std::shared_ptr<ManagedModelEntry>& e, bool reused) {
        SessionLease lease;
        lease.session_id     = next_session_id();
        lease.model_id       = e->model_id;
        lease.client_pid     = req.client_pid;
        lease.client_cmd     = req.client_cmd;
        lease.acquired_at    = unix_now_sec();
        lease.last_active_at = lease.acquired_at;
        lease.is_local_pid   = (req.client_pid > 0);

        e->leases[lease.session_id] = lease;
        e->has_idle_since           = false; // Cancel any idle expiry countdown!
        e->idle_since               = 0;
        e->last_used_at             = lease.acquired_at;
        session_to_id_[lease.session_id] = e->model_id;

        res.ok           = true;
        res.session_id   = lease.session_id;
        res.model_id     = e->model_id;
        res.reused       = reused;
        res.backend      = e->model->backend_name();
        res.arch         = e->model->config().arch;
        res.n_ctx        = e->model->config().get_int("n_ctx", e->max_ctx);
        res.vocab_size   = e->model->vocab_size();
        res.weight_bytes = e->weight_bytes;
        res.cache_bytes  = e->cache_bytes;
        res.ttl_seconds  = e->ttl_seconds;
        res.has_mtp      = e->model->has_mtp();
        res.config_json  = e->model->config().to_json();
    };

    // Fast path: check if ALREADY loaded (Active OR Idle Cached!) -> 0 ms load, 0 extra VRAM!
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto kit = key_to_id_.find(key);
        if (kit != key_to_id_.end()) {
            auto eit = by_id_.find(kit->second);
            if (eit != by_id_.end() && eit->second) {
                attach_lease_locked(eit->second, /*reused=*/true);
                return res;
            }
        }
        // Also allow acquiring by existing model_id directly
        auto direct_it = by_id_.find(req.model_path);
        if (direct_it != by_id_.end() && direct_it->second && canon_oom.empty()) {
            attach_lease_locked(direct_it->second, /*reused=*/true);
            return res;
        }
    }

    // Slow path: serialize load so concurrent clients requesting same model deduplicate cleanly
    std::lock_guard<std::mutex> load_lk(load_mu_);

    // Double-check after acquiring load_mu_
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto kit = key_to_id_.find(key);
        if (kit != key_to_id_.end()) {
            auto eit = by_id_.find(kit->second);
            if (eit != by_id_.end() && eit->second) {
                attach_lease_locked(eit->second, /*reused=*/true);
                return res;
            }
        }
    }

    if (req.apply_use && !apply_oom_use_file(canon_oom, canon_model, &res.error)) {
        return res;
    }

    ScopedThreadLocalLoad local_guard;
    auto model = std::make_unique<Model>();
    if (req.use_mtp) model->set_mtp_enabled(true, req.n_drafts);
    const std::string eff_kv_dir = !req.kv_cache_dir.empty() ? req.kv_cache_dir : default_kv_cache_dir();
    if (!eff_kv_dir.empty()) model->set_kv_cache_dir(eff_kv_dir);

    const int max_ctx = (req.max_ctx > 0) ? req.max_ctx : 4096;
    const bool ok = canon_oom.empty()
                        ? model->init(canon_model.c_str(), max_ctx)
                        : model->init_from_oom(canon_model.c_str(), canon_oom.c_str(), max_ctx);
    if (!ok) {
        res.error = "Failed to load model '" + canon_model + "'";
        return res;
    }

    auto entry = std::make_shared<ManagedModelEntry>();
    entry->canonical_key = key;
    entry->model_path    = canon_model;
    entry->oom_path      = canon_oom;
    entry->max_ctx       = max_ctx;
    entry->pinned        = false;
    entry->loaded_at     = unix_now_sec();
    entry->last_used_at  = entry->loaded_at;
    entry->weight_bytes  = compute_weight_bytes(*model);
    entry->cache_bytes   = model->compiled_ir().total_cache_bytes;
    const std::string backend_lbl = model->backend_name();
#ifdef LLMOO_HAS_SERVING_SCHEDULE
    if (model->has_serving_schedule()) {
        entry->paged_kv_pool = std::make_unique<PagedKvPool>();
    }
#endif
    entry->model = std::move(model);

    {
        std::lock_guard<std::mutex> lk(mu_);
        entry->ttl_seconds = default_ttl_seconds_;
        const std::string desired_id = req.model_id.empty() ? derive_base_model_id(canon_model) : req.model_id;
        entry->model_id = allocate_unique_model_id_locked(desired_id);
        by_id_[entry->model_id] = entry;
        key_to_id_[key]         = entry->model_id;
        if (default_model_id_.empty()) default_model_id_ = entry->model_id;
        if (!backend_lbl.empty() && backend_lbl != "NONE") detected_backend_ = backend_lbl;
        attach_lease_locked(entry, /*reused=*/false);
    }

    std::printf("[llmoo_server] Session acquired (fresh load) model='%s' pid=%lld session='%s' (weights=%.2f MB, cache=%.2f MB)\n",
                res.model_id.c_str(),
                static_cast<long long>(req.client_pid),
                res.session_id.c_str(),
                static_cast<double>(res.weight_bytes) / (1024.0 * 1024.0),
                static_cast<double>(res.cache_bytes) / (1024.0 * 1024.0));
    std::fflush(stdout);
    return res;
}

bool ServerModelPool::release_session(const std::string& session_id,
                                      int*               out_remaining_leases,
                                      int*               out_ttl_sec) {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = session_to_id_.find(session_id);
    if (sit == session_to_id_.end()) {
        if (out_remaining_leases) *out_remaining_leases = 0;
        if (out_ttl_sec) *out_ttl_sec = default_ttl_seconds_;
        return false;
    }
    const std::string mid = sit->second;
    session_to_id_.erase(sit);

    auto eit = by_id_.find(mid);
    if (eit == by_id_.end() || !eit->second) {
        if (out_remaining_leases) *out_remaining_leases = 0;
        if (out_ttl_sec) *out_ttl_sec = default_ttl_seconds_;
        return true;
    }
    auto& e = eit->second;
    e->leases.erase(session_id);
    const int rem = static_cast<int>(e->leases.size());
    if (rem == 0) {
        e->has_idle_since    = true;
        e->idle_since_steady = std::chrono::steady_clock::now();
        e->idle_since        = unix_now_sec();
    }
    if (out_remaining_leases) *out_remaining_leases = rem;
    if (out_ttl_sec) *out_ttl_sec = e->ttl_seconds;
    return true;
}

bool ServerModelPool::unload_model(const std::string& model_id, bool force, std::string* out_err) {
    std::shared_ptr<ManagedModelEntry> victim;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_id_.find(model_id);
        if (it == by_id_.end()) {
            if (out_err) *out_err = "Model not found: " + model_id;
            return false;
        }
        if (!force && !it->second->leases.empty()) {
            if (out_err) *out_err = "Model has active client leases: " + model_id;
            return false;
        }
        victim = std::move(it->second);
        by_id_.erase(it);
        if (!victim->canonical_key.empty()) {
            auto kit = key_to_id_.find(victim->canonical_key);
            if (kit != key_to_id_.end() && kit->second == model_id) {
                key_to_id_.erase(kit);
            }
        }
        for (const auto& lkv : victim->leases) {
            session_to_id_.erase(lkv.first);
        }
        victim->leases.clear();
        if (default_model_id_ == model_id) {
            default_model_id_ = by_id_.empty() ? std::string() : by_id_.begin()->first;
        }
    }

    if (victim) {
        std::lock_guard<std::mutex> elk(victim->exec_mu);
        if (victim->model) {
            victim->model->release_unused_cache();
            victim->model.reset();
        }
        if (victim->pipeline) {
            victim->pipeline->release();
            victim->pipeline.reset();
        }
        std::printf("[llmoo_server] Unloaded model '%s'\n", model_id.c_str());
        std::fflush(stdout);
    }
    return true;
}

size_t ServerModelPool::unload_all_idle(std::vector<std::string>* out_unloaded_ids) {
    std::vector<std::shared_ptr<ManagedModelEntry>> victims;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = by_id_.begin(); it != by_id_.end(); ) {
            auto& e = it->second;
            if (e && e->leases.empty() && !e->pinned) {
                if (out_unloaded_ids) out_unloaded_ids->push_back(e->model_id);
                if (!e->canonical_key.empty()) {
                    auto kit = key_to_id_.find(e->canonical_key);
                    if (kit != key_to_id_.end() && kit->second == e->model_id) {
                        key_to_id_.erase(kit);
                    }
                }
                if (default_model_id_ == e->model_id) default_model_id_.clear();
                victims.push_back(std::move(e));
                it = by_id_.erase(it);
            } else {
                ++it;
            }
        }
        if (default_model_id_.empty() && !by_id_.empty()) {
            default_model_id_ = by_id_.begin()->first;
        }
    }

    for (auto& v : victims) {
        if (!v) continue;
        std::lock_guard<std::mutex> elk(v->exec_mu);
        if (v->model) {
            v->model->release_unused_cache();
            v->model.reset();
        }
        if (v->pipeline) {
            v->pipeline->release();
            v->pipeline.reset();
        }
        std::printf("[llmoo_server] Unloaded idle model '%s'\n", v->model_id.c_str());
    }
    std::fflush(stdout);
    return victims.size();
}

bool ServerModelPool::set_pin(const std::string& model_id, bool pinned, std::string* out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(model_id);
    if (it == by_id_.end() || !it->second) {
        if (out_err) *out_err = "Model not found: " + model_id;
        return false;
    }
    auto& e = it->second;
    e->pinned = pinned;
    if (!pinned && e->leases.empty()) {
        // Fresh full TTL countdown when unpinning an idle model
        e->has_idle_since    = true;
        e->idle_since_steady = std::chrono::steady_clock::now();
        e->idle_since        = unix_now_sec();
    }
    return true;
}

bool ServerModelPool::set_ttl(const std::string& model_id,
                              int                ttl_seconds,
                              bool               reset_timer,
                              std::string*       out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (model_id.empty()) {
        if (ttl_seconds > 0) {
            default_ttl_seconds_ = ttl_seconds;
        }
        return true;
    }
    auto it = by_id_.find(model_id);
    if (it == by_id_.end() || !it->second) {
        if (out_err) *out_err = "Model not found: " + model_id;
        return false;
    }
    auto& e = it->second;
    if (ttl_seconds > 0) {
        e->ttl_seconds = ttl_seconds;
    }
    if (reset_timer) {
        e->last_used_at = unix_now_sec();
        if (e->leases.empty()) {
            e->has_idle_since    = true;
            e->idle_since_steady = std::chrono::steady_clock::now();
            e->idle_since        = e->last_used_at;
        }
    }
    return true;
}

std::shared_ptr<ManagedModelEntry> ServerModelPool::find_loaded_model(const std::string& requested_model_id) const {
    if (requested_model_id.empty()) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = by_id_.find(requested_model_id); it != by_id_.end()) {
        return it->second;
    }
    const std::string canon = canonicalize_model_path(requested_model_id);
    for (const auto& kv : by_id_) {
        if (kv.second && !kv.second->model_path.empty() && kv.second->model_path == canon) {
            return kv.second;
        }
    }
    const std::string base = derive_base_model_id(requested_model_id);
    if (auto it = by_id_.find(base); it != by_id_.end()) {
        return it->second;
    }
    return nullptr;
}

std::shared_ptr<ManagedModelEntry> ServerModelPool::resolve_model(const std::string& requested_model_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (by_id_.empty()) return nullptr;

    if (!requested_model_id.empty()) {
        if (auto it = by_id_.find(requested_model_id); it != by_id_.end()) {
            return it->second;
        }
        // Match by canonical model_path
        const std::string canon = canonicalize_model_path(requested_model_id);
        for (const auto& kv : by_id_) {
            if (kv.second && kv.second->model_path == canon) return kv.second;
        }
        // Match by basename
        const std::string base = derive_base_model_id(requested_model_id);
        if (auto it = by_id_.find(base); it != by_id_.end()) {
            return it->second;
        }
    }

    if (!default_model_id_.empty()) {
        if (auto it = by_id_.find(default_model_id_); it != by_id_.end() && it->second && it->second->model) {
            return it->second;
        }
    }
    for (const auto& kv : by_id_) {
        if (kv.second && kv.second->model) return kv.second;
    }
    return by_id_.begin()->second;
}

std::shared_ptr<ManagedModelEntry> ServerModelPool::resolve_pipeline_model(const std::string& service_kind,
                                                                           const std::string& requested_model_id,
                                                                           bool               allow_fallback) {
    std::lock_guard<std::mutex> lk(mu_);
    if (by_id_.empty()) return nullptr;

    auto matches_kind = [&](const ManagedModelEntry& e) -> bool {
        if (!e.pipeline || !e.pipeline->is_initialized()) return false;
        if (service_kind.empty()) return true;
        return e.pipeline->service_kind() == service_kind;
    };

    if (!requested_model_id.empty()) {
        if (auto it = by_id_.find(requested_model_id); it != by_id_.end() && it->second && matches_kind(*it->second)) {
            return it->second;
        }
        const std::string canon = canonicalize_model_path(requested_model_id);
        const std::string base  = derive_base_model_id(requested_model_id);
        for (const auto& kv : by_id_) {
            const auto& e = kv.second;
            if (!e || !matches_kind(*e)) continue;
            if (e->pipeline->pipeline_name() == requested_model_id ||
                (!e->model_path.empty() && e->model_path == canon) ||
                e->model_id == base) {
                return e;
            }
        }
        if (!allow_fallback) return nullptr;
    }

    std::shared_ptr<ManagedModelEntry> best;
    for (const auto& kv : by_id_) {
        const auto& e = kv.second;
        if (!e || !matches_kind(*e)) continue;
        if (!best || e->loaded_at < best->loaded_at) best = e;
    }
    return best;
}

std::shared_ptr<ManagedModelEntry> ServerModelPool::resolve_session(const std::string& session_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = session_to_id_.find(session_id);
    if (sit == session_to_id_.end()) return nullptr;
    auto eit = by_id_.find(sit->second);
    if (eit == by_id_.end() || !eit->second) return nullptr;
    auto& e = eit->second;
    const int64_t now = unix_now_sec();
    e->last_used_at = now;
    e->request_count.fetch_add(1, std::memory_order_relaxed);
    if (auto lit = e->leases.find(session_id); lit != e->leases.end()) {
        lit->second.last_active_at = now;
    }
    return e;
}

void ServerModelPool::touch_model(const std::shared_ptr<ManagedModelEntry>& entry) {
    if (!entry) return;
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t now = unix_now_sec();
    entry->last_used_at = now;
    entry->request_count.fetch_add(1, std::memory_order_relaxed);
    if (entry->leases.empty()) {
        entry->has_idle_since    = true;
        entry->idle_since_steady = std::chrono::steady_clock::now();
        entry->idle_since        = now;
    }
}

size_t ServerModelPool::sweep_once() {
    const auto steady_now = std::chrono::steady_clock::now();
    const int64_t unix_now = unix_now_sec();

    std::vector<std::shared_ptr<ManagedModelEntry>> expired;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = by_id_.begin(); it != by_id_.end(); ) {
            auto& e = it->second;
            if (!e) {
                it = by_id_.erase(it);
                continue;
            }

            // 1. Reap dead local client PIDs (kill(pid, 0) == -1 && errno == ESRCH)
            for (auto lit = e->leases.begin(); lit != e->leases.end(); ) {
                if (lit->second.is_local_pid && is_pid_dead_local(lit->second.client_pid)) {
                    std::printf("[llmoo_server] Reaped dead client PID %lld (session=%s, model=%s)\n",
                                static_cast<long long>(lit->second.client_pid),
                                lit->first.c_str(),
                                e->model_id.c_str());
                    session_to_id_.erase(lit->first);
                    lit = e->leases.erase(lit);
                } else {
                    ++lit;
                }
            }

            // 2. Start idle timer if leases dropped to 0
            if (e->leases.empty()) {
                if (!e->has_idle_since) {
                    e->has_idle_since    = true;
                    e->idle_since_steady = steady_now;
                    e->idle_since        = unix_now;
                }
                // 3. Evict if unpinned and idle >= ttl_seconds
                if (!e->pinned) {
                    const double idle_sec =
                        std::chrono::duration<double>(steady_now - e->idle_since_steady).count();
                    if (idle_sec >= static_cast<double>(e->ttl_seconds)) {
                        std::printf("[llmoo_server] Auto-unloading idle model '%s' (idle %.1fs >= TTL %ds)\n",
                                    e->model_id.c_str(), idle_sec, e->ttl_seconds);
                        if (!e->canonical_key.empty()) {
                            auto kit = key_to_id_.find(e->canonical_key);
                            if (kit != key_to_id_.end() && kit->second == e->model_id) {
                                key_to_id_.erase(kit);
                            }
                        }
                        if (default_model_id_ == e->model_id) default_model_id_.clear();
                        expired.push_back(std::move(e));
                        it = by_id_.erase(it);
                        continue;
                    }
                }
            }
            ++it;
        }
        if (default_model_id_.empty() && !by_id_.empty()) {
            default_model_id_ = by_id_.begin()->first;
        }
    }

    for (auto& v : expired) {
        if (!v) continue;
        std::lock_guard<std::mutex> elk(v->exec_mu);
        if (v->model) {
            v->model->release_unused_cache();
            v->model.reset();
        }
        if (v->pipeline) {
            v->pipeline->release();
            v->pipeline.reset();
        }
    }
    if (!expired.empty()) {
        std::fflush(stdout);
    }
    return expired.size();
}

std::vector<ModelStatusSnapshot> ServerModelPool::list_models() const {
    const auto steady_now = std::chrono::steady_clock::now();
    std::vector<ModelStatusSnapshot> out;
    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(by_id_.size());
    for (const auto& kv : by_id_) {
        const auto& e = kv.second;
        if (!e || (!e->model && !e->pipeline)) continue;
        ModelStatusSnapshot s;
        s.model_id      = e->model_id;
        s.model_path    = e->model_path;
        s.oom_path      = e->oom_path;
        if (e->model) {
            s.backend    = e->model->backend_name();
            s.arch       = e->model->config().arch;
            s.n_ctx      = e->model->config().get_int("n_ctx", e->max_ctx);
            s.vocab_size = e->model->vocab_size();
            s.has_mtp    = e->model->has_mtp();
#ifdef LLMOO_HAS_SERVING_SCHEDULE
            s.serving_schedule = e->model->has_serving_schedule();
#endif
        } else if (e->pipeline) {
            s.backend    = e->pipeline->backend_name();
            s.arch       = e->pipeline->pipeline_name();
            s.n_ctx      = 0;
            s.vocab_size = 0;
            s.has_mtp    = false;
        }
        s.weight_bytes  = e->weight_bytes;
        s.cache_bytes   = e->cache_bytes;
        s.pinned        = e->pinned;
        s.active_leases = static_cast<int>(e->leases.size());
        for (const auto& lkv : e->leases) {
            s.client_pids.push_back(lkv.second.client_pid);
            s.client_cmds.push_back(lkv.second.client_cmd);
        }
        s.ttl_seconds   = e->ttl_seconds;
        s.loaded_at     = e->loaded_at;
        s.last_used_at    = e->last_used_at;
        s.idle_since      = e->idle_since;
        s.request_count   = e->request_count.load(std::memory_order_relaxed);
        s.active_inflight = e->active_inflight.load(std::memory_order_relaxed);

        if (s.active_leases > 0) {
            s.status            = "active";
            s.remaining_ttl_sec = -1;
        } else if (e->pinned) {
            s.status            = "pinned";
            s.remaining_ttl_sec = -1;
        } else {
            s.status = "idle_cached";
            if (e->has_idle_since) {
                const double elapsed = std::chrono::duration<double>(steady_now - e->idle_since_steady).count();
                s.remaining_ttl_sec  = std::max(0, e->ttl_seconds - static_cast<int>(elapsed));
            } else {
                s.remaining_ttl_sec = e->ttl_seconds;
            }
        }
        out.push_back(std::move(s));
    }
    std::sort(out.begin(), out.end(), [](const ModelStatusSnapshot& a, const ModelStatusSnapshot& b) {
        return a.loaded_at < b.loaded_at;
    });
    return out;
}

ServerPoolHealth ServerModelPool::health_snapshot() const {
    ServerPoolHealth h;
#ifndef _WIN32
    h.pid = static_cast<int64_t>(::getpid());
#endif
    std::lock_guard<std::mutex> lk(mu_);
    h.host            = server_host_;
    h.port            = server_port_;
    h.backend         = detected_backend_;
    h.default_ttl_sec = default_ttl_seconds_;
    h.started_at      = started_at_;
    h.uptime_sec      = std::max<int64_t>(0, unix_now_sec() - started_at_);
#ifdef LLMOO_HAS_SERVING_SCHEDULE
    h.serving_schedule_supported = true;
#endif
    for (const auto& kv : by_id_) {
        const auto& e = kv.second;
        if (!e) continue;
        h.loaded_models += 1;
        h.total_weight_bytes += e->weight_bytes;
        h.total_cache_bytes  += e->cache_bytes;
        if (!e->leases.empty()) {
            h.active_models += 1;
        } else if (e->pinned) {
            h.pinned_models += 1;
        } else {
            h.idle_models += 1;
        }
    }
    return h;
}

size_t ServerModelPool::loaded_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return by_id_.size();
}

void ServerModelPool::list_arch_presets(std::vector<std::string>&    out_arch_dirs,
                                        std::vector<ArchPresetFile>& out_files,
                                        std::vector<std::string>&    out_embedded) {
    namespace fs = std::filesystem;
    out_arch_dirs = get_arch_dirs_compat();
    out_files.clear();
    out_embedded = ArchRegistry::instance().list_archs();
    std::sort(out_embedded.begin(), out_embedded.end());

    std::set<std::string> seen_paths;
    auto scan_dir = [&](const std::string& dir, const std::string& source) {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return;
        std::vector<fs::path> entries;
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            if (ent.path().extension() == ".oom") {
                entries.push_back(ent.path());
            }
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& p : entries) {
            const std::string canon = canonicalize_model_path(p.string());
            if (seen_paths.insert(canon).second) {
                out_files.push_back({p.filename().string(), canon, source});
            }
        }
    };

    for (const auto& d : out_arch_dirs) {
        scan_dir(d, "LLMOO_ARCH");
    }
    scan_dir("arch", "local");
}

#ifdef LLMOO_HAS_SERVING_SCHEDULE
bool ServerModelPool::execute_ragged_batch(const std::shared_ptr<ManagedModelEntry>& entry,
                                           const RaggedBatchEnvelope&                env,
                                           std::vector<float>&                       out_seq_last_logits) {
    if (!entry || !entry->model || !entry->paged_kv_pool) return false;
    std::lock_guard<std::mutex> elk(entry->exec_mu);
    return entry->model->execute_ragged_paged(env, *entry->paged_kv_pool, out_seq_last_logits);
}
#endif

} // namespace llmoo
