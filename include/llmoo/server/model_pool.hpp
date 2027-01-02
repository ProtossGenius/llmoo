#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/model/model.hpp"
#include "llmoo/model/oom_pipeline_runner.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace llmoo {

struct SessionLease {
    std::string session_id;
    std::string model_id;
    int64_t     client_pid     = 0;
    std::string client_cmd;
    int64_t     acquired_at    = 0;
    int64_t     last_active_at = 0;
    bool        is_local_pid   = true;
};

struct PipelineSnapshot {
    std::string                                    tail_id;
    std::unordered_map<std::string, PipelineValue> state;
    int                                            width  = 0;
    int                                            height = 0;
    std::string                                    tail_frame_media_id;
    std::string                                    tail_frame_url;
    std::string                                    video_url;
    std::string                                    prompt;
};

struct PipelineSnapshotStore {
    bool        has_tail_state = false;
    std::string active_tail_id;
    int         tail_width     = 0;
    int         tail_height    = 0;
    std::string tail_frame_media_id;
    std::string tail_frame_url;
    std::string last_video_url;
    std::string last_prompt;
    uint64_t    clip_counter   = 0;

    std::unordered_map<std::string, PipelineSnapshot> snapshots;
    std::vector<std::string>                          order;

    const PipelineSnapshot* find_snapshot(const std::string& tid) const {
        if (tid.empty()) return nullptr;
        auto it = snapshots.find(tid);
        return (it != snapshots.end()) ? &it->second : nullptr;
    }

    void store_snapshot(PipelineSnapshot snap) {
        const std::string tid = snap.tail_id;
        snapshots[tid] = std::move(snap);
        order.push_back(tid);
        while (order.size() > 128u) {
            const std::string old = order.front();
            order.erase(order.begin());
            if (old != active_tail_id) {
                snapshots.erase(old);
            }
        }
    }

    void apply_active_snapshot(const PipelineSnapshot& snap) {
        active_tail_id      = snap.tail_id;
        has_tail_state      = true;
        tail_width          = snap.width;
        tail_height         = snap.height;
        tail_frame_media_id = snap.tail_frame_media_id;
        tail_frame_url      = snap.tail_frame_url;
        last_video_url      = snap.video_url;
        last_prompt         = snap.prompt;
    }

    void reset_tail(bool clear_snapshots = false) {
        has_tail_state = false;
        active_tail_id.clear();
        tail_width  = 0;
        tail_height = 0;
        tail_frame_media_id.clear();
        tail_frame_url.clear();
        if (clear_snapshots) {
            snapshots.clear();
            order.clear();
            last_video_url.clear();
            last_prompt.clear();
            clip_counter = 0;
        }
    }

    nlohmann::json state_json(const std::string&    engine,
                              const std::string&    model_id,
                              const std::string&    backend,
                              bool                  ready,
                              const nlohmann::json& defaults_in = nlohmann::json::object()) const {
        nlohmann::json defs = {
            {"width",  768},
            {"height", 448},
            {"frames", 49},
            {"fps",    24},
        };
        if (defaults_in.is_object()) {
            for (auto it = defaults_in.begin(); it != defaults_in.end(); ++it) {
                defs[it.key()] = it.value();
            }
        }
        return nlohmann::json{
            {"ok",             true},
            {"ready",          ready},
            {"engine",         engine},
            {"model",          model_id},
            {"backend",        backend},
            {"has_tail_frame", has_tail_state},
            {"active_tail_id", active_tail_id},
            {"tail_width",     tail_width},
            {"tail_height",    tail_height},
            {"tail_frame_url", tail_frame_url},
            {"last_video_url", last_video_url},
            {"last_prompt",    last_prompt},
            {"clip_count",     clip_counter},
            {"snapshot_count", snapshots.size()},
            {"defaults",       std::move(defs)},
        };
    }
};

struct ManagedModelEntry {
    std::string                             model_id;
    std::string                             canonical_key;
    std::string                             model_path;
    std::string                             oom_path;
    int                                     max_ctx      = 4096;
    std::unique_ptr<Model>                  model;
    std::unique_ptr<OomPipelineRunner>      pipeline;
    std::unique_ptr<PipelineSnapshotStore>  snapshot_store;
    std::mutex                              exec_mu;
    bool                                    pinned       = false;
    int                                     ttl_seconds  = 900;
    int64_t                                 loaded_at    = 0;
    int64_t                                 last_used_at = 0;
    int64_t                                 idle_since   = 0;
    std::chrono::steady_clock::time_point   idle_since_steady{};
    bool                                    has_idle_since = false;
    size_t                                  weight_bytes   = 0;
    size_t                                  cache_bytes    = 0;
    std::atomic<uint64_t>                   request_count{0};
    std::atomic<int>                        active_inflight{0};
    std::unordered_map<std::string, SessionLease> leases;

#ifdef LLMOO_HAS_SERVING_SCHEDULE
    std::unique_ptr<PagedKvPool>            paged_kv_pool;
#endif
};

struct ModelLoadRequest {
    std::string model_path;
    std::string oom_path;
    std::string model_id;    // Optional explicit ID
    std::string preferred_backend;
    int         max_ctx      = 4096;
    bool        pin          = false;
    bool        use_mtp      = false;
    int         n_drafts     = 0;
    std::string kv_cache_dir;
    bool        apply_use    = false;
    int         ttl_seconds  = 0; // <= 0 uses pool default TTL
};

struct SessionAcquireRequest {
    std::string model_path;
    std::string oom_path;
    std::string model_id;
    int         max_ctx      = 4096;
    int64_t     client_pid   = 0;
    std::string client_cmd;
    bool        use_mtp      = false;
    int         n_drafts     = 0;
    std::string kv_cache_dir;
    bool        apply_use    = false;
};

struct SessionAcquireResult {
    bool        ok           = false;
    std::string error;
    std::string session_id;
    std::string model_id;
    bool        reused       = false;
    std::string backend;
    std::string arch;
    int         n_ctx        = 0;
    int         vocab_size   = 0;
    size_t      weight_bytes = 0;
    size_t      cache_bytes  = 0;
    int         ttl_seconds  = 900;
    bool        has_mtp      = false;
    std::string config_json;
};

struct ModelStatusSnapshot {
    std::string              model_id;
    std::string              model_path;
    std::string              oom_path;
    std::string              backend;
    std::string              arch;
    int                      n_ctx             = 0;
    int                      vocab_size        = 0;
    size_t                   weight_bytes      = 0;
    size_t                   cache_bytes       = 0;
    bool                     pinned            = false;
    bool                     has_mtp           = false;
    bool                     serving_schedule  = false;
    std::string              status; // "active" | "idle_cached" | "pinned"
    int                      active_leases     = 0;
    std::vector<int64_t>     client_pids;
    std::vector<std::string> client_cmds;
    int                      ttl_seconds       = 900;
    int                      remaining_ttl_sec = -1; // -1 if active or pinned
    int64_t                  loaded_at         = 0;
    int64_t                  last_used_at      = 0;
    int64_t                  idle_since        = 0;
    uint64_t                 request_count     = 0;
    int                      active_inflight   = 0;
};

struct ServerPoolHealth {
    int64_t     pid                = 0;
    std::string host;
    int         port               = 0;
    std::string backend;
    int         default_ttl_sec    = 900;
    int         loaded_models      = 0;
    int         active_models      = 0;
    int         idle_models        = 0;
    int         pinned_models      = 0;
    size_t      total_weight_bytes = 0;
    size_t      total_cache_bytes  = 0;
    int64_t     started_at         = 0;
    int64_t     uptime_sec         = 0;
    bool        serving_schedule_supported = false;
};

struct ArchPresetFile {
    std::string name;
    std::string path;
    std::string source; // "LLMOO_ARCH" | "local"
};

class ServerModelPool {
public:
    static constexpr int kDefaultIdleTtlSeconds = 900; // 15 minutes

    explicit ServerModelPool(int default_ttl_seconds = kDefaultIdleTtlSeconds, bool start_sweeper = true);
    ~ServerModelPool();

    ServerModelPool(const ServerModelPool&)            = delete;
    ServerModelPool& operator=(const ServerModelPool&) = delete;

    void set_server_info(const std::string& host, int port);
    void start_sweeper();
    void stop_sweeper();

    int         default_ttl_seconds() const;
    void        set_default_ttl_seconds(int ttl_seconds);
    std::string default_kv_cache_dir() const;
    void        apply_kv_cache_dir(const std::string& dir);

    // Load (or reuse if already loaded!) a model into the pool.
    // Newly loaded models without active client leases enter Idle Cached (unless pin=true).
    bool load_model(const ModelLoadRequest& req,
                    std::string&            out_model_id,
                    bool&                   out_reused,
                    std::string*            out_err = nullptr);

    // Register an already-initialized Model instance (useful for tests or embedded usage).
    std::string register_preloaded_model(std::unique_ptr<Model> model,
                                         const std::string&     model_id,
                                         const std::string&     model_path = "",
                                         const std::string&     oom_path   = "",
                                         bool                   pin        = false,
                                         int                    ttl_sec    = 0);

    // Zero-cost cross-process session acquire: reuses loaded/cached model instantly if present.
    SessionAcquireResult acquire_session(const SessionAcquireRequest& req);

    // Release a client session lease. When active_leases drops to 0, starts the idle TTL timer.
    bool release_session(const std::string& session_id, int* out_remaining_leases = nullptr, int* out_ttl_sec = nullptr);

    // Unload a specific model (by model_id) or all unpinned idle models.
    bool   unload_model(const std::string& model_id, bool force = true, std::string* out_err = nullptr);
    size_t unload_all_idle(std::vector<std::string>* out_unloaded_ids = nullptr);

    // Pin / Unpin a loaded model (pinned models are exempt from idle TTL eviction).
    bool set_pin(const std::string& model_id, bool pinned, std::string* out_err = nullptr);

    // Update per-model TTL (or default pool TTL if model_id is empty) and/or reset idle countdown.
    bool set_ttl(const std::string& model_id, int ttl_seconds, bool reset_timer, std::string* out_err = nullptr);

    // Lookup active entry for request execution (returns owning shared_ptr safe from concurrent eviction).
    std::shared_ptr<ManagedModelEntry> resolve_model(const std::string& requested_model_id = "");
    // Lookup active executable `.oom` pipeline entry matching `service_kind` (e.g. "video").
    std::shared_ptr<ManagedModelEntry> resolve_pipeline_model(const std::string& service_kind,
                                                              const std::string& requested_model_id = "",
                                                              bool               allow_fallback     = true);
    // Strict lookup without falling back to default_model_id_ (returns nullptr if requested_model_id is not loaded).
    std::shared_ptr<ManagedModelEntry> find_loaded_model(const std::string& requested_model_id) const;
    std::shared_ptr<ManagedModelEntry> resolve_session(const std::string& session_id);

    // Notify pool that a model handled a direct HTTP request (refreshes last_used_at & idle countdown).
    void touch_model(const std::shared_ptr<ManagedModelEntry>& entry);

    // Run one sweep cycle (reap dead client PIDs + evict expired idle unpinned models).
    size_t sweep_once();

    // Status snapshots for /api/v1/models and /api/v1/health
    std::vector<ModelStatusSnapshot> list_models() const;
    ServerPoolHealth                 health_snapshot() const;
    size_t                           loaded_count() const;

    // Discover available .oom presets from $LLMOO_ARCH, ./arch, and embedded ArchRegistry
    static void list_arch_presets(std::vector<std::string>&    out_arch_dirs,
                                  std::vector<ArchPresetFile>& out_files,
                                  std::vector<std::string>&    out_embedded);

#ifdef LLMOO_HAS_SERVING_SCHEDULE
    // Continuous ragged batching execution helper when sibling optimize-moe-paged is active
    bool execute_ragged_batch(const std::shared_ptr<ManagedModelEntry>& entry,
                              const RaggedBatchEnvelope&                env,
                              std::vector<float>&                       out_seq_last_logits);
#endif

private:
    static std::string make_canonical_key(const std::string& canon_model, const std::string& canon_oom);
    static std::string derive_base_model_id(const std::string& model_path);
    std::string        allocate_unique_model_id_locked(const std::string& base_id) const;
    static std::string next_session_id();
    static size_t      compute_weight_bytes(const Model& m);
    void               sweeper_loop();

    mutable std::mutex                                              mu_;
    std::mutex                                                      load_mu_; // Serializes heavy model loads to avoid duplicate VRAM loads
    std::unordered_map<std::string, std::shared_ptr<ManagedModelEntry>> by_id_;
    std::unordered_map<std::string, std::string>                    key_to_id_;
    std::unordered_map<std::string, std::string>                    session_to_id_;
    std::string                                                     default_model_id_;

    int         default_ttl_seconds_ = kDefaultIdleTtlSeconds;
    std::string default_kv_cache_dir_; // Empty = OFF by default!
    std::string server_host_         = "127.0.0.1";
    int         server_port_         = 0;
    std::string detected_backend_;
    int64_t     started_at_          = 0;

    std::mutex              sweeper_mu_;
    std::condition_variable sweeper_cv_;
    bool                    sweeper_stop_ = false;
    std::thread             sweeper_thread_;
};

} // namespace llmoo
