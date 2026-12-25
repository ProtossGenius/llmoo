#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace llmoo {

namespace cpu_pool_detail {

// Hardware-parameterized per-core L1d cache size query (cached once, zero hardcoding).
inline size_t query_l1d_cache_bytes() noexcept {
    static const size_t cached = []() -> size_t {
#if defined(__APPLE__)
        uint64_t sz = 0;
        size_t   len = sizeof(sz);
        if (sysctlbyname("hw.l1dcachesize", &sz, &len, nullptr, 0) == 0 && sz >= 16384u && sz <= 1048576u) {
            return static_cast<size_t>(sz);
        }
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        const long sz = sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if (sz >= 16384L && sz <= 1048576L) {
            return static_cast<size_t>(sz);
        }
#endif
        return 32768u;
    }();
    return cached;
}

inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(__arm__)
#if defined(__clang__) || defined(__GNUC__)
    __builtin_arm_yield();
#else
    asm volatile("yield" ::: "memory");
#endif
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

} // namespace cpu_pool_detail

// ============================================================================
// Lightweight Lock-Free Persistent Multi-Threaded CPU Thread Pool
//
// Design:
// - Persistent worker threads created once and reused across forward passes.
// - Per-worker cache-line-aligned (alignas(64)) state & work-stealing slots:
//   zero false sharing, zero mutex acquisition on the dispatch hot path.
// - Hybrid static-slice + work-stealing (plus pure dynamic atomic cursor mode)
//   via lock-free atomic fetch_add(grain) for balanced load across heterogeneous
//   P+E cores (Apple Silicon) and irregular workloads (causal GQA attention).
// - CpuActiveComputeGuard keeps workers in low-latency user-space micro-spin
//   (~150 us, < 80 ns dispatch wakeup, zero syscalls) during active forward
//   execution, then parks cleanly on C++20 std::atomic<uint32_t>::wait (0% idle CPU).
// ============================================================================
class CpuThreadPool {
public:
    static constexpr int kMaxThreads       = 128;
    static constexpr int kDefaultSpinUs    = 200;

    struct alignas(64) WorkerSlot {
        std::atomic<int64_t> cur{0};
        int64_t              end{0};
    };

    struct alignas(64) WorkerState {
        std::atomic<uint32_t> wake_gen{0};
        std::atomic<uint32_t> done_gen{0};
        std::atomic<bool>     parked{false};
        std::atomic<bool>     stop{false};
    };

    static CpuThreadPool& instance() {
        static CpuThreadPool pool;
        return pool;
    }

    static int default_thread_count() noexcept {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
        return 1;
#else
        if (const char* env = std::getenv("LLMOO_THREADS")) {
            if (env[0] != '\0') {
                const int parsed = std::atoi(env);
                if (parsed > 0) return std::clamp(parsed, 1, kMaxThreads);
            }
        }
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) return 1;
        // On high-core-count hosts (>= 10 cores), reserve 2 cores for OS/compositor
        // headroom to eliminate preemption convoys on tight micro-spin barriers;
        // on <= 8-core machines (e.g. 6-core x86_64), use all hardware cores.
        const int def_t = (hw >= 10u) ? static_cast<int>(hw - 2u) : static_cast<int>(hw);
        return std::clamp(def_t, 1, kMaxThreads);
#endif
    }

    ~CpuThreadPool() {
        shutdown_workers();
    }

    CpuThreadPool(const CpuThreadPool&)            = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;

    void set_num_threads(int n) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
        (void)n;
        num_threads_.store(1, std::memory_order_release);
        return;
#else
        const int target = (n <= 0) ? default_thread_count() : std::clamp(n, 1, kMaxThreads);
        std::lock_guard<std::mutex> lk(mgmt_mtx_);
        if (target == num_threads_.load(std::memory_order_acquire) &&
            static_cast<int>(threads_.size()) == std::max(0, target - 1)) {
            return;
        }
        // Acquire busy_ exclusively so no parallel_for is accessing worker arrays during resize.
        while (busy_.exchange(true, std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        stop_workers_unlocked();
        start_workers_unlocked(target);
        busy_.store(false, std::memory_order_release);
#endif
    }

    int num_threads() const noexcept {
        return num_threads_.load(std::memory_order_acquire);
    }

    void set_active_spin_us(int us) noexcept {
        active_spin_us_.store(std::max(0, us), std::memory_order_relaxed);
    }

    int active_spin_us() const noexcept {
        return active_spin_us_.load(std::memory_order_relaxed);
    }

    void enter_active_compute() noexcept {
        active_depth_.fetch_add(1, std::memory_order_relaxed);
    }

    void leave_active_compute() noexcept {
        const int prev = active_depth_.fetch_sub(1, std::memory_order_relaxed);
        if (prev <= 0) {
            active_depth_.store(0, std::memory_order_relaxed);
        }
    }

    // Parallel execution over [begin, end) with static-first per-worker slices + lock-free work-stealing.
    // Callable signature: fn(int64_t chunk_begin, int64_t chunk_end) OR fn(int64_t chunk_begin, int64_t chunk_end, int tid).
    template <typename Fn>
    void parallel_for(int64_t begin, int64_t end, int64_t grain, Fn&& fn) {
        dispatch_impl(begin, end, grain, /*dynamic_cursor=*/false, /*max_threads=*/0, std::forward<Fn>(fn));
    }

    // Parallel execution capped to at most max_threads workers (e.g. reserving 1 OS headroom core on
    // DRAM-bandwidth-bound M==1 Decode when pool spans 100% of hardware cores to prevent CFS convoys).
    template <typename Fn>
    void parallel_for_capped(int64_t begin, int64_t end, int64_t grain, int max_threads, Fn&& fn) {
        dispatch_impl(begin, end, grain, /*dynamic_cursor=*/false, max_threads, std::forward<Fn>(fn));
    }

    // Dynamic single-atomic-cursor chunk dispatch (ideal for skewed/triangular work like causal attention).
    template <typename Fn>
    void parallel_for_dynamic(int64_t begin, int64_t end, int64_t grain, Fn&& fn) {
        dispatch_impl(begin, end, grain, /*dynamic_cursor=*/true, /*max_threads=*/0, std::forward<Fn>(fn));
    }

    // Hardware-parameterized thread cap for DRAM-bandwidth-bound Decode (M == 1):
    // When pool spans 100% of hardware cores on >= 4-core hosts, reserving 1 core for OS/IRQ headroom
    // eliminates Linux CFS preemption convoys and reduces DRAM bank thrashing while saturating memory BW.
    int decode_thread_cap() const noexcept {
        const int pool_t = num_threads_.load(std::memory_order_acquire);
        const int hw     = static_cast<int>(std::thread::hardware_concurrency());
        if (hw >= 4 && pool_t >= hw) {
            return std::max(1, hw - 1);
        }
        return pool_t;
    }

    // Helper to query how many worker threads are currently parked (for testing/telemetry).
    int parked_worker_count() const noexcept {
        int cnt = 0;
        const int n = num_threads_.load(std::memory_order_acquire);
        for (int w = 1; w < n && w < static_cast<int>(worker_states_.size()); ++w) {
            if (worker_states_[static_cast<size_t>(w)] &&
                worker_states_[static_cast<size_t>(w)]->parked.load(std::memory_order_acquire)) {
                ++cnt;
            }
        }
        return cnt;
    }

private:
    using TrampolineFn = void (*)(const void* ctx, int64_t b, int64_t e, int tid);

    CpuThreadPool() {
        const int target = default_thread_count();
        std::lock_guard<std::mutex> lk(mgmt_mtx_);
        start_workers_unlocked(target);
    }

    void shutdown_workers() {
        std::lock_guard<std::mutex> lk(mgmt_mtx_);
        while (busy_.exchange(true, std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        stop_workers_unlocked();
        num_threads_.store(1, std::memory_order_release);
        busy_.store(false, std::memory_order_release);
    }

    void stop_workers_unlocked() {
        for (size_t w = 1; w < worker_states_.size(); ++w) {
            if (!worker_states_[w]) continue;
            worker_states_[w]->stop.store(true, std::memory_order_seq_cst);
            worker_states_[w]->wake_gen.fetch_add(1u, std::memory_order_seq_cst);
            worker_states_[w]->wake_gen.notify_one();
        }
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
        worker_states_.clear();
        slots_.clear();
    }

    void start_workers_unlocked(int target) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
        (void)target;
        num_threads_.store(1, std::memory_order_release);
        return;
#else
        num_threads_.store(target, std::memory_order_release);
        slots_.resize(static_cast<size_t>(target));
        worker_states_.resize(static_cast<size_t>(target));
        for (int i = 0; i < target; ++i) {
            slots_[static_cast<size_t>(i)]         = std::make_unique<WorkerSlot>();
            worker_states_[static_cast<size_t>(i)] = std::make_unique<WorkerState>();
        }
        dispatch_gen_ = 0u;
        threads_.reserve(static_cast<size_t>(std::max(0, target - 1)));
        for (int tid = 1; tid < target; ++tid) {
            threads_.emplace_back(&CpuThreadPool::worker_loop, this, tid);
        }
#endif
    }

    template <typename Fn>
    void dispatch_impl(int64_t begin, int64_t end, int64_t grain, bool dynamic_cursor, int max_threads, Fn&& fn) {
        if (end <= begin) return;
        const int64_t total = end - begin;
        grain               = std::max<int64_t>(1, grain);

        int pool_t = num_threads_.load(std::memory_order_acquire);
        if (max_threads > 0 && max_threads < pool_t) pool_t = max_threads;
        const int64_t max_chunks = (total + grain - 1) / grain;
        const int use_t = static_cast<int>(std::min<int64_t>(pool_t, max_chunks));

        if (use_t <= 1 || busy_.exchange(true, std::memory_order_acquire)) {
            invoke_user_fn(fn, begin, end, 0);
            return;
        }

        // Re-check pool size after acquiring busy_ (in case set_num_threads ran concurrently).
        int actual_pool_t = num_threads_.load(std::memory_order_acquire);
        if (max_threads > 0 && max_threads < actual_pool_t) actual_pool_t = max_threads;
        const int active_t      = static_cast<int>(std::min<int64_t>(actual_pool_t, max_chunks));
        if (active_t <= 1) {
            busy_.store(false, std::memory_order_release);
            invoke_user_fn(fn, begin, end, 0);
            return;
        }

        using FnDecay = std::remove_reference_t<Fn>;
        job_ctx_     = &fn;
        job_fn_      = [](const void* ctx, int64_t b, int64_t e, int tid) {
            invoke_user_fn(*static_cast<const FnDecay*>(ctx), b, e, tid);
        };
        job_grain_   = grain;
        job_end_     = end;
        job_use_t_   = active_t;
        job_dynamic_ = dynamic_cursor;

        if (dynamic_cursor) {
            global_cursor_.store(begin, std::memory_order_relaxed);
        } else {
            // Partition [begin, end) into active_t slices aligned to grain for L1/L2 locality,
            // while remaining chunks can be stolen by faster cores.
            const int64_t n_chunks        = (total + grain - 1) / grain;
            const int64_t base_chunks     = n_chunks / active_t;
            const int64_t rem_chunks      = n_chunks % active_t;
            int64_t       pos             = begin;
            for (int t = 0; t < active_t; ++t) {
                const int64_t tc    = base_chunks + (t < rem_chunks ? 1 : 0);
                const int64_t s_end = std::min(end, pos + tc * grain);
                auto&         sl    = *slots_[static_cast<size_t>(t)];
                sl.cur.store(pos, std::memory_order_relaxed);
                sl.end = s_end;
                pos    = s_end;
            }
        }

        uint32_t gen = ++dispatch_gen_;
        if (gen == 0u) gen = ++dispatch_gen_;

        // Wake workers 1 .. active_t - 1 with a single seq_cst Dekker fence instead of N-1 LOCK XCHGs.
        for (int w = 1; w < active_t; ++w) {
            worker_states_[static_cast<size_t>(w)]->wake_gen.store(gen, std::memory_order_release);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int w = 1; w < active_t; ++w) {
            auto& ws = *worker_states_[static_cast<size_t>(w)];
            if (ws.parked.load(std::memory_order_relaxed)) {
                ws.wake_gen.notify_one();
            }
        }

        // Caller thread executes as tid = 0.
        run_worker_chunks(0);

        // Wait for all participating workers to finish reading job payload.
        for (int w = 1; w < active_t; ++w) {
            auto& ws = *worker_states_[static_cast<size_t>(w)];
            uint32_t spins = 0u;
            while (ws.done_gen.load(std::memory_order_acquire) != gen) {
                if (++spins < 512u) {
                    cpu_pool_detail::cpu_relax();
                } else {
                    std::this_thread::yield();
                    spins = 0u;
                }
            }
        }

        busy_.store(false, std::memory_order_release);
    }

    template <typename Fn>
    static void invoke_user_fn(const Fn& fn, int64_t b, int64_t e, int tid) {
        if constexpr (std::is_invocable_v<const Fn&, int64_t, int64_t, int>) {
            fn(b, e, tid);
        } else {
            fn(b, e);
        }
    }

    void run_worker_chunks(int tid) noexcept {
        const TrampolineFn fn      = job_fn_;
        const void*        ctx     = job_ctx_;
        const int64_t      grain   = job_grain_;
        const int64_t      end     = job_end_;
        const int          use_t   = job_use_t_;

        if (job_dynamic_) {
            for (;;) {
                const int64_t b = global_cursor_.fetch_add(grain, std::memory_order_relaxed);
                if (b >= end) break;
                const int64_t e = std::min(end, b + grain);
                fn(ctx, b, e, tid);
            }
            return;
        }

        // 1. Drain own affine slice first (zero cross-core cache-line contention when balanced).
        {
            auto& my_sl = *slots_[static_cast<size_t>(tid)];
            const int64_t my_end = my_sl.end;
            for (;;) {
                const int64_t b = my_sl.cur.fetch_add(grain, std::memory_order_relaxed);
                if (b >= my_end) break;
                const int64_t e = std::min(my_end, b + grain);
                fn(ctx, b, e, tid);
            }
        }

        // 2. Work-steal remaining chunks from siblings (handles P+E core speed differences).
        for (int off = 1; off < use_t; ++off) {
            const int victim = (tid + off) % use_t;
            auto& v_sl       = *slots_[static_cast<size_t>(victim)];
            const int64_t v_end = v_sl.end;
            for (;;) {
                // Fast pre-check to avoid dirtying victim's cache line if already empty.
                if (v_sl.cur.load(std::memory_order_relaxed) >= v_end) break;
                const int64_t b = v_sl.cur.fetch_add(grain, std::memory_order_relaxed);
                if (b >= v_end) break;
                const int64_t e = std::min(v_end, b + grain);
                fn(ctx, b, e, tid);
            }
        }
    }

    void worker_loop(int tid) noexcept {
        auto&    ws       = *worker_states_[static_cast<size_t>(tid)];
        uint32_t seen_gen = 0u;

        for (;;) {
            uint32_t g = ws.wake_gen.load(std::memory_order_acquire);
            if (g == seen_gen) {
                if (ws.stop.load(std::memory_order_acquire)) return;

                // Low-latency user-space micro-spin while inside an active forward pass.
                const int spin_us = active_spin_us_.load(std::memory_order_relaxed);
                if (spin_us > 0 && active_depth_.load(std::memory_order_relaxed) > 0) {
                    const auto spin_start = std::chrono::steady_clock::now();
                    for (;;) {
                        for (int k = 0; k < 256; ++k) {
                            g = ws.wake_gen.load(std::memory_order_acquire);
                            if (g != seen_gen) break;
                            cpu_pool_detail::cpu_relax();
                        }
                        if (g != seen_gen) break;
                        if (ws.stop.load(std::memory_order_relaxed)) return;
                        if (active_depth_.load(std::memory_order_relaxed) <= 0) break;
                        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                                                 std::chrono::steady_clock::now() - spin_start)
                                                 .count();
                        if (elapsed >= spin_us) break;
                    }
                }

                g = ws.wake_gen.load(std::memory_order_acquire);
                if (g == seen_gen) {
                    if (ws.stop.load(std::memory_order_acquire)) return;
                    ws.parked.store(true, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (ws.wake_gen.load(std::memory_order_acquire) == seen_gen &&
                        !ws.stop.load(std::memory_order_acquire)) {
                        ws.wake_gen.wait(seen_gen, std::memory_order_acquire);
                    }
                    ws.parked.store(false, std::memory_order_release);
                    continue;
                }
            }

            if (ws.stop.load(std::memory_order_acquire)) return;
            seen_gen = g;

            run_worker_chunks(tid);
            ws.done_gen.store(g, std::memory_order_release);
        }
    }

    std::mutex                                mgmt_mtx_;
    std::atomic<int>                          num_threads_{1};
    std::atomic<int>                          active_depth_{0};
    std::atomic<int>                          active_spin_us_{kDefaultSpinUs};
    alignas(64) std::atomic<bool>             busy_{false};
    alignas(64) std::atomic<int64_t>          global_cursor_{0};

    // Active job payload (written exclusively while busy_ == true before wake_gen release)
    TrampolineFn                              job_fn_      = nullptr;
    const void*                               job_ctx_     = nullptr;
    int64_t                                   job_grain_   = 1;
    int64_t                                   job_end_     = 0;
    int                                       job_use_t_   = 1;
    bool                                      job_dynamic_ = false;
    uint32_t                                  dispatch_gen_ = 0u;

    std::vector<std::unique_ptr<WorkerSlot>>  slots_;
    std::vector<std::unique_ptr<WorkerState>> worker_states_;
    std::vector<std::thread>                  threads_;
};

// RAII guard enabling low-latency user-space micro-spin during active forward passes.
// On destruction, workers transition cleanly back to C++20 atomic::wait (0% idle CPU).
class CpuActiveComputeGuard {
public:
    explicit CpuActiveComputeGuard(CpuThreadPool& pool = CpuThreadPool::instance()) noexcept
        : pool_(&pool) {
        pool_->enter_active_compute();
    }

    ~CpuActiveComputeGuard() {
        if (pool_) pool_->leave_active_compute();
    }

    CpuActiveComputeGuard(const CpuActiveComputeGuard&)            = delete;
    CpuActiveComputeGuard& operator=(const CpuActiveComputeGuard&) = delete;

    CpuActiveComputeGuard(CpuActiveComputeGuard&& other) noexcept : pool_(other.pool_) {
        other.pool_ = nullptr;
    }

    CpuActiveComputeGuard& operator=(CpuActiveComputeGuard&& other) noexcept {
        if (this != &other) {
            if (pool_) pool_->leave_active_compute();
            pool_       = other.pool_;
            other.pool_ = nullptr;
        }
        return *this;
    }

private:
    CpuThreadPool* pool_ = nullptr;
};

} // namespace llmoo
