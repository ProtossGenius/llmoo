#include "llmoo/model/compiled_runner.hpp"

#include "llmoo/ir/dp_compiler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifndef _WIN32
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace llmoo {

namespace {

constexpr const char* kStageZeroTensorName = "__llmoo_stage_zero__";
constexpr char        kTcpMagic[4]         = {'L', 'M', 'S', '1'};

enum class SlaveRpcOp : uint8_t {
    Ping              = 1,
    ResetCaches       = 2,
    TruncateCaches    = 3,
    RunStage          = 4,
    GetStats          = 5,
    PushWeightsBegin  = 6,
    PushWeightsTensor = 7,
    PushWeightsCommit = 8,
    Shutdown          = 9,
};

std::string to_lower_runner(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const char* step_kind_label(FusedStepKind k) noexcept {
    switch (k) {
        case FusedStepKind::SingleOp:            return "SingleOp";
        case FusedStepKind::FusedQKV:            return "FusedQKV";
        case FusedStepKind::FusedParallelLinear: return "FusedParallelLinear";
        case FusedStepKind::FusedGateUpSwiGLU:   return "FusedGateUpSwiGLU";
        case FusedStepKind::FusedGateUpGeGLU:    return "FusedGateUpGeGLU";
        case FusedStepKind::FusedRopeCache:      return "FusedRopeCache";
        case FusedStepKind::FusedResidualNorm:   return "FusedResidualNorm";
        case FusedStepKind::FusedLinearResidual: return "FusedLinearResidual";
        case FusedStepKind::FusedElemChain:      return "FusedElemChain";
        case FusedStepKind::FusedMoeRouterTopK:  return "FusedMoeRouterTopK";
        case FusedStepKind::FusedNormAdaLN:      return "FusedNormAdaLN";
        case FusedStepKind::FusedGateResidual:   return "FusedGateResidual";
    }
    return "SingleOp";
}

std::string normalize_runner_backend_id(const std::string& raw) {
    std::string s = to_lower_runner(raw);
    const size_t paren = s.find('(');
    if (paren != std::string::npos) s = s.substr(0, paren);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.rfind("mlx", 0) == 0) return "mlx";
    if (s.rfind("cuda", 0) == 0) return "cuda";
    if (s.rfind("rocm", 0) == 0 || s.rfind("hip", 0) == 0) return "rocm";
    if (s.rfind("tpu", 0) == 0 || s.rfind("pjrt", 0) == 0) return "tpu";
    if (s.rfind("wgpu", 0) == 0 || s.rfind("webgpu", 0) == 0) return "wgpu";
    if (s.rfind("cpu", 0) == 0) return "cpu";
    return s;
}

std::unique_ptr<Backend> instantiate_backend_by_id(const std::string& backend_id) {
    const std::string bid = normalize_runner_backend_id(backend_id);
    if (bid == "cpu") {
        return create_cpu_backend();
    }
#ifdef LLMOO_HAS_BACKEND_PLUGINS
    if (!bid.empty()) {
        if (auto b = create_backend(bid)) return b;
    }
#endif
    auto def_b = create_backend();
    if (def_b && (bid.empty() || normalize_runner_backend_id(def_b->name() ? def_b->name() : "") == bid)) {
        return def_b;
    }
    return def_b ? std::move(def_b) : create_cpu_backend();
}

template <typename B>
void backend_set_profiling_compat(B& backend, bool enabled) {
    if constexpr (requires { backend.set_profiling_enabled(enabled); }) {
        backend.set_profiling_enabled(enabled);
    } else {
        (void)backend;
        (void)enabled;
    }
}

template <typename B>
void backend_set_schedule_compat(B& backend, const std::string& json_str) {
    if constexpr (requires { backend.set_runtime_schedule_json(json_str); }) {
        backend.set_runtime_schedule_json(json_str);
    } else {
        (void)backend;
        (void)json_str;
    }
}

template <typename B>
std::vector<RunnerStepTelemetry> backend_take_telemetry_compat(B&                 backend,
                                                               const std::string& phase,
                                                               const std::string& slave_id) {
    std::vector<RunnerStepTelemetry> out;
    if constexpr (requires { backend.take_step_telemetry(); }) {
        auto raw = backend.take_step_telemetry();
        out.reserve(raw.size());
        for (const auto& e : raw) {
            RunnerStepTelemetry r;
            r.step_idx       = e.step_idx;
            r.op_begin       = e.op_begin;
            r.op_end         = e.op_end;
            r.phase          = phase;
            r.slave_id       = slave_id;
            r.step_kind      = e.step_kind;
            r.weight_name    = e.weight_name;
            r.planned_dtype  = e.planned_dtype;
            r.executed_dtype = e.executed_dtype;
            r.used_fast_path = e.used_fast_path;
            r.latency_us     = e.latency_us;
            r.bytes_read     = e.bytes_read;
            out.push_back(std::move(r));
        }
    } else {
        (void)backend;
        (void)phase;
        (void)slave_id;
    }
    return out;
}

template <typename B>
bool backend_try_execute_subgraph_compat(
    B&                                                        backend,
    const CompiledIR&                                         stage_compiled,
    int                                                       op_begin,
    int                                                       op_end,
    const std::vector<int32_t>&                               tokens,
    int                                                       n_past,
    const std::unordered_map<std::string, std::vector<float>>& in_slots,
    std::unordered_map<std::string, std::vector<float>>&       out_slots) {
    if constexpr (requires {
                      backend.execute_subgraph(stage_compiled, op_begin, op_end, tokens, n_past, in_slots, out_slots);
                  }) {
        return backend.execute_subgraph(stage_compiled, op_begin, op_end, tokens, n_past, in_slots, out_slots);
    } else {
        (void)backend;
        (void)stage_compiled;
        (void)op_begin;
        (void)op_end;
        (void)tokens;
        (void)n_past;
        (void)in_slots;
        (void)out_slots;
        return false;
    }
}

// Filter ParsedModel to ONLY allowed_weights (+ optional 4-byte stage zero helper tensor)
io::ParsedModel filter_parsed_model(const io::ParsedModel&          src,
                                    const std::vector<std::string>& allowed_weights,
                                    bool                            add_stage_zero_tensor) {
    io::ParsedModel dst;
    dst.format = src.format;
    dst.cfg    = src.cfg;
    dst.vocab  = src.vocab;

    std::unordered_set<std::string> allow(allowed_weights.begin(), allowed_weights.end());
    for (const auto& rt : src.tensors) {
        if (allow.count(rt.name)) {
            dst.tensors.push_back(rt);
            if (auto it = src.weight_shapes.find(rt.name); it != src.weight_shapes.end()) {
                dst.weight_shapes[rt.name] = it->second;
            } else {
                dst.weight_shapes[rt.name] = TensorShape{rt.dims, rt.dtype, rt.bytes.size()};
            }
        }
    }
    if (add_stage_zero_tensor && !dst.weight_shapes.count(kStageZeroTensorName)) {
        io::RawTensorData zt;
        zt.name  = kStageZeroTensorName;
        zt.dims  = {1, 1};
        zt.dtype = DType::F32;
        zt.bytes.assign(4, 0u);
        dst.weight_shapes[kStageZeroTensorName] = TensorShape{{1, 1}, DType::F32, 4u};
        dst.tensors.push_back(std::move(zt));
    }
    return dst;
}

// Stream ONLY needed weights from disk into a filtered ParsedModel (avoids loading full 6.5GB file into RAM!)
bool stream_filtered_model_file(const std::string&                     model_path,
                                int                                    max_ctx,
                                const std::unordered_set<std::string>* filter_set,
                                bool                                   add_stage_zero_tensor,
                                io::ParsedModel&                       out_parsed,
                                std::string*                           out_err) {
    out_parsed = io::ParsedModel{};
    TensorShapeMap all_shapes;
    std::string err;
    const bool ok = io::load_model_file_streaming(
        model_path,
        max_ctx,
        out_parsed.cfg,
        out_parsed.vocab,
        all_shapes,
        [&](io::RawTensorData&& rt) -> bool {
            if (!filter_set || filter_set->count(rt.name)) {
                const size_t sb = rt.bytes.size() + rt.mlx_affine.scales.size() + rt.mlx_affine.biases.size() +
                                  (rt.fp8_quant.enabled ? (rt.fp8_quant.scale_f16.size() * sizeof(uint16_t)) : 0u);
                out_parsed.weight_shapes[rt.name] = TensorShape{rt.dims, rt.dtype, sb};
                out_parsed.tensors.push_back(std::move(rt));
            }
            return true;
        },
        &err);
    if (!ok) {
        if (out_err) *out_err = "Failed to stream model '" + model_path + "': " + err;
        return false;
    }
    if (add_stage_zero_tensor && !out_parsed.weight_shapes.count(kStageZeroTensorName)) {
        io::RawTensorData zt;
        zt.name  = kStageZeroTensorName;
        zt.dims  = {1, 1};
        zt.dtype = DType::F32;
        zt.bytes.assign(4, 0u);
        out_parsed.weight_shapes[kStageZeroTensorName] = TensorShape{{1, 1}, DType::F32, 4u};
        out_parsed.tensors.push_back(std::move(zt));
    }
    return true;
}

// ============================================================================
// Cache-Line-Aligned Lock-Free MPMC Activation Ring Buffer
// ============================================================================
struct alignas(64) ActivationPacket {
    enum class Cmd : uint8_t {
        RunStage       = 0,
        ResetCaches    = 1,
        TruncateCaches = 2,
        Shutdown       = 3,
    };

    Cmd                                                 cmd        = Cmd::RunStage;
    int                                                 request_id = 0;
    int                                                 stage_idx  = 0;
    int                                                 n_past     = 0;
    bool                                                is_prefill = false;
    std::vector<int32_t>                                tokens;
    std::unordered_map<std::string, std::vector<float>> slots;
    std::vector<RunnerStepTelemetry>                    telemetry;
    bool                                                ok = true;
    std::string                                         err;
};

template <size_t CapacityPow2 = 32>
class alignas(64) LockFreeActivationRing {
    static_assert((CapacityPow2 & (CapacityPow2 - 1)) == 0, "CapacityPow2 must be power of two");

    struct alignas(64) Cell {
        std::atomic<size_t> seq{0};
        ActivationPacket    data;
    };

public:
    LockFreeActivationRing() {
        for (size_t i = 0; i < CapacityPow2; ++i) {
            cells_[i].seq.store(i, std::memory_order_relaxed);
        }
    }

    bool try_push(ActivationPacket&& item) {
        Cell* cell = nullptr;
        size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell            = &cells_[pos & (CapacityPow2 - 1)];
            const size_t sq = cell->seq.load(std::memory_order_acquire);
            const intptr_t diff = static_cast<intptr_t>(sq) - static_cast<intptr_t>(pos);
            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false; // full
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
        cell->data = std::move(item);
        cell->seq.store(pos + 1, std::memory_order_release);
        bell_.fetch_add(1, std::memory_order_release);
        bell_.notify_one();
        return true;
    }

    void push_blocking(ActivationPacket&& item) {
        while (!try_push(std::move(item))) {
#if defined(__aarch64__) || defined(__arm64__)
            __builtin_arm_yield();
#else
            std::this_thread::yield();
#endif
        }
    }

    bool try_pop(ActivationPacket& out) {
        Cell* cell = nullptr;
        size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell            = &cells_[pos & (CapacityPow2 - 1)];
            const size_t sq = cell->seq.load(std::memory_order_acquire);
            const intptr_t diff = static_cast<intptr_t>(sq) - static_cast<intptr_t>(pos + 1);
            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false; // empty
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
        out = std::move(cell->data);
        cell->seq.store(pos + CapacityPow2, std::memory_order_release);
        return true;
    }

    void pop_blocking(ActivationPacket& out) {
        // Low-latency user-space micro-spin before parking cleanly on C++20 atomic::wait (0% idle CPU)
        for (int spin = 0; spin < 256; ++spin) {
            if (try_pop(out)) return;
#if defined(__aarch64__) || defined(__arm64__)
            __builtin_arm_yield();
#endif
        }
        for (;;) {
            const uint32_t seen = bell_.load(std::memory_order_acquire);
            if (try_pop(out)) return;
            bell_.wait(seen, std::memory_order_relaxed);
        }
    }

private:
    alignas(64) std::array<Cell, CapacityPow2> cells_;
    alignas(64) std::atomic<size_t>            enqueue_pos_{0};
    alignas(64) std::atomic<size_t>            dequeue_pos_{0};
    alignas(64) std::atomic<uint32_t>          bell_{0};
};

// ============================================================================
// Sliced Subgraph Execution Engine for a Single Slave Backend
// ============================================================================
class SlaveWorkerEngine {
public:
    struct StageLoweredPlan {
        SlaveSpec                spec;
        std::vector<int>         in_slot_dims;
        std::vector<int>         out_slot_dims;
        int                      total_in_dim  = 0;
        int                      total_out_dim = 0;

        // Compacted core stage CompiledIR [0 .. K) for native Backend::execute_subgraph
        CompiledIR               core_prefill;
        CompiledIR               core_decode;

        // Universal zero-modification fallback plans:
        // - op_begin == 0: reads "tokens" and packs boundary_out_slots into "logits"
        CompiledIR               stage0_token_ir;
        // - op_begin > 0, n_past == 0: reads "inputs" [L, total_in_dim], slices boundary_in_slots, packs "logits"
        CompiledIR               mid_batch_ir;
        // - op_begin > 0, n_past > 0: injects [1, total_in_dim] via __llmoo_stage_zero__ + ADD_SCALAR + CONCAT
        CompiledIR               mid_inject_ir;
        int                      inject_scalar_op_offset = -1;
    };

    bool init(const AotArtifact&       slave_art,
              const std::vector<SlaveSpec>& my_stages,
              const io::ParsedModel&   filtered_model,
              std::unique_ptr<Backend> custom_backend,
              std::string*             out_err) {
        slave_id_ = slave_art.self_slave.slave_id.empty() ? "slave" : slave_art.self_slave.slave_id;
        backend_  = custom_backend ? std::move(custom_backend)
                                   : instantiate_backend_by_id(slave_art.self_slave.backend_id);
        if (!backend_) {
            if (out_err) *out_err = "Failed to create backend for slave '" + slave_id_ + "'";
            return false;
        }

        ModelConfig loaded_cfg;
        VocabData   loaded_vocab;
        if (!backend_->load_parsed_model(filtered_model, loaded_cfg, loaded_vocab, loaded_shapes_)) {
            if (out_err) *out_err = "Slave '" + slave_id_ + "' backend '" + backend_->name() + "' failed to load filtered weights";
            return false;
        }

        loaded_weight_count_ = 0;
        loaded_weight_bytes_ = 0;
        for (const auto& [wn, sh] : loaded_shapes_) {
            if (wn == kStageZeroTensorName) continue;
            loaded_weight_count_ += 1;
            loaded_weight_bytes_ += sh.byte_size();
        }

        // Collect all cache layer indices used across ALL stages owned by this slave and compact to 0..K_c-1
        const auto& full_dec = slave_art.decode_plan.compiled;
        const auto& full_pre = slave_art.prefill_plan.compiled;

        std::unordered_map<std::string, std::vector<int>> cache_used_layers;
        for (const auto& stg : my_stages) {
            for (int oi = stg.op_begin; oi < stg.op_end && oi < static_cast<int>(full_dec.ir.ops.size()); ++oi) {
                const auto& nd = full_dec.ir.ops[static_cast<size_t>(oi)];
                if (nd.op == OpType::CACHE_APPEND || nd.op == OpType::CACHE_RING || nd.op == OpType::CACHE_SET) {
                    cache_used_layers[nd.weight].push_back(std::max(0, nd.layer_idx));
                } else if (nd.op == OpType::PLE_LAYER || nd.op == OpType::GATED_DELTANET ||
                           nd.op == OpType::QSA_ATTENTION || nd.op == OpType::CASCADE_GQA_ATTENTION) {
                    for (const auto& cr : nd.cache_refs) {
                        cache_used_layers[cr].push_back(std::max(0, nd.layer_idx));
                    }
                }
            }
        }

        compacted_caches_.clear();
        compacted_cache_idx_.clear();
        std::unordered_map<std::string, std::unordered_map<int, int>> layer_remap;
        allocated_kv_bytes_ = 0;

        for (const auto& rc : full_dec.caches) {
            auto uit = cache_used_layers.find(rc.name);
            if (uit == cache_used_layers.end() || uit->second.empty()) continue;
            auto layers = uit->second;
            std::sort(layers.begin(), layers.end());
            layers.erase(std::unique(layers.begin(), layers.end()), layers.end());

            for (size_t li = 0; li < layers.size(); ++li) {
                layer_remap[rc.name][layers[li]] = static_cast<int>(li);
            }

            ResolvedCacheSpec sub_rc = rc;
            sub_rc.n_layers    = rc.per_layer ? static_cast<int>(layers.size()) : 1;
            sub_rc.total_elems = static_cast<size_t>(sub_rc.n_layers) *
                                 static_cast<size_t>(sub_rc.feature_dim) *
                                 static_cast<size_t>(sub_rc.length);
            sub_rc.total_bytes = dtype_nbytes(sub_rc.dtype, sub_rc.total_elems);
            allocated_kv_bytes_ += sub_rc.total_bytes;

            compacted_cache_idx_[sub_rc.name] = compacted_caches_.size();
            compacted_caches_.push_back(std::move(sub_rc));
        }

        // Build lowered plans for every stage assigned to this slave
        stages_.clear();
        for (const auto& stg : my_stages) {
            if (stg.op_begin >= stg.op_end) continue;
            StageLoweredPlan lp;
            lp.spec = stg;

            auto dim_of_slot = [&](const std::string& s) -> int {
                auto it = full_dec.slot_feature_dims.find(s);
                if (it != full_dec.slot_feature_dims.end() && it->second > 0) return it->second;
                return loaded_cfg.get_int("n_embd", 64);
            };

            for (const auto& s : stg.boundary_in_slots) {
                const int d = dim_of_slot(s);
                lp.in_slot_dims.push_back(d);
                lp.total_in_dim += d;
            }
            for (const auto& s : stg.boundary_out_slots) {
                const int d = dim_of_slot(s);
                lp.out_slot_dims.push_back(d);
                lp.total_out_dim += d;
            }

            lp.core_decode  = slice_core_plan(full_dec, stg, layer_remap);
            lp.core_prefill = slice_core_plan(full_pre, stg, layer_remap);

            if (stg.op_begin == 0) {
                lp.stage0_token_ir = build_stage0_fallback_ir(lp.core_decode, lp);
            } else {
                lp.mid_batch_ir  = build_mid_batch_fallback_ir(lp.core_prefill, lp);
                lp.mid_inject_ir = build_mid_inject_fallback_ir(lp.core_decode, lp, lp.inject_scalar_op_offset);
            }
            stages_.push_back(std::move(lp));
        }

        // Initialize persistent compacted KV caches once on backend!
        CompiledIR cache_init_ir;
        cache_init_ir.caches            = compacted_caches_;
        cache_init_ir.cache_index       = compacted_cache_idx_;
        cache_init_ir.total_cache_bytes = allocated_kv_bytes_;
        if (!backend_->init_caches(cache_init_ir)) {
            if (out_err) *out_err = "Slave '" + slave_id_ + "' failed to initialize compacted KV caches";
            return false;
        }
        return true;
    }

    void reset_caches() {
        if (backend_) backend_->reset_caches();
    }

    void truncate_caches(int n_past) {
        if (backend_) backend_->truncate_caches(n_past);
    }

    void set_profiling_enabled(bool en) {
        profiling_ = en;
        if (backend_) backend_set_profiling_compat(*backend_, en);
    }

    SlaveRuntimeStats runtime_stats(int first_op_begin, int last_op_end) const {
        SlaveRuntimeStats st;
        st.slave_id            = slave_id_;
        st.backend_name        = backend_ ? backend_->name() : "NONE";
        st.loaded_weight_count = loaded_weight_count_;
        st.loaded_weight_bytes = loaded_weight_bytes_;
        st.allocated_kv_bytes  = allocated_kv_bytes_;
        st.op_begin            = first_op_begin;
        st.op_end              = last_op_end;
        return st;
    }

    bool execute_stage_by_bounds(int                                                       op_begin,
                                 int                                                       op_end,
                                 const std::vector<int32_t>&                               tokens,
                                 int                                                       n_past,
                                 bool                                                      is_prefill,
                                 const std::unordered_map<std::string, std::vector<float>>& in_slots,
                                 std::unordered_map<std::string, std::vector<float>>&       out_slots,
                                 std::vector<RunnerStepTelemetry>*                         out_telemetry,
                                 std::string*                                              out_err) {
        if (op_begin >= op_end) return true;
        StageLoweredPlan* lp = nullptr;
        for (auto& cand : stages_) {
            if (cand.spec.op_begin == op_begin && cand.spec.op_end == op_end) {
                lp = &cand;
                break;
            }
        }
        if (!lp) {
            if (out_err) {
                *out_err = "Slave '" + slave_id_ + "' has no lowered stage for [" +
                           std::to_string(op_begin) + ", " + std::to_string(op_end) + ")";
            }
            return false;
        }

        int n_rows = static_cast<int>(tokens.size());
        if (n_rows <= 0 && !lp->spec.boundary_in_slots.empty()) {
            const auto& s0 = lp->spec.boundary_in_slots.front();
            auto it        = in_slots.find(s0);
            if (it == in_slots.end() || lp->in_slot_dims[0] <= 0) {
                if (out_err) *out_err = "Missing boundary input slot '" + s0 + "' entering slave '" + slave_id_ + "'";
                return false;
            }
            n_rows = static_cast<int>(it->second.size()) / lp->in_slot_dims[0];
        }
        if (n_rows <= 0) {
            if (out_err) *out_err = "Stage [" + std::to_string(op_begin) + ", " + std::to_string(op_end) + ") received 0 tokens";
            return false;
        }

        const auto t_start = std::chrono::steady_clock::now();
        const CompiledIR& core_ir = is_prefill ? lp->core_prefill : lp->core_decode;
        const int K = static_cast<int>(core_ir.ir.ops.size());

        out_slots.clear();
        bool ok = backend_try_execute_subgraph_compat(
            *backend_, core_ir, 0, K, tokens, n_past, in_slots, out_slots);
        if (ok) {
            for (const auto& req_out : lp->spec.boundary_out_slots) {
                auto oit = out_slots.find(req_out);
                if (oit == out_slots.end() || oit->second.empty()) {
                    ok = false;
                    break;
                }
            }
        }

        if (!ok) {
            out_slots.clear();
            ok = execute_stage_fallback(*lp, tokens, n_rows, n_past, in_slots, out_slots, out_err);
        }

        // Terminal LM-head stage during prefill only needs the final token's logits row
        // (avoids serializing N x V logits — e.g. 340 MB at pp512 — over TCP only to discard rows 0..N-2).
        if (ok && n_rows > 1 && lp->spec.boundary_out_slots.size() == 1 &&
            lp->spec.boundary_out_slots[0] == "logits") {
            auto lit = out_slots.find("logits");
            if (lit != out_slots.end()) {
                auto& lg = lit->second;
                const size_t nr = static_cast<size_t>(n_rows);
                if (lg.size() >= nr && (lg.size() % nr) == 0) {
                    const size_t cols = lg.size() / nr;
                    if (cols > 0 && lg.size() > cols) {
                        const size_t last_off = (nr - 1) * cols;
                        std::memmove(lg.data(), lg.data() + last_off, cols * sizeof(float));
                        lg.resize(cols);
                    }
                }
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double elapsed_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();

        if (ok && profiling_ && out_telemetry) {
            auto b_tel = backend_take_telemetry_compat(*backend_, is_prefill ? "prefill" : "decode", slave_id_);
            if (!b_tel.empty()) {
                for (auto& e : b_tel) {
                    e.op_begin += op_begin;
                    e.op_end   += op_begin;
                    out_telemetry->push_back(std::move(e));
                }
            } else {
                const int n_steps = std::max(1, static_cast<int>(core_ir.exec_plan.size()));
                for (int si = 0; si < static_cast<int>(core_ir.exec_plan.size()); ++si) {
                    const auto& st = core_ir.exec_plan[static_cast<size_t>(si)];
                    const auto& op0 = core_ir.ir.ops[static_cast<size_t>(st.op_begin)];
                    RunnerStepTelemetry rt;
                    rt.step_idx      = si;
                    rt.op_begin      = op_begin + st.op_begin;
                    rt.op_end        = op_begin + st.op_end;
                    rt.phase         = is_prefill ? "prefill" : "decode";
                    rt.slave_id      = slave_id_;
                    rt.step_kind     = step_kind_label(st.kind);
                    rt.weight_name   = op0.weight;
                    rt.planned_dtype = st.weight_dtype;
                    if (auto wit = loaded_shapes_.find(op0.weight); wit != loaded_shapes_.end()) {
                        rt.executed_dtype = wit->second.dtype;
                        rt.bytes_read     = wit->second.byte_size();
                    } else {
                        rt.executed_dtype = st.weight_dtype;
                    }
                    rt.used_fast_path = true;
                    rt.latency_us     = elapsed_us / n_steps;
                    out_telemetry->push_back(std::move(rt));
                }
            }
        }
        return ok;
    }

private:
    CompiledIR slice_core_plan(const CompiledIR&                                                    full,
                               const SlaveSpec&                                                     stg,
                               const std::unordered_map<std::string, std::unordered_map<int, int>>& layer_remap) const {
        CompiledIR sub;
        sub.ir.arch_name                 = full.ir.arch_name;
        sub.ir.llm_end_flags             = full.ir.llm_end_flags;
        sub.caches                       = compacted_caches_;
        sub.cache_index                  = compacted_cache_idx_;
        sub.total_cache_bytes            = allocated_kv_bytes_;
        sub.slot_feature_dims            = full.slot_feature_dims;
        sub.slot_to_phys_buf             = full.slot_to_phys_buf;
        sub.phys_buf_dims                = full.phys_buf_dims;
        sub.total_phys_buf_elems_per_tok = full.total_phys_buf_elems_per_tok;
        sub.target_caps                  = backend_->capabilities();
        sub.moe_schedules                = full.moe_schedules;
        sub.serving_schedule             = full.serving_schedule;
        sub.compute_schedule             = full.compute_schedule;
        sub.eos_ids                      = full.eos_ids;
        sub.prefill_last_token_slice_op  = -1;

        for (int oi = stg.op_begin; oi < stg.op_end; ++oi) {
            OpNode nd = full.ir.ops[static_cast<size_t>(oi)];
            if (nd.op == OpType::CACHE_APPEND || nd.op == OpType::CACHE_RING || nd.op == OpType::CACHE_SET) {
                auto cit = layer_remap.find(nd.weight);
                if (cit != layer_remap.end()) {
                    auto lit = cit->second.find(std::max(0, nd.layer_idx));
                    if (lit != cit->second.end()) nd.layer_idx = lit->second;
                }
            } else if (nd.op == OpType::PLE_LAYER || nd.op == OpType::GATED_DELTANET ||
                       nd.op == OpType::QSA_ATTENTION || nd.op == OpType::CASCADE_GQA_ATTENTION) {
                if (!nd.cache_refs.empty()) {
                    auto cit = layer_remap.find(nd.cache_refs.front());
                    if (cit != layer_remap.end()) {
                        auto lit = cit->second.find(std::max(0, nd.layer_idx));
                        if (lit != cit->second.end()) nd.layer_idx = lit->second;
                    }
                }
            }
            sub.ir.ops.push_back(std::move(nd));
            sub.op_shapes.push_back(full.op_shapes[static_cast<size_t>(oi)]);
        }

        for (const auto& st : full.exec_plan) {
            if (st.op_begin >= stg.op_begin && st.op_end <= stg.op_end) {
                FusedExecStep s2 = st;
                s2.op_begin -= stg.op_begin;
                s2.op_end   -= stg.op_begin;
                if (s2.gate_op_idx >= 0) s2.gate_op_idx -= stg.op_begin;
                if (s2.up_op_idx >= 0)   s2.up_op_idx   -= stg.op_begin;
                sub.exec_plan.push_back(s2);
            } else if (!(st.op_end <= stg.op_begin || st.op_begin >= stg.op_end)) {
                const int b = std::max(st.op_begin, stg.op_begin);
                const int e = std::min(st.op_end, stg.op_end);
                for (int k = b; k < e; ++k) {
                    sub.exec_plan.push_back(FusedExecStep{
                        FusedStepKind::SingleOp, k - stg.op_begin, k - stg.op_begin + 1, st.weight_dtype, -1, -1
                    });
                }
            }
        }
        return sub;
    }

    static void append_raw_op(CompiledIR& ir, OpNode node, int in0_d, int in1_d, int in2_d, int out_d) {
        const int idx = static_cast<int>(ir.ir.ops.size());
        OpShapeInfo sh;
        sh.in0_dim = in0_d;
        sh.in1_dim = in1_d;
        sh.in2_dim = in2_d;
        sh.out_dim = out_d;
        if (!node.out.empty() && out_d > 0) {
            ir.slot_feature_dims[node.out] = out_d;
        }
        ir.ir.ops.push_back(std::move(node));
        ir.op_shapes.push_back(std::move(sh));
        ir.exec_plan.push_back(FusedExecStep{FusedStepKind::SingleOp, idx, idx + 1, DType::F32, -1, -1});
    }

    static void append_output_packer_to_logits(CompiledIR& ir, const StageLoweredPlan& lp) {
        const auto& outs = lp.spec.boundary_out_slots;
        if (outs.empty()) return;
        if (outs.size() == 1 && outs[0] == "logits") {
            ir.ir.output_feature_dim = lp.total_out_dim;
            return;
        }
        if (outs.size() == 1) {
            OpNode sc{OpType::SCALE, -1, outs[0], "", "", "logits", "", "", "", {}, {}, {}};
            sc.attr.scale = 1.0f;
            append_raw_op(ir, std::move(sc), lp.out_slot_dims[0], 0, 0, lp.out_slot_dims[0]);
            ir.ir.output_feature_dim = lp.out_slot_dims[0];
            return;
        }
        // Pack >= 2 live boundary slots via 2/3-way CONCAT chain into "logits"
        std::string cur_slot = outs[0];
        int         cur_dim  = lp.out_slot_dims[0];
        size_t      idx      = 1;
        int         tmp_id   = 0;
        while (idx < outs.size()) {
            const bool has_third = (idx + 1 < outs.size());
            const bool is_last   = (idx + (has_third ? 2u : 1u) >= outs.size());
            const std::string dst = is_last ? "logits" : ("__llmoo_pack_" + std::to_string(tmp_id++));
            const std::string s1  = outs[idx];
            const int         d1  = lp.out_slot_dims[idx];
            const std::string s2  = has_third ? outs[idx + 1] : "";
            const int         d2  = has_third ? lp.out_slot_dims[idx + 1] : 0;
            const int         od  = cur_dim + d1 + d2;

            OpNode cc{OpType::CONCAT, -1, cur_slot, s1, s2, dst, "", "", "", {}, {}, {}};
            cc.attr.axis = -1;
            append_raw_op(ir, std::move(cc), cur_dim, d1, d2, od);
            cur_slot = dst;
            cur_dim  = od;
            idx += has_third ? 2u : 1u;
        }
        ir.ir.output_feature_dim = lp.total_out_dim;
    }

    static CompiledIR build_stage0_fallback_ir(const CompiledIR& core, const StageLoweredPlan& lp) {
        CompiledIR ir = core;
        append_output_packer_to_logits(ir, lp);
        return ir;
    }

    static CompiledIR build_mid_batch_fallback_ir(const CompiledIR& core, const StageLoweredPlan& lp) {
        CompiledIR ir;
        ir.ir.arch_name           = core.ir.arch_name;
        ir.ir.input_feature_dim   = lp.total_in_dim;
        ir.caches                 = core.caches;
        ir.cache_index            = core.cache_index;
        ir.total_cache_bytes      = core.total_cache_bytes;
        ir.slot_feature_dims      = core.slot_feature_dims;
        ir.slot_feature_dims["inputs"] = lp.total_in_dim;
        ir.target_caps            = core.target_caps;
        ir.moe_schedules          = core.moe_schedules;
        ir.serving_schedule       = core.serving_schedule;
        ir.compute_schedule       = core.compute_schedule;
        ir.eos_ids                = core.eos_ids;

        int off = 0;
        for (size_t i = 0; i < lp.spec.boundary_in_slots.size(); ++i) {
            const int len = lp.in_slot_dims[i];
            OpNode sl{OpType::SLICE, -1, "inputs", "", "", lp.spec.boundary_in_slots[i], "", "", "", {}, {}, {}};
            sl.attr.slice_offset = off;
            sl.attr.slice_len    = len;
            append_raw_op(ir, std::move(sl), lp.total_in_dim, 0, 0, len);
            off += len;
        }

        const int base_off = static_cast<int>(ir.ir.ops.size());
        for (size_t i = 0; i < core.ir.ops.size(); ++i) {
            ir.ir.ops.push_back(core.ir.ops[i]);
            ir.op_shapes.push_back(core.op_shapes[i]);
        }
        for (const auto& st : core.exec_plan) {
            FusedExecStep s2 = st;
            s2.op_begin += base_off;
            s2.op_end   += base_off;
            if (s2.gate_op_idx >= 0) s2.gate_op_idx += base_off;
            if (s2.up_op_idx >= 0)   s2.up_op_idx   += base_off;
            ir.exec_plan.push_back(s2);
        }

        append_output_packer_to_logits(ir, lp);
        return ir;
    }

    static CompiledIR build_mid_inject_fallback_ir(const CompiledIR&       core,
                                                   const StageLoweredPlan& lp,
                                                   int&                    out_scalar_op_offset) {
        CompiledIR ir;
        ir.ir.arch_name      = core.ir.arch_name;
        ir.caches            = core.caches;
        ir.cache_index       = core.cache_index;
        ir.total_cache_bytes = core.total_cache_bytes;
        ir.slot_feature_dims = core.slot_feature_dims;
        ir.target_caps       = core.target_caps;
        ir.moe_schedules     = core.moe_schedules;
        ir.serving_schedule  = core.serving_schedule;
        ir.compute_schedule  = core.compute_schedule;
        ir.eos_ids           = core.eos_ids;

        // 1. EMBEDDING("__llmoo_stage_zero__") on tokens={0} -> "__llmoo_z0" [1, 1] = 0.0f
        OpNode emb{OpType::EMBEDDING, -1, "tokens", "", "", "__llmoo_z0", kStageZeroTensorName, "", "", {}, {}, {}};
        append_raw_op(ir, std::move(emb), 1, 0, 0, 1);

        // 2. D_in ADD_SCALAR ops creating [1, 1] exact IEEE-754 float constants
        out_scalar_op_offset = static_cast<int>(ir.ir.ops.size());
        std::vector<std::pair<std::string, int>> level_slots;
        level_slots.reserve(static_cast<size_t>(std::max(1, lp.total_in_dim)));
        for (int d = 0; d < lp.total_in_dim; ++d) {
            const std::string cname = "__llmoo_c_" + std::to_string(d);
            OpNode as{OpType::ADD_SCALAR, -1, "__llmoo_z0", "", "", cname, "", "", "", {}, {}, {}};
            as.attr.scalar = 0.0f;
            append_raw_op(ir, std::move(as), 1, 0, 0, 1);
            level_slots.emplace_back(cname, 1);
        }

        // 3. Balanced 3-way CONCAT tree -> "__llmoo_packed_in" [1, total_in_dim]
        int tree_id = 0;
        while (level_slots.size() > 1) {
            std::vector<std::pair<std::string, int>> next_level;
            next_level.reserve((level_slots.size() + 2) / 3);
            size_t i = 0;
            while (i < level_slots.size()) {
                const size_t rem = level_slots.size() - i;
                if (rem == 1) {
                    next_level.push_back(level_slots[i]);
                    ++i;
                    continue;
                }
                const bool use3 = (rem >= 3);
                const bool is_root = (next_level.empty() && (i + (use3 ? 3u : 2u) == level_slots.size()));
                const std::string dst = is_root ? "__llmoo_packed_in" : ("__llmoo_t_" + std::to_string(tree_id++));
                const int d0 = level_slots[i].second;
                const int d1 = level_slots[i + 1].second;
                const int d2 = use3 ? level_slots[i + 2].second : 0;
                const int od = d0 + d1 + d2;
                OpNode cc{OpType::CONCAT, -1,
                          level_slots[i].first,
                          level_slots[i + 1].first,
                          use3 ? level_slots[i + 2].first : "",
                          dst, "", "", "", {}, {}, {}};
                cc.attr.axis = -1;
                append_raw_op(ir, std::move(cc), d0, d1, d2, od);
                next_level.emplace_back(dst, od);
                i += use3 ? 3u : 2u;
            }
            level_slots = std::move(next_level);
        }
        const std::string packed_name = level_slots.empty() ? "__llmoo_z0" : level_slots[0].first;

        // 4. Unpack into boundary_in_slots
        int off = 0;
        for (size_t i = 0; i < lp.spec.boundary_in_slots.size(); ++i) {
            const int len = lp.in_slot_dims[i];
            OpNode sl{OpType::SLICE, -1, packed_name, "", "", lp.spec.boundary_in_slots[i], "", "", "", {}, {}, {}};
            sl.attr.slice_offset = off;
            sl.attr.slice_len    = len;
            append_raw_op(ir, std::move(sl), lp.total_in_dim, 0, 0, len);
            off += len;
        }

        // 5. Append core stage ops
        const int base_off = static_cast<int>(ir.ir.ops.size());
        for (size_t i = 0; i < core.ir.ops.size(); ++i) {
            ir.ir.ops.push_back(core.ir.ops[i]);
            ir.op_shapes.push_back(core.op_shapes[i]);
        }
        for (const auto& st : core.exec_plan) {
            FusedExecStep s2 = st;
            s2.op_begin += base_off;
            s2.op_end   += base_off;
            if (s2.gate_op_idx >= 0) s2.gate_op_idx += base_off;
            if (s2.up_op_idx >= 0)   s2.up_op_idx   += base_off;
            ir.exec_plan.push_back(s2);
        }

        // 6. Pack outputs into "logits"
        append_output_packer_to_logits(ir, lp);
        return ir;
    }

    static void unpack_rows_to_out_slots(const StageLoweredPlan&                             lp,
                                         const std::vector<float>&                           packed_out,
                                         int                                                 n_rows,
                                         std::unordered_map<std::string, std::vector<float>>& out_slots) {
        out_slots.clear();
        if (lp.spec.boundary_out_slots.size() == 1) {
            out_slots[lp.spec.boundary_out_slots[0]] = packed_out;
            return;
        }
        for (size_t i = 0; i < lp.spec.boundary_out_slots.size(); ++i) {
            out_slots[lp.spec.boundary_out_slots[i]].resize(
                static_cast<size_t>(n_rows) * static_cast<size_t>(lp.out_slot_dims[i]));
        }
        for (int r = 0; r < n_rows; ++r) {
            const float* row_p = packed_out.data() + static_cast<size_t>(r) * static_cast<size_t>(lp.total_out_dim);
            int off = 0;
            for (size_t i = 0; i < lp.spec.boundary_out_slots.size(); ++i) {
                const int d = lp.out_slot_dims[i];
                auto& dst   = out_slots[lp.spec.boundary_out_slots[i]];
                std::copy_n(row_p + off, d, dst.data() + static_cast<size_t>(r) * static_cast<size_t>(d));
                off += d;
            }
        }
    }

    bool execute_stage_fallback(StageLoweredPlan&                                         lp,
                                const std::vector<int32_t>&                               tokens,
                                int                                                       n_rows,
                                int                                                       n_past,
                                const std::unordered_map<std::string, std::vector<float>>& in_slots,
                                std::unordered_map<std::string, std::vector<float>>&       out_slots,
                                std::string*                                              out_err) {
        if (lp.spec.op_begin == 0) {
            if (static_cast<int>(tokens.size()) != n_rows) {
                if (out_err) *out_err = "Stage 0 requires discrete tokens vector";
                return false;
            }
            if (n_rows == 1) {
                std::vector<float> row_out;
                if (!backend_->execute(lp.stage0_token_ir, tokens, n_past, row_out)) {
                    if (out_err) *out_err = "Stage 0 token execution failed on '" + slave_id_ + "'";
                    return false;
                }
                unpack_rows_to_out_slots(lp, row_out, 1, out_slots);
                return true;
            }
            std::vector<float> all_rows(static_cast<size_t>(n_rows) * static_cast<size_t>(lp.total_out_dim));
            std::vector<float> row_out;
            for (int t = 0; t < n_rows; ++t) {
                if (!backend_->execute(lp.stage0_token_ir, {tokens[static_cast<size_t>(t)]}, n_past + t, row_out) ||
                    static_cast<int>(row_out.size()) != lp.total_out_dim) {
                    if (out_err) *out_err = "Stage 0 prefill step failed on '" + slave_id_ + "'";
                    return false;
                }
                std::copy_n(row_out.data(), lp.total_out_dim,
                            all_rows.data() + static_cast<size_t>(t) * static_cast<size_t>(lp.total_out_dim));
            }
            unpack_rows_to_out_slots(lp, all_rows, n_rows, out_slots);
            return true;
        }

        // Pack boundary_in_slots into [n_rows, total_in_dim]
        std::vector<float> packed_in(static_cast<size_t>(n_rows) * static_cast<size_t>(lp.total_in_dim), 0.0f);
        for (int r = 0; r < n_rows; ++r) {
            float* dst_r = packed_in.data() + static_cast<size_t>(r) * static_cast<size_t>(lp.total_in_dim);
            int off = 0;
            for (size_t i = 0; i < lp.spec.boundary_in_slots.size(); ++i) {
                const auto& sname = lp.spec.boundary_in_slots[i];
                const int   d     = lp.in_slot_dims[i];
                auto it           = in_slots.find(sname);
                if (it == in_slots.end() ||
                    static_cast<int>(it->second.size()) < (r + 1) * d) {
                    if (out_err) *out_err = "Missing/undersized slot '" + sname + "' entering '" + slave_id_ + "'";
                    return false;
                }
                std::copy_n(it->second.data() + static_cast<size_t>(r) * static_cast<size_t>(d), d, dst_r + off);
                off += d;
            }
        }

        if (n_past == 0) {
            std::vector<float> packed_out;
            if (!backend_->forward_batch(lp.mid_batch_ir, packed_in, n_rows, packed_out) ||
                static_cast<int>(packed_out.size()) != n_rows * lp.total_out_dim) {
                if (out_err) *out_err = "Batched subgraph forward_batch failed on '" + slave_id_ + "'";
                return false;
            }
            unpack_rows_to_out_slots(lp, packed_out, n_rows, out_slots);
            return true;
        }

        // n_past > 0: inject exact IEEE-754 floats via pre-built mid_inject_ir at exact position n_past + t
        std::vector<float> all_rows(static_cast<size_t>(n_rows) * static_cast<size_t>(lp.total_out_dim));
        std::vector<float> row_out;
        const std::vector<int32_t> zero_tok = {0};
        for (int t = 0; t < n_rows; ++t) {
            const float* src_r = packed_in.data() + static_cast<size_t>(t) * static_cast<size_t>(lp.total_in_dim);
            for (int d = 0; d < lp.total_in_dim; ++d) {
                lp.mid_inject_ir.ir.ops[static_cast<size_t>(lp.inject_scalar_op_offset + d)].attr.scalar = src_r[d];
            }
            if (!backend_->execute(lp.mid_inject_ir, zero_tok, n_past + t, row_out) ||
                static_cast<int>(row_out.size()) != lp.total_out_dim) {
                if (out_err) *out_err = "Decode subgraph execute failed on '" + slave_id_ + "'";
                return false;
            }
            std::copy_n(row_out.data(), lp.total_out_dim,
                        all_rows.data() + static_cast<size_t>(t) * static_cast<size_t>(lp.total_out_dim));
        }
        unpack_rows_to_out_slots(lp, all_rows, n_rows, out_slots);
        return true;
    }

    std::string                             slave_id_;
    std::unique_ptr<Backend>                backend_;
    TensorShapeMap                          loaded_shapes_;
    size_t                                  loaded_weight_count_ = 0;
    size_t                                  loaded_weight_bytes_ = 0;
    size_t                                  allocated_kv_bytes_  = 0;
    std::vector<ResolvedCacheSpec>          compacted_caches_;
    std::unordered_map<std::string, size_t> compacted_cache_idx_;
    std::vector<StageLoweredPlan>           stages_;
    bool                                    profiling_ = false;
};

// ============================================================================
// Binary TCP Framing Helpers for MultiMachine
// ============================================================================
#ifndef _WIN32
bool tcp_write_all(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, p + off, len - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool tcp_read_all(int fd, void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::recv(fd, p + off, len - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

void put_u8(std::vector<uint8_t>& b, uint8_t v) {
    b.push_back(v);
}
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
}
void put_i32(std::vector<uint8_t>& b, int32_t v) {
    const size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t o = b.size();
    b.resize(o + 8);
    std::memcpy(b.data() + o, &v, 8);
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u32(b, static_cast<uint32_t>(s.size()));
    const size_t o = b.size();
    b.resize(o + s.size());
    if (!s.empty()) std::memcpy(b.data() + o, s.data(), s.size());
}
void put_bytes(std::vector<uint8_t>& b, const void* data, size_t nbytes) {
    put_u64(b, static_cast<uint64_t>(nbytes));
    if (nbytes > 0) {
        const size_t o = b.size();
        b.resize(o + nbytes);
        std::memcpy(b.data() + o, data, nbytes);
    }
}

bool get_u8(const uint8_t* p, size_t sz, size_t& off, uint8_t& out) {
    if (off + 1 > sz) return false;
    out = p[off++];
    return true;
}
bool get_u32(const uint8_t* p, size_t sz, size_t& off, uint32_t& out) {
    if (off + 4 > sz) return false;
    std::memcpy(&out, p + off, 4);
    off += 4;
    return true;
}
bool get_i32(const uint8_t* p, size_t sz, size_t& off, int32_t& out) {
    if (off + 4 > sz) return false;
    std::memcpy(&out, p + off, 4);
    off += 4;
    return true;
}
bool get_u64(const uint8_t* p, size_t sz, size_t& off, uint64_t& out) {
    if (off + 8 > sz) return false;
    std::memcpy(&out, p + off, 8);
    off += 8;
    return true;
}
bool get_str(const uint8_t* p, size_t sz, size_t& off, std::string& out) {
    uint32_t len = 0;
    if (!get_u32(p, sz, off, len) || off + len > sz) return false;
    out.assign(reinterpret_cast<const char*>(p + off), len);
    off += len;
    return true;
}
bool get_bytes(const uint8_t* p, size_t sz, size_t& off, std::vector<uint8_t>& out) {
    uint64_t len = 0;
    if (!get_u64(p, sz, off, len) || len > (sz - off)) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
        std::memcpy(out.data(), p + off, static_cast<size_t>(len));
        off += static_cast<size_t>(len);
    }
    return true;
}

void serialize_slave_stats(std::vector<uint8_t>& out, const SlaveRuntimeStats& st) {
    put_str(out, st.slave_id);
    put_str(out, st.backend_name);
    put_u64(out, st.loaded_weight_count);
    put_u64(out, st.loaded_weight_bytes);
    put_u64(out, st.allocated_kv_bytes);
    put_i32(out, st.op_begin);
    put_i32(out, st.op_end);
}

bool deserialize_slave_stats(const uint8_t* p, size_t sz, size_t& off, SlaveRuntimeStats& st) {
    uint64_t wc = 0, wb = 0, kb = 0;
    if (!get_str(p, sz, off, st.slave_id) ||
        !get_str(p, sz, off, st.backend_name) ||
        !get_u64(p, sz, off, wc) ||
        !get_u64(p, sz, off, wb) ||
        !get_u64(p, sz, off, kb) ||
        !get_i32(p, sz, off, st.op_begin) ||
        !get_i32(p, sz, off, st.op_end)) {
        return false;
    }
    st.loaded_weight_count = static_cast<size_t>(wc);
    st.loaded_weight_bytes = static_cast<size_t>(wb);
    st.allocated_kv_bytes  = static_cast<size_t>(kb);
    return true;
}

// Serialize PushWeightsBegin: ModelFileFormat + full ModelConfig JSON (ints, floats, strings,
// int_arrays, float_arrays, bpe_pre) + VocabData + add_stage_zero_tensor flag.
void serialize_push_weights_begin(io::ModelFileFormat   fmt,
                                  const ModelConfig&    cfg,
                                  const VocabData&      vocab,
                                  bool                  add_stage_zero_tensor,
                                  std::vector<uint8_t>& out) {
    out.clear();
    put_u32(out, static_cast<uint32_t>(fmt));
    put_str(out, cfg.arch);
    put_str(out, cfg.to_json());

    put_u32(out, static_cast<uint32_t>(vocab.tokens.size()));
    for (const auto& tk : vocab.tokens) put_str(out, tk);

    put_u32(out, static_cast<uint32_t>(vocab.merges.size()));
    for (const auto& mg : vocab.merges) put_str(out, mg);

    put_u32(out, static_cast<uint32_t>(vocab.scores.size()));
    if (!vocab.scores.empty()) {
        const size_t o = out.size();
        const size_t nb = vocab.scores.size() * sizeof(float);
        out.resize(o + nb);
        std::memcpy(out.data() + o, vocab.scores.data(), nb);
    }

    put_u32(out, static_cast<uint32_t>(vocab.token_types.size()));
    if (!vocab.token_types.empty()) {
        const size_t o = out.size();
        const size_t nb = vocab.token_types.size() * sizeof(int32_t);
        out.resize(o + nb);
        std::memcpy(out.data() + o, vocab.token_types.data(), nb);
    }

    put_i32(out, vocab.bos_id);
    put_i32(out, vocab.eos_id);
    const uint8_t vflags = static_cast<uint8_t>(
        (vocab.add_bos              ? 1u : 0u) |
        (vocab.has_add_bos          ? 2u : 0u) |
        (vocab.add_space_prefix     ? 4u : 0u) |
        (vocab.has_add_space_prefix ? 8u : 0u));
    put_u8(out, vflags);
    put_u8(out, add_stage_zero_tensor ? 1u : 0u);
}

bool deserialize_push_weights_begin(const uint8_t*       p,
                                    size_t               sz,
                                    io::ModelFileFormat& out_fmt,
                                    ModelConfig&         out_cfg,
                                    VocabData&           out_vocab,
                                    bool&                out_add_stage_zero) {
    size_t off = 0;
    uint32_t fmt_raw = 0;
    std::string arch_str;
    std::string cfg_json;
    if (!get_u32(p, sz, off, fmt_raw) ||
        !get_str(p, sz, off, arch_str) ||
        !get_str(p, sz, off, cfg_json)) {
        return false;
    }
    out_fmt = static_cast<io::ModelFileFormat>(fmt_raw);
    try {
        out_cfg = cfg_json.empty() ? ModelConfig{} : ModelConfig::parse_json(cfg_json);
    } catch (...) {
        return false;
    }
    if (!arch_str.empty() && out_cfg.arch.empty()) {
        out_cfg.arch = arch_str;
    }

    out_vocab = VocabData{};
    uint32_t n_tokens = 0, n_merges = 0, n_scores = 0, n_types = 0;
    if (!get_u32(p, sz, off, n_tokens)) return false;
    out_vocab.tokens.resize(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (!get_str(p, sz, off, out_vocab.tokens[i])) return false;
    }

    if (!get_u32(p, sz, off, n_merges)) return false;
    out_vocab.merges.resize(n_merges);
    for (uint32_t i = 0; i < n_merges; ++i) {
        if (!get_str(p, sz, off, out_vocab.merges[i])) return false;
    }

    if (!get_u32(p, sz, off, n_scores)) return false;
    if (static_cast<size_t>(n_scores) > (sz - off) / sizeof(float)) return false;
    out_vocab.scores.resize(n_scores);
    if (n_scores > 0) {
        const size_t nb = static_cast<size_t>(n_scores) * sizeof(float);
        std::memcpy(out_vocab.scores.data(), p + off, nb);
        off += nb;
    }

    if (!get_u32(p, sz, off, n_types)) return false;
    if (static_cast<size_t>(n_types) > (sz - off) / sizeof(int32_t)) return false;
    out_vocab.token_types.resize(n_types);
    if (n_types > 0) {
        const size_t nb = static_cast<size_t>(n_types) * sizeof(int32_t);
        std::memcpy(out_vocab.token_types.data(), p + off, nb);
        off += nb;
    }

    int32_t bos = 0, eos = 0;
    uint8_t vflags = 0, add_z = 0;
    if (!get_i32(p, sz, off, bos) ||
        !get_i32(p, sz, off, eos) ||
        !get_u8(p, sz, off, vflags) ||
        !get_u8(p, sz, off, add_z)) {
        return false;
    }
    out_vocab.bos_id               = bos;
    out_vocab.eos_id               = eos;
    out_vocab.add_bos              = (vflags & 1u) != 0u;
    out_vocab.has_add_bos          = (vflags & 2u) != 0u;
    out_vocab.add_space_prefix     = (vflags & 4u) != 0u;
    out_vocab.has_add_space_prefix = (vflags & 8u) != 0u;
    out_add_stage_zero             = (add_z != 0u);
    return true;
}

// Serialize PushWeightsTensor: single io::RawTensorData (name, dims, dtype, bytes, mlx_affine, fp8_quant)
void serialize_push_weights_tensor(const io::RawTensorData& rt, std::vector<uint8_t>& out) {
    const size_t est = 64 + rt.name.size() + rt.dims.size() * 8u + rt.bytes.size() +
                       rt.mlx_affine.scales.size() + rt.mlx_affine.biases.size() +
                       rt.fp8_quant.scale_f16.size() * sizeof(uint16_t);
    out.clear();
    out.reserve(est);
    put_str(out, rt.name);
    put_u32(out, static_cast<uint32_t>(rt.dims.size()));
    for (int64_t d : rt.dims) put_u64(out, static_cast<uint64_t>(d));
    put_u8(out, static_cast<uint8_t>(rt.dtype));
    put_bytes(out, rt.bytes.data(), rt.bytes.size());

    put_u8(out, rt.mlx_affine.enabled ? 1u : 0u);
    if (rt.mlx_affine.enabled) {
        put_i32(out, rt.mlx_affine.bits);
        put_i32(out, rt.mlx_affine.group_size);
        put_u8(out, static_cast<uint8_t>(rt.mlx_affine.scale_dtype));
        put_bytes(out, rt.mlx_affine.scales.data(), rt.mlx_affine.scales.size());
        put_bytes(out, rt.mlx_affine.biases.data(), rt.mlx_affine.biases.size());
    }

    put_u8(out, rt.fp8_quant.enabled ? 1u : 0u);
    if (rt.fp8_quant.enabled) {
        put_u8(out, rt.fp8_quant.is_e5m2 ? 1u : 0u);
        put_i32(out, rt.fp8_quant.scale_rows);
        put_i32(out, rt.fp8_quant.scale_cols);
        put_i32(out, rt.fp8_quant.blk_r);
        put_i32(out, rt.fp8_quant.blk_c);
        put_u64(out, static_cast<uint64_t>(rt.fp8_quant.scale_f16.size()));
        if (!rt.fp8_quant.scale_f16.empty()) {
            const size_t o = out.size();
            const size_t nb = rt.fp8_quant.scale_f16.size() * sizeof(uint16_t);
            out.resize(o + nb);
            std::memcpy(out.data() + o, rt.fp8_quant.scale_f16.data(), nb);
        }
    }
}

bool deserialize_push_weights_tensor(const uint8_t* p, size_t sz, io::RawTensorData& out_rt) {
    out_rt = io::RawTensorData{};
    size_t off = 0;
    uint32_t ndims = 0;
    uint8_t dtype_raw = 0;
    if (!get_str(p, sz, off, out_rt.name) || !get_u32(p, sz, off, ndims) || ndims > 16u) return false;
    out_rt.dims.resize(ndims);
    for (uint32_t i = 0; i < ndims; ++i) {
        uint64_t dv = 0;
        if (!get_u64(p, sz, off, dv)) return false;
        out_rt.dims[i] = static_cast<int64_t>(dv);
    }
    if (!get_u8(p, sz, off, dtype_raw) || !get_bytes(p, sz, off, out_rt.bytes)) return false;
    out_rt.dtype = static_cast<DType>(dtype_raw);

    uint8_t mlx_en = 0;
    if (!get_u8(p, sz, off, mlx_en)) return false;
    out_rt.mlx_affine.enabled = (mlx_en != 0u);
    if (out_rt.mlx_affine.enabled) {
        int32_t bits = 8, gs = 64;
        uint8_t sdt = 0;
        if (!get_i32(p, sz, off, bits) ||
            !get_i32(p, sz, off, gs) ||
            !get_u8(p, sz, off, sdt) ||
            !get_bytes(p, sz, off, out_rt.mlx_affine.scales) ||
            !get_bytes(p, sz, off, out_rt.mlx_affine.biases)) {
            return false;
        }
        out_rt.mlx_affine.bits        = bits;
        out_rt.mlx_affine.group_size  = gs;
        out_rt.mlx_affine.scale_dtype = static_cast<DType>(sdt);
    }

    uint8_t fp8_en = 0;
    if (!get_u8(p, sz, off, fp8_en)) return false;
    out_rt.fp8_quant.enabled = (fp8_en != 0u);
    if (out_rt.fp8_quant.enabled) {
        uint8_t is_e5m2 = 0;
        int32_t sr = 1, sc = 1, br = 1, bc = 1;
        uint64_t nscales = 0;
        if (!get_u8(p, sz, off, is_e5m2) ||
            !get_i32(p, sz, off, sr) ||
            !get_i32(p, sz, off, sc) ||
            !get_i32(p, sz, off, br) ||
            !get_i32(p, sz, off, bc) ||
            !get_u64(p, sz, off, nscales) ||
            nscales > (sz - off) / sizeof(uint16_t)) {
            return false;
        }
        out_rt.fp8_quant.is_e5m2    = (is_e5m2 != 0u);
        out_rt.fp8_quant.scale_rows = sr;
        out_rt.fp8_quant.scale_cols = sc;
        out_rt.fp8_quant.blk_r      = br;
        out_rt.fp8_quant.blk_c      = bc;
        out_rt.fp8_quant.scale_f16.resize(static_cast<size_t>(nscales));
        if (nscales > 0) {
            const size_t nb = static_cast<size_t>(nscales) * sizeof(uint16_t);
            std::memcpy(out_rt.fp8_quant.scale_f16.data(), p + off, nb);
            off += nb;
        }
    }
    return true;
}

constexpr uint8_t kRpcFlagPrefill   = 1u << 0; // RunStage request: prefill phase
constexpr uint8_t kRpcFlagTelemetry = 1u << 1; // RunStage request: return telemetry
constexpr uint8_t kRpcFlagFp16Wire  = 1u << 2; // RunStage req/resp: boundary activations encoded as IEEE-754 FP16 (2 B/elem)
constexpr uint8_t kRpcFlagWantFp16  = 1u << 3; // RunStage request: client accepts 2 B/elem compressed response (FP16 or BF16)
constexpr uint8_t kRpcFlagBf16Wire  = 1u << 4; // RunStage req/resp: boundary activations encoded as BF16 (2 B/elem, full FP32 range)

enum class WireActDType : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
};

inline const char* wire_dtype_name(WireActDType dt) noexcept {
    switch (dt) {
        case WireActDType::FP16: return "FP16";
        case WireActDType::BF16: return "BF16";
        default:                 return "FP32";
    }
}

inline uint8_t wire_dtype_flag(WireActDType dt) noexcept {
    switch (dt) {
        case WireActDType::FP16: return kRpcFlagFp16Wire;
        case WireActDType::BF16: return kRpcFlagBf16Wire;
        default:                 return 0u;
    }
}

inline WireActDType decode_wire_dtype(uint8_t flags) noexcept {
    if ((flags & kRpcFlagBf16Wire) != 0u) return WireActDType::BF16;
    if ((flags & kRpcFlagFp16Wire) != 0u) return WireActDType::FP16;
    return WireActDType::FP32;
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -24) return static_cast<uint16_t>(sign);
    if (unbiased < -14) {
        const uint32_t full_m = mant | 0x800000u;
        const int      shift  = -14 - unbiased + 13;
        const uint32_t half_m = full_m >> shift;
        const uint32_t rem    = full_m & ((1u << shift) - 1u);
        const uint32_t mid    = 1u << (shift - 1);
        const uint32_t round  = (rem > mid || (rem == mid && (half_m & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_m + round));
    }
    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_man = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_man & 1u))) {
        ++h_man;
        if (h_man == 0x400u) {
            h_man = 0;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_man);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline void encode_f32_to_f16_bulk(const float* src, uint8_t* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vf = vld1q_f32(src + i);
        const uint16x4_t  vh = vreinterpret_u16_f16(vcvt_f16_f32(vf));
        uint16_t tmp[4];
        vst1_u16(tmp, vh);
        std::memcpy(dst + i * 2, tmp, 8);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        const __m256  vf = _mm256_loadu_ps(src + i);
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2), vh);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t h = f32_to_f16_bits(src[i]);
        std::memcpy(dst + i * 2, &h, 2);
    }
}

inline void decode_f16_to_f32_bulk(const uint8_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        uint16_t tmp[4];
        std::memcpy(tmp, src + i * 2, 8);
        const float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tmp)));
        vst1q_f32(dst + i, vf);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
        const __m256  vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst + i, vf);
    }
#endif
    for (; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, src + i * 2, 2);
        dst[i] = f16_bits_to_f32(h);
    }
}

inline void encode_f32_to_bf16_bulk(const float* src, uint8_t* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = 0;
        std::memcpy(&x, src + i, 4);
        const uint32_t lsb = (x >> 16) & 1u;
        const uint16_t bf  = static_cast<uint16_t>((x + 0x7FFFu + lsb) >> 16);
        std::memcpy(dst + i * 2, &bf, 2);
    }
}

inline void decode_bf16_to_f32_bulk(const uint8_t* src, float* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint16_t bf = 0;
        std::memcpy(&bf, src + i * 2, 2);
        const uint32_t x = static_cast<uint32_t>(bf) << 16;
        std::memcpy(dst + i, &x, 4);
    }
}

bool rpc_fp16_compression_enabled() noexcept {
    const char* env = std::getenv("LLMOO_RPC_FP32");
    if (env && env[0] != '\0' && std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0) {
        return false;
    }
    return true;
}

bool rpc_trace_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("LLMOO_RPC_TRACE");
        return env && env[0] != '\0' && std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0;
    }();
    return enabled;
}

// Fast SIMD scan over boundary slots to pick the best lossless-range 2 B/elem wire format:
// - IEEE-754 FP16 (11-bit mantissa) whenever all values are finite and |v| <= 65504.0f
// - BF16 (full FP32 exponent range) whenever all values are finite but |v| > 65504.0f (e.g. massive activation spikes)
// - FP32 fallback only if NaN/Inf is encountered or compression is disabled.
WireActDType select_wire_dtype(const std::unordered_map<std::string, std::vector<float>>& slots,
                               bool                                                        allow_16bit,
                               float*                                                      out_absmax = nullptr) noexcept {
    if (!allow_16bit || slots.empty()) {
        if (out_absmax) *out_absmax = 0.0f;
        return WireActDType::FP32;
    }
    float max_abs     = 0.0f;
    bool  non_finite  = false;
    for (const auto& [_, sv] : slots) {
        const float* p = sv.data();
        const size_t n = sv.size();
        size_t i = 0;
#if defined(__aarch64__)
        float32x4_t vmax_v = vdupq_n_f32(0.0f);
        uint32x4_t  nf_acc = vdupq_n_u32(0u);
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t vf = vld1q_f32(p + i);
            const uint32x4_t  vu = vreinterpretq_u32_f32(vf);
            nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vu, exp_mask), exp_mask));
            vmax_v = vmaxq_f32(vmax_v, vabsq_f32(vf));
        }
        if (vmaxvq_u32(nf_acc) != 0u) non_finite = true;
        const float vm = vmaxvq_f32(vmax_v);
        if (vm > max_abs) max_abs = vm;
#elif defined(__AVX2__)
        __m256  vmax_v   = _mm256_setzero_ps();
        __m256i nf_acc   = _mm256_setzero_si256();
        const __m256  abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        for (; i + 8 <= n; i += 8) {
            const __m256  vf = _mm256_loadu_ps(p + i);
            const __m256i vi = _mm256_castps_si256(vf);
            nf_acc = _mm256_or_si256(nf_acc, _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask));
            vmax_v = _mm256_max_ps(vmax_v, _mm256_and_ps(vf, abs_mask));
        }
        if (!_mm256_testz_si256(nf_acc, nf_acc)) non_finite = true;
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax_v);
        for (int k = 0; k < 8; ++k) if (tmp[k] > max_abs) max_abs = tmp[k];
#endif
        for (; i < n; ++i) {
            const float v = p[i];
            if (!std::isfinite(v)) {
                non_finite = true;
            } else {
                const float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
        }
        if (non_finite) break;
    }
    if (out_absmax) *out_absmax = max_abs;
    if (non_finite) return WireActDType::FP32;
    return (max_abs <= 65504.0f) ? WireActDType::FP16 : WireActDType::BF16;
}

void put_slot_tensor(std::vector<uint8_t>& b, const std::string& name, const std::vector<float>& sv, WireActDType wire_dt) {
    put_str(b, name);
    put_u64(b, static_cast<uint64_t>(sv.size()));
    if (sv.empty()) return;
    const size_t o = b.size();
    if (wire_dt == WireActDType::FP16) {
        b.resize(o + sv.size() * sizeof(uint16_t));
        encode_f32_to_f16_bulk(sv.data(), b.data() + o, sv.size());
    } else if (wire_dt == WireActDType::BF16) {
        b.resize(o + sv.size() * sizeof(uint16_t));
        encode_f32_to_bf16_bulk(sv.data(), b.data() + o, sv.size());
    } else {
        b.resize(o + sv.size() * sizeof(float));
        std::memcpy(b.data() + o, sv.data(), sv.size() * sizeof(float));
    }
}

bool get_slot_tensor(const uint8_t* p, size_t sz, size_t& off, WireActDType wire_dt,
                     std::string& out_name, std::vector<float>& out_vec) {
    uint64_t nf = 0;
    if (!get_str(p, sz, off, out_name) || !get_u64(p, sz, off, nf)) return false;
    const size_t elem_bytes = (wire_dt == WireActDType::FP32) ? sizeof(float) : sizeof(uint16_t);
    if (nf > (sz - off) / elem_bytes) return false;
    out_vec.resize(static_cast<size_t>(nf));
    if (nf > 0) {
        if (wire_dt == WireActDType::FP16) {
            decode_f16_to_f32_bulk(p + off, out_vec.data(), static_cast<size_t>(nf));
        } else if (wire_dt == WireActDType::BF16) {
            decode_bf16_to_f32_bulk(p + off, out_vec.data(), static_cast<size_t>(nf));
        } else {
            std::memcpy(out_vec.data(), p + off, static_cast<size_t>(nf) * sizeof(float));
        }
        off += static_cast<size_t>(nf) * elem_bytes;
    }
    return true;
}

void tune_tcp_socket_low_latency(int fd) noexcept {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    int buf_sz = 4 * 1024 * 1024;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

bool send_rpc_frame(int fd, SlaveRpcOp op, uint8_t flags, const std::vector<uint8_t>& payload) {
    uint8_t hdr[16] = {};
    std::memcpy(hdr, kTcpMagic, 4);
    hdr[4] = static_cast<uint8_t>(op);
    hdr[5] = flags;
    const uint64_t plen = payload.size();
    std::memcpy(hdr + 8, &plen, 8);
    if (payload.empty()) {
        return tcp_write_all(fd, hdr, sizeof(hdr));
    }
    // Single writev() sends header + payload in one TCP segment under TCP_NODELAY
    struct iovec iov[2];
    iov[0].iov_base = hdr;
    iov[0].iov_len  = sizeof(hdr);
    iov[1].iov_base = const_cast<uint8_t*>(payload.data());
    iov[1].iov_len  = payload.size();
    size_t idx = 0;
    while (idx < 2) {
        const ssize_t n = ::writev(fd, iov + idx, static_cast<int>(2 - idx));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        size_t rem = static_cast<size_t>(n);
        while (idx < 2 && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            ++idx;
        }
        if (idx < 2 && rem > 0) {
            iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return true;
}

bool recv_rpc_frame(int fd, SlaveRpcOp& out_op, uint8_t& out_flags, std::vector<uint8_t>& out_payload) {
    uint8_t hdr[16] = {};
    if (!tcp_read_all(fd, hdr, sizeof(hdr))) return false;
    if (std::memcmp(hdr, kTcpMagic, 4) != 0) return false;
    out_op    = static_cast<SlaveRpcOp>(hdr[4]);
    out_flags = hdr[5];
    uint64_t plen = 0;
    std::memcpy(&plen, hdr + 8, 8);
    const uint64_t max_plen = (out_op == SlaveRpcOp::PushWeightsTensor)
                                  ? (8ULL * 1024ULL * 1024ULL * 1024ULL)
                                  : (512ULL * 1024ULL * 1024ULL);
    if (plen > max_plen) return false;
    out_payload.resize(static_cast<size_t>(plen));
    if (plen > 0 && !tcp_read_all(fd, out_payload.data(), static_cast<size_t>(plen))) return false;
#ifdef TCP_QUICKACK
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return true;
}

int connect_tcp_endpoint(const std::string& host, int port, std::string* out_err) {
    addrinfo hints{};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res     = nullptr;
    const std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        if (out_err) *out_err = "Failed to resolve slave endpoint '" + host + ":" + port_s + "'";
        return -1;
    }
    int fd = -1;
    for (addrinfo* p = res; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        tune_tcp_socket_low_latency(fd);
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
            tune_tcp_socket_low_latency(fd);
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0 && out_err) {
        *out_err = "Failed to connect to slave TCP server at " + host + ":" + port_s;
    }
    return fd;
}
#endif

// Stop-sequence helpers matching Model::generate / generate_stream
size_t find_first_stop_seq(const std::string& text, const std::vector<std::string>& stops) {
    size_t best = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        const size_t pos = text.find(s);
        if (pos != std::string::npos && (best == std::string::npos || pos < best)) {
            best = pos;
        }
    }
    return best;
}

size_t pending_stop_suffix_holdback(const std::string& text, const std::vector<std::string>& stops) {
    size_t max_hold = 0;
    for (const auto& s : stops) {
        if (s.size() <= 1) continue;
        const size_t max_k = std::min(text.size(), s.size() - 1);
        for (size_t k = max_k; k >= 1; --k) {
            if (text.compare(text.size() - k, k, s, 0, k) == 0) {
                max_hold = std::max(max_hold, k);
                break;
            }
        }
    }
    return max_hold;
}

size_t incomplete_utf8_tail_bytes(const std::string& s) {
    if (s.empty()) return 0;
    const size_t n = s.size();
    size_t i = n;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
        if (n - i >= 4) return 0;
    }
    if (i == 0) return 0;
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0x00)      expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return 0;
    const size_t have = n - (i - 1);
    return (have < expected) ? have : 0;
}

int32_t sample_logits_runner(const std::vector<float>& logits,
                             float                     temperature,
                             float                     top_p,
                             std::mt19937_64&          rng) {
    if (logits.empty()) return 0;
    if (temperature <= 1e-6f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const float inv_t = 1.0f / temperature;
    float max_l = logits[0];
    for (float v : logits) if (v > max_l) max_l = v;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    double sum_all = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float scaled = (logits[i] - max_l) * inv_t;
        if (scaled > -18.0f) {
            const float p = std::exp(scaled);
            sum_all += p;
            cand.emplace_back(p, static_cast<int32_t>(i));
        }
    }
    if (cand.empty()) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (top_p > 0.0f && top_p < 1.0f && cand.size() > 1) {
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cut_sum = 0.0;
        const double thresh = sum_all * static_cast<double>(top_p);
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cut_sum += cand[keep].first;
            if (cut_sum >= thresh) { ++keep; break; }
        }
        cand.resize(std::max<size_t>(1, keep));
        sum_all = cut_sum;
    }
    std::uniform_real_distribution<double> dist(0.0, sum_all);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& [p, id] : cand) {
        acc += p;
        if (acc >= r) return id;
    }
    return cand.back().second;
}

} // namespace

// ============================================================================
// parse_host_port & BackgroundSlaveServer / run_slave_server
// ============================================================================
bool parse_host_port(const std::string& host_port, std::string& out_host, int& out_port) {
    const auto pos = host_port.rfind(':');
    if (pos == std::string::npos) return false;
    out_host = (pos == 0) ? "0.0.0.0" : host_port.substr(0, pos);
    const std::string ps = host_port.substr(pos + 1);
    if (ps.empty()) return false;
    char* endp = nullptr;
    const long p = std::strtol(ps.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || p < 0 || p > 65535) return false;
    out_port = static_cast<int>(p);
    return true;
}

struct BackgroundSlaveServer::Impl {
    SlaveWorkerEngine      engine;
    AotArtifact            slave_artifact;
    std::vector<SlaveSpec> my_stages;
    std::string            preferred_backend;
    mutable std::mutex     stats_mu;
    SlaveRuntimeStats      stats;
    std::atomic<bool>      awaiting_weights{false};
    io::ParsedModel        staged_model;
    bool                   staged_add_zero = false;
    bool                   staging_active  = false;
    std::atomic<bool>      running{false};
    std::atomic<int>       listen_fd{-1};
    std::atomic<int>       active_conn_fd{-1};
    int                    port = 0;
    std::thread            server_thread;

    ~Impl() { stop(); }

    void stop() {
        running.store(false, std::memory_order_release);
#ifndef _WIN32
        const int lfd = listen_fd.exchange(-1, std::memory_order_acq_rel);
        if (lfd >= 0) {
            ::shutdown(lfd, SHUT_RDWR);
            ::close(lfd);
        }
        const int cfd = active_conn_fd.exchange(-1, std::memory_order_acq_rel);
        if (cfd >= 0) {
            ::shutdown(cfd, SHUT_RDWR);
            ::close(cfd);
        }
#endif
        if (server_thread.joinable()) {
            server_thread.join();
        }
    }

    static std::vector<SlaveSpec> collect_my_stages(const AotArtifact& art) {
        std::vector<SlaveSpec> stages;
        const std::string& sid = art.self_slave.slave_id;
        for (const auto& s : art.topology.slaves) {
            if (s.slave_id == sid && s.op_begin < s.op_end) stages.push_back(s);
        }
        if (stages.empty() && art.self_slave.op_begin < art.self_slave.op_end) {
            stages.push_back(art.self_slave);
        }
        return stages;
    }

    void serve_loop() {
#ifndef _WIN32
        while (running.load(std::memory_order_acquire)) {
            const int lfd = listen_fd.load(std::memory_order_acquire);
            if (lfd < 0) break;
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            const int conn_fd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (conn_fd < 0) {
                if (!running.load(std::memory_order_acquire)) break;
                continue;
            }
            tune_tcp_socket_low_latency(conn_fd);
            active_conn_fd.store(conn_fd, std::memory_order_release);

            while (running.load(std::memory_order_acquire)) {
                SlaveRpcOp op{};
                uint8_t flags = 0;
                std::vector<uint8_t> req;
                if (!recv_rpc_frame(conn_fd, op, flags, req)) break;

                if (op == SlaveRpcOp::Ping) {
                    (void)send_rpc_frame(conn_fd, SlaveRpcOp::Ping, 1, {});
                } else if (op == SlaveRpcOp::ResetCaches) {
                    if (!awaiting_weights.load(std::memory_order_acquire)) {
                        engine.reset_caches();
                    }
                    (void)send_rpc_frame(conn_fd, SlaveRpcOp::ResetCaches, 1, {});
                } else if (op == SlaveRpcOp::TruncateCaches) {
                    size_t off = 0;
                    int32_t np = 0;
                    (void)get_i32(req.data(), req.size(), off, np);
                    if (!awaiting_weights.load(std::memory_order_acquire)) {
                        engine.truncate_caches(np);
                    }
                    (void)send_rpc_frame(conn_fd, SlaveRpcOp::TruncateCaches, 1, {});
                } else if (op == SlaveRpcOp::GetStats) {
                    SlaveRuntimeStats st_copy;
                    {
                        std::lock_guard<std::mutex> lk(stats_mu);
                        st_copy = stats;
                    }
                    std::vector<uint8_t> resp;
                    serialize_slave_stats(resp, st_copy);
                    (void)send_rpc_frame(conn_fd, SlaveRpcOp::GetStats, 1, resp);
                } else if (op == SlaveRpcOp::PushWeightsBegin) {
                    staged_model    = io::ParsedModel{};
                    staged_add_zero = false;
                    staging_active  = false;
                    std::vector<uint8_t> resp;
                    if (!deserialize_push_weights_begin(req.data(), req.size(),
                                                        staged_model.format,
                                                        staged_model.cfg,
                                                        staged_model.vocab,
                                                        staged_add_zero)) {
                        resp.push_back(0u);
                        put_str(resp, "Malformed PushWeightsBegin payload");
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsBegin, 0, resp);
                    } else {
                        staging_active = true;
                        resp.push_back(1u);
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsBegin, 1, resp);
                    }
                } else if (op == SlaveRpcOp::PushWeightsTensor) {
                    std::vector<uint8_t> resp;
                    io::RawTensorData rt;
                    if (!staging_active) {
                        resp.push_back(0u);
                        put_str(resp, "PushWeightsTensor received before PushWeightsBegin");
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsTensor, 0, resp);
                    } else if (!deserialize_push_weights_tensor(req.data(), req.size(), rt)) {
                        resp.push_back(0u);
                        put_str(resp, "Malformed PushWeightsTensor payload");
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsTensor, 0, resp);
                    } else {
                        const size_t sb = rt.bytes.size() + rt.mlx_affine.scales.size() + rt.mlx_affine.biases.size() +
                                          (rt.fp8_quant.enabled ? (rt.fp8_quant.scale_f16.size() * sizeof(uint16_t)) : 0u);
                        staged_model.weight_shapes[rt.name] = TensorShape{rt.dims, rt.dtype, sb};
                        staged_model.tensors.push_back(std::move(rt));
                        if (req.capacity() > (16ULL * 1024ULL * 1024ULL)) {
                            std::vector<uint8_t>().swap(req);
                        }
                        resp.push_back(1u);
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsTensor, 1, resp);
                    }
                } else if (op == SlaveRpcOp::PushWeightsCommit) {
                    std::vector<uint8_t> resp;
                    if (!staging_active) {
                        resp.push_back(0u);
                        put_str(resp, "PushWeightsCommit received before PushWeightsBegin");
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsCommit, 0, resp);
                    } else {
                        const bool needs_zero = staged_add_zero ||
                                                std::any_of(my_stages.begin(), my_stages.end(),
                                                            [](const SlaveSpec& s) { return s.op_begin > 0; });
                        if (needs_zero && !staged_model.weight_shapes.count(kStageZeroTensorName)) {
                            io::RawTensorData zt;
                            zt.name  = kStageZeroTensorName;
                            zt.dims  = {1, 1};
                            zt.dtype = DType::F32;
                            zt.bytes.assign(4, 0u);
                            staged_model.weight_shapes[kStageZeroTensorName] = TensorShape{{1, 1}, DType::F32, 4u};
                            staged_model.tensors.push_back(std::move(zt));
                        }
                        std::unique_ptr<Backend> custom_b;
                        if (!preferred_backend.empty()) {
                            custom_b = instantiate_backend_by_id(preferred_backend);
                        }
                        std::string init_err;
                        const bool init_ok = engine.init(slave_artifact, my_stages, staged_model, std::move(custom_b), &init_err);
                        staged_model   = io::ParsedModel{};
                        staging_active = false;
#if defined(__GLIBC__)
                        ::malloc_trim(0);
#endif
                        if (!init_ok) {
                            resp.push_back(0u);
                            put_str(resp, init_err.empty() ? "Slave engine init failed on PushWeightsCommit" : init_err);
                            (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsCommit, 0, resp);
                        } else {
                            SlaveRuntimeStats new_stats = engine.runtime_stats(
                                slave_artifact.self_slave.op_begin, slave_artifact.self_slave.op_end);
                            {
                                std::lock_guard<std::mutex> lk(stats_mu);
                                stats = new_stats;
                            }
                            awaiting_weights.store(false, std::memory_order_release);
                            std::fprintf(stderr,
                                         "[llmoo slave] Committed streamed shard weights for '%s' (%zu tensors, %.2f MiB, backend=%s)\n",
                                         new_stats.slave_id.c_str(),
                                         new_stats.loaded_weight_count,
                                         static_cast<double>(new_stats.loaded_weight_bytes) / (1024.0 * 1024.0),
                                         new_stats.backend_name.c_str());
                            resp.push_back(1u);
                            serialize_slave_stats(resp, new_stats);
                            (void)send_rpc_frame(conn_fd, SlaveRpcOp::PushWeightsCommit, 1, resp);
                        }
                    }
                } else if (op == SlaveRpcOp::RunStage) {
                    if (awaiting_weights.load(std::memory_order_acquire)) {
                        std::vector<uint8_t> resp;
                        resp.push_back(0u);
                        put_str(resp, "Slave is awaiting weight streaming (PushWeightsBegin/Tensor/Commit required)");
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::RunStage, 0, resp);
                        continue;
                    }
                    size_t off = 0;
                    const uint8_t* p = req.data();
                    const size_t sz  = req.size();
                    int32_t op_b = 0, op_e = 0, n_past = 0;
                    uint32_t n_tok = 0, n_in = 0;
                    bool parse_ok = get_i32(p, sz, off, op_b) &&
                                    get_i32(p, sz, off, op_e) &&
                                    get_i32(p, sz, off, n_past) &&
                                    get_u32(p, sz, off, n_tok);
                    std::vector<int32_t> tokens;
                    if (parse_ok && n_tok > 0) {
                        if (off + static_cast<size_t>(n_tok) * 4u > sz) parse_ok = false;
                        else {
                            tokens.resize(n_tok);
                            std::memcpy(tokens.data(), p + off, static_cast<size_t>(n_tok) * 4u);
                            off += static_cast<size_t>(n_tok) * 4u;
                        }
                    }
                    parse_ok = parse_ok && get_u32(p, sz, off, n_in);
                    const WireActDType req_wire_dt = decode_wire_dtype(flags);
                    const bool client_accepts_16   = (flags & (kRpcFlagFp16Wire | kRpcFlagBf16Wire | kRpcFlagWantFp16)) != 0u;
                    std::unordered_map<std::string, std::vector<float>> in_slots;
                    for (uint32_t i = 0; parse_ok && i < n_in; ++i) {
                        std::string sname;
                        std::vector<float> vec;
                        if (!get_slot_tensor(p, sz, off, req_wire_dt, sname, vec)) {
                            parse_ok = false;
                            break;
                        }
                        in_slots.emplace(std::move(sname), std::move(vec));
                    }

                    std::vector<uint8_t> resp;
                    if (!parse_ok) {
                        resp.push_back(0u);
                        put_str(resp, "Malformed OP_RUN_STAGE payload");
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::RunStage, 0, resp);
                        continue;
                    }

                    const bool is_prefill = (flags & kRpcFlagPrefill) != 0u;
                    const bool want_tel   = (flags & kRpcFlagTelemetry) != 0u;
                    engine.set_profiling_enabled(want_tel);

                    std::unordered_map<std::string, std::vector<float>> out_slots;
                    std::vector<RunnerStepTelemetry> tel;
                    std::string err;
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = engine.execute_stage_by_bounds(
                        op_b, op_e, tokens, n_past, is_prefill, in_slots, out_slots, want_tel ? &tel : nullptr, &err);
                    const auto t1 = std::chrono::steady_clock::now();
                    const double stage_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

                    if (!ok) {
                        resp.push_back(0u);
                        put_str(resp, err);
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::RunStage, 0, resp);
                    } else {
                        const auto t_enc0 = std::chrono::steady_clock::now();
                        float absmax = 0.0f;
                        const WireActDType resp_wire_dt = select_wire_dtype(out_slots, client_accepts_16, &absmax);
                        const size_t elem_b = (resp_wire_dt == WireActDType::FP32) ? sizeof(float) : sizeof(uint16_t);
                        size_t est_bytes = 32;
                        size_t tot_elems = 0;
                        for (const auto& [sn, sv] : out_slots) {
                            est_bytes += 12 + sn.size() + sv.size() * elem_b;
                            tot_elems += sv.size();
                        }
                        resp.reserve(est_bytes);
                        resp.push_back(1u);
                        uint64_t us_bits = 0;
                        std::memcpy(&us_bits, &stage_us, 8);
                        put_u64(resp, us_bits);
                        put_u32(resp, static_cast<uint32_t>(out_slots.size()));
                        for (const auto& [sn, sv] : out_slots) {
                            put_slot_tensor(resp, sn, sv, resp_wire_dt);
                        }
                        const auto t_enc1 = std::chrono::steady_clock::now();
                        if (rpc_trace_enabled()) {
                            const double enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
                            std::fprintf(stderr,
                                         "[SLAVE-RPC] slave=%s op=[%d,%d) prefill=%d elems=%zu absmax=%.2f wire=%s stage_ms=%.2f enc_ms=%.2f resp_bytes=%zu\n",
                                         stats.slave_id.c_str(), op_b, op_e, is_prefill ? 1 : 0, tot_elems, absmax,
                                         wire_dtype_name(resp_wire_dt), stage_us / 1000.0, enc_ms, resp.size());
                        }
                        const uint8_t resp_flags = static_cast<uint8_t>(1u | wire_dtype_flag(resp_wire_dt));
                        (void)send_rpc_frame(conn_fd, SlaveRpcOp::RunStage, resp_flags, resp);
                    }
                } else if (op == SlaveRpcOp::Shutdown) {
                    (void)send_rpc_frame(conn_fd, SlaveRpcOp::Shutdown, 1, {});
                    running.store(false, std::memory_order_release);
                    break;
                }
            }

            const int old_c = active_conn_fd.exchange(-1, std::memory_order_acq_rel);
            if (old_c >= 0) ::close(old_c);
        }
#endif
    }

    bool bind_and_start_socket(const std::string& listen_host, int listen_port, std::string* out_err) {
#ifndef _WIN32
        const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) {
            if (out_err) *out_err = "Failed to create slave TCP listening socket";
            return false;
        }
        int one = 1;
        (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(listen_port));
        if (listen_host.empty() || listen_host == "0.0.0.0" || listen_host == "*") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (listen_host == "localhost") {
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        } else if (::inet_pton(AF_INET, listen_host.c_str(), &addr.sin_addr) != 1) {
            ::close(lfd);
            if (out_err) *out_err = "Invalid IPv4 listen_host: '" + listen_host + "'";
            return false;
        }

        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(lfd, 8) != 0) {
            ::close(lfd);
            if (out_err) *out_err = "Failed to bind/listen on " + listen_host + ":" + std::to_string(listen_port);
            return false;
        }

        socklen_t alen = sizeof(addr);
        if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
            port = ntohs(addr.sin_port);
        } else {
            port = listen_port;
        }

        listen_fd.store(lfd, std::memory_order_release);
        running.store(true, std::memory_order_release);
        server_thread = std::thread([this]() { serve_loop(); });
        return true;
#else
        (void)listen_host;
        (void)listen_port;
        if (out_err) *out_err = "TCP slave server requires POSIX sockets";
        return false;
#endif
    }

    bool start_awaiting_weights(const AotArtifact& art,
                                const std::string& listen_host,
                                int                listen_port,
                                const std::string& pref_backend,
                                std::string*       out_err) {
        stop();
        slave_artifact    = art;
        my_stages         = collect_my_stages(art);
        preferred_backend = pref_backend;
        staged_model      = io::ParsedModel{};
        staged_add_zero   = false;
        staging_active    = false;

        SlaveRuntimeStats empty_st;
        empty_st.slave_id            = art.self_slave.slave_id.empty() ? "slave" : art.self_slave.slave_id;
        empty_st.backend_name        = !pref_backend.empty() ? pref_backend : art.self_slave.backend_id;
        empty_st.loaded_weight_count = 0;
        empty_st.loaded_weight_bytes = 0;
        empty_st.allocated_kv_bytes  = 0;
        empty_st.op_begin            = art.self_slave.op_begin;
        empty_st.op_end              = art.self_slave.op_end;
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stats = empty_st;
        }
        awaiting_weights.store(true, std::memory_order_release);

        if (!bind_and_start_socket(listen_host, listen_port, out_err)) {
            return false;
        }
        std::fprintf(stderr,
                     "[llmoo slave] Zero-download mode: awaiting weight shard from master on %s:%d "
                     "(slave_id=%s, expected_weights=%zu)\n",
                     listen_host.c_str(), port, empty_st.slave_id.c_str(),
                     art.self_slave.assigned_weights.size());
        return true;
    }

    bool start_with_filtered(const AotArtifact&  art,
                             io::ParsedModel&&   filtered_model,
                             const std::string&  listen_host,
                             int                 listen_port,
                             const std::string&  pref_backend,
                             std::string*        out_err) {
        stop();
        slave_artifact    = art;
        my_stages         = collect_my_stages(art);
        preferred_backend = pref_backend;
        staged_model      = io::ParsedModel{};
        staged_add_zero   = false;
        staging_active    = false;

        std::unique_ptr<Backend> custom_b;
        if (!pref_backend.empty()) {
            custom_b = instantiate_backend_by_id(pref_backend);
        }
        const bool init_ok = engine.init(art, my_stages, filtered_model, std::move(custom_b), out_err);
        // Release host-side filtered weights immediately after backend upload (prevents host RAM OOM on >24GB models!)
        filtered_model = io::ParsedModel{};
#if defined(__GLIBC__)
        ::malloc_trim(0);
#endif
        if (!init_ok) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stats = engine.runtime_stats(art.self_slave.op_begin, art.self_slave.op_end);
        }
        awaiting_weights.store(false, std::memory_order_release);
        return bind_and_start_socket(listen_host, listen_port, out_err);
    }
};

BackgroundSlaveServer::BackgroundSlaveServer() : impl_(std::make_unique<Impl>()) {}
BackgroundSlaveServer::~BackgroundSlaveServer() = default;

bool BackgroundSlaveServer::start(const AotArtifact&     slave_artifact,
                                  const io::ParsedModel& parsed_model,
                                  const std::string&     listen_host,
                                  int                    listen_port,
                                  const std::string&     preferred_backend,
                                  std::string*           out_err) {
    stop();

    const auto my_stages = Impl::collect_my_stages(slave_artifact);
    const bool needs_zero = std::any_of(my_stages.begin(), my_stages.end(),
                                        [](const SlaveSpec& s) { return s.op_begin > 0; });
    io::ParsedModel filtered = filter_parsed_model(parsed_model, slave_artifact.self_slave.assigned_weights, needs_zero);
    return impl_->start_with_filtered(slave_artifact, std::move(filtered), listen_host, listen_port, preferred_backend, out_err);
}

bool BackgroundSlaveServer::start_from_files(const std::string& slave_artifact_path,
                                             const std::string& model_path,
                                             const std::string& listen_host,
                                             int                listen_port,
                                             const std::string& preferred_backend,
                                             std::string*       out_err) {
    AotArtifact art;
    if (!load_aot_artifact(slave_artifact_path, art, out_err)) return false;

    std::error_code ec;
    const bool has_local_model = !model_path.empty() && std::filesystem::exists(model_path, ec);
    if (!has_local_model) {
        // Zero-download mode: no local model file required; master streams ONLY this slave's shard over TCP.
        return impl_->start_awaiting_weights(art, listen_host, listen_port, preferred_backend, out_err);
    }

    const auto my_stages = Impl::collect_my_stages(art);
    const bool needs_zero = std::any_of(my_stages.begin(), my_stages.end(),
                                        [](const SlaveSpec& s) { return s.op_begin > 0; });

    std::unordered_set<std::string> filter(art.self_slave.assigned_weights.begin(),
                                           art.self_slave.assigned_weights.end());
    // Handle weight-tied models where output.weight is absent and aliases token_embd.weight
    if (filter.count("output.weight") && !filter.count("token_embd.weight")) {
        io::ParsedModel meta;
        if (io::inspect_model_metadata_file(model_path, meta, nullptr) &&
            meta.weight_shapes.find("output.weight") == meta.weight_shapes.end()) {
            filter.insert("token_embd.weight");
        }
    }
    io::ParsedModel filtered;
    if (!stream_filtered_model_file(model_path, art.options.max_ctx, &filter, needs_zero, filtered, out_err)) {
        return false;
    }
    return impl_->start_with_filtered(art, std::move(filtered), listen_host, listen_port, preferred_backend, out_err);
}

void BackgroundSlaveServer::stop() {
    if (impl_) impl_->stop();
}

bool BackgroundSlaveServer::is_running() const noexcept {
    return impl_ && impl_->running.load(std::memory_order_acquire);
}

bool BackgroundSlaveServer::is_awaiting_weights() const noexcept {
    return impl_ && impl_->awaiting_weights.load(std::memory_order_acquire);
}

int BackgroundSlaveServer::bound_port() const noexcept {
    return impl_ ? impl_->port : 0;
}

SlaveRuntimeStats BackgroundSlaveServer::runtime_stats() const {
    if (!impl_) return SlaveRuntimeStats{};
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    return impl_->stats;
}

bool run_slave_server(const std::string& slave_artifact_path,
                      const std::string& model_path,
                      const std::string& listen_host,
                      int                listen_port,
                      const std::string& preferred_backend,
                      std::string*       out_err) {
    BackgroundSlaveServer srv;
    if (!srv.start_from_files(slave_artifact_path, model_path, listen_host, listen_port, preferred_backend, out_err)) {
        return false;
    }
    while (srv.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

// ============================================================================
// CompiledModelRunner Implementation
// ============================================================================
struct CompiledModelRunner::Impl {
    struct LocalWorkerSlot {
        std::string                    slave_id;
        SlaveWorkerEngine              engine;
        LockFreeActivationRing<32>     inbox;
        std::thread                    worker_thread;
        int                            first_op_begin = 0;
        int                            last_op_end    = 0;
    };

    struct TcpWorkerSlot {
        std::string                    slave_id;
        std::string                    host;
        int                            port    = 0;
        int                            sock_fd = -1;
        SlaveRuntimeStats              remote_stats;
        LockFreeActivationRing<32>     inbox;
        std::thread                    worker_thread;
    };

    bool                                        initialized = false;
    std::string                                 last_err;
    AotArtifact                                 art;
    ModelConfig                                 cfg;
    VocabData                                   vocab;
    ByteBpeTokenizer                            tokenizer;
    bool                                        profiling_enabled = false;
    std::mutex                                  telemetry_mu;
    std::vector<RunnerStepTelemetry>            collected_telemetry;
    std::mutex                                  exec_mu;

    // Mode 1: Single-device direct execution (SingleGpu OR unsplit Master)
    bool                                        use_direct_single = true;
    std::unique_ptr<Backend>                    single_backend;
    TensorShapeMap                              single_loaded_shapes;
    size_t                                      single_weight_bytes = 0;

    // Mode 2: Threaded GpuCpu lock-free ring pipeline
    std::vector<SlaveSpec>                      active_stages;
    std::vector<std::unique_ptr<LocalWorkerSlot>> local_workers;
    std::vector<int>                            stage_to_worker;
    LockFreeActivationRing<32>                  completion_ring;

    // Mode 3: TCP MultiMachine socket pipeline
    std::vector<std::unique_ptr<TcpWorkerSlot>> tcp_workers;
    std::string                                 pending_stream_model_path;

    ~Impl() { shutdown_workers(); }

    void shutdown_workers() {
        for (auto& w : local_workers) {
            if (w && w->worker_thread.joinable()) {
                ActivationPacket quit;
                quit.cmd = ActivationPacket::Cmd::Shutdown;
                w->inbox.push_blocking(std::move(quit));
            }
        }
        for (auto& w : local_workers) {
            if (w && w->worker_thread.joinable()) w->worker_thread.join();
        }
        local_workers.clear();

        for (auto& tw : tcp_workers) {
            if (tw && tw->worker_thread.joinable()) {
                ActivationPacket quit;
                quit.cmd = ActivationPacket::Cmd::Shutdown;
                tw->inbox.push_blocking(std::move(quit));
            }
        }
        for (auto& tw : tcp_workers) {
            if (tw && tw->worker_thread.joinable()) tw->worker_thread.join();
#ifndef _WIN32
            if (tw && tw->sock_fd >= 0) {
                ::close(tw->sock_fd);
                tw->sock_fd = -1;
            }
#endif
        }
        tcp_workers.clear();
        active_stages.clear();
        stage_to_worker.clear();
    }

    void route_next_or_complete(ActivationPacket&& pkt, bool is_tcp) {
        if (!pkt.ok || pkt.stage_idx >= static_cast<int>(active_stages.size())) {
            completion_ring.push_blocking(std::move(pkt));
            return;
        }
        const int widx = stage_to_worker[static_cast<size_t>(pkt.stage_idx)];
        if (is_tcp) {
            tcp_workers[static_cast<size_t>(widx)]->inbox.push_blocking(std::move(pkt));
        } else {
            local_workers[static_cast<size_t>(widx)]->inbox.push_blocking(std::move(pkt));
        }
    }

    void start_local_worker_thread(size_t worker_idx) {
        auto* slot = local_workers[worker_idx].get();
        slot->worker_thread = std::thread([this, slot]() {
            ActivationPacket pkt;
            for (;;) {
                slot->inbox.pop_blocking(pkt);
                if (pkt.cmd == ActivationPacket::Cmd::Shutdown) break;
                if (pkt.cmd == ActivationPacket::Cmd::ResetCaches) {
                    slot->engine.reset_caches();
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }
                if (pkt.cmd == ActivationPacket::Cmd::TruncateCaches) {
                    slot->engine.truncate_caches(pkt.n_past);
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }
                const auto& stg = active_stages[static_cast<size_t>(pkt.stage_idx)];
                std::unordered_map<std::string, std::vector<float>> next_slots;
                std::string err;
                slot->engine.set_profiling_enabled(profiling_enabled);
                pkt.ok = slot->engine.execute_stage_by_bounds(
                    stg.op_begin, stg.op_end, pkt.tokens, pkt.n_past, pkt.is_prefill,
                    pkt.slots, next_slots, profiling_enabled ? &pkt.telemetry : nullptr, &err);
                if (!pkt.ok) {
                    pkt.err = std::move(err);
                } else {
                    pkt.slots = std::move(next_slots);
                    pkt.stage_idx += 1;
                }
                route_next_or_complete(std::move(pkt), /*is_tcp=*/false);
            }
        });
    }

    void start_tcp_worker_thread(size_t worker_idx) {
        auto* slot = tcp_workers[worker_idx].get();
        slot->worker_thread = std::thread([this, slot]() {
            ActivationPacket pkt;
            for (;;) {
                slot->inbox.pop_blocking(pkt);
                if (pkt.cmd == ActivationPacket::Cmd::Shutdown) break;
#ifndef _WIN32
                if (pkt.cmd == ActivationPacket::Cmd::ResetCaches) {
                    SlaveRpcOp rop{};
                    uint8_t rf = 0;
                    std::vector<uint8_t> rbuf;
                    pkt.ok = send_rpc_frame(slot->sock_fd, SlaveRpcOp::ResetCaches, 0, {}) &&
                             recv_rpc_frame(slot->sock_fd, rop, rf, rbuf);
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }
                if (pkt.cmd == ActivationPacket::Cmd::TruncateCaches) {
                    std::vector<uint8_t> req;
                    put_i32(req, pkt.n_past);
                    SlaveRpcOp rop{};
                    uint8_t rf = 0;
                    std::vector<uint8_t> rbuf;
                    pkt.ok = send_rpc_frame(slot->sock_fd, SlaveRpcOp::TruncateCaches, 0, req) &&
                             recv_rpc_frame(slot->sock_fd, rop, rf, rbuf);
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }

                const auto& stg = active_stages[static_cast<size_t>(pkt.stage_idx)];
                std::vector<uint8_t> req;
                put_i32(req, stg.op_begin);
                put_i32(req, stg.op_end);
                put_i32(req, pkt.n_past);
                if (stg.op_begin == 0) {
                    put_u32(req, static_cast<uint32_t>(pkt.tokens.size()));
                    if (!pkt.tokens.empty()) {
                        const size_t o = req.size();
                        req.resize(o + pkt.tokens.size() * 4u);
                        std::memcpy(req.data() + o, pkt.tokens.data(), pkt.tokens.size() * 4u);
                    }
                } else {
                    put_u32(req, 0u);
                }
                const auto t_req0 = std::chrono::steady_clock::now();
                const bool want_16bit = rpc_fp16_compression_enabled();
                float req_absmax = 0.0f;
                const WireActDType req_wire_dt = select_wire_dtype(pkt.slots, want_16bit, &req_absmax);
                const size_t req_elem_b = (req_wire_dt == WireActDType::FP32) ? sizeof(float) : sizeof(uint16_t);
                size_t est_req_bytes = 32 + ((stg.op_begin == 0) ? (pkt.tokens.size() * 4u) : 0u);
                for (const auto& [sn, sv] : pkt.slots) {
                    est_req_bytes += 12 + sn.size() + sv.size() * req_elem_b;
                }
                req.reserve(est_req_bytes);
                put_u32(req, static_cast<uint32_t>(pkt.slots.size()));
                for (const auto& [sn, sv] : pkt.slots) {
                    put_slot_tensor(req, sn, sv, req_wire_dt);
                }

                const uint8_t flags = static_cast<uint8_t>(
                    (pkt.is_prefill ? kRpcFlagPrefill : 0u) |
                    (profiling_enabled ? kRpcFlagTelemetry : 0u) |
                    wire_dtype_flag(req_wire_dt) |
                    (want_16bit ? kRpcFlagWantFp16 : 0u));
                SlaveRpcOp rop{};
                uint8_t rflags = 0;
                std::vector<uint8_t> resp;
                const auto t_rpc0 = std::chrono::steady_clock::now();
                if (!send_rpc_frame(slot->sock_fd, SlaveRpcOp::RunStage, flags, req) ||
                    !recv_rpc_frame(slot->sock_fd, rop, rflags, resp) || resp.empty()) {
                    pkt.ok  = false;
                    pkt.err = "TCP RPC transport failure communicating with '" + slot->slave_id + "'";
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }
                const auto t_rpc1 = std::chrono::steady_clock::now();

                size_t off = 1;
                if (resp[0] == 0u) {
                    pkt.ok = false;
                    (void)get_str(resp.data(), resp.size(), off, pkt.err);
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }

                uint64_t us_bits = 0;
                uint32_t n_out   = 0;
                bool ok = get_u64(resp.data(), resp.size(), off, us_bits) &&
                          get_u32(resp.data(), resp.size(), off, n_out);
                double stage_us = 0.0;
                std::memcpy(&stage_us, &us_bits, 8);

                const WireActDType resp_wire_dt = decode_wire_dtype(rflags);
                std::unordered_map<std::string, std::vector<float>> next_slots;
                for (uint32_t i = 0; ok && i < n_out; ++i) {
                    std::string sn;
                    std::vector<float> vec;
                    if (!get_slot_tensor(resp.data(), resp.size(), off, resp_wire_dt, sn, vec)) {
                        ok = false;
                        break;
                    }
                    next_slots.emplace(std::move(sn), std::move(vec));
                }
                const auto t_dec1 = std::chrono::steady_clock::now();
                if (ok && rpc_trace_enabled()) {
                    const double enc_ms = std::chrono::duration<double, std::milli>(t_rpc0 - t_req0).count();
                    const double rpc_ms = std::chrono::duration<double, std::milli>(t_rpc1 - t_rpc0).count();
                    const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_rpc1).count();
                    std::fprintf(stderr,
                                 "[MASTER-RPC] slave=%s op=[%d,%d) prefill=%d req=%zuB(%s) resp=%zuB(%s) stage_ms=%.2f rpc_ms=%.2f enc_ms=%.2f dec_ms=%.2f\n",
                                 slot->slave_id.c_str(), stg.op_begin, stg.op_end, pkt.is_prefill ? 1 : 0,
                                 req.size(), wire_dtype_name(req_wire_dt), resp.size(), wire_dtype_name(resp_wire_dt),
                                 stage_us / 1000.0, rpc_ms, enc_ms, dec_ms);
                }

                if (!ok) {
                    pkt.ok  = false;
                    pkt.err = "Malformed OP_RUN_STAGE response from '" + slot->slave_id + "'";
                    completion_ring.push_blocking(std::move(pkt));
                    continue;
                }

                if (profiling_enabled) {
                    RunnerStepTelemetry rt;
                    rt.step_idx   = pkt.stage_idx;
                    rt.op_begin   = stg.op_begin;
                    rt.op_end     = stg.op_end;
                    rt.phase      = pkt.is_prefill ? "prefill" : "decode";
                    rt.slave_id   = slot->slave_id;
                    rt.step_kind  = "RemoteStage";
                    rt.latency_us = stage_us;
                    pkt.telemetry.push_back(std::move(rt));
                }

                pkt.slots      = std::move(next_slots);
                pkt.stage_idx += 1;
                route_next_or_complete(std::move(pkt), /*is_tcp=*/true);
#else
                pkt.ok  = false;
                pkt.err = "TCP MultiMachine unsupported on Windows";
                completion_ring.push_blocking(std::move(pkt));
#endif
            }
        });
    }
};

CompiledModelRunner::CompiledModelRunner() : impl_(std::make_unique<Impl>()) {}
CompiledModelRunner::~CompiledModelRunner() = default;
CompiledModelRunner::CompiledModelRunner(CompiledModelRunner&&) noexcept            = default;
CompiledModelRunner& CompiledModelRunner::operator=(CompiledModelRunner&&) noexcept = default;

bool CompiledModelRunner::init_from_artifacts(const AotArtifact&              primary_artifact,
                                              const std::vector<AotArtifact>& slave_artifacts,
                                              const io::ParsedModel&          parsed_model,
                                              const CompiledRunnerOptions&    opts,
                                              std::unique_ptr<Backend>        custom_primary,
                                              std::unique_ptr<Backend>        custom_secondary) {
    impl_->shutdown_workers();
    impl_->initialized = false;
    impl_->last_err.clear();
    impl_->collected_telemetry.clear();

    impl_->art               = primary_artifact;
    impl_->cfg               = parsed_model.cfg;
    impl_->cfg.merge_from(primary_artifact.manifest.model_config, /*overwrite=*/false);
    if (primary_artifact.options.max_ctx > 0) {
        impl_->cfg.set("n_ctx", primary_artifact.options.max_ctx);
    }
    impl_->vocab             = parsed_model.vocab;
    impl_->tokenizer.init(impl_->vocab);
    impl_->profiling_enabled = opts.enable_profiling;

    const std::string stream_model_path = std::move(impl_->pending_stream_model_path);
    impl_->pending_stream_model_path.clear();

    // 1. MultiMachine TCP Master Mode
    if (primary_artifact.compile_mode == CompileMode::MultiMachine &&
        primary_artifact.role == ArtifactRole::Master &&
        primary_artifact.topology.is_split_active) {
#ifndef _WIN32
        impl_->use_direct_single = false;
        impl_->active_stages.clear();
        for (const auto& s : primary_artifact.topology.slaves) {
            if (s.op_begin < s.op_end) impl_->active_stages.push_back(s);
        }
        if (impl_->active_stages.empty()) {
            impl_->last_err = "MultiMachine Master artifact has 0 non-empty slave stages";
            return false;
        }

        std::unordered_map<std::string, int> sid_to_worker;
        for (size_t si = 0; si < impl_->active_stages.size(); ++si) {
            const auto& stg = impl_->active_stages[si];
            const std::string ep = (si < opts.slave_endpoint_overrides.size() && !opts.slave_endpoint_overrides[si].empty())
                                       ? opts.slave_endpoint_overrides[si]
                                       : stg.target_machine;
            auto it = sid_to_worker.find(stg.slave_id);
            if (it == sid_to_worker.end()) {
                std::string host;
                int port = 0;
                if (!parse_host_port(ep, host, port)) {
                    impl_->last_err = "Invalid TCP slave endpoint '" + ep + "' for '" + stg.slave_id + "'";
                    impl_->shutdown_workers();
                    return false;
                }
                const int fd = connect_tcp_endpoint(host, port, &impl_->last_err);
                if (fd < 0) {
                    impl_->shutdown_workers();
                    return false;
                }
                auto tw       = std::make_unique<Impl::TcpWorkerSlot>();
                tw->slave_id  = stg.slave_id;
                tw->host      = host;
                tw->port      = port;
                tw->sock_fd   = fd;

                // Fetch remote slave runtime stats
                SlaveRpcOp rop{};
                uint8_t rf = 0;
                std::vector<uint8_t> rbuf;
                if (send_rpc_frame(fd, SlaveRpcOp::GetStats, 0, {}) &&
                    recv_rpc_frame(fd, rop, rf, rbuf)) {
                    size_t off = 0;
                    (void)deserialize_slave_stats(rbuf.data(), rbuf.size(), off, tw->remote_stats);
                }

                const int widx = static_cast<int>(impl_->tcp_workers.size());
                sid_to_worker[stg.slave_id] = widx;
                impl_->tcp_workers.push_back(std::move(tw));
                impl_->stage_to_worker.push_back(widx);
            } else {
                impl_->stage_to_worker.push_back(it->second);
            }
        }

        // Zero-download weight streaming: if any remote slave reports loaded_weight_count == 0,
        // stream ONLY that slave's assigned weight shard from Master over TCP in a single bounded-RAM pass!
        std::vector<size_t> slaves_needing_weights;
        for (size_t wi = 0; wi < impl_->tcp_workers.size(); ++wi) {
            if (impl_->tcp_workers[wi]->remote_stats.loaded_weight_count == 0) {
                slaves_needing_weights.push_back(wi);
            }
        }

        if (!slaves_needing_weights.empty()) {
            const auto t_stream0 = std::chrono::steady_clock::now();
            std::string eff_stream_path = stream_model_path;
            if (eff_stream_path.empty() && !primary_artifact.manifest.model_path_hint.empty()) {
                std::error_code ec;
                if (std::filesystem::exists(primary_artifact.manifest.model_path_hint, ec)) {
                    eff_stream_path = primary_artifact.manifest.model_path_hint;
                }
            }
            const bool have_mem_tensors = std::any_of(
                parsed_model.tensors.begin(), parsed_model.tensors.end(),
                [](const io::RawTensorData& rt) { return !rt.bytes.empty(); });
            std::error_code f_ec;
            const bool have_disk_model = !eff_stream_path.empty() && std::filesystem::exists(eff_stream_path, f_ec);
            if (!have_mem_tensors && !have_disk_model) {
                impl_->last_err = "Remote slave '" + impl_->tcp_workers[slaves_needing_weights[0]]->slave_id +
                                  "' has 0 loaded weights (awaiting_weights), but master has no local model file to stream";
                impl_->shutdown_workers();
                return false;
            }

            const bool output_tied_to_embd = !parsed_model.weight_shapes.empty() &&
                                             (parsed_model.weight_shapes.find("output.weight") == parsed_model.weight_shapes.end());

            std::vector<std::unordered_set<std::string>> slave_allowed(slaves_needing_weights.size());
            std::vector<bool>                            slave_needs_zero(slaves_needing_weights.size(), false);
            std::vector<size_t>                          slave_sent_count(slaves_needing_weights.size(), 0);
            std::vector<size_t>                          slave_sent_bytes(slaves_needing_weights.size(), 0);

            for (size_t k = 0; k < slaves_needing_weights.size(); ++k) {
                const auto& tw = impl_->tcp_workers[slaves_needing_weights[k]];
                auto& allow    = slave_allowed[k];
                for (const auto& stg : impl_->active_stages) {
                    if (stg.slave_id == tw->slave_id) {
                        allow.insert(stg.assigned_weights.begin(), stg.assigned_weights.end());
                        if (stg.op_begin > 0) slave_needs_zero[k] = true;
                    }
                }
                for (const auto& sa : slave_artifacts) {
                    if (sa.self_slave.slave_id == tw->slave_id) {
                        allow.insert(sa.self_slave.assigned_weights.begin(), sa.self_slave.assigned_weights.end());
                    }
                }
                if (output_tied_to_embd && allow.count("output.weight")) {
                    allow.insert("token_embd.weight");
                }

                // 1) PushWeightsBegin
                std::vector<uint8_t> begin_req;
                serialize_push_weights_begin(parsed_model.format, impl_->cfg, impl_->vocab, slave_needs_zero[k], begin_req);
                SlaveRpcOp rop{};
                uint8_t rf = 0;
                std::vector<uint8_t> rbuf;
                if (!send_rpc_frame(tw->sock_fd, SlaveRpcOp::PushWeightsBegin, 0, begin_req) ||
                    !recv_rpc_frame(tw->sock_fd, rop, rf, rbuf) || rbuf.empty() || rbuf[0] != 1u) {
                    std::string rerr;
                    if (rbuf.size() > 1) {
                        size_t o = 1;
                        (void)get_str(rbuf.data(), rbuf.size(), o, rerr);
                    }
                    impl_->last_err = "PushWeightsBegin failed on slave '" + tw->slave_id + "'" +
                                      (rerr.empty() ? "" : (": " + rerr));
                    impl_->shutdown_workers();
                    return false;
                }
            }

            // 2) PushWeightsTensor (1 tensor per RPC frame -> strictly bounded host memory!)
            std::vector<uint8_t> tensor_buf;
            std::string stream_rpc_err;
            auto dispatch_tensor = [&](const io::RawTensorData& rt) -> bool {
                bool any_needed = false;
                for (size_t k = 0; k < slaves_needing_weights.size(); ++k) {
                    if (slave_allowed[k].count(rt.name)) {
                        any_needed = true;
                        break;
                    }
                }
                if (!any_needed) return true;

                serialize_push_weights_tensor(rt, tensor_buf);
                const size_t raw_bytes = rt.bytes.size() + rt.mlx_affine.scales.size() + rt.mlx_affine.biases.size() +
                                         (rt.fp8_quant.enabled ? (rt.fp8_quant.scale_f16.size() * sizeof(uint16_t)) : 0u);
                for (size_t k = 0; k < slaves_needing_weights.size(); ++k) {
                    if (!slave_allowed[k].count(rt.name)) continue;
                    const auto& tw = impl_->tcp_workers[slaves_needing_weights[k]];
                    SlaveRpcOp rop{};
                    uint8_t rf = 0;
                    std::vector<uint8_t> rbuf;
                    if (!send_rpc_frame(tw->sock_fd, SlaveRpcOp::PushWeightsTensor, 0, tensor_buf) ||
                        !recv_rpc_frame(tw->sock_fd, rop, rf, rbuf) || rbuf.empty() || rbuf[0] != 1u) {
                        std::string rerr;
                        if (rbuf.size() > 1) {
                            size_t o = 1;
                            (void)get_str(rbuf.data(), rbuf.size(), o, rerr);
                        }
                        stream_rpc_err = "PushWeightsTensor failed for '" + rt.name + "' on slave '" + tw->slave_id + "'" +
                                         (rerr.empty() ? "" : (": " + rerr));
                        return false;
                    }
                    slave_sent_count[k] += 1;
                    slave_sent_bytes[k] += raw_bytes;
                }
                if (tensor_buf.capacity() > (16ULL * 1024ULL * 1024ULL)) {
                    std::vector<uint8_t>().swap(tensor_buf);
                }
                return true;
            };

            bool stream_ok = true;
            if (have_mem_tensors) {
                for (const auto& rt : parsed_model.tensors) {
                    if (!dispatch_tensor(rt)) {
                        stream_ok = false;
                        break;
                    }
                }
            } else {
                ModelConfig    s_cfg;
                VocabData      s_vocab;
                TensorShapeMap s_shapes;
                std::string    s_err;
                stream_ok = io::load_model_file_streaming(
                    eff_stream_path,
                    primary_artifact.options.max_ctx,
                    s_cfg,
                    s_vocab,
                    s_shapes,
                    [&](io::RawTensorData&& rt) -> bool { return dispatch_tensor(rt); },
                    &s_err);
                if (!stream_ok && stream_rpc_err.empty()) {
                    stream_rpc_err = "Failed streaming local weights from '" + eff_stream_path + "': " + s_err;
                }
            }
            if (!stream_ok) {
                impl_->last_err = stream_rpc_err.empty() ? "Failed streaming shard weights to remote slave" : stream_rpc_err;
                impl_->shutdown_workers();
                return false;
            }

            // 3) PushWeightsCommit
            for (size_t k = 0; k < slaves_needing_weights.size(); ++k) {
                auto& tw = impl_->tcp_workers[slaves_needing_weights[k]];
                SlaveRpcOp rop{};
                uint8_t rf = 0;
                std::vector<uint8_t> rbuf;
                if (!send_rpc_frame(tw->sock_fd, SlaveRpcOp::PushWeightsCommit, 0, {}) ||
                    !recv_rpc_frame(tw->sock_fd, rop, rf, rbuf) || rbuf.empty() || rbuf[0] != 1u) {
                    std::string rerr;
                    if (rbuf.size() > 1) {
                        size_t o = 1;
                        (void)get_str(rbuf.data(), rbuf.size(), o, rerr);
                    }
                    impl_->last_err = "PushWeightsCommit failed on slave '" + tw->slave_id + "'" +
                                      (rerr.empty() ? "" : (": " + rerr));
                    impl_->shutdown_workers();
                    return false;
                }
                size_t off = 1;
                (void)deserialize_slave_stats(rbuf.data(), rbuf.size(), off, tw->remote_stats);
                const auto t_now = std::chrono::steady_clock::now();
                const double elapsed_ms = std::chrono::duration<double, std::milli>(t_now - t_stream0).count();
                std::fprintf(stderr,
                             "[Multi-Machine] Streamed %zu shard weights (%.2f MiB) to slave %s:%d in %.1f ms (zero local download)\n",
                             slave_sent_count[k],
                             static_cast<double>(slave_sent_bytes[k]) / (1024.0 * 1024.0),
                             tw->host.c_str(),
                             tw->port,
                             elapsed_ms);
            }
        }

        for (size_t wi = 0; wi < impl_->tcp_workers.size(); ++wi) {
            impl_->start_tcp_worker_thread(wi);
        }
        impl_->initialized = true;
        return true;
#else
        impl_->last_err = "MultiMachine TCP mode requires POSIX sockets";
        return false;
#endif
    }

    // 2. Threaded GpuCpu Heterogeneous Mode (2 persistent worker threads + lock-free activation ring!)
    if (primary_artifact.compile_mode == CompileMode::GpuCpu &&
        primary_artifact.role == ArtifactRole::Master &&
        primary_artifact.topology.is_split_active) {
        impl_->use_direct_single = false;
        impl_->active_stages.clear();
        for (const auto& s : primary_artifact.topology.slaves) {
            if (s.op_begin < s.op_end) impl_->active_stages.push_back(s);
        }
        if (impl_->active_stages.empty()) {
            impl_->last_err = "GpuCpu Master artifact has 0 non-empty stages";
            return false;
        }

        auto find_slave_art = [&](const std::string& sid) -> AotArtifact {
            for (const auto& sa : slave_artifacts) {
                if (sa.self_slave.slave_id == sid) return sa;
            }
            // Synthesize slave artifact from Master if not separately provided
            AotArtifact syn = primary_artifact;
            syn.role        = ArtifactRole::Slave;
            syn.self_slave.slave_id   = sid;
            syn.self_slave.backend_id = (sid == "cpu-slave") ? "cpu" : primary_artifact.platform.primary_backend;
            std::set<std::string> ws;
            for (const auto& stg : impl_->active_stages) {
                if (stg.slave_id == sid) {
                    ws.insert(stg.assigned_weights.begin(), stg.assigned_weights.end());
                }
            }
            syn.self_slave.assigned_weights.assign(ws.begin(), ws.end());
            return syn;
        };

        // Group stages by unique slave_id (spawns persistent gpu-slave thread + cpu-slave thread)
        std::unordered_map<std::string, int> sid_to_worker;
        for (const auto& stg : impl_->active_stages) {
            if (sid_to_worker.count(stg.slave_id)) continue;

            std::vector<SlaveSpec> my_stages;
            int first_b = stg.op_begin;
            int last_e  = stg.op_end;
            bool needs_zero = false;
            for (const auto& s2 : impl_->active_stages) {
                if (s2.slave_id == stg.slave_id) {
                    my_stages.push_back(s2);
                    first_b = std::min(first_b, s2.op_begin);
                    last_e  = std::max(last_e, s2.op_end);
                    if (s2.op_begin > 0) needs_zero = true;
                }
            }

            AotArtifact sa = find_slave_art(stg.slave_id);
            if (!opts.preferred_backend.empty() && stg.slave_id != "cpu-slave") {
                sa.self_slave.backend_id = opts.preferred_backend;
            }
            io::ParsedModel filtered = filter_parsed_model(parsed_model, sa.self_slave.assigned_weights, needs_zero);

            std::unique_ptr<Backend> custom_b;
            if (stg.slave_id != "cpu-slave" && custom_primary) {
                custom_b = std::move(custom_primary);
            } else if (stg.slave_id == "cpu-slave" && custom_secondary) {
                custom_b = std::move(custom_secondary);
            }

            auto slot            = std::make_unique<Impl::LocalWorkerSlot>();
            slot->slave_id       = stg.slave_id;
            slot->first_op_begin = first_b;
            slot->last_op_end    = last_e;
            if (!slot->engine.init(sa, my_stages, filtered, std::move(custom_b), &impl_->last_err)) {
                impl_->shutdown_workers();
                return false;
            }

            const int widx = static_cast<int>(impl_->local_workers.size());
            sid_to_worker[stg.slave_id] = widx;
            impl_->local_workers.push_back(std::move(slot));
        }

        for (const auto& stg : impl_->active_stages) {
            impl_->stage_to_worker.push_back(sid_to_worker.at(stg.slave_id));
        }
        for (size_t wi = 0; wi < impl_->local_workers.size(); ++wi) {
            impl_->start_local_worker_thread(wi);
        }

        impl_->initialized = true;
        return true;
    }

    // 3. Direct Single-Device Mode (SingleGpu OR A1 Zero-Regression unsplit GpuCpu Master!)
    impl_->use_direct_single = true;
    const std::string target_bid = !opts.preferred_backend.empty()
                                       ? opts.preferred_backend
                                       : primary_artifact.platform.primary_backend;
    impl_->single_backend = custom_primary ? std::move(custom_primary)
                                           : instantiate_backend_by_id(target_bid);
    if (!impl_->single_backend) {
        impl_->last_err = "Failed to instantiate backend '" + target_bid + "'";
        return false;
    }

    ModelConfig loaded_cfg;
    VocabData   loaded_vocab;
    if (!impl_->single_backend->load_parsed_model(parsed_model, loaded_cfg, loaded_vocab, impl_->single_loaded_shapes)) {
        impl_->last_err = std::string("Backend '") + impl_->single_backend->name() + "' failed to load model weights";
        return false;
    }
    impl_->single_weight_bytes = 0;
    for (const auto& [_, sh] : impl_->single_loaded_shapes) {
        impl_->single_weight_bytes += sh.byte_size();
    }

    if (!impl_->single_backend->init_caches(impl_->art.decode_plan.compiled)) {
        impl_->last_err = std::string("Backend '") + impl_->single_backend->name() + "' failed to init KV caches";
        return false;
    }

    backend_set_profiling_compat(*impl_->single_backend, impl_->profiling_enabled);
    backend_set_schedule_compat(*impl_->single_backend, impl_->art.schedule.to_json().dump());
    impl_->initialized = true;
    return true;
}

bool CompiledModelRunner::init(const std::string&           artifact_path,
                               const std::string&           model_path_override,
                               const CompiledRunnerOptions& opts) {
    impl_->shutdown_workers();
    impl_->initialized = false;
    impl_->last_err.clear();

    AotArtifact primary;
    if (!load_aot_artifact(artifact_path, primary, &impl_->last_err)) {
        return false;
    }

    // Load sibling slave artifacts if Master
    std::vector<AotArtifact> slaves;
    if (primary.role == ArtifactRole::Master) {
        const std::filesystem::path master_dir = std::filesystem::path(artifact_path).parent_path();
        std::unordered_set<std::string> loaded_sids;
        for (const auto& stg : primary.topology.slaves) {
            if (stg.slave_artifact_path.empty() || loaded_sids.count(stg.slave_id)) continue;
            std::filesystem::path sp(stg.slave_artifact_path);
            if (sp.is_relative() && !master_dir.empty()) {
                sp = master_dir / sp;
            }
            std::error_code ec;
            if (std::filesystem::exists(sp, ec)) {
                AotArtifact sa;
                if (load_aot_artifact(sp.string(), sa, &impl_->last_err)) {
                    loaded_sids.insert(stg.slave_id);
                    slaves.push_back(std::move(sa));
                }
            }
        }
    }

    // Resolve model source: model_path_override -> bundled_weights_blob -> manifest.model_path_hint
    io::ParsedModel parsed;
    const std::string eff_model_path = !model_path_override.empty()
                                           ? model_path_override
                                           : primary.manifest.model_path_hint;

    if (!primary.bundled_weights_blob.empty() && model_path_override.empty()) {
        std::string err;
        if (!io::load_model_memory(primary.bundled_weights_blob.data(),
                                   primary.bundled_weights_blob.size(),
                                   primary.options.max_ctx,
                                   parsed,
                                   &err)) {
            impl_->last_err = "Failed to parse bundled weights in artifact: " + err;
            return false;
        }
    } else if (primary.compile_mode == CompileMode::MultiMachine &&
               primary.role == ArtifactRole::Master &&
               primary.topology.is_split_active) {
        // MultiMachine Master does NOT need to load GBs of weights on the master node — only header metadata + vocab!
        if (!eff_model_path.empty()) {
            std::string err;
            if (!io::inspect_model_metadata_file(eff_model_path, parsed, &err, /*include_vocab=*/true)) {
                impl_->last_err = "Failed to inspect model metadata '" + eff_model_path + "': " + err;
                return false;
            }
            if (opts.verify_manifest && !verify_model_manifest(primary.manifest, eff_model_path, &impl_->last_err)) {
                return false;
            }
        } else {
            parsed.cfg = primary.manifest.model_config;
        }
    } else if (primary.compile_mode == CompileMode::GpuCpu &&
               primary.role == ArtifactRole::Master &&
               primary.topology.is_split_active &&
               primary.bundled_weights_blob.empty()) {
        // Low-RAM Per-Slave Streaming Load: inspect metadata only (~0 MB RAM), then stream each
        // local worker's assigned_weights sequentially and release host buffers immediately after
        // slot->engine.init(...) so peak host RAM stays minimal (zero full-model RAM duplication!).
        if (eff_model_path.empty()) {
            impl_->last_err = "Model path not specified and manifest.model_path_hint is empty";
            return false;
        }
        if (opts.verify_manifest && !verify_model_manifest(primary.manifest, eff_model_path, &impl_->last_err)) {
            return false;
        }
        std::string meta_err;
        if (!io::inspect_model_metadata_file(eff_model_path, parsed, &meta_err)) {
            impl_->last_err = "Failed to inspect model metadata '" + eff_model_path + "': " + meta_err;
            return false;
        }

        impl_->collected_telemetry.clear();
        impl_->art               = primary;
        impl_->cfg               = parsed.cfg;
        impl_->cfg.merge_from(primary.manifest.model_config, /*overwrite=*/false);
        if (primary.options.max_ctx > 0) {
            impl_->cfg.set("n_ctx", primary.options.max_ctx);
        }
        impl_->vocab             = parsed.vocab;
        impl_->tokenizer.init(impl_->vocab);
        impl_->profiling_enabled = opts.enable_profiling;
        impl_->use_direct_single = false;
        impl_->active_stages.clear();
        for (const auto& s : primary.topology.slaves) {
            if (s.op_begin < s.op_end) impl_->active_stages.push_back(s);
        }
        if (impl_->active_stages.empty()) {
            impl_->last_err = "GpuCpu Master artifact has 0 non-empty stages";
            return false;
        }

        auto find_slave_art = [&](const std::string& sid) -> AotArtifact {
            for (const auto& sa : slaves) {
                if (sa.self_slave.slave_id == sid) return sa;
            }
            AotArtifact syn = primary;
            syn.role        = ArtifactRole::Slave;
            syn.self_slave.slave_id   = sid;
            syn.self_slave.backend_id = (sid == "cpu-slave") ? "cpu" : primary.platform.primary_backend;
            std::set<std::string> ws;
            for (const auto& stg : impl_->active_stages) {
                if (stg.slave_id == sid) {
                    ws.insert(stg.assigned_weights.begin(), stg.assigned_weights.end());
                }
            }
            syn.self_slave.assigned_weights.assign(ws.begin(), ws.end());
            return syn;
        };

        const bool output_tied_to_embd = (parsed.weight_shapes.find("output.weight") == parsed.weight_shapes.end());
        // Stream non-CPU (GPU) workers first so their temporary host buffers are released before
        // CPU workers allocate permanent host weight memory (minimizes peak RSS on RAM-constrained hosts).
        std::vector<std::string> unique_sids;
        {
            std::unordered_set<std::string> seen_sids;
            for (const auto& stg : impl_->active_stages) {
                if (seen_sids.insert(stg.slave_id).second) unique_sids.push_back(stg.slave_id);
            }
            std::stable_sort(unique_sids.begin(), unique_sids.end(),
                             [](const std::string& a, const std::string& b) {
                                 const bool a_cpu = (a == "cpu-slave");
                                 const bool b_cpu = (b == "cpu-slave");
                                 return !a_cpu && b_cpu;
                             });
        }

        std::unordered_map<std::string, int> sid_to_worker;
        for (const std::string& sid : unique_sids) {
            std::vector<SlaveSpec> my_stages;
            int  first_b    = 0;
            int  last_e     = 0;
            bool first_hit  = true;
            bool needs_zero = false;
            for (const auto& s2 : impl_->active_stages) {
                if (s2.slave_id == sid) {
                    my_stages.push_back(s2);
                    first_b = first_hit ? s2.op_begin : std::min(first_b, s2.op_begin);
                    last_e  = first_hit ? s2.op_end   : std::max(last_e, s2.op_end);
                    first_hit = false;
                    if (s2.op_begin > 0) needs_zero = true;
                }
            }

            AotArtifact sa = find_slave_art(sid);
            if (!opts.preferred_backend.empty() && sid != "cpu-slave") {
                sa.self_slave.backend_id = opts.preferred_backend;
            }

            std::unordered_set<std::string> slave_filter(
                sa.self_slave.assigned_weights.begin(),
                sa.self_slave.assigned_weights.end());
            if (output_tied_to_embd && slave_filter.count("output.weight")) {
                slave_filter.insert("token_embd.weight");
            }

            auto slot            = std::make_unique<Impl::LocalWorkerSlot>();
            slot->slave_id       = sid;
            slot->first_op_begin = first_b;
            slot->last_op_end    = last_e;

            {
                io::ParsedModel filtered;
                if (!stream_filtered_model_file(eff_model_path,
                                                primary.options.max_ctx,
                                                &slave_filter,
                                                needs_zero,
                                                filtered,
                                                &impl_->last_err)) {
                    impl_->shutdown_workers();
                    return false;
                }
                if (impl_->vocab.tokens.empty() && !filtered.vocab.tokens.empty()) {
                    impl_->vocab = filtered.vocab;
                    impl_->tokenizer.init(impl_->vocab);
                    impl_->cfg.merge_from(filtered.cfg, /*overwrite=*/false);
                }
                if (!slot->engine.init(sa, my_stages, filtered, nullptr, &impl_->last_err)) {
                    impl_->shutdown_workers();
                    return false;
                }
                // Explicitly drop filtered host weight buffers before streaming the next slave!
                filtered = io::ParsedModel{};
#if defined(__GLIBC__)
                ::malloc_trim(0);
#endif
            }

            const int widx = static_cast<int>(impl_->local_workers.size());
            sid_to_worker[sid] = widx;
            impl_->local_workers.push_back(std::move(slot));
        }

        for (const auto& stg : impl_->active_stages) {
            impl_->stage_to_worker.push_back(sid_to_worker.at(stg.slave_id));
        }
        for (size_t wi = 0; wi < impl_->local_workers.size(); ++wi) {
            impl_->start_local_worker_thread(wi);
        }

        impl_->initialized = true;
        if (!eff_model_path.empty()) {
            std::error_code ec;
            if (std::filesystem::is_directory(eff_model_path, ec)) {
                (void)(impl_->tokenizer.load_tiktoken(eff_model_path) ||
                       impl_->tokenizer.load_hf_tokenizer_json(eff_model_path));
            } else if (impl_->vocab.tokens.empty() && !std::filesystem::path(eff_model_path).parent_path().empty()) {
                (void)impl_->tokenizer.load_hf_tokenizer_json(
                    std::filesystem::path(eff_model_path).parent_path().string());
            }
        }
        return true;
    } else {
        if (eff_model_path.empty()) {
            impl_->last_err = "Model path not specified and manifest.model_path_hint is empty";
            return false;
        }
        if (opts.verify_manifest && !verify_model_manifest(primary.manifest, eff_model_path, &impl_->last_err)) {
            return false;
        }
        if (!stream_filtered_model_file(eff_model_path, primary.options.max_ctx, nullptr, false, parsed, &impl_->last_err)) {
            return false;
        }
    }

    impl_->pending_stream_model_path = eff_model_path;
    const bool ok = init_from_artifacts(primary, slaves, parsed, opts);
    if (ok && !eff_model_path.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(eff_model_path, ec)) {
            (void)(impl_->tokenizer.load_tiktoken(eff_model_path) ||
                   impl_->tokenizer.load_hf_tokenizer_json(eff_model_path));
        } else if (impl_->vocab.tokens.empty() && !std::filesystem::path(eff_model_path).parent_path().empty()) {
            (void)impl_->tokenizer.load_hf_tokenizer_json(
                std::filesystem::path(eff_model_path).parent_path().string());
        }
    }
    return ok;
}

bool CompiledModelRunner::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

const std::string& CompiledModelRunner::last_error() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->last_err : kEmpty;
}

const AotArtifact& CompiledModelRunner::artifact() const noexcept {
    return impl_->art;
}

const ModelConfig& CompiledModelRunner::config() const noexcept {
    return impl_->cfg;
}

const ByteBpeTokenizer& CompiledModelRunner::tokenizer() const noexcept {
    return impl_->tokenizer;
}

const char* CompiledModelRunner::backend_name() const noexcept {
    if (!impl_ || !impl_->initialized) return "NONE";
    if (impl_->use_direct_single && impl_->single_backend) {
        return impl_->single_backend->name();
    }
    if (impl_->art.compile_mode == CompileMode::MultiMachine) return "MULTI-MACHINE-TCP";
    return "GPU-CPU-PIPELINE";
}

std::vector<int32_t> CompiledModelRunner::encode(const String& text) const {
    auto ids = impl_->tokenizer.encode(text);
    const bool want_bos = impl_->cfg.get_bool("tokenizer.ggml.add_bos_token", false) ||
                          (impl_->cfg.get_int("tokenizer.ggml.add_bos_token", 0) != 0);
    if (want_bos) {
        const int bos_id = impl_->cfg.get_int("bos_id", -1);
        if (bos_id >= 0 && !ids.empty() && ids.front() != bos_id) {
            ids.insert(ids.begin(), bos_id);
        }
    }
    return ids;
}

String CompiledModelRunner::decode_token(int32_t token_id) const {
    return impl_->tokenizer.decode_token(token_id);
}

int CompiledModelRunner::vocab_size() const noexcept {
    const int nv = impl_->cfg.get_int("n_vocab", 0);
    if (nv > 0) return nv;
    if (impl_->art.manifest.vocab_size > 0) return impl_->art.manifest.vocab_size;
    return static_cast<int>(impl_->vocab.tokens.size());
}

bool CompiledModelRunner::is_stop_token(int32_t token_id) const noexcept {
    const int eos_id = impl_->cfg.get_int("eos_id", 151645);
    const int bos_id = impl_->cfg.get_int("bos_id", 151643);
    if (token_id == eos_id || token_id == bos_id) return true;
    for (int32_t e : impl_->art.decode_plan.compiled.eos_ids) {
        if (token_id == e) return true;
    }
    const auto cfg_eos = impl_->cfg.get_int_vec("eos_ids");
    return std::find(cfg_eos.begin(), cfg_eos.end(), token_id) != cfg_eos.end();
}

std::vector<std::string> CompiledModelRunner::llm_end_flags() const {
    std::vector<std::string> flags = impl_->art.decode_plan.compiled.ir.llm_end_flags;
    for (const auto& s : impl_->cfg.get_str_vec("llm_end_flags")) {
        if (!s.empty() && std::find(flags.begin(), flags.end(), s) == flags.end()) {
            flags.push_back(s);
        }
    }
    return flags;
}

void CompiledModelRunner::reset_caches() {
    if (!impl_ || !impl_->initialized) return;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (impl_->use_direct_single) {
        if (impl_->single_backend) impl_->single_backend->reset_caches();
        return;
    }
    const size_t nw = !impl_->local_workers.empty() ? impl_->local_workers.size() : impl_->tcp_workers.size();
    for (size_t i = 0; i < nw; ++i) {
        ActivationPacket pkt;
        pkt.cmd = ActivationPacket::Cmd::ResetCaches;
        if (!impl_->local_workers.empty()) impl_->local_workers[i]->inbox.push_blocking(std::move(pkt));
        else                               impl_->tcp_workers[i]->inbox.push_blocking(std::move(pkt));
    }
    for (size_t i = 0; i < nw; ++i) {
        ActivationPacket ack;
        impl_->completion_ring.pop_blocking(ack);
    }
}

void CompiledModelRunner::truncate_caches(int n_past) {
    if (!impl_ || !impl_->initialized) return;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (impl_->use_direct_single) {
        if (impl_->single_backend) impl_->single_backend->truncate_caches(n_past);
        return;
    }
    const size_t nw = !impl_->local_workers.empty() ? impl_->local_workers.size() : impl_->tcp_workers.size();
    for (size_t i = 0; i < nw; ++i) {
        ActivationPacket pkt;
        pkt.cmd    = ActivationPacket::Cmd::TruncateCaches;
        pkt.n_past = n_past;
        if (!impl_->local_workers.empty()) impl_->local_workers[i]->inbox.push_blocking(std::move(pkt));
        else                               impl_->tcp_workers[i]->inbox.push_blocking(std::move(pkt));
    }
    for (size_t i = 0; i < nw; ++i) {
        ActivationPacket ack;
        impl_->completion_ring.pop_blocking(ack);
    }
}

bool CompiledModelRunner::forward_tokens(const std::vector<int32_t>& tokens,
                                         int                         n_past,
                                         std::vector<float>&         out_logits) {
    if (!impl_ || !impl_->initialized || tokens.empty()) return false;
    std::vector<std::vector<float>> batch_out;
    if (!forward_pipeline_batch({tokens}, {n_past}, batch_out) || batch_out.empty()) {
        return false;
    }
    out_logits = std::move(batch_out[0]);
    return !out_logits.empty();
}

bool CompiledModelRunner::forward_pipeline_batch(const std::vector<std::vector<int32_t>>& batch_tokens,
                                                 const std::vector<int>&                  batch_n_past,
                                                 std::vector<std::vector<float>>&         out_batch_logits) {
    out_batch_logits.clear();
    if (!impl_ || !impl_->initialized || batch_tokens.empty()) return false;
    const size_t B = batch_tokens.size();
    out_batch_logits.resize(B);

    std::lock_guard<std::mutex> lk(impl_->exec_mu);

    if (impl_->use_direct_single) {
        if (!impl_->single_backend) return false;
        for (size_t b = 0; b < B; ++b) {
            const auto& toks = batch_tokens[b];
            if (toks.empty()) return false;
            const int np = (b < batch_n_past.size()) ? batch_n_past[b] : 0;
            const bool is_pre = (toks.size() > 1);
            const auto& phase_plan = is_pre ? impl_->art.prefill_plan : impl_->art.decode_plan;

            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = impl_->single_backend->execute(phase_plan.compiled, toks, np, out_batch_logits[b]);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                impl_->last_err = "Direct SingleGpu execution failed";
                return false;
            }

            if (impl_->profiling_enabled) {
                const std::string ph_str = is_pre ? "prefill" : "decode";
                auto b_tel = backend_take_telemetry_compat(*impl_->single_backend, ph_str, "single");
                std::lock_guard<std::mutex> tlk(impl_->telemetry_mu);
                if (!b_tel.empty()) {
                    for (auto& e : b_tel) impl_->collected_telemetry.push_back(std::move(e));
                } else {
                    const double tot_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    const double est_sum = std::max(1e-6, phase_plan.total_estimated_latency_us);
                    for (const auto& sm : phase_plan.step_meta) {
                        RunnerStepTelemetry rt;
                        rt.step_idx      = sm.step_idx;
                        rt.op_begin      = sm.op_begin;
                        rt.op_end        = sm.op_end;
                        rt.phase         = ph_str;
                        rt.slave_id      = "single";
                        rt.step_kind     = step_kind_label(sm.kind);
                        rt.weight_name   = sm.primary_weight;
                        rt.planned_dtype = sm.expected_weight_dtype;
                        if (auto wit = impl_->single_loaded_shapes.find(sm.primary_weight);
                            wit != impl_->single_loaded_shapes.end()) {
                            rt.executed_dtype = wit->second.dtype;
                        } else {
                            rt.executed_dtype = sm.expected_weight_dtype;
                        }
                        rt.used_fast_path = true;
                        rt.latency_us     = tot_us * (sm.estimated_latency_us / est_sum);
                        rt.bytes_read     = sm.estimated_bytes_read;
                        impl_->collected_telemetry.push_back(std::move(rt));
                    }
                }
            }
        }
        return true;
    }

    // Heterogeneous GpuCpu OR MultiMachine TCP Pipeline:
    // Inject requests into Stage-0 worker ring; Stage-0 overlaps req (r+1) while Stage-1 runs req (r)!
    const bool is_tcp     = !impl_->tcp_workers.empty();
    const int  first_widx = impl_->stage_to_worker.front();

    // Check if any worker appears in >1 non-adjacent stage (e.g. 3-stage cpu -> gpu -> cpu window);
    // if 2-stage disjoint workers (gpu -> cpu), stream all B requests overlapped in chunks of 16!
    const bool disjoint_2stage = (impl_->active_stages.size() == 2 &&
                                  impl_->stage_to_worker[0] != impl_->stage_to_worker[1]);
    const size_t chunk_sz = disjoint_2stage ? 16u : 1u;

    int vocab_dim = impl_->art.decode_plan.compiled.ir.output_feature_dim;
    if (vocab_dim <= 0) {
        auto it = impl_->art.decode_plan.compiled.slot_feature_dims.find("logits");
        if (it != impl_->art.decode_plan.compiled.slot_feature_dims.end()) vocab_dim = it->second;
    }
    if (vocab_dim <= 0) vocab_dim = std::max(1, vocab_size());

    bool all_ok = true;
    for (size_t base = 0; base < B; base += chunk_sz) {
        const size_t cnt = std::min(chunk_sz, B - base);
        for (size_t k = 0; k < cnt; ++k) {
            const size_t r = base + k;
            ActivationPacket pkt;
            pkt.cmd        = ActivationPacket::Cmd::RunStage;
            pkt.request_id = static_cast<int>(r);
            pkt.stage_idx  = 0;
            pkt.n_past     = (r < batch_n_past.size()) ? batch_n_past[r] : 0;
            pkt.is_prefill = (batch_tokens[r].size() > 1);
            pkt.tokens     = batch_tokens[r];
            if (is_tcp) {
                impl_->tcp_workers[static_cast<size_t>(first_widx)]->inbox.push_blocking(std::move(pkt));
            } else {
                impl_->local_workers[static_cast<size_t>(first_widx)]->inbox.push_blocking(std::move(pkt));
            }
        }

        for (size_t k = 0; k < cnt; ++k) {
            ActivationPacket done;
            impl_->completion_ring.pop_blocking(done);
            if (!done.ok) {
                impl_->last_err = done.err;
                all_ok = false;
                continue;
            }
            auto lit = done.slots.find("logits");
            if (lit == done.slots.end() || lit->second.empty()) {
                impl_->last_err = "Final slave stage did not produce 'logits' slot";
                all_ok = false;
                continue;
            }
            const auto& full_lg = lit->second;
            const int rows      = std::max(1, static_cast<int>(full_lg.size()) / vocab_dim);
            const int cols      = static_cast<int>(full_lg.size()) / rows;
            const int last_r    = rows - 1;
            out_batch_logits[static_cast<size_t>(done.request_id)].assign(
                full_lg.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_r) * static_cast<size_t>(cols)),
                full_lg.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_r + 1) * static_cast<size_t>(cols)));

            if (impl_->profiling_enabled && !done.telemetry.empty()) {
                std::lock_guard<std::mutex> tlk(impl_->telemetry_mu);
                for (auto& te : done.telemetry) {
                    impl_->collected_telemetry.push_back(std::move(te));
                }
            }
        }
        if (!all_ok) return false;
    }
    return true;
}

bool CompiledModelRunner::forward_tokens_greedy(const std::vector<int32_t>& tokens,
                                                int                         n_past,
                                                int32_t&                    out_next_token) {
    if (!impl_ || !impl_->initialized || tokens.empty()) return false;
    if (impl_->use_direct_single && impl_->single_backend && !impl_->profiling_enabled) {
        std::lock_guard<std::mutex> lk(impl_->exec_mu);
        const auto& plan = (tokens.size() > 1) ? impl_->art.prefill_plan : impl_->art.decode_plan;
        return impl_->single_backend->execute_greedy(plan.compiled, tokens, n_past, out_next_token);
    }
    std::vector<float> logits;
    if (!forward_tokens(tokens, n_past, logits) || logits.empty()) return false;
    out_next_token = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    return true;
}

bool CompiledModelRunner::decode_greedy_steps(int32_t               first_token,
                                              int                   n_past,
                                              int                   n_steps,
                                              bool                  stop_on_eos,
                                              std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (n_steps <= 0) return true;
    if (!impl_ || !impl_->initialized) return false;

    if (impl_->use_direct_single && impl_->single_backend && !impl_->profiling_enabled) {
        std::lock_guard<std::mutex> lk(impl_->exec_mu);
        const int eos_id = impl_->cfg.get_int("eos_id", 151645);
        const int bos_id = impl_->cfg.get_int("bos_id", 151643);
        return impl_->single_backend->decode_greedy_steps(
            impl_->art.decode_plan.compiled, first_token, n_past, n_steps, eos_id, bos_id, stop_on_eos, out_tokens);
    }

    int32_t cur = first_token;
    out_tokens.reserve(static_cast<size_t>(n_steps));
    for (int s = 0; s < n_steps; ++s) {
        if (!forward_tokens_greedy({cur}, n_past + s, cur)) return false;
        out_tokens.push_back(cur);
        if (stop_on_eos && is_stop_token(cur)) break;
    }
    return true;
}

void CompiledModelRunner::generate(const String&         prompt,
                                   String&               output,
                                   std::vector<int32_t>* out_tokens) {
    output.clear();
    if (out_tokens) out_tokens->clear();
    std::string accum;
    GenerateOptions opts;
    opts.temperature    = 0.0f;
    opts.max_new_tokens = 128;
    (void)generate_stream(prompt, opts, [&](const std::string& delta, int32_t tid) -> bool {
        accum += delta;
        if (out_tokens && tid >= 0) out_tokens->push_back(tid);
        return true;
    });
    output = String(accum);
}

GenerateStats CompiledModelRunner::generate_stream(const String&              prompt,
                                                   const GenerateOptions&     opts,
                                                   const TokenStreamCallback& on_token) {
    GenerateStats stats;
    if (!impl_ || !impl_->initialized) return stats;

    reset_caches();

    const int n_ctx = impl_->cfg.get_int("n_ctx", std::max(512, impl_->art.options.max_ctx));
    std::vector<int32_t> prompt_ids = encode(prompt);
    if (prompt_ids.empty()) return stats;
    if (static_cast<int>(prompt_ids.size()) >= n_ctx) {
        prompt_ids.resize(static_cast<size_t>(std::max(1, n_ctx - 1)));
    }
    stats.prompt_tokens = static_cast<int>(prompt_ids.size());

    std::vector<std::string> stops = opts.stop_sequences;
    for (const auto& f : llm_end_flags()) {
        if (!f.empty() && std::find(stops.begin(), stops.end(), f) == stops.end()) {
            stops.push_back(f);
        }
    }

    const bool greedy = (opts.temperature <= 1e-6f);
    std::mt19937_64 rng(opts.seed != 0 ? opts.seed : std::random_device{}());

    int32_t next_id = 0;
    std::vector<float> logits;

    const auto tp0 = std::chrono::steady_clock::now();
    if (greedy) {
        if (!forward_tokens_greedy(prompt_ids, 0, next_id)) return stats;
    } else {
        if (!forward_tokens(prompt_ids, 0, logits)) return stats;
        next_id = sample_logits_runner(logits, opts.temperature, opts.top_p, rng);
    }
    const auto tp1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    if (opts.max_new_tokens <= 0) {
        stats.finish_reason = "length";
        return stats;
    }

    std::string pending;
    size_t emitted_bytes = 0;
    int n_past = static_cast<int>(prompt_ids.size());

    auto flush_safe = [&](int32_t tid, bool force_all) -> bool {
        if (!stops.empty()) {
            const size_t sp = find_first_stop_seq(pending, stops);
            if (sp != std::string::npos) {
                if (sp > emitted_bytes && on_token) {
                    (void)on_token(pending.substr(emitted_bytes, sp - emitted_bytes), tid);
                }
                emitted_bytes       = sp;
                stats.finish_reason = "stop";
                return false;
            }
        }
        size_t hold = force_all ? 0 : pending_stop_suffix_holdback(pending, stops);
        const size_t safe_end = (pending.size() > hold) ? (pending.size() - hold) : 0;
        if (safe_end > emitted_bytes) {
            const size_t utf8_tail = force_all ? 0 : incomplete_utf8_tail_bytes(pending.substr(0, safe_end));
            const size_t emit_end  = (safe_end > utf8_tail) ? (safe_end - utf8_tail) : 0;
            if (emit_end > emitted_bytes) {
                const std::string chunk = pending.substr(emitted_bytes, emit_end - emitted_bytes);
                emitted_bytes = emit_end;
                if (on_token && !on_token(chunk, tid)) {
                    stats.finish_reason = "stop";
                    return false;
                }
            } else if (on_token && tid >= 0 && !force_all) {
                if (!on_token("", tid)) {
                    stats.finish_reason = "stop";
                    return false;
                }
            }
        }
        return true;
    };

    const auto td0 = std::chrono::steady_clock::now();
    stats.finish_reason = "length";
    for (int step = 0; step < opts.max_new_tokens; ++step) {
        if (is_stop_token(next_id)) {
            stats.finish_reason = "stop";
            break;
        }
        String piece = decode_token(next_id);
        pending.append(piece.c_str(), piece.size());
        stats.completion_tokens += 1;

        if (!flush_safe(next_id, false)) break;
        if (step + 1 >= opts.max_new_tokens || n_past >= n_ctx) break;

        if (greedy) {
            if (!forward_tokens_greedy({next_id}, n_past, next_id)) break;
        } else {
            if (!forward_tokens({next_id}, n_past, logits)) break;
            next_id = sample_logits_runner(logits, opts.temperature, opts.top_p, rng);
        }
        n_past += 1;
    }
    (void)flush_safe(-1, true);
    const auto td1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return stats;
}

void CompiledModelRunner::set_profiling_enabled(bool enabled) {
    if (!impl_) return;
    impl_->profiling_enabled = enabled;
    if (impl_->use_direct_single && impl_->single_backend) {
        backend_set_profiling_compat(*impl_->single_backend, enabled);
    }
    for (auto& w : impl_->local_workers) {
        if (w) w->engine.set_profiling_enabled(enabled);
    }
}

std::vector<RunnerStepTelemetry> CompiledModelRunner::take_step_telemetry() {
    if (!impl_) return {};
    std::lock_guard<std::mutex> tlk(impl_->telemetry_mu);
    std::vector<RunnerStepTelemetry> out = std::move(impl_->collected_telemetry);
    impl_->collected_telemetry.clear();
    return out;
}

std::vector<SlaveRuntimeStats> CompiledModelRunner::slave_runtime_stats() const {
    std::vector<SlaveRuntimeStats> out;
    if (!impl_ || !impl_->initialized) return out;
    if (impl_->use_direct_single && impl_->single_backend) {
        SlaveRuntimeStats st;
        st.slave_id            = "single";
        st.backend_name        = impl_->single_backend->name();
        st.loaded_weight_count = impl_->single_loaded_shapes.size();
        st.loaded_weight_bytes = impl_->single_weight_bytes;
        st.allocated_kv_bytes  = impl_->art.decode_plan.compiled.total_cache_bytes;
        st.op_begin            = 0;
        st.op_end              = static_cast<int>(impl_->art.decode_plan.compiled.ir.ops.size());
        out.push_back(std::move(st));
        return out;
    }
    for (const auto& lw : impl_->local_workers) {
        if (lw) out.push_back(lw->engine.runtime_stats(lw->first_op_begin, lw->last_op_end));
    }
    for (const auto& tw : impl_->tcp_workers) {
        if (tw) out.push_back(tw->remote_stats);
    }
    return out;
}

} // namespace llmoo
