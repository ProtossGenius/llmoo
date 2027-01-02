#include "llmoo/opt/hot_optimizer.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/oom/compiler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <unordered_set>

namespace llmoo::opt {

namespace {

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

const char* fused_step_kind_str(FusedStepKind k) noexcept {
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

double dtype_bits_per_elem(DType dt) noexcept {
    const size_t blk_e = dtype_block_elems(dt);
    const size_t blk_b = dtype_block_bytes(dt);
    return (blk_e > 0) ? (8.0 * static_cast<double>(blk_b) / static_cast<double>(blk_e)) : 32.0;
}

bool is_float_degradation_dtype(DType dt) noexcept {
    return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32;
}

bool resolve_model_ir(const ModelConfig&    cfg,
                      const TensorShapeMap& weight_shapes,
                      const std::string&    model_path,
                      const std::string&    oom_path,
                      ModelIR&              out_ir,
                      std::string*          out_err) {
    namespace fs = std::filesystem;
    std::string chosen_oom = oom_path;
    if (chosen_oom.empty() && !model_path.empty()) {
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            fs::path local_oom = fs::path(model_path) / "model.oom";
            if (fs::exists(local_oom, ec)) chosen_oom = local_oom.string();
        }
    }
    if (!chosen_oom.empty()) {
        std::string err;
        if (!oom::compile_oom_file_to_ir(chosen_oom, cfg, weight_shapes, out_ir, &err)) {
            if (out_err) *out_err = "Failed to compile .oom script '" + chosen_oom + "': " + err;
            return false;
        }
        return true;
    }
    if (ArchRegistry::instance().build(cfg.arch, cfg, weight_shapes, out_ir)) {
        return true;
    }
    if (out_err) *out_err = "No built-in architecture registered for arch='" + cfg.arch + "'";
    return false;
}

struct CandidateMutation {
    std::string       description;
    ScheduleOverrides overrides;
};

std::vector<CandidateMutation> generate_candidate_mutations(const ScheduleOverrides& base,
                                                            const DegradationReport& prefill_diag,
                                                            const DegradationReport& decode_diag,
                                                            const AotArtifact&       current_art) {
    std::vector<CandidateMutation> cands;

    // 1. Direct fix for any degraded quant dtype or unfused slow fallback found in diagnosis
    std::unordered_set<std::string> degraded_dtypes;
    for (const auto& f : prefill_diag.findings) {
        if (f.kind == DegradationKind::DtypeDegradation && dtype_is_quantized(f.planned_dtype)) {
            degraded_dtypes.insert(dtype_name(f.planned_dtype));
        }
    }
    for (const auto& f : decode_diag.findings) {
        if (f.kind == DegradationKind::DtypeDegradation && dtype_is_quantized(f.planned_dtype)) {
            degraded_dtypes.insert(dtype_name(f.planned_dtype));
        }
    }
    if (!degraded_dtypes.empty()) {
        ScheduleOverrides ov = base;
        for (const auto& dt_name : degraded_dtypes) {
            ov.per_dtype_prefill_variant[dt_name] = "native_quant";
            ov.per_dtype_decode_variant[dt_name]  = "native_quant";
        }
        ov.prefill_fuse_gate_up = true;
        ov.decode_fuse_qkv      = true;
        cands.push_back({"force native quantized kernel variants for degraded dtypes", ov});
    }

    // 2. Enable aggressive fusion overrides on Prefill + Decode
    {
        ScheduleOverrides ov = base;
        ov.prefill_fuse_qkv           = true;
        ov.prefill_fuse_gate_up       = true;
        ov.prefill_fuse_residual_norm = true;
        ov.prefill_fuse_rope_cache    = true;
        ov.decode_fuse_qkv            = true;
        ov.decode_fuse_gate_up        = true;
        ov.decode_fuse_residual_norm  = true;
        ov.decode_fuse_rope_cache     = true;
        ov.decode_fuse_lmhead_argmax  = true;
        cands.push_back({"enable full phase-specific prefill+decode fusion overrides", ov});
    }

    // 3. Tune prefill chunk size for better L2/threadgroup cache locality
    {
        ScheduleOverrides ov = base;
        ov.prefill_chunk_size     = (base.prefill_chunk_size == 256) ? 512 : 256;
        ov.prefill_kernel_variant = "tiled_qmm";
        cands.push_back({"tune prefill_chunk_size=" + std::to_string(ov.prefill_chunk_size) + " + tiled_qmm", ov});
    }

    // 4. Decode fast GEMV + lmhead fusion + KV page size alignment
    {
        ScheduleOverrides ov = base;
        ov.decode_kernel_variant     = "fast_gemv";
        ov.decode_fuse_lmhead_argmax = true;
        ov.kv_page_size_override     = (current_art.options.kv_page_size == 16) ? 32 : 16;
        cands.push_back({"decode fast_gemv + lmhead_argmax + kv_page_size=" + std::to_string(ov.kv_page_size_override), ov});
    }

    // 5. Prefill unfused QKV alternative (some backends run faster with separate GEMM when shapes are asymmetric)
    {
        ScheduleOverrides ov = base;
        ov.prefill_fuse_qkv     = false;
        ov.prefill_fuse_gate_up = true;
        cands.push_back({"prefill separate QKV + fused GateUp", ov});
    }

    // 6. GPU/CPU layer split refinement when running in GpuCpu mode with an active split
    if (current_art.compile_mode == CompileMode::GpuCpu && current_art.topology.is_split_active) {
        const int cur_gpu = current_art.topology.gpu_layers;
        if (cur_gpu > 1) {
            ScheduleOverrides ov = base;
            ov.forced_gpu_layer_count = cur_gpu - 1;
            cands.push_back({"rebalance gpu-cpu split forced_gpu_layer_count=" + std::to_string(ov.forced_gpu_layer_count), ov});
        }
    }

    return cands;
}

void enrich_artifact_with_empirical_diagnostics(AotArtifact&          art,
                                                const HotRoundRecord& best_round,
                                                double                best_prefill_tps,
                                                double                best_decode_tps) {
    const double theo_pre = art.theoretical.theo_prefill_tps;
    const double theo_dec = art.theoretical.theo_decode_sustained_tps;

    art.measured_prefill_tps     = best_prefill_tps;
    art.measured_decode_tps      = best_decode_tps;
    art.measured_prefill_eff_pct = (theo_pre > 1e-6 && best_prefill_tps > 0.0)
                                       ? (100.0 * best_prefill_tps / theo_pre)
                                       : 0.0;
    art.measured_decode_eff_pct  = (theo_dec > 1e-6 && best_decode_tps > 0.0)
                                       ? (100.0 * best_decode_tps / theo_dec)
                                       : 0.0;

    const double sust_bw_gbps = std::max(1e-3, art.platform.sustained_bw_gbps > 0.0
                                                   ? art.platform.sustained_bw_gbps
                                                   : (art.platform.peak_bw_gbps > 0.0 ? art.platform.peak_bw_gbps : 1.0));
    const double peak_tflops  = art.platform.peak_compute_tflops;

    auto find_meta = [&](const CompiledPhasePlan& plan, const RunnerStepTelemetry& rt) -> const PlannedStepMeta* {
        if (rt.step_idx >= 0 && static_cast<size_t>(rt.step_idx) < plan.step_meta.size()) {
            const auto& m = plan.step_meta[static_cast<size_t>(rt.step_idx)];
            if ((rt.op_begin == 0 && rt.op_end == 0) ||
                (m.op_begin == rt.op_begin && m.op_end == rt.op_end) ||
                (!rt.weight_name.empty() && m.primary_weight == rt.weight_name)) {
                return &m;
            }
        }
        for (const auto& m : plan.step_meta) {
            if (rt.op_end > rt.op_begin && m.op_begin == rt.op_begin && m.op_end == rt.op_end) return &m;
            if (!rt.weight_name.empty() && m.primary_weight == rt.weight_name) return &m;
        }
        return nullptr;
    };

    // Average per-step empirical telemetry across repeated requests/decode tokens
    struct StepAvg {
        std::string phase;
        int         step_idx       = 0;
        std::string step_kind;
        std::string weight_name;
        DType       planned_dtype  = DType::UNKNOWN;
        DType       executed_dtype = DType::UNKNOWN;
        bool        used_fast_path = true;
        double      sum_actual_us  = 0.0;
        double      sum_ideal_us   = 0.0;
        int         samples        = 0;
    };
    std::map<std::pair<std::string, int>, StepAvg> step_avgs;

    for (const auto& rt : best_round.stress_metrics.runner_telemetry) {
        if (rt.latency_us <= 0.0) continue;
        const std::string phase = rt.phase.empty() ? std::string("decode") : rt.phase;
        const CompiledPhasePlan& plan = (phase == "prefill") ? art.prefill_plan : art.decode_plan;
        const PlannedStepMeta* meta   = find_meta(plan, rt);

        const size_t bytes = (rt.bytes_read > 0) ? rt.bytes_read : (meta ? meta->estimated_bytes_read : 0u);
        const double flops = meta ? meta->estimated_flops : 0.0;
        const double t_mem = static_cast<double>(bytes) / (sust_bw_gbps * 1e3);
        const double t_cmp = (peak_tflops > 1e-6) ? (flops / (peak_tflops * 1e6)) : 0.0;
        const double ideal_us = std::max(t_mem, t_cmp);

        auto& acc = step_avgs[{phase, rt.step_idx}];
        acc.phase          = phase;
        acc.step_idx       = rt.step_idx;
        if (acc.step_kind.empty()) {
            acc.step_kind = !rt.step_kind.empty() ? rt.step_kind : (meta ? fused_step_kind_str(meta->kind) : "SingleOp");
        }
        if (acc.weight_name.empty()) {
            acc.weight_name = !rt.weight_name.empty() ? rt.weight_name : (meta ? meta->primary_weight : "");
        }
        if (acc.planned_dtype == DType::UNKNOWN) {
            acc.planned_dtype = (meta && meta->expected_weight_dtype != DType::UNKNOWN)
                                    ? meta->expected_weight_dtype
                                    : rt.planned_dtype;
        }
        if (acc.executed_dtype == DType::UNKNOWN) acc.executed_dtype = rt.executed_dtype;
        if (!rt.used_fast_path) acc.used_fast_path = false;
        acc.sum_actual_us += rt.latency_us;
        acc.sum_ideal_us  += ideal_us;
        acc.samples       += 1;
    }

    // Group empirical per-step excess latency (actual_us - ideal_roofline_us) by (phase, step_kind, planned_dt, exec_dt)
    struct GroupGap {
        std::string phase;
        std::string step_kind;
        DType       planned_dtype  = DType::UNKNOWN;
        DType       executed_dtype = DType::UNKNOWN;
        bool        any_slow_path  = false;
        bool        is_dtype_deg   = false;
        int         op_count       = 0;
        double      total_actual   = 0.0;
        double      total_ideal    = 0.0;
        double      total_gap_us   = 0.0;
        double      worst_op_gap   = 0.0;
        std::string worst_tensor;
    };
    std::map<std::string, GroupGap> grouped;

    for (const auto& [key, s] : step_avgs) {
        if (s.samples <= 0) continue;
        const double avg_act = s.sum_actual_us / static_cast<double>(s.samples);
        const double avg_idl = s.sum_ideal_us  / static_cast<double>(s.samples);
        const double gap_us  = std::max(0.0, avg_act - avg_idl);
        if (gap_us <= 0.1) continue;

        const bool dtype_deg = dtype_is_quantized(s.planned_dtype) &&
                               s.executed_dtype != DType::UNKNOWN &&
                               s.executed_dtype != s.planned_dtype &&
                               is_float_degradation_dtype(s.executed_dtype);

        const std::string gkey = s.phase + "|" + s.step_kind + "|" +
                                 dtype_name(s.planned_dtype) + "->" + dtype_name(s.executed_dtype);
        auto& g = grouped[gkey];
        g.phase          = s.phase;
        g.step_kind      = s.step_kind;
        g.planned_dtype  = s.planned_dtype;
        g.executed_dtype = s.executed_dtype;
        g.any_slow_path  = g.any_slow_path || !s.used_fast_path;
        g.is_dtype_deg   = g.is_dtype_deg  || dtype_deg;
        g.op_count      += 1;
        g.total_actual  += avg_act;
        g.total_ideal   += avg_idl;
        g.total_gap_us  += gap_us;
        if (gap_us > g.worst_op_gap) {
            g.worst_op_gap = gap_us;
            g.worst_tensor = s.weight_name;
        }
    }

    std::vector<GroupGap> ranked;
    ranked.reserve(grouped.size());
    for (auto& [k, g] : grouped) ranked.push_back(std::move(g));
    std::sort(ranked.begin(), ranked.end(), [](const GroupGap& a, const GroupGap& b) {
        return a.total_gap_us > b.total_gap_us;
    });

    // Remove stale empirical entries if re-running enrichment
    art.bottleneck_diagnostics.erase(
        std::remove_if(art.bottleneck_diagnostics.begin(), art.bottleneck_diagnostics.end(),
                       [](const BottleneckDiagnostic& d) {
                           return d.category == "EMPIRICAL_MEASURED_OP_GAP";
                       }),
        art.bottleneck_diagnostics.end());

    // Enrich matching static diagnostics OR append top empirical non-schedule-tunable op/dtype bottlenecks
    int empirical_added = 0;
    for (const auto& g : ranked) {
        if (g.is_dtype_deg) {
            bool updated = false;
            for (auto& d : art.bottleneck_diagnostics) {
                if (d.category == "MISSING_NATIVE_QUANT_KERNEL") {
                    std::ostringstream emp;
                    emp << std::fixed << std::setprecision(1);
                    emp << " [EMPIRICAL -Opt=hot: " << g.op_count << " " << g.phase << " ops degraded "
                        << dtype_name(g.planned_dtype) << "->" << dtype_name(g.executed_dtype)
                        << ", actual=" << g.total_actual << " us vs ideal=" << g.total_ideal
                        << " us (gap=+" << g.total_gap_us << " us)]";
                    d.summary += emp.str();
                    d.estimated_loss_us = std::max(d.estimated_loss_us, g.total_gap_us);
                    updated = true;
                    break;
                }
            }
            if (updated) continue;
        }

        if (empirical_added >= 3) break;
        BottleneckDiagnostic d;
        d.category            = "EMPIRICAL_MEASURED_OP_GAP";
        d.phase               = g.phase;
        d.tunable_by_schedule = false; // -Opt=hot already explored ScheduleOverrides knobs
        d.affected_ops        = g.op_count;
        d.estimated_loss_us   = g.total_gap_us;

        const double ratio = (g.total_ideal > 1e-3) ? (g.total_actual / g.total_ideal) : 0.0;
        std::ostringstream sum;
        sum << std::fixed << std::setprecision(2);
        sum << "[EMPIRICAL -Opt=hot] " << g.op_count << " " << g.phase << " " << g.step_kind
            << " step(s) (" << dtype_name(g.planned_dtype);
        if (g.executed_dtype != DType::UNKNOWN && g.executed_dtype != g.planned_dtype) {
            sum << "->" << dtype_name(g.executed_dtype);
        }
        sum << "): measured=" << g.total_actual << " us vs ideal_roofline=" << g.total_ideal
            << " us (gap=+" << g.total_gap_us << " us";
        if (ratio > 0.0) sum << ", " << ratio << "x ideal";
        if (!g.worst_tensor.empty()) sum << ", top_tensor='" << g.worst_tensor << "'";
        sum << "); remains after exhausting ScheduleOverrides.";
        d.summary = sum.str();

        const bool is_matmul_step =
            (g.step_kind == "LINEAR" || g.step_kind == "FusedQKV" ||
             g.step_kind == "FusedParallelLinear" || g.step_kind == "FusedGateUpSwiGLU" ||
             g.step_kind == "FusedGateUpGeGLU" || g.step_kind == "FusedLinearResidual");
        const std::string eff_dt = dtype_name(g.executed_dtype != DType::UNKNOWN ? g.executed_dtype : g.planned_dtype);

        if (g.is_dtype_deg) {
            d.code_optimization_hint =
                "Implement native quantized backend kernel for " + std::string(dtype_name(g.planned_dtype)) +
                " to eliminate runtime float dequantization fallback.";
        } else if (g.any_slow_path) {
            d.code_optimization_hint =
                "Implement backend fast-path fused kernel for " + g.step_kind + " on " +
                std::string(dtype_name(g.planned_dtype)) + " (telemetry reported used_fast_path=false).";
        } else if (!is_matmul_step) {
            d.code_optimization_hint =
                "Fuse or vectorize " + g.step_kind + " (" + eff_dt +
                ") in backend code to eliminate intermediate DRAM round-trips and kernel launch overhead.";
        } else if (g.phase == "prefill") {
            d.code_optimization_hint =
                "Optimize Prefill kernel tiling/TensorCore/MMQ utilization for " + g.step_kind + " (" +
                eff_dt + ") to close measured-vs-roofline gap.";
        } else {
            d.code_optimization_hint =
                "Optimize Decode memory coalescing, SM occupancy, or kernel fusion for " + g.step_kind + " (" +
                eff_dt + ") in backend code.";
        }
        art.bottleneck_diagnostics.push_back(std::move(d));
        empirical_added += 1;
    }

    // Fallback: if runner emitted no per-step telemetry, still capture empirical phase-level roofline gap
    if (empirical_added == 0 && ranked.empty()) {
        if (theo_dec > 1e-6 && best_decode_tps > 1e-6 && art.measured_decode_eff_pct < 90.0) {
            const double ideal_us = 1e6 / theo_dec;
            const double act_us   = 1e6 / best_decode_tps;
            const double gap_us   = std::max(0.0, act_us - ideal_us);
            if (gap_us > 1.0) {
                BottleneckDiagnostic d;
                d.category            = "EMPIRICAL_MEASURED_OP_GAP";
                d.phase               = "decode";
                d.tunable_by_schedule = false;
                d.affected_ops        = static_cast<int>(art.decode_plan.compiled.exec_plan.size());
                d.estimated_loss_us   = gap_us;
                std::ostringstream sum;
                sum << std::fixed << std::setprecision(2);
                sum << "[EMPIRICAL -Opt=hot] Decode measured " << best_decode_tps << " tok/s ("
                    << act_us << " us/tok, " << art.measured_decode_eff_pct << "% of " << theo_dec
                    << " tok/s wall; unclosed gap=+" << gap_us << " us/tok after ScheduleOverrides tuning).";
                d.summary = sum.str();
                d.code_optimization_hint =
                    "Enable per-op backend profiling and address top code/hardware bottlenecks above "
                    "(native quant kernels, fused projections, SM occupancy, and CUDA Graph / single-encoder batching).";
                art.bottleneck_diagnostics.push_back(std::move(d));
            }
        }
    }

    // Re-normalize gap_share_pct and sort descending by estimated_loss_us
    double total_loss = 0.0;
    for (const auto& d : art.bottleneck_diagnostics) {
        if (d.estimated_loss_us > 0.0) total_loss += d.estimated_loss_us;
    }
    for (auto& d : art.bottleneck_diagnostics) {
        d.gap_share_pct = (total_loss > 1e-9 && d.estimated_loss_us > 0.0)
                              ? (100.0 * d.estimated_loss_us / total_loss)
                              : 0.0;
    }
    std::sort(art.bottleneck_diagnostics.begin(), art.bottleneck_diagnostics.end(),
              [](const BottleneckDiagnostic& a, const BottleneckDiagnostic& b) {
                  if (std::fabs(a.estimated_loss_us - b.estimated_loss_us) > 1e-6) {
                      return a.estimated_loss_us > b.estimated_loss_us;
                  }
                  if (a.tunable_by_schedule != b.tunable_by_schedule) {
                      return !a.tunable_by_schedule;
                  }
                  return a.category < b.category;
              });
}

} // namespace

// ============================================================================
// Interactive Multi-Thread Compile Prompt
// ============================================================================
MultithreadPromptResult prompt_multithread_compile_config(std::istream& in,
                                                          std::ostream& out,
                                                          int           hw_default_threads,
                                                          int           default_concurrency,
                                                          bool          assume_yes) {
    MultithreadPromptResult res;
    const int def_threads = std::max(1, hw_default_threads);
    const int def_conc    = std::max(1, default_concurrency);
    res.multithread        = true;
    res.cpu_threads        = def_threads;
    res.server_concurrency = def_conc;

    if (assume_yes) {
        res.prompted = false;
        out << "[llmoo compile] Auto-accepting multi-threaded defaults (--yes): "
            << "multithread=true, cpu_threads=" << def_threads
            << ", concurrency=" << def_conc << "\n";
        out.flush();
        return res;
    }

    res.prompted = true;
    out << "Enable multi-threaded optimization? [Y/n] (default: Y): ";
    out.flush();

    std::string line1;
    if (std::getline(in, line1)) {
        const std::string ans = to_lower_copy(trim_ws(line1));
        if (ans == "n" || ans == "no" || ans == "false" || ans == "0") {
            res.multithread        = false;
            res.cpu_threads        = 1;
            res.server_concurrency = 1;
            return res;
        }
    } else {
        // Non-TTY EOF safely takes hardware defaults
        return res;
    }

    out << "CPU threads (default: " << def_threads << ") & concurrent requests (default: " << def_conc
        << ") [Enter for defaults]: ";
    out.flush();

    std::string line2;
    if (std::getline(in, line2)) {
        const std::string t = trim_ws(line2);
        if (!t.empty()) {
            // Allow space- or comma-separated "<threads> <concurrency>"
            std::string normalized = t;
            for (char& c : normalized) {
                if (c == ',' || c == '/' || c == ';') c = ' ';
            }
            std::istringstream iss(normalized);
            int parsed_threads = 0;
            int parsed_conc    = 0;
            if (iss >> parsed_threads && parsed_threads > 0) {
                res.cpu_threads = parsed_threads;
                if (iss >> parsed_conc && parsed_conc > 0) {
                    res.server_concurrency = parsed_conc;
                }
            }
        }
    }
    return res;
}

// ============================================================================
// Graph Degradation Assertions
// ============================================================================
const char* degradation_kind_name(DegradationKind k) noexcept {
    switch (k) {
        case DegradationKind::DtypeDegradation:    return "dtype_degradation";
        case DegradationKind::UnfusedSlowFallback: return "unfused_slow_fallback";
        case DegradationKind::SevereSlowdown:      return "severe_slowdown";
    }
    return "unknown";
}

nlohmann::json DegradationFinding::to_json() const {
    return nlohmann::json{
        {"kind", degradation_kind_name(kind)},
        {"phase", phase},
        {"step_idx", step_idx},
        {"op_begin", op_begin},
        {"op_end", op_end},
        {"step_kind", step_kind},
        {"tensor_name", tensor_name},
        {"planned_dtype", dtype_name(planned_dtype)},
        {"executed_dtype", dtype_name(executed_dtype)},
        {"estimated_us", estimated_us},
        {"actual_us", actual_us},
        {"slowdown_ratio", slowdown_ratio},
        {"message", message},
    };
}

nlohmann::json DegradationReport::to_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& f : findings) arr.push_back(f.to_json());
    return nlohmann::json{
        {"passed", passed},
        {"dtype_degradation_count", dtype_degradation_count},
        {"unfused_fallback_count", unfused_fallback_count},
        {"severe_slowdown_count", severe_slowdown_count},
        {"findings", arr},
        {"summary", summary},
    };
}

DegradationReport assert_no_dtype_degradation(const CompiledPhasePlan&             plan,
                                              const std::vector<OpTelemetryEntry>& telemetry,
                                              double                               slowdown_threshold) {
    DegradationReport report;
    const double thresh = std::max(1.05, slowdown_threshold);

    auto find_planned = [&](const OpTelemetryEntry& te) -> const PlannedStepMeta* {
        if (te.step_idx >= 0 && static_cast<size_t>(te.step_idx) < plan.step_meta.size()) {
            const auto& m = plan.step_meta[static_cast<size_t>(te.step_idx)];
            if ((te.op_begin == 0 && te.op_end == 0) ||
                (m.op_begin == te.op_begin && m.op_end == te.op_end) ||
                (!te.weight_name.empty() && m.primary_weight == te.weight_name)) {
                return &m;
            }
        }
        for (const auto& m : plan.step_meta) {
            if (te.op_end > te.op_begin && m.op_begin == te.op_begin && m.op_end == te.op_end) {
                return &m;
            }
            if (!te.weight_name.empty() && m.primary_weight == te.weight_name) {
                return &m;
            }
        }
        return nullptr;
    };

    for (const auto& te : telemetry) {
        const PlannedStepMeta* meta = find_planned(te);
        const DType expected_dt = (meta && meta->expected_weight_dtype != DType::UNKNOWN)
                                      ? meta->expected_weight_dtype
                                      : te.planned_dtype;
        const DType executed_dt = te.executed_dtype;
        const std::string tensor = !te.weight_name.empty()
                                       ? te.weight_name
                                       : (meta ? meta->primary_weight : "<unnamed>");
        const int op_beg = (te.op_end > te.op_begin) ? te.op_begin : (meta ? meta->op_begin : 0);
        const int op_end = (te.op_end > te.op_begin) ? te.op_end : (meta ? meta->op_end : op_beg + 1);
        const double est_us = meta ? meta->estimated_latency_us : 0.0;
        const double act_us = te.latency_us;
        const double time_slowdown = (est_us > 1e-6 && act_us > 0.0) ? (act_us / est_us) : 0.0;

        // 1. Silent quantized -> float dtype degradation (e.g. Q5_0 / Q4_K / Q8_0 silently running as F16 / F32)
        if (dtype_is_quantized(expected_dt) &&
            executed_dt != DType::UNKNOWN &&
            executed_dt != expected_dt &&
            is_float_degradation_dtype(executed_dt)) {
            DegradationFinding f;
            f.kind           = DegradationKind::DtypeDegradation;
            f.phase          = plan.phase_name;
            f.step_idx       = te.step_idx;
            f.op_begin       = op_beg;
            f.op_end         = op_end;
            f.step_kind      = !te.step_kind.empty() ? te.step_kind : (meta ? fused_step_kind_str(meta->kind) : "SingleOp");
            f.tensor_name    = tensor;
            f.planned_dtype  = expected_dt;
            f.executed_dtype = executed_dt;
            f.estimated_us   = est_us;
            f.actual_us      = act_us;
            const double bw_inflation = dtype_bits_per_elem(executed_dt) / std::max(1.0, dtype_bits_per_elem(expected_dt));
            f.slowdown_ratio = (time_slowdown > 1.0) ? time_slowdown : bw_inflation;

            char msg[512];
            std::snprintf(
                msg, sizeof(msg),
                "[DTYPE DEGRADATION] phase=%s step=%d op[%d..%d) tensor='%s': planned %s silently executed as %s "
                "(slowdown=%.2fx, est=%.1fus, actual=%.1fus)",
                plan.phase_name.c_str(), f.step_idx, f.op_begin, f.op_end, f.tensor_name.c_str(),
                dtype_name(expected_dt), dtype_name(executed_dt), f.slowdown_ratio, f.estimated_us, f.actual_us);
            f.message = msg;
            report.findings.push_back(std::move(f));
            report.dtype_degradation_count += 1;
            continue;
        }

        // 2. Unfused / slow fallback path
        const bool planned_fused = (meta != nullptr && meta->kind != FusedStepKind::SingleOp);
        const bool fell_back_unfused = planned_fused && (te.step_kind == "SingleOp" || te.step_kind == "Unfused");
        if (!te.used_fast_path || fell_back_unfused) {
            DegradationFinding f;
            f.kind           = DegradationKind::UnfusedSlowFallback;
            f.phase          = plan.phase_name;
            f.step_idx       = te.step_idx;
            f.op_begin       = op_beg;
            f.op_end         = op_end;
            f.step_kind      = !te.step_kind.empty() ? te.step_kind : (meta ? fused_step_kind_str(meta->kind) : "SingleOp");
            f.tensor_name    = tensor;
            f.planned_dtype  = expected_dt;
            f.executed_dtype = executed_dt;
            f.estimated_us   = est_us;
            f.actual_us      = act_us;
            f.slowdown_ratio = (time_slowdown > 0.0) ? time_slowdown : 1.0;

            char msg[512];
            std::snprintf(
                msg, sizeof(msg),
                "[UNFUSED/SLOW FALLBACK] phase=%s step=%d op[%d..%d) tensor='%s': planned=%s executed=%s fast_path=%s "
                "(slowdown=%.2fx, est=%.1fus, actual=%.1fus)",
                plan.phase_name.c_str(), f.step_idx, f.op_begin, f.op_end, f.tensor_name.c_str(),
                meta ? fused_step_kind_str(meta->kind) : "SingleOp",
                f.step_kind.c_str(), te.used_fast_path ? "true" : "false",
                f.slowdown_ratio, f.estimated_us, f.actual_us);
            f.message = msg;
            report.findings.push_back(std::move(f));
            report.unfused_fallback_count += 1;
            continue;
        }

        // 3. Severe latency slowdown vs planned estimate
        if (est_us >= 5.0 && act_us > est_us * thresh) {
            DegradationFinding f;
            f.kind           = DegradationKind::SevereSlowdown;
            f.phase          = plan.phase_name;
            f.step_idx       = te.step_idx;
            f.op_begin       = op_beg;
            f.op_end         = op_end;
            f.step_kind      = !te.step_kind.empty() ? te.step_kind : (meta ? fused_step_kind_str(meta->kind) : "SingleOp");
            f.tensor_name    = tensor;
            f.planned_dtype  = expected_dt;
            f.executed_dtype = executed_dt;
            f.estimated_us   = est_us;
            f.actual_us      = act_us;
            f.slowdown_ratio = time_slowdown;

            char msg[512];
            std::snprintf(
                msg, sizeof(msg),
                "[SEVERE SLOWDOWN] phase=%s step=%d op[%d..%d) tensor='%s': actual=%.1fus vs est=%.1fus (%.2fx slower)",
                plan.phase_name.c_str(), f.step_idx, f.op_begin, f.op_end, f.tensor_name.c_str(),
                f.actual_us, f.estimated_us, f.slowdown_ratio);
            f.message = msg;
            report.findings.push_back(std::move(f));
            report.severe_slowdown_count += 1;
        }
    }

    report.passed = report.findings.empty();
    std::ostringstream oss;
    if (report.passed) {
        oss << "PASS (" << plan.phase_name << "): 0 degradations across " << telemetry.size() << " telemetry ops";
    } else {
        oss << "FAIL (" << plan.phase_name << "): " << report.findings.size()
            << " findings (dtype_degradation=" << report.dtype_degradation_count
            << ", unfused_fallback=" << report.unfused_fallback_count
            << ", severe_slowdown=" << report.severe_slowdown_count << ")";
        for (size_t i = 0; i < std::min<size_t>(report.findings.size(), 5u); ++i) {
            oss << "\n  - " << report.findings[i].message;
        }
    }
    report.summary = oss.str();
    return report;
}

DegradationReport assert_no_dtype_degradation(const CompiledPhasePlan&                plan,
                                              const std::vector<RunnerStepTelemetry>& telemetry,
                                              double                                  slowdown_threshold) {
    std::vector<OpTelemetryEntry> filtered;
    filtered.reserve(telemetry.size());
    for (const auto& rt : telemetry) {
        if (!plan.phase_name.empty() && !rt.phase.empty() && rt.phase != plan.phase_name) {
            continue;
        }
        OpTelemetryEntry oe;
        oe.step_idx       = rt.step_idx;
        oe.op_begin       = rt.op_begin;
        oe.op_end         = rt.op_end;
        oe.step_kind      = rt.step_kind;
        oe.weight_name    = rt.weight_name;
        oe.planned_dtype  = rt.planned_dtype;
        oe.executed_dtype = rt.executed_dtype;
        oe.used_fast_path = rt.used_fast_path;
        oe.latency_us     = rt.latency_us;
        oe.bytes_read     = rt.bytes_read;
        filtered.push_back(std::move(oe));
    }
    return assert_no_dtype_degradation(plan, filtered, slowdown_threshold);
}

// ============================================================================
// 4 Stopping Criteria & Zero-Regression Guard
// ============================================================================
const char* hot_stop_reason_name(HotStopReason r) noexcept {
    switch (r) {
        case HotStopReason::NotStopped:            return "not_stopped";
        case HotStopReason::NoDegradedOpsLeft:     return "no_degraded_ops_left";
        case HotStopReason::WithinTheoreticalWall: return "within_theoretical_wall";
        case HotStopReason::DiminishingReturns:    return "diminishing_returns";
        case HotStopReason::FixedPointPlanHash:    return "fixed_point_plan_hash";
        case HotStopReason::MaxRoundsReached:      return "max_rounds_reached";
    }
    return "unknown";
}

HotStopReason evaluate_hot_stop_condition(const HotStopCheckInput& in) noexcept {
    // (2) Measured throughput within target_gap_pct (default 12%) of theoretical wall
    auto within_wall = [&](double meas, double theo) -> bool {
        if (theo <= 1e-6 || meas <= 0.0) return false;
        const double gap_pct = ((theo - meas) / theo) * 100.0;
        return gap_pct <= in.target_gap_pct;
    };
    const bool has_pre_wall = in.theo_prefill_tps > 1e-6;
    const bool has_dec_wall = in.theo_decode_tps > 1e-6;
    if (has_pre_wall && has_dec_wall) {
        if (within_wall(in.measured_prefill_tps, in.theo_prefill_tps) &&
            within_wall(in.measured_decode_tps, in.theo_decode_tps)) {
            return HotStopReason::WithinTheoreticalWall;
        }
    } else if (has_dec_wall && within_wall(in.measured_decode_tps, in.theo_decode_tps)) {
        return HotStopReason::WithinTheoreticalWall;
    } else if (has_pre_wall && within_wall(in.measured_prefill_tps, in.theo_prefill_tps)) {
        return HotStopReason::WithinTheoreticalWall;
    }

    // (1) No degraded / optimizable ops left
    if (!in.has_degraded_or_opt_ops) {
        return HotStopReason::NoDegradedOpsLeft;
    }

    // (4) Graph plan hash unchanged (fixed-point)
    if (in.round_index >= 1 && !in.prev_plan_hash.empty() && in.prev_plan_hash == in.curr_plan_hash) {
        return HotStopReason::FixedPointPlanHash;
    }

    // (3) < min_gain_pct (default 1.5%) gain for consecutive_low_gain_rounds (default 2) consecutive rounds
    if (in.consecutive_low_gain >= std::max(1, in.low_gain_rounds_required)) {
        return HotStopReason::DiminishingReturns;
    }

    if (in.max_rounds > 0 && in.round_index >= in.max_rounds) {
        return HotStopReason::MaxRoundsReached;
    }

    return HotStopReason::NotStopped;
}

bool is_regression_vs_best(double cand_prefill_tps,
                           double cand_decode_tps,
                           double best_prefill_tps,
                           double best_decode_tps,
                           double tolerance_pct) noexcept {
    const double factor = 1.0 - std::max(0.0, tolerance_pct) / 100.0;
    if (best_prefill_tps > 1e-6 && cand_prefill_tps < best_prefill_tps * factor) {
        return true;
    }
    if (best_decode_tps > 1e-6 && cand_decode_tps < best_decode_tps * factor) {
        return true;
    }
    return false;
}

void update_dp_feedback_from_telemetry(const std::vector<RunnerStepTelemetry>& telemetry,
                                       DpFeedbackProfile&                      io_feedback) {
    struct Accum {
        double sum_us = 0.0;
        int    count  = 0;
    };
    std::unordered_map<int, Accum>         pre_op, dec_op;
    std::unordered_map<std::string, Accum> pre_edge, dec_edge;

    for (const auto& rt : telemetry) {
        if (rt.latency_us <= 0.0) continue;
        const bool is_prefill = (rt.phase == "prefill");
        const int span = std::max(1, rt.op_end - rt.op_begin);
        const double per_op_us = rt.latency_us / static_cast<double>(span);
        const std::string edge_key = DpFeedbackProfile::make_edge_key(rt.op_begin, rt.op_end);

        if (is_prefill) {
            auto& e = pre_edge[edge_key];
            e.sum_us += rt.latency_us;
            e.count  += 1;
            for (int op = rt.op_begin; op < rt.op_end; ++op) {
                auto& o = pre_op[op];
                o.sum_us += per_op_us;
                o.count  += 1;
            }
        } else {
            auto& e = dec_edge[edge_key];
            e.sum_us += rt.latency_us;
            e.count  += 1;
            for (int op = rt.op_begin; op < rt.op_end; ++op) {
                auto& o = dec_op[op];
                o.sum_us += per_op_us;
                o.count  += 1;
            }
        }
    }

    for (const auto& [op, a] : pre_op) {
        if (a.count > 0) io_feedback.measured_prefill_op_us[op] = a.sum_us / static_cast<double>(a.count);
    }
    for (const auto& [op, a] : dec_op) {
        if (a.count > 0) io_feedback.measured_decode_op_us[op] = a.sum_us / static_cast<double>(a.count);
    }
    for (const auto& [k, a] : pre_edge) {
        if (a.count > 0) io_feedback.measured_prefill_edge_us[k] = a.sum_us / static_cast<double>(a.count);
    }
    for (const auto& [k, a] : dec_edge) {
        if (a.count > 0) io_feedback.measured_decode_edge_us[k] = a.sum_us / static_cast<double>(a.count);
    }
}

// ============================================================================
// HotRoundRecord / HotOptResult JSON Serialization
// ============================================================================
nlohmann::json HotRoundRecord::to_json() const {
    return nlohmann::json{
        {"round", round},
        {"plan_hash", plan_hash},
        {"mutation_desc", mutation_desc},
        {"overrides", overrides.to_json()},
        {"prefill_tps", stress_metrics.aggregate_prefill_tps},
        {"decode_tps", stress_metrics.aggregate_decode_tps},
        {"p50_latency_ms", stress_metrics.p50_latency_ms},
        {"p95_latency_ms", stress_metrics.p95_latency_ms},
        {"prefix_hit_rate", stress_metrics.prefix_hit_rate},
        {"prefill_diag", prefill_diag.to_json()},
        {"decode_diag", decode_diag.to_json()},
        {"gain_pct", gain_pct},
        {"accepted", accepted},
        {"rolled_back", rolled_back},
        {"reject_reason", reject_reason},
    };
}

nlohmann::json HotOptResult::to_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& r : rounds) arr.push_back(r.to_json());
    return nlohmann::json{
        {"ok", ok},
        {"error", error},
        {"stop_reason", hot_stop_reason_name(stop_reason)},
        {"baseline_prefill_tps", baseline_prefill_tps},
        {"baseline_decode_tps", baseline_decode_tps},
        {"best_prefill_tps", best_prefill_tps},
        {"best_decode_tps", best_decode_tps},
        {"rounds", arr},
    };
}

// ============================================================================
// Iterative `-Opt=hot` Optimizer
// ============================================================================
bool run_hot_optimization_in_memory(const ModelIR&               raw_ir,
                                    const ModelConfig&           cfg,
                                    const io::ParsedModel&       parsed_model,
                                    const ProbedHardwareProfile& hw,
                                    const HotOptOptions&         opts,
                                    const StressWorkload&        workload,
                                    HotOptResult&                out_result) {
    out_result = HotOptResult{};
    if (workload.empty()) {
        out_result.error = "Hot optimization requires a non-empty stress workload";
        return false;
    }

    TensorShapeMap weight_shapes = parsed_model.weight_shapes;
    ModelManifest manifest = build_model_manifest_from_shapes(
        cfg, weight_shapes, opts.model_path, static_cast<int>(parsed_model.vocab.tokens.size()));

    AotCompileOptions base_compile_opts = opts.compile_opts;
    base_compile_opts.opt_mode = OptMode::Cold; // Round 0 starts from -Opt=cold

    StressRunOptions s_opts = opts.stress_opts;
    s_opts.concurrency = std::max(1, base_compile_opts.multithread ? std::max(1, base_compile_opts.server_concurrency) : 1);
    s_opts.max_ctx     = base_compile_opts.max_ctx;
    s_opts.page_size   = std::max(1, base_compile_opts.kv_page_size);
    s_opts.kv_dtype    = base_compile_opts.kv_dtype;
    s_opts.enable_op_telemetry = true;

    std::ostringstream log_ss;
    log_ss << "[HotOpt] Starting iterative -Opt=hot compilation (max_rounds=" << opts.max_rounds
           << ", target_gap=" << opts.target_gap_pct << "%, min_gain=" << opts.min_gain_pct
           << "% x " << opts.consecutive_low_gain_rounds
           << ", concurrency=" << s_opts.concurrency
           << ", ctx=" << s_opts.max_ctx
           << ", workload=" << workload.source_name
           << " [" << workload.requests.size() << " reqs])\n";

    auto eval_compile_result = [&](const AotCompileResult& cr,
                                   StressRunMetrics&       out_stress,
                                   DegradationReport&      out_pre_diag,
                                   DegradationReport&      out_dec_diag,
                                   std::string&            out_err) -> bool {
        CompiledRunnerOptions ropts;
        ropts.preferred_backend = base_compile_opts.preferred_backend;
        ropts.verify_manifest   = false; // In-memory ParsedModel already matches
        ropts.cpu_threads       = base_compile_opts.cpu_threads;
        ropts.enable_profiling  = true;

        CompiledModelRunner runner;
        if (!runner.init_from_artifacts(cr.primary_artifact, cr.slave_artifacts, parsed_model, ropts)) {
            out_err = "CompiledModelRunner init failed: " + runner.last_error();
            return false;
        }
        out_stress = run_stress_workload(runner, workload, s_opts);
        if (out_stress.succeeded_requests <= 0) {
            out_err = "All stress workload requests failed during hot evaluation";
            return false;
        }
        out_pre_diag = assert_no_dtype_degradation(cr.primary_artifact.prefill_plan,
                                                   out_stress.runner_telemetry,
                                                   opts.slowdown_threshold);
        out_dec_diag = assert_no_dtype_degradation(cr.primary_artifact.decode_plan,
                                                   out_stress.runner_telemetry,
                                                   opts.slowdown_threshold);
        return true;
    };

    // ---------------- Round 0: -Opt=cold baseline ----------------
    DpFeedbackProfile feedback;
    AotCompileResult best_cr;
    std::string cerr;
    if (!compile_aot_graph(raw_ir, cfg, weight_shapes, hw, base_compile_opts, best_cr, nullptr, &manifest, &cerr)) {
        out_result.error = "Round 0 (-Opt=cold) compile_aot_graph failed: " + cerr;
        return false;
    }

    HotRoundRecord r0;
    r0.round         = 0;
    r0.plan_hash     = best_cr.primary_artifact.compute_plan_hash();
    r0.mutation_desc = "round-0 baseline (-Opt=cold)";
    r0.overrides     = base_compile_opts.overrides;
    if (!eval_compile_result(best_cr, r0.stress_metrics, r0.prefill_diag, r0.decode_diag, cerr)) {
        out_result.error = cerr;
        return false;
    }
    update_dp_feedback_from_telemetry(r0.stress_metrics.runner_telemetry, feedback);

    out_result.baseline_prefill_tps = r0.stress_metrics.aggregate_prefill_tps;
    out_result.baseline_decode_tps  = r0.stress_metrics.aggregate_decode_tps;
    out_result.best_prefill_tps     = out_result.baseline_prefill_tps;
    out_result.best_decode_tps      = out_result.baseline_decode_tps;
    out_result.rounds.push_back(r0);

    log_ss << "[HotOpt] Round 0 (cold): plan_hash=" << r0.plan_hash
           << " prefill=" << r0.stress_metrics.aggregate_prefill_tps << " tok/s"
           << " decode=" << r0.stress_metrics.aggregate_decode_tps << " tok/s"
           << " p95=" << r0.stress_metrics.p95_latency_ms << "ms"
           << " prefix_hit=" << (r0.stress_metrics.prefix_hit_rate * 100.0) << "%\n"
           << "  " << r0.prefill_diag.summary << "\n"
           << "  " << r0.decode_diag.summary << "\n";

    auto candidates = generate_candidate_mutations(base_compile_opts.overrides,
                                                   r0.prefill_diag,
                                                   r0.decode_diag,
                                                   best_cr.primary_artifact);

    const bool r0_has_opt = (!r0.prefill_diag.passed || !r0.decode_diag.passed || !candidates.empty());
    HotStopCheckInput stop_in;
    stop_in.round_index              = 0;
    stop_in.max_rounds               = opts.max_rounds;
    stop_in.has_degraded_or_opt_ops  = r0_has_opt;
    stop_in.measured_prefill_tps     = out_result.best_prefill_tps;
    stop_in.measured_decode_tps      = out_result.best_decode_tps;
    stop_in.theo_prefill_tps         = best_cr.primary_artifact.theoretical.theo_prefill_tps;
    stop_in.theo_decode_tps          = best_cr.primary_artifact.theoretical.theo_decode_sustained_tps;
    stop_in.target_gap_pct           = opts.target_gap_pct;
    stop_in.min_gain_pct             = opts.min_gain_pct;
    stop_in.low_gain_rounds_required = opts.consecutive_low_gain_rounds;
    stop_in.curr_plan_hash           = r0.plan_hash;

    HotStopReason stop_reason = evaluate_hot_stop_condition(stop_in);
    std::string prev_hash = r0.plan_hash;
    int consecutive_low_gain = 0;
    size_t best_round_idx = 0;

    // ---------------- Rounds 1..max_rounds: Feedback-Guided Refinement ----------------
    size_t cand_cursor = 0;
    for (int round = 1; stop_reason == HotStopReason::NotStopped && round <= opts.max_rounds; ++round) {
        ScheduleOverrides next_ov = best_cr.primary_artifact.schedule;
        std::string mut_desc = "dp-feedback-only recompile";
        if (cand_cursor < candidates.size()) {
            next_ov  = candidates[cand_cursor].overrides;
            mut_desc = candidates[cand_cursor].description;
            ++cand_cursor;
        }

        AotCompileOptions round_opts = base_compile_opts;
        round_opts.opt_mode  = OptMode::Hot;
        round_opts.overrides = next_ov;

        AotCompileResult cand_cr;
        if (!compile_aot_graph(raw_ir, cfg, weight_shapes, hw, round_opts, cand_cr, &feedback, &manifest, &cerr)) {
            HotRoundRecord fail_rec;
            fail_rec.round         = round;
            fail_rec.mutation_desc = mut_desc;
            fail_rec.overrides     = next_ov;
            fail_rec.accepted      = false;
            fail_rec.rolled_back   = true;
            fail_rec.reject_reason = "compile_aot_graph failed: " + cerr;
            out_result.rounds.push_back(std::move(fail_rec));
            consecutive_low_gain += 1;
            if (consecutive_low_gain >= opts.consecutive_low_gain_rounds) {
                stop_reason = HotStopReason::DiminishingReturns;
            }
            continue;
        }

        HotRoundRecord rec;
        rec.round         = round;
        rec.plan_hash     = cand_cr.primary_artifact.compute_plan_hash();
        rec.mutation_desc = mut_desc;
        rec.overrides     = next_ov;

        if (!eval_compile_result(cand_cr, rec.stress_metrics, rec.prefill_diag, rec.decode_diag, cerr)) {
            rec.accepted      = false;
            rec.rolled_back   = true;
            rec.reject_reason = cerr;
            out_result.rounds.push_back(std::move(rec));
            consecutive_low_gain += 1;
            continue;
        }

        update_dp_feedback_from_telemetry(rec.stress_metrics.runner_telemetry, feedback);

        const double pre_tps = rec.stress_metrics.aggregate_prefill_tps;
        const double dec_tps = rec.stress_metrics.aggregate_decode_tps;
        const double pre_gain = (out_result.best_prefill_tps > 1e-6)
                                    ? ((pre_tps - out_result.best_prefill_tps) / out_result.best_prefill_tps) * 100.0
                                    : 0.0;
        const double dec_gain = (out_result.best_decode_tps > 1e-6)
                                    ? ((dec_tps - out_result.best_decode_tps) / out_result.best_decode_tps) * 100.0
                                    : 0.0;
        rec.gain_pct = 0.5 * (pre_gain + dec_gain);

        // Zero-Regression Guard: reject & rollback if Prefill OR Decode regresses vs best-so-far
        if (is_regression_vs_best(pre_tps, dec_tps,
                                  out_result.best_prefill_tps, out_result.best_decode_tps,
                                  opts.regression_tolerance_pct)) {
            rec.accepted      = false;
            rec.rolled_back   = true;
            rec.reject_reason = "Zero-Regression Guard: candidate regressed Prefill or Decode vs best";
            consecutive_low_gain += 1;
        } else if (pre_gain > 0.0 || dec_gain > 0.0) {
            rec.accepted   = true;
            best_cr        = std::move(cand_cr);
            best_round_idx = out_result.rounds.size();
            out_result.best_prefill_tps = std::max(out_result.best_prefill_tps, pre_tps);
            out_result.best_decode_tps  = std::max(out_result.best_decode_tps, dec_tps);
            if (std::max(pre_gain, dec_gain) < opts.min_gain_pct) {
                consecutive_low_gain += 1;
            } else {
                consecutive_low_gain = 0;
            }
        } else {
            rec.accepted      = false;
            rec.rolled_back   = true;
            rec.reject_reason = "No improvement over best-so-far";
            consecutive_low_gain += 1;
        }

        log_ss << "[HotOpt] Round " << round << " (" << mut_desc << "): plan_hash=" << rec.plan_hash
               << " prefill=" << pre_tps << " tok/s (" << (pre_gain >= 0 ? "+" : "") << pre_gain << "%)"
               << " decode=" << dec_tps << " tok/s (" << (dec_gain >= 0 ? "+" : "") << dec_gain << "%)"
               << " -> " << (rec.accepted ? "ACCEPTED" : ("ROLLED BACK: " + rec.reject_reason)) << "\n";

        const bool still_optimizable =
            (!rec.prefill_diag.passed || !rec.decode_diag.passed || cand_cursor < candidates.size());

        stop_in.round_index              = round;
        stop_in.has_degraded_or_opt_ops  = still_optimizable;
        stop_in.measured_prefill_tps     = out_result.best_prefill_tps;
        stop_in.measured_decode_tps      = out_result.best_decode_tps;
        stop_in.theo_prefill_tps         = best_cr.primary_artifact.theoretical.theo_prefill_tps;
        stop_in.theo_decode_tps          = best_cr.primary_artifact.theoretical.theo_decode_sustained_tps;
        stop_in.last_gain_pct            = rec.gain_pct;
        stop_in.consecutive_low_gain     = consecutive_low_gain;
        stop_in.prev_plan_hash           = prev_hash;
        stop_in.curr_plan_hash           = rec.plan_hash;

        prev_hash = rec.plan_hash;
        out_result.rounds.push_back(std::move(rec));
        stop_reason = evaluate_hot_stop_condition(stop_in);
    }

    if (stop_reason == HotStopReason::NotStopped) {
        stop_reason = HotStopReason::MaxRoundsReached;
    }

    best_cr.primary_artifact.opt_mode = OptMode::Hot;
    for (auto& sl : best_cr.slave_artifacts) sl.opt_mode = OptMode::Hot;
    out_result.stop_reason = stop_reason;

    // Enrich artifact with empirical measured throughput/efficiency + per-op roofline gaps
    if (best_round_idx < out_result.rounds.size()) {
        enrich_artifact_with_empirical_diagnostics(
            best_cr.primary_artifact,
            out_result.rounds[best_round_idx],
            out_result.best_prefill_tps,
            out_result.best_decode_tps);
        for (auto& sl : best_cr.slave_artifacts) {
            sl.bottleneck_diagnostics   = best_cr.primary_artifact.bottleneck_diagnostics;
            sl.measured_prefill_tps     = best_cr.primary_artifact.measured_prefill_tps;
            sl.measured_decode_tps      = best_cr.primary_artifact.measured_decode_tps;
            sl.measured_prefill_eff_pct = best_cr.primary_artifact.measured_prefill_eff_pct;
            sl.measured_decode_eff_pct  = best_cr.primary_artifact.measured_decode_eff_pct;
        }
    }

    log_ss << "[HotOpt] Finished after " << out_result.rounds.size()
           << " round(s), stop_reason=" << hot_stop_reason_name(stop_reason)
           << ", best_prefill=" << out_result.best_prefill_tps << " tok/s"
           << " (" << best_cr.primary_artifact.measured_prefill_eff_pct << "% of wall)"
           << ", best_decode=" << out_result.best_decode_tps << " tok/s"
           << " (" << best_cr.primary_artifact.measured_decode_eff_pct << "% of wall)\n"
           << format_bottleneck_diagnostics_section(best_cr.primary_artifact);
    out_result.report_log = log_ss.str();

    best_cr.primary_artifact.opt_metadata["hot_opt"] = out_result.to_json();
    best_cr.compile_log = format_aot_artifact_info(best_cr.primary_artifact, /*as_json=*/false) +
                          "\n" + out_result.report_log;
    best_cr.primary_artifact.compiler_log = best_cr.compile_log;

    if (!opts.compile_opts.output_path.empty()) {
        std::string save_err;
        if (!save_aot_compile_result(best_cr, opts.compile_opts.output_path, &save_err)) {
            out_result.error = "Failed to save -Opt=hot artifact: " + save_err;
            return false;
        }
    }

    out_result.best_compile_result = std::move(best_cr);
    out_result.ok = true;
    return true;
}

bool run_hot_optimization(const HotOptOptions& opts, HotOptResult& out_result) {
    out_result = HotOptResult{};
    if (opts.model_path.empty()) {
        out_result.error = "Hot optimization requires model_path";
        return false;
    }

    // 1. Load model once into memory so iterative rounds skip redundant disk reads
    io::ParsedModel parsed;
    std::string err;
    if (!io::load_model_file(opts.model_path, opts.compile_opts.max_ctx, parsed, &err)) {
        out_result.error = "Failed to load model '" + opts.model_path + "': " + err;
        return false;
    }

    // 2. Resolve architecture IR
    ModelIR raw_ir;
    if (!resolve_model_ir(parsed.cfg, parsed.weight_shapes, opts.model_path, opts.oom_path, raw_ir, &err)) {
        out_result.error = err;
        return false;
    }

    // 3. Probe hardware once (uses disk cache under ~/.llmoo/hw_cache)
    ProbedHardwareProfile hw;
    HwProbeOptions probe_opts;
    probe_opts.cpu_threads = opts.compile_opts.cpu_threads;
    if (!probe_hardware_profile(hw, probe_opts, opts.compile_opts.preferred_backend, &err)) {
        out_result.error = "Hardware probe failed: " + err;
        return false;
    }

    // 4. Load recorded trace OR generate sample-free novel stress workload
    StressWorkload workload;
    if (!opts.workload_jsonl_path.empty()) {
        if (!load_recorded_workload(opts.workload_jsonl_path, workload, &err)) {
            out_result.error = err;
            return false;
        }
    } else {
        NovelStressOptions nopts = opts.novel_opts;
        nopts.max_ctx     = opts.compile_opts.max_ctx;
        nopts.concurrency = std::max(1, opts.compile_opts.server_concurrency);
        workload = build_novel_stress_workload(opts.novel_path, nopts);
    }

    return run_hot_optimization_in_memory(raw_ir, parsed.cfg, parsed, hw, opts, workload, out_result);
}

} // namespace llmoo::opt
