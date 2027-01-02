#include "llmoo/ir/aot_artifact.hpp"

#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/kernel_tuner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace llmoo {

namespace {

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string to_upper_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string fnv1a_128_hex_str(const std::string& data) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9E3779B97F4A7C15ULL;
    for (unsigned char c : data) {
        h1 ^= static_cast<uint64_t>(c);
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(c) + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2);
        h2 *= 1099511628211ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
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

FusedStepKind parse_fused_step_kind(const std::string& s) noexcept {
    if (s == "FusedQKV")            return FusedStepKind::FusedQKV;
    if (s == "FusedParallelLinear") return FusedStepKind::FusedParallelLinear;
    if (s == "FusedGateUpSwiGLU")   return FusedStepKind::FusedGateUpSwiGLU;
    if (s == "FusedGateUpGeGLU")    return FusedStepKind::FusedGateUpGeGLU;
    if (s == "FusedRopeCache")      return FusedStepKind::FusedRopeCache;
    if (s == "FusedResidualNorm")   return FusedStepKind::FusedResidualNorm;
    if (s == "FusedLinearResidual") return FusedStepKind::FusedLinearResidual;
    if (s == "FusedElemChain")      return FusedStepKind::FusedElemChain;
    if (s == "FusedMoeRouterTopK")  return FusedStepKind::FusedMoeRouterTopK;
    if (s == "FusedNormAdaLN")      return FusedStepKind::FusedNormAdaLN;
    if (s == "FusedGateResidual")   return FusedStepKind::FusedGateResidual;
    return FusedStepKind::SingleOp;
}

bool parse_op_type_name(const std::string& s, OpType& out) noexcept {
    for (size_t i = 0; i < kOpTypeCount; ++i) {
        const auto op = static_cast<OpType>(i);
        if (s == op_type_name(op)) {
            out = op;
            return true;
        }
    }
    return false;
}

CacheMode parse_cache_mode_str(const std::string& s) noexcept {
    if (s == "Ring") return CacheMode::Ring;
    if (s == "Set")  return CacheMode::Set;
    return CacheMode::Append;
}

VirtualCacheKind parse_virtual_cache_kind_str(const std::string& s) noexcept {
    if (s == "PagedAppend") return VirtualCacheKind::PagedAppend;
    if (s == "PagedRing")   return VirtualCacheKind::PagedRing;
    if (s == "SlotState")   return VirtualCacheKind::SlotState;
    return VirtualCacheKind::Direct;
}

// Sparse delta serialization for OpAttr (emits only non-default fields so .llmooc stays < 100 KB!)
nlohmann::json op_attr_to_json(const OpAttr& a) {
    const OpAttr def{};
    nlohmann::json j = nlohmann::json::object();
    auto put_f = [&](const char* k, float v, float dv) {
        if (std::fabs(v - dv) > 1e-8f) j[k] = v;
    };
    auto put_i = [&](const char* k, int v, int dv) {
        if (v != dv) j[k] = v;
    };
    auto put_b = [&](const char* k, bool v, bool dv) {
        if (v != dv) j[k] = v;
    };

    put_f("rope_base",         a.rope_base,         def.rope_base);
    put_f("rope_rotary",       a.rope_rotary,       def.rope_rotary);
    put_f("eps",               a.eps,               def.eps);
    put_f("softcap",           a.softcap,           def.softcap);
    put_f("scale",             a.scale,             def.scale);
    put_i("n_head",            a.n_head,            def.n_head);
    put_i("n_head_kv",         a.n_head_kv,         def.n_head_kv);
    put_i("head_dim",          a.head_dim,          def.head_dim);
    put_i("ring_len",          a.ring_len,          def.ring_len);
    put_i("slice_offset",      a.slice_offset,      def.slice_offset);
    put_i("slice_len",         a.slice_len,         def.slice_len);
    put_i("shared_layer",      a.shared_layer,      def.shared_layer);
    put_b("add_one_weight",    a.add_one_weight,    def.add_one_weight);
    put_b("rope_interleaved",  a.rope_interleaved,  def.rope_interleaved);
    put_i("kernel_size",       a.kernel_size,       def.kernel_size);
    put_i("stride",            a.stride,            def.stride);
    put_i("padding",           a.padding,           def.padding);
    put_i("dilation",          a.dilation,          def.dilation);
    put_i("groups",            a.groups,            def.groups);
    put_i("axis0",             a.axis0,             def.axis0);
    put_i("axis1",             a.axis1,             def.axis1);
    put_f("scalar",            a.scalar,            def.scalar);
    put_f("clamp_min",         a.clamp_min,         def.clamp_min);
    put_f("clamp_max",         a.clamp_max,         def.clamp_max);
    put_i("axis",              a.axis,              def.axis);
    put_b("keepdim",           a.keepdim,           def.keepdim);
    put_b("is_min",            a.is_min,            def.is_min);
    put_b("transpose_b",       a.transpose_b,       def.transpose_b);
    put_i("repeats",           a.repeats,           def.repeats);
    put_i("reshape_dim",       a.reshape_dim,       def.reshape_dim);
    put_i("in_h",              a.in_h,              def.in_h);
    put_i("in_w",              a.in_w,              def.in_w);
    put_i("kernel_h",          a.kernel_h,          def.kernel_h);
    put_i("kernel_w",          a.kernel_w,          def.kernel_w);
    put_i("scale_factor",      a.scale_factor,      def.scale_factor);
    put_i("spatial_mode",      a.spatial_mode,      def.spatial_mode);
    put_b("rope_2d",           a.rope_2d,           def.rope_2d);
    put_i("top_k",             a.top_k,             def.top_k);
    put_b("norm_topk",         a.norm_topk,         def.norm_topk);
    put_f("routed_scale",      a.routed_scale,      def.routed_scale);
    put_i("n_experts",         a.n_experts,         def.n_experts);
    put_i("moe_block_m",       a.moe_block_m,       def.moe_block_m);
    put_i("moe_act",           a.moe_act,           def.moe_act);
    put_b("moe_capacity_drop", a.moe_capacity_drop, def.moe_capacity_drop);
    put_b("moe_grouped_gemm",  a.moe_grouped_gemm,  def.moe_grouped_gemm);
    put_b("moe_fuse_gate_up",  a.moe_fuse_gate_up,  def.moe_fuse_gate_up);
    put_i("kernel_t",          a.kernel_t,          def.kernel_t);
    put_i("stride_t",          a.stride_t,          def.stride_t);
    put_i("stride_h",          a.stride_h,          def.stride_h);
    put_i("stride_w",          a.stride_w,          def.stride_w);
    put_i("pad_t",             a.pad_t,             def.pad_t);
    put_i("pad_h",             a.pad_h,             def.pad_h);
    put_i("pad_w",             a.pad_w,             def.pad_w);
    put_i("pad_mode",          a.pad_mode,          def.pad_mode);
    put_i("up_t",              a.up_t,              def.up_t);
    put_i("up_h",              a.up_h,              def.up_h);
    put_i("up_w",              a.up_w,              def.up_w);
    put_i("drop_t",            a.drop_t,            def.drop_t);
    put_i("mod_scale_off",     a.mod_scale_off,     def.mod_scale_off);
    put_i("mod_shift_off",     a.mod_shift_off,     def.mod_shift_off);
    put_b("gelu_tanh",         a.gelu_tanh,         def.gelu_tanh);
    put_i("cast_dtype",        a.cast_dtype,        def.cast_dtype);
    return j;
}

OpAttr op_attr_from_json(const nlohmann::json& j) {
    OpAttr a{};
    if (!j.is_object()) return a;
    a.rope_base         = j.value("rope_base",         a.rope_base);
    a.rope_rotary       = j.value("rope_rotary",       a.rope_rotary);
    a.eps               = j.value("eps",               a.eps);
    a.softcap           = j.value("softcap",           a.softcap);
    a.scale             = j.value("scale",             a.scale);
    a.n_head            = j.value("n_head",            a.n_head);
    a.n_head_kv         = j.value("n_head_kv",         a.n_head_kv);
    a.head_dim          = j.value("head_dim",          a.head_dim);
    a.ring_len          = j.value("ring_len",          a.ring_len);
    a.slice_offset      = j.value("slice_offset",      a.slice_offset);
    a.slice_len         = j.value("slice_len",         a.slice_len);
    a.shared_layer      = j.value("shared_layer",      a.shared_layer);
    a.add_one_weight    = j.value("add_one_weight",    a.add_one_weight);
    a.rope_interleaved  = j.value("rope_interleaved",  a.rope_interleaved);
    a.kernel_size       = j.value("kernel_size",       a.kernel_size);
    a.stride            = j.value("stride",            a.stride);
    a.padding           = j.value("padding",           a.padding);
    a.dilation          = j.value("dilation",          a.dilation);
    a.groups            = j.value("groups",            a.groups);
    a.axis0             = j.value("axis0",             a.axis0);
    a.axis1             = j.value("axis1",             a.axis1);
    a.scalar            = j.value("scalar",            a.scalar);
    a.clamp_min         = j.value("clamp_min",         a.clamp_min);
    a.clamp_max         = j.value("clamp_max",         a.clamp_max);
    a.axis              = j.value("axis",              a.axis);
    a.keepdim           = j.value("keepdim",           a.keepdim);
    a.is_min            = j.value("is_min",            a.is_min);
    a.transpose_b       = j.value("transpose_b",       a.transpose_b);
    a.repeats           = j.value("repeats",           a.repeats);
    a.reshape_dim       = j.value("reshape_dim",       a.reshape_dim);
    a.in_h              = j.value("in_h",              a.in_h);
    a.in_w              = j.value("in_w",              a.in_w);
    a.kernel_h          = j.value("kernel_h",          a.kernel_h);
    a.kernel_w          = j.value("kernel_w",          a.kernel_w);
    a.scale_factor      = j.value("scale_factor",      a.scale_factor);
    a.spatial_mode      = j.value("spatial_mode",      a.spatial_mode);
    a.rope_2d           = j.value("rope_2d",           a.rope_2d);
    a.top_k             = j.value("top_k",             a.top_k);
    a.norm_topk         = j.value("norm_topk",         a.norm_topk);
    a.routed_scale      = j.value("routed_scale",      a.routed_scale);
    a.n_experts         = j.value("n_experts",         a.n_experts);
    a.moe_block_m       = j.value("moe_block_m",       a.moe_block_m);
    a.moe_act           = j.value("moe_act",           a.moe_act);
    a.moe_capacity_drop = j.value("moe_capacity_drop", a.moe_capacity_drop);
    a.moe_grouped_gemm  = j.value("moe_grouped_gemm",  a.moe_grouped_gemm);
    a.moe_fuse_gate_up  = j.value("moe_fuse_gate_up",  a.moe_fuse_gate_up);
    a.kernel_t          = j.value("kernel_t",          a.kernel_t);
    a.stride_t          = j.value("stride_t",          a.stride_t);
    a.stride_h          = j.value("stride_h",          a.stride_h);
    a.stride_w          = j.value("stride_w",          a.stride_w);
    a.pad_t             = j.value("pad_t",             a.pad_t);
    a.pad_h             = j.value("pad_h",             a.pad_h);
    a.pad_w             = j.value("pad_w",             a.pad_w);
    a.pad_mode          = j.value("pad_mode",          a.pad_mode);
    a.up_t              = j.value("up_t",              a.up_t);
    a.up_h              = j.value("up_h",              a.up_h);
    a.up_w              = j.value("up_w",              a.up_w);
    a.drop_t            = j.value("drop_t",            a.drop_t);
    a.mod_scale_off     = j.value("mod_scale_off",     a.mod_scale_off);
    a.mod_shift_off     = j.value("mod_shift_off",     a.mod_shift_off);
    a.gelu_tanh         = j.value("gelu_tanh",         a.gelu_tanh);
    a.cast_dtype        = j.value("cast_dtype",        a.cast_dtype);
    return a;
}

std::string fmt_bytes_human(size_t b) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (b >= (1ULL << 30)) {
        oss << (static_cast<double>(b) / static_cast<double>(1ULL << 30)) << " GiB";
    } else if (b >= (1ULL << 20)) {
        oss << (static_cast<double>(b) / static_cast<double>(1ULL << 20)) << " MiB";
    } else if (b >= (1ULL << 10)) {
        oss << (static_cast<double>(b) / static_cast<double>(1ULL << 10)) << " KiB";
    } else {
        oss << b << " B";
    }
    return oss.str();
}

} // namespace

// ============================================================================
// Enum Parsing & Formatting
// ============================================================================
const char* artifact_role_name(ArtifactRole r) noexcept {
    switch (r) {
        case ArtifactRole::Single: return "single";
        case ArtifactRole::Master: return "master";
        case ArtifactRole::Slave:  return "slave";
    }
    return "single";
}

bool parse_artifact_role(const std::string& s, ArtifactRole& out) noexcept {
    const std::string l = to_lower_str(s);
    if (l == "single") { out = ArtifactRole::Single; return true; }
    if (l == "master") { out = ArtifactRole::Master; return true; }
    if (l == "slave")  { out = ArtifactRole::Slave;  return true; }
    return false;
}

const char* compile_mode_name(CompileMode m) noexcept {
    switch (m) {
        case CompileMode::SingleGpu:    return "single-gpu";
        case CompileMode::GpuCpu:       return "gpu-cpu";
        case CompileMode::MultiMachine: return "multi-machine";
    }
    return "single-gpu";
}

bool parse_compile_mode(const std::string& s, CompileMode& out) noexcept {
    const std::string l = to_lower_str(s);
    if (l == "single-gpu" || l == "single_gpu" || l == "single") {
        out = CompileMode::SingleGpu;
        return true;
    }
    if (l == "gpu-cpu" || l == "gpu_cpu" || l == "gpucpu" || l == "heterogeneous") {
        out = CompileMode::GpuCpu;
        return true;
    }
    if (l == "multi-machine" || l == "multi_machine" || l == "multimachine" || l == "distributed") {
        out = CompileMode::MultiMachine;
        return true;
    }
    return false;
}

const char* opt_mode_name(OptMode m) noexcept {
    switch (m) {
        case OptMode::Cold: return "cold";
        case OptMode::Hot:  return "hot";
        case OptMode::Ai:   return "ai";
    }
    return "cold";
}

bool parse_opt_mode(const std::string& s, OptMode& out) noexcept {
    const std::string l = to_lower_str(s);
    if (l == "cold" || l == "0" || l == "o0" || l == "o1") {
        out = OptMode::Cold;
        return true;
    }
    if (l == "hot" || l == "pgo") {
        out = OptMode::Hot;
        return true;
    }
    if (l == "ai" || l == "mcp") {
        out = OptMode::Ai;
        return true;
    }
    return false;
}

bool parse_dtype_str(const std::string& s, DType& out) noexcept {
    const std::string u = to_upper_str(s);
    if (u == "FP32" || u == "FLOAT32") { out = DType::F32;  return true; }
    if (u == "FP16" || u == "FLOAT16") { out = DType::F16;  return true; }
    if (u == "BFLOAT16")               { out = DType::BF16; return true; }
    for (uint8_t i = 0; i <= static_cast<uint8_t>(DType::UNKNOWN); ++i) {
        const auto dt = static_cast<DType>(i);
        if (u == dtype_name(dt)) {
            out = dt;
            return true;
        }
    }
    return false;
}

// ============================================================================
// Struct JSON Serialization
// ============================================================================
nlohmann::json ScheduleOverrides::to_json() const {
    nlohmann::json j = nlohmann::json::object();
    auto put_opt_b = [&](const char* k, const std::optional<bool>& v) {
        if (v.has_value()) j[k] = *v;
    };
    put_opt_b("prefill_fuse_qkv",           prefill_fuse_qkv);
    put_opt_b("prefill_fuse_gate_up",       prefill_fuse_gate_up);
    put_opt_b("prefill_fuse_residual_norm", prefill_fuse_residual_norm);
    put_opt_b("prefill_fuse_rope_cache",    prefill_fuse_rope_cache);
    put_opt_b("prefill_fuse_elem_chain",    prefill_fuse_elem_chain);
    put_opt_b("decode_fuse_qkv",            decode_fuse_qkv);
    put_opt_b("decode_fuse_gate_up",        decode_fuse_gate_up);
    put_opt_b("decode_fuse_residual_norm",  decode_fuse_residual_norm);
    put_opt_b("decode_fuse_rope_cache",     decode_fuse_rope_cache);
    put_opt_b("decode_fuse_elem_chain",     decode_fuse_elem_chain);
    put_opt_b("decode_fuse_lmhead_argmax",  decode_fuse_lmhead_argmax);

    j["prefill_chunk_size"]     = prefill_chunk_size;
    j["prefill_kernel_variant"] = prefill_kernel_variant;
    j["decode_kernel_variant"]  = decode_kernel_variant;

    nlohmann::json pl_p = nlohmann::json::object();
    for (const auto& [l, v] : per_layer_prefill_variant) pl_p[std::to_string(l)] = v;
    j["per_layer_prefill_variant"] = std::move(pl_p);

    nlohmann::json pl_d = nlohmann::json::object();
    for (const auto& [l, v] : per_layer_decode_variant) pl_d[std::to_string(l)] = v;
    j["per_layer_decode_variant"] = std::move(pl_d);

    j["per_dtype_prefill_variant"]   = per_dtype_prefill_variant;
    j["per_dtype_decode_variant"]    = per_dtype_decode_variant;
    j["forced_gpu_layer_count"]      = forced_gpu_layer_count;
    j["pinned_shared_weight_groups"] = pinned_shared_weight_groups;
    if (kv_dtype_override.has_value()) {
        j["kv_dtype_override"] = dtype_name(*kv_dtype_override);
    }
    j["kv_page_size_override"] = kv_page_size_override;
    j["cpu_threads_override"]  = cpu_threads_override;
    return j;
}

ScheduleOverrides ScheduleOverrides::from_json(const nlohmann::json& j) {
    ScheduleOverrides s;
    if (!j.is_object()) return s;
    auto get_opt_b = [&](const char* k, std::optional<bool>& out) {
        if (j.contains(k) && j.at(k).is_boolean()) out = j.at(k).get<bool>();
    };
    get_opt_b("prefill_fuse_qkv",           s.prefill_fuse_qkv);
    get_opt_b("prefill_fuse_gate_up",       s.prefill_fuse_gate_up);
    get_opt_b("prefill_fuse_residual_norm", s.prefill_fuse_residual_norm);
    get_opt_b("prefill_fuse_rope_cache",    s.prefill_fuse_rope_cache);
    get_opt_b("prefill_fuse_elem_chain",    s.prefill_fuse_elem_chain);
    get_opt_b("decode_fuse_qkv",            s.decode_fuse_qkv);
    get_opt_b("decode_fuse_gate_up",        s.decode_fuse_gate_up);
    get_opt_b("decode_fuse_residual_norm",  s.decode_fuse_residual_norm);
    get_opt_b("decode_fuse_rope_cache",     s.decode_fuse_rope_cache);
    get_opt_b("decode_fuse_elem_chain",     s.decode_fuse_elem_chain);
    get_opt_b("decode_fuse_lmhead_argmax",  s.decode_fuse_lmhead_argmax);

    s.prefill_chunk_size     = j.value("prefill_chunk_size", 0);
    s.prefill_kernel_variant = j.value("prefill_kernel_variant", std::string());
    s.decode_kernel_variant  = j.value("decode_kernel_variant", std::string());

    if (j.contains("per_layer_prefill_variant") && j.at("per_layer_prefill_variant").is_object()) {
        for (auto it = j.at("per_layer_prefill_variant").begin(); it != j.at("per_layer_prefill_variant").end(); ++it) {
            if (it.value().is_string()) s.per_layer_prefill_variant[std::atoi(it.key().c_str())] = it.value().get<std::string>();
        }
    }
    if (j.contains("per_layer_decode_variant") && j.at("per_layer_decode_variant").is_object()) {
        for (auto it = j.at("per_layer_decode_variant").begin(); it != j.at("per_layer_decode_variant").end(); ++it) {
            if (it.value().is_string()) s.per_layer_decode_variant[std::atoi(it.key().c_str())] = it.value().get<std::string>();
        }
    }
    if (j.contains("per_dtype_prefill_variant") && j.at("per_dtype_prefill_variant").is_object()) {
        s.per_dtype_prefill_variant = j.at("per_dtype_prefill_variant").get<std::map<std::string, std::string>>();
    }
    if (j.contains("per_dtype_decode_variant") && j.at("per_dtype_decode_variant").is_object()) {
        s.per_dtype_decode_variant = j.at("per_dtype_decode_variant").get<std::map<std::string, std::string>>();
    }
    s.forced_gpu_layer_count = j.value("forced_gpu_layer_count", -1);
    if (j.contains("pinned_shared_weight_groups") && j.at("pinned_shared_weight_groups").is_object()) {
        s.pinned_shared_weight_groups = j.at("pinned_shared_weight_groups").get<std::map<std::string, std::string>>();
    }
    if (j.contains("kv_dtype_override") && j.at("kv_dtype_override").is_string()) {
        DType dt = DType::F16;
        if (parse_dtype_str(j.at("kv_dtype_override").get<std::string>(), dt)) {
            s.kv_dtype_override = dt;
        }
    }
    s.kv_page_size_override = j.value("kv_page_size_override", 0);
    s.cpu_threads_override  = j.value("cpu_threads_override", 0);
    return s;
}

nlohmann::json AotCompileOptions::to_json() const {
    return {
        {"mode",                      compile_mode_name(mode)},
        {"opt_mode",                  opt_mode_name(opt_mode)},
        {"multithread",               multithread},
        {"cpu_threads",               cpu_threads},
        {"server_concurrency",        server_concurrency},
        {"max_ctx",                   max_ctx},
        {"kv_dtype",                  dtype_name(kv_dtype)},
        {"kv_page_size",              kv_page_size},
        {"vram_budget_bytes",         vram_budget_bytes},
        {"vram_safety_reserve_bytes", vram_safety_reserve_bytes},
        {"force_split",               force_split},
        {"prefill_len",               prefill_len},
        {"decode_ctx",                decode_ctx},
        {"bundle_weights",            bundle_weights},
        {"preferred_backend",         preferred_backend},
        {"output_path",               output_path},
        {"slave_targets",             slave_targets},
        {"overrides",                 overrides.to_json()},
    };
}

AotCompileOptions AotCompileOptions::from_json(const nlohmann::json& j) {
    AotCompileOptions o;
    if (!j.is_object()) return o;
    if (j.contains("mode") && j.at("mode").is_string()) {
        (void)parse_compile_mode(j.at("mode").get<std::string>(), o.mode);
    }
    if (j.contains("opt_mode") && j.at("opt_mode").is_string()) {
        (void)parse_opt_mode(j.at("opt_mode").get<std::string>(), o.opt_mode);
    }
    o.multithread               = j.value("multithread", o.multithread);
    o.cpu_threads               = j.value("cpu_threads", o.cpu_threads);
    o.server_concurrency        = j.value("server_concurrency", o.server_concurrency);
    o.max_ctx                   = j.value("max_ctx", o.max_ctx);
    if (j.contains("kv_dtype") && j.at("kv_dtype").is_string()) {
        (void)parse_dtype_str(j.at("kv_dtype").get<std::string>(), o.kv_dtype);
    }
    o.kv_page_size              = j.value("kv_page_size", o.kv_page_size);
    o.vram_budget_bytes         = j.value("vram_budget_bytes", o.vram_budget_bytes);
    o.vram_safety_reserve_bytes = j.value("vram_safety_reserve_bytes", o.vram_safety_reserve_bytes);
    o.force_split               = j.value("force_split", o.force_split);
    o.prefill_len               = j.value("prefill_len", o.prefill_len);
    o.decode_ctx                = j.value("decode_ctx", o.decode_ctx);
    o.bundle_weights            = j.value("bundle_weights", o.bundle_weights);
    o.preferred_backend         = j.value("preferred_backend", std::string());
    o.output_path               = j.value("output_path", std::string());
    if (j.contains("slave_targets") && j.at("slave_targets").is_array()) {
        o.slave_targets = j.at("slave_targets").get<std::vector<std::string>>();
    }
    if (j.contains("overrides") && j.at("overrides").is_object()) {
        o.overrides = ScheduleOverrides::from_json(j.at("overrides"));
    }
    return o;
}

nlohmann::json TensorManifestEntry::to_json() const {
    return {
        {"name",        name},
        {"dims",        dims},
        {"dtype",       dtype_name(dtype)},
        {"byte_size",   byte_size},
        {"file_offset", file_offset},
    };
}

TensorManifestEntry TensorManifestEntry::from_json(const nlohmann::json& j) {
    TensorManifestEntry e;
    e.name = j.value("name", std::string());
    if (j.contains("dims") && j.at("dims").is_array()) {
        e.dims = j.at("dims").get<std::vector<int64_t>>();
    }
    if (j.contains("dtype") && j.at("dtype").is_string()) {
        (void)parse_dtype_str(j.at("dtype").get<std::string>(), e.dtype);
    }
    e.byte_size   = j.value("byte_size", size_t{0});
    e.file_offset = j.value("file_offset", uint64_t{0});
    return e;
}

TensorShapeMap ModelManifest::to_shape_map() const {
    TensorShapeMap m;
    m.reserve(tensors.size());
    for (const auto& t : tensors) {
        m[t.name] = TensorShape{t.dims, t.dtype, t.byte_size};
    }
    return m;
}

nlohmann::json ModelManifest::to_json() const {
    nlohmann::json tarr = nlohmann::json::array();
    for (const auto& t : tensors) tarr.push_back(t.to_json());
    nlohmann::json cfg_j = model_config.raw().is_object() ? model_config.raw() : nlohmann::json::object();
    if (!model_config.arch.empty()) cfg_j["arch"] = model_config.arch;
    return {
        {"model_path_hint",    model_path_hint},
        {"arch_name",          arch_name},
        {"format_name",        format_name},
        {"file_size_bytes",    file_size_bytes},
        {"manifest_hash",      manifest_hash},
        {"total_weight_bytes", total_weight_bytes},
        {"vocab_size",         vocab_size},
        {"model_config",       std::move(cfg_j)},
        {"tensors",            std::move(tarr)},
    };
}

ModelManifest ModelManifest::from_json(const nlohmann::json& j) {
    ModelManifest m;
    m.model_path_hint    = j.value("model_path_hint", std::string());
    m.arch_name          = j.value("arch_name", std::string());
    m.format_name        = j.value("format_name", std::string("gguf"));
    m.file_size_bytes    = j.value("file_size_bytes", uint64_t{0});
    m.manifest_hash      = j.value("manifest_hash", std::string());
    m.total_weight_bytes = j.value("total_weight_bytes", size_t{0});
    m.vocab_size         = j.value("vocab_size", 0);
    if (j.contains("model_config") && j.at("model_config").is_object()) {
        m.model_config = ModelConfig::from_json(j.at("model_config"));
    }
    if (j.contains("tensors") && j.at("tensors").is_array()) {
        for (const auto& item : j.at("tensors")) {
            m.tensors.push_back(TensorManifestEntry::from_json(item));
        }
    }
    return m;
}

nlohmann::json PlatformCapabilitiesSummary::to_json() const {
    return {
        {"primary_backend",        primary_backend},
        {"primary_device_name",    primary_device_name},
        {"secondary_backend",      secondary_backend},
        {"secondary_device_name",  secondary_device_name},
        {"is_unified_memory",      is_unified_memory},
        {"cpu_cores",              cpu_cores},
        {"configured_cpu_threads", configured_cpu_threads},
        {"free_vram_bytes",        free_vram_bytes},
        {"usable_vram_bytes",      usable_vram_bytes},
        {"total_ram_bytes",        total_ram_bytes},
        {"sustained_bw_gbps",      sustained_bw_gbps},
        {"peak_bw_gbps",           peak_bw_gbps},
        {"peak_compute_tflops",    peak_compute_tflops},
        {"cpu_sustained_bw_gbps",  cpu_sustained_bw_gbps},
        {"cpu_compute_tflops",     cpu_compute_tflops},
        {"link_transport",         link_transport},
        {"link_latency_us",        link_latency_us},
        {"link_bandwidth_gbps",    link_bandwidth_gbps},
    };
}

PlatformCapabilitiesSummary PlatformCapabilitiesSummary::from_json(const nlohmann::json& j) {
    PlatformCapabilitiesSummary p;
    p.primary_backend        = j.value("primary_backend", std::string());
    p.primary_device_name    = j.value("primary_device_name", std::string());
    p.secondary_backend      = j.value("secondary_backend", std::string());
    p.secondary_device_name  = j.value("secondary_device_name", std::string());
    p.is_unified_memory      = j.value("is_unified_memory", false);
    p.cpu_cores              = j.value("cpu_cores", 1);
    p.configured_cpu_threads = j.value("configured_cpu_threads", 1);
    p.free_vram_bytes        = j.value("free_vram_bytes", size_t{0});
    p.usable_vram_bytes      = j.value("usable_vram_bytes", size_t{0});
    p.total_ram_bytes        = j.value("total_ram_bytes", size_t{0});
    p.sustained_bw_gbps      = j.value("sustained_bw_gbps", 0.0);
    p.peak_bw_gbps           = j.value("peak_bw_gbps", 0.0);
    p.peak_compute_tflops    = j.value("peak_compute_tflops", 0.0);
    p.cpu_sustained_bw_gbps  = j.value("cpu_sustained_bw_gbps", 0.0);
    p.cpu_compute_tflops     = j.value("cpu_compute_tflops", 0.0);
    p.link_transport         = j.value("link_transport", std::string());
    p.link_latency_us        = j.value("link_latency_us", 0.0);
    p.link_bandwidth_gbps    = j.value("link_bandwidth_gbps", 0.0);
    return p;
}

nlohmann::json TheoreticalPerfSummary::to_json() const {
    return {
        {"theo_prefill_tps",             theo_prefill_tps},
        {"theo_decode_sustained_tps",    theo_decode_sustained_tps},
        {"theo_decode_peak_tps",         theo_decode_peak_tps},
        {"theo_concurrent_pipeline_tps", theo_concurrent_pipeline_tps},
        {"dp_estimated_prefill_us",      dp_estimated_prefill_us},
        {"dp_estimated_decode_us",       dp_estimated_decode_us},
        {"total_weight_bytes",           total_weight_bytes},
        {"active_weight_bytes_per_tok",  active_weight_bytes_per_tok},
        {"total_kv_bytes",               total_kv_bytes},
        {"activation_workspace_bytes",   activation_workspace_bytes},
        {"vram_used_bytes",              vram_used_bytes},
        {"ram_used_bytes",               ram_used_bytes},
        {"flops_per_tok",                flops_per_tok},
        {"arithmetic_intensity_decode",  arithmetic_intensity_decode},
    };
}

TheoreticalPerfSummary TheoreticalPerfSummary::from_json(const nlohmann::json& j) {
    TheoreticalPerfSummary t;
    t.theo_prefill_tps             = j.value("theo_prefill_tps", 0.0);
    t.theo_decode_sustained_tps    = j.value("theo_decode_sustained_tps", 0.0);
    t.theo_decode_peak_tps         = j.value("theo_decode_peak_tps", 0.0);
    t.theo_concurrent_pipeline_tps = j.value("theo_concurrent_pipeline_tps", 0.0);
    t.dp_estimated_prefill_us      = j.value("dp_estimated_prefill_us", 0.0);
    t.dp_estimated_decode_us       = j.value("dp_estimated_decode_us", 0.0);
    t.total_weight_bytes           = j.value("total_weight_bytes", size_t{0});
    t.active_weight_bytes_per_tok  = j.value("active_weight_bytes_per_tok", size_t{0});
    t.total_kv_bytes               = j.value("total_kv_bytes", size_t{0});
    t.activation_workspace_bytes   = j.value("activation_workspace_bytes", size_t{0});
    t.vram_used_bytes              = j.value("vram_used_bytes", size_t{0});
    t.ram_used_bytes               = j.value("ram_used_bytes", size_t{0});
    t.flops_per_tok                = j.value("flops_per_tok", 0.0);
    t.arithmetic_intensity_decode  = j.value("arithmetic_intensity_decode", 0.0);
    return t;
}

nlohmann::json PlannedStepMeta::to_json() const {
    return {
        {"step_idx",              step_idx},
        {"op_begin",              op_begin},
        {"op_end",                op_end},
        {"kind",                  fused_step_kind_str(kind)},
        {"primary_weight",        primary_weight},
        {"expected_weight_dtype", dtype_name(expected_weight_dtype)},
        {"kernel_variant",        kernel_variant},
        {"estimated_latency_us",  estimated_latency_us},
        {"estimated_bytes_read",  estimated_bytes_read},
        {"estimated_flops",       estimated_flops},
    };
}

PlannedStepMeta PlannedStepMeta::from_json(const nlohmann::json& j) {
    PlannedStepMeta m;
    m.step_idx       = j.value("step_idx", 0);
    m.op_begin       = j.value("op_begin", 0);
    m.op_end         = j.value("op_end", 0);
    m.kind           = parse_fused_step_kind(j.value("kind", std::string("SingleOp")));
    m.primary_weight = j.value("primary_weight", std::string());
    if (j.contains("expected_weight_dtype") && j.at("expected_weight_dtype").is_string()) {
        (void)parse_dtype_str(j.at("expected_weight_dtype").get<std::string>(), m.expected_weight_dtype);
    }
    m.kernel_variant       = j.value("kernel_variant", std::string("default"));
    m.estimated_latency_us = j.value("estimated_latency_us", 0.0);
    m.estimated_bytes_read = j.value("estimated_bytes_read", size_t{0});
    m.estimated_flops      = j.value("estimated_flops", 0.0);
    return m;
}

// ============================================================================
// Lossless CompiledIR JSON Serialization
// ============================================================================
nlohmann::json serialize_compiled_ir_json(const CompiledIR& c) {
    nlohmann::json ops_j = nlohmann::json::array();
    for (const auto& op : c.ir.ops) {
        nlohmann::json oj = {
            {"op", op_type_name(op.op)},
        };
        if (op.layer_idx != -1)       oj["layer_idx"]  = op.layer_idx;
        if (!op.in0.empty())          oj["in0"]        = op.in0;
        if (!op.in1.empty())          oj["in1"]        = op.in1;
        if (!op.in2.empty())          oj["in2"]        = op.in2;
        if (!op.out.empty())          oj["out"]        = op.out;
        if (!op.weight.empty())       oj["weight"]     = op.weight;
        if (!op.bias.empty())         oj["bias"]       = op.bias;
        if (!op.out2.empty())         oj["out2"]       = op.out2;
        if (!op.cache_refs.empty())   oj["cache_refs"]  = op.cache_refs;
        if (!op.extra_outs.empty())   oj["extra_outs"]  = op.extra_outs;
        if (!op.aux_weight.empty())   oj["aux_weight"]  = op.aux_weight;
        if (!op.aux_weight2.empty())  oj["aux_weight2"] = op.aux_weight2;
        nlohmann::json attr_j = op_attr_to_json(op.attr);
        if (!attr_j.empty())          oj["attr"]       = std::move(attr_j);
        ops_j.push_back(std::move(oj));
    }

    nlohmann::json cv_j = nlohmann::json::array();
    for (const auto& cv : c.ir.cached_vars) {
        cv_j.push_back({
            {"name",    cv.name},
            {"max_len", cv.max_len},
            {"dtype",   dtype_name(cv.dtype)},
        });
    }

    nlohmann::json shapes_j = nlohmann::json::array();
    for (const auto& sh : c.op_shapes) {
        nlohmann::json sj = nlohmann::json::object();
        if (sh.in0_dim != 0)           sj["in0_dim"]        = sh.in0_dim;
        if (sh.in1_dim != 0)           sj["in1_dim"]        = sh.in1_dim;
        if (sh.in2_dim != 0)           sj["in2_dim"]        = sh.in2_dim;
        if (sh.out_dim != 0)           sj["out_dim"]        = sh.out_dim;
        if (!sh.extra_out_dims.empty()) sj["extra_out_dims"] = sh.extra_out_dims;
        if (sh.n_head != 0)            sj["n_head"]         = sh.n_head;
        if (sh.n_head_kv != 0)         sj["n_head_kv"]      = sh.n_head_kv;
        if (sh.head_dim != 0)          sj["head_dim"]       = sh.head_dim;
        if (sh.ring_len != 0)          sj["ring_len"]       = sh.ring_len;
        if (sh.rope_base != 0.0f)      sj["rope_base"]      = sh.rope_base;
        if (sh.eps != 0.0f)            sj["eps"]            = sh.eps;
        if (sh.softcap != 0.0f)        sj["softcap"]        = sh.softcap;
        if (sh.scale != 0.0f)          sj["scale"]          = sh.scale;
        if (sh.weight_dtype != DType::UNKNOWN) sj["weight_dtype"] = dtype_name(sh.weight_dtype);
        shapes_j.push_back(std::move(sj));
    }

    nlohmann::json caches_j = nlohmann::json::array();
    for (const auto& rc : c.caches) {
        caches_j.push_back({
            {"name",        rc.name},
            {"mode",        cache_mode_name(rc.mode)},
            {"dtype",       dtype_name(rc.dtype)},
            {"feature_dim", rc.feature_dim},
            {"length",      rc.length},
            {"n_layers",    rc.n_layers},
            {"per_layer",   rc.per_layer},
            {"total_elems", rc.total_elems},
            {"total_bytes", rc.total_bytes},
        });
    }

    nlohmann::json plan_j = nlohmann::json::array();
    for (const auto& st : c.exec_plan) {
        nlohmann::json sj = {
            {"kind",         fused_step_kind_str(st.kind)},
            {"op_begin",     st.op_begin},
            {"op_end",       st.op_end},
            {"weight_dtype", dtype_name(st.weight_dtype)},
            {"gate_op_idx",  st.gate_op_idx},
            {"up_op_idx",    st.up_op_idx},
        };
        if (!st.kernel_choices.empty()) sj["kernel_choices"] = kernel_choices_to_json(st.kernel_choices);
        plan_j.push_back(std::move(sj));
    }

    nlohmann::json moe_j = nlohmann::json::array();
    for (const auto& ms : c.moe_schedules) {
        moe_j.push_back({
            {"target_fn",        ms.target_fn},
            {"strategy",         ms.strategy},
            {"block_m",          ms.block_m},
            {"fuse_router_topk", ms.fuse_router_topk},
            {"fuse_gate_up_act", ms.fuse_gate_up_act},
            {"combine_epilogue", ms.combine_epilogue},
        });
    }

    nlohmann::json cs_arr = nlohmann::json::array();
    for (const auto& cs : c.serving_schedule.cache_specs) {
        cs_arr.push_back({
            {"cache_name",          cs.cache_name},
            {"kind",                virtual_cache_kind_name(cs.kind)},
            {"page_size",           cs.page_size},
            {"window",              cs.window},
            {"max_concurrent_seqs", cs.max_concurrent_seqs},
        });
    }
    nlohmann::json serv_j = {
        {"enabled",            c.serving_schedule.enabled},
        {"ragged_batch",       c.serving_schedule.ragged_batch},
        {"max_total_tokens",   c.serving_schedule.max_total_tokens},
        {"explicit_pos_ids",   c.serving_schedule.explicit_pos_ids},
        {"prefill_kernel",     c.serving_schedule.prefill_kernel},
        {"decode_kernel",      c.serving_schedule.decode_kernel},
        {"radix_prefix_cache", c.serving_schedule.radix_prefix_cache},
        {"cache_specs",        std::move(cs_arr)},
    };

    nlohmann::json comp_j = {
        {"enabled",              c.compute_schedule.enabled},
        {"attn_block_k",         c.compute_schedule.attn_block_k},
        {"ffn_chunk_tokens",     c.compute_schedule.ffn_chunk_tokens},
        {"periodic_eval_layers", c.compute_schedule.periodic_eval_layers},
        {"keep_fp32_weights",    c.compute_schedule.keep_fp32_weights},
        {"cache_inputs",         c.compute_schedule.cache_inputs},
    };
    if (c.compute_schedule.kv_precision.has_value()) {
        comp_j["kv_precision"] = dtype_name(*c.compute_schedule.kv_precision);
    }
    if (c.compute_schedule.prefill_last_token_only.has_value()) {
        comp_j["prefill_last_token_only"] = *c.compute_schedule.prefill_last_token_only;
    }
    if (c.compute_schedule.fuse_projections.has_value()) {
        comp_j["fuse_projections"] = *c.compute_schedule.fuse_projections;
    }
    if (c.compute_schedule.fuse_epilogues.has_value()) {
        comp_j["fuse_epilogues"] = *c.compute_schedule.fuse_epilogues;
    }
    if (c.compute_schedule.flash_attention.has_value()) {
        comp_j["flash_attention"] = *c.compute_schedule.flash_attention;
    }

    nlohmann::json caps_j = {
        {"target_name",              c.target_caps.target_name},
        {"supported_ops_lo",         c.target_caps.supported_ops_mask.lo},
        {"supported_ops_hi",         c.target_caps.supported_ops_mask.hi},
        {"compute_major",            c.target_caps.compute_major},
        {"compute_minor",            c.target_caps.compute_minor},
        {"has_int8_dp4a",            c.target_caps.has_int8_dp4a},
        {"has_fp16_tensor_core",     c.target_caps.has_fp16_tensor_core},
        {"supports_cuda_graph",      c.target_caps.supports_cuda_graph},
        {"fuse_qkv",                 c.target_caps.fuse_qkv},
        {"fuse_parallel_linear",     c.target_caps.fuse_parallel_linear},
        {"fuse_gate_up_swiglu",      c.target_caps.fuse_gate_up_swiglu},
        {"fuse_gate_up_geglu",       c.target_caps.fuse_gate_up_geglu},
        {"fuse_residual_norm",       c.target_caps.fuse_residual_norm},
        {"fuse_rope_cache",          c.target_caps.fuse_rope_cache},
        {"fuse_linear_residual",     c.target_caps.fuse_linear_residual},
        {"fuse_elem_chain",          c.target_caps.fuse_elem_chain},
        {"fuse_moe_router_topk",     c.target_caps.fuse_moe_router_topk},
        {"fuse_norm_adaln",          c.target_caps.fuse_norm_adaln},
        {"fuse_gate_residual",       c.target_caps.fuse_gate_residual},
        {"allow_mixed_quant_fusion", c.target_caps.allow_mixed_quant_fusion},
        {"fast_quant_mask",          c.target_caps.fast_quant_mask},
        {"preferred_kv_dtype",       dtype_name(c.target_caps.preferred_kv_dtype)},
    };

    nlohmann::json in_dt_j = nlohmann::json::object();
    for (const auto& [k, v] : c.ir.input_slot_dtypes) {
        in_dt_j[k] = dtype_name(v);
    }

    return {
        {"arch_name",                    c.ir.arch_name},
        {"input_feature_dim",            c.ir.input_feature_dim},
        {"output_feature_dim",           c.ir.output_feature_dim},
        {"input_slot_dims",              c.ir.input_slot_dims},
        {"input_slot_dtypes",            std::move(in_dt_j)},
        {"input_param_names",            c.ir.input_param_names},
        {"output_slots",                 c.ir.output_slots},
        {"llm_end_flags",                c.ir.llm_end_flags},
        {"encoder_plugin",               c.ir.encoder_plugin},
        {"decoder_plugin",               c.ir.decoder_plugin},
        {"cached_vars",                  std::move(cv_j)},
        {"ops",                          std::move(ops_j)},
        {"op_shapes",                    std::move(shapes_j)},
        {"caches",                       std::move(caches_j)},
        {"slot_feature_dims",            c.slot_feature_dims},
        {"slot_to_phys_buf",             c.slot_to_phys_buf},
        {"phys_buf_dims",                c.phys_buf_dims},
        {"total_phys_buf_elems_per_tok", c.total_phys_buf_elems_per_tok},
        {"total_cache_bytes",            c.total_cache_bytes},
        {"prefill_last_token_slice_op",  c.prefill_last_token_slice_op},
        {"slice_live_slots",             c.slice_live_slots},
        {"target_caps",                  std::move(caps_j)},
        {"exec_plan",                    std::move(plan_j)},
        {"moe_schedules",                std::move(moe_j)},
        {"serving_schedule",             std::move(serv_j)},
        {"compute_schedule",             std::move(comp_j)},
        {"eos_ids",                      c.eos_ids},
        {"raw_ops_before_opt",           c.raw_ops_before_opt},
        {"folded_custom_blocks",         c.folded_custom_blocks},
    };
}

bool deserialize_compiled_ir_json(const nlohmann::json& j, CompiledIR& out, std::string* out_err) {
    if (!j.is_object()) {
        if (out_err) *out_err = "CompiledIR JSON must be an object";
        return false;
    }
    CompiledIR c;
    c.ir.arch_name          = j.value("arch_name", std::string());
    c.ir.input_feature_dim  = j.value("input_feature_dim", 0);
    c.ir.output_feature_dim = j.value("output_feature_dim", 0);
    if (j.contains("input_slot_dims") && j.at("input_slot_dims").is_object()) {
        c.ir.input_slot_dims = j.at("input_slot_dims").get<std::unordered_map<std::string, int>>();
    }
    if (j.contains("input_slot_dtypes") && j.at("input_slot_dtypes").is_object()) {
        for (auto it = j.at("input_slot_dtypes").begin(); it != j.at("input_slot_dtypes").end(); ++it) {
            DType dt = DType::F32;
            if (it.value().is_string() && parse_dtype_str(it.value().get<std::string>(), dt)) {
                c.ir.input_slot_dtypes[it.key()] = dt;
            }
        }
    }
    if (j.contains("input_param_names") && j.at("input_param_names").is_array()) {
        c.ir.input_param_names = j.at("input_param_names").get<std::vector<std::string>>();
    }
    if (j.contains("output_slots") && j.at("output_slots").is_array()) {
        c.ir.output_slots = j.at("output_slots").get<std::vector<std::string>>();
    }
    if (j.contains("llm_end_flags") && j.at("llm_end_flags").is_array()) {
        c.ir.llm_end_flags = j.at("llm_end_flags").get<std::vector<std::string>>();
    }
    c.ir.encoder_plugin = j.value("encoder_plugin", std::string());
    c.ir.decoder_plugin = j.value("decoder_plugin", std::string());
    if (j.contains("cached_vars") && j.at("cached_vars").is_array()) {
        for (const auto& cv : j.at("cached_vars")) {
            CachedVarDecl d;
            d.name    = cv.value("name", std::string());
            d.max_len = cv.value("max_len", 0);
            if (cv.contains("dtype") && cv.at("dtype").is_string()) {
                (void)parse_dtype_str(cv.at("dtype").get<std::string>(), d.dtype);
            }
            c.ir.cached_vars.push_back(std::move(d));
        }
    }
    if (j.contains("ops") && j.at("ops").is_array()) {
        for (const auto& oj : j.at("ops")) {
            OpNode n;
            const std::string op_s = oj.value("op", std::string());
            if (!parse_op_type_name(op_s, n.op)) {
                if (out_err) *out_err = "Unknown OpType in artifact: '" + op_s + "'";
                return false;
            }
            n.layer_idx = oj.value("layer_idx", -1);
            n.in0       = oj.value("in0", std::string());
            n.in1       = oj.value("in1", std::string());
            n.in2       = oj.value("in2", std::string());
            n.out       = oj.value("out", std::string());
            n.weight    = oj.value("weight", std::string());
            n.bias      = oj.value("bias", std::string());
            n.out2      = oj.value("out2", std::string());
            if (oj.contains("cache_refs") && oj.at("cache_refs").is_array()) {
                n.cache_refs = oj.at("cache_refs").get<std::vector<std::string>>();
            }
            if (oj.contains("extra_outs") && oj.at("extra_outs").is_array()) {
                n.extra_outs = oj.at("extra_outs").get<std::vector<std::string>>();
            }
            n.aux_weight  = oj.value("aux_weight", std::string());
            n.aux_weight2 = oj.value("aux_weight2", std::string());
            if (oj.contains("attr")) {
                n.attr = op_attr_from_json(oj.at("attr"));
            }
            c.ir.ops.push_back(std::move(n));
        }
    }
    if (j.contains("op_shapes") && j.at("op_shapes").is_array()) {
        for (const auto& sj : j.at("op_shapes")) {
            OpShapeInfo sh;
            sh.in0_dim   = sj.value("in0_dim", 0);
            sh.in1_dim   = sj.value("in1_dim", 0);
            sh.in2_dim   = sj.value("in2_dim", 0);
            sh.out_dim   = sj.value("out_dim", 0);
            if (sj.contains("extra_out_dims") && sj.at("extra_out_dims").is_array()) {
                sh.extra_out_dims = sj.at("extra_out_dims").get<std::vector<int>>();
            }
            sh.n_head    = sj.value("n_head", 0);
            sh.n_head_kv = sj.value("n_head_kv", 0);
            sh.head_dim  = sj.value("head_dim", 0);
            sh.ring_len  = sj.value("ring_len", 0);
            sh.rope_base = sj.value("rope_base", 0.0f);
            sh.eps       = sj.value("eps", 0.0f);
            sh.softcap   = sj.value("softcap", 0.0f);
            sh.scale     = sj.value("scale", 0.0f);
            if (sj.contains("weight_dtype") && sj.at("weight_dtype").is_string()) {
                (void)parse_dtype_str(sj.at("weight_dtype").get<std::string>(), sh.weight_dtype);
            }
            c.op_shapes.push_back(std::move(sh));
        }
    }
    if (c.op_shapes.size() < c.ir.ops.size()) {
        c.op_shapes.resize(c.ir.ops.size());
    }

    if (j.contains("caches") && j.at("caches").is_array()) {
        for (const auto& cj : j.at("caches")) {
            ResolvedCacheSpec rc;
            rc.name        = cj.value("name", std::string());
            rc.mode        = parse_cache_mode_str(cj.value("mode", std::string("Append")));
            if (cj.contains("dtype") && cj.at("dtype").is_string()) {
                (void)parse_dtype_str(cj.at("dtype").get<std::string>(), rc.dtype);
            }
            rc.feature_dim = cj.value("feature_dim", 0);
            rc.length      = cj.value("length", 0);
            rc.n_layers    = cj.value("n_layers", 1);
            rc.per_layer   = cj.value("per_layer", false);
            rc.total_elems = cj.value("total_elems", size_t{0});
            rc.total_bytes = cj.value("total_bytes", size_t{0});
            c.cache_index[rc.name] = c.caches.size();
            c.caches.push_back(std::move(rc));
        }
    }
    if (j.contains("slot_feature_dims") && j.at("slot_feature_dims").is_object()) {
        c.slot_feature_dims = j.at("slot_feature_dims").get<std::unordered_map<std::string, int>>();
    }
    if (j.contains("slot_to_phys_buf") && j.at("slot_to_phys_buf").is_object()) {
        c.slot_to_phys_buf = j.at("slot_to_phys_buf").get<std::unordered_map<std::string, int>>();
    }
    if (j.contains("phys_buf_dims") && j.at("phys_buf_dims").is_array()) {
        c.phys_buf_dims = j.at("phys_buf_dims").get<std::vector<int>>();
    }
    c.total_phys_buf_elems_per_tok = j.value("total_phys_buf_elems_per_tok", size_t{0});
    c.total_cache_bytes            = j.value("total_cache_bytes", size_t{0});
    c.prefill_last_token_slice_op  = j.value("prefill_last_token_slice_op", -1);
    if (j.contains("slice_live_slots") && j.at("slice_live_slots").is_array()) {
        c.slice_live_slots = j.at("slice_live_slots").get<std::vector<std::string>>();
    }

    if (j.contains("target_caps") && j.at("target_caps").is_object()) {
        const auto& tc = j.at("target_caps");
        c.target_caps.target_name              = tc.value("target_name", std::string("generic"));
        c.target_caps.supported_ops_mask.lo    = tc.value("supported_ops_lo", ~uint64_t{0});
        c.target_caps.supported_ops_mask.hi    = tc.value("supported_ops_hi", ~uint64_t{0});
        c.target_caps.compute_major            = tc.value("compute_major", 0);
        c.target_caps.compute_minor            = tc.value("compute_minor", 0);
        c.target_caps.has_int8_dp4a            = tc.value("has_int8_dp4a", false);
        c.target_caps.has_fp16_tensor_core     = tc.value("has_fp16_tensor_core", false);
        c.target_caps.supports_cuda_graph      = tc.value("supports_cuda_graph", false);
        c.target_caps.fuse_qkv                 = tc.value("fuse_qkv", false);
        c.target_caps.fuse_parallel_linear     = tc.value("fuse_parallel_linear", false);
        c.target_caps.fuse_gate_up_swiglu      = tc.value("fuse_gate_up_swiglu", false);
        c.target_caps.fuse_gate_up_geglu       = tc.value("fuse_gate_up_geglu", false);
        c.target_caps.fuse_residual_norm       = tc.value("fuse_residual_norm", false);
        c.target_caps.fuse_rope_cache          = tc.value("fuse_rope_cache", false);
        c.target_caps.fuse_linear_residual     = tc.value("fuse_linear_residual", false);
        c.target_caps.fuse_elem_chain          = tc.value("fuse_elem_chain", true);
        c.target_caps.fuse_moe_router_topk     = tc.value("fuse_moe_router_topk", true);
        c.target_caps.fuse_norm_adaln          = tc.value("fuse_norm_adaln", false);
        c.target_caps.fuse_gate_residual       = tc.value("fuse_gate_residual", false);
        c.target_caps.allow_mixed_quant_fusion = tc.value("allow_mixed_quant_fusion", false);
        c.target_caps.fast_quant_mask          = tc.value("fast_quant_mask", uint32_t{0});
        if (tc.contains("preferred_kv_dtype") && tc.at("preferred_kv_dtype").is_string()) {
            (void)parse_dtype_str(tc.at("preferred_kv_dtype").get<std::string>(), c.target_caps.preferred_kv_dtype);
        }
    }

    if (j.contains("exec_plan") && j.at("exec_plan").is_array()) {
        for (const auto& pj : j.at("exec_plan")) {
            FusedExecStep st;
            st.kind        = parse_fused_step_kind(pj.value("kind", std::string("SingleOp")));
            st.op_begin    = pj.value("op_begin", 0);
            st.op_end      = pj.value("op_end", 0);
            if (pj.contains("weight_dtype") && pj.at("weight_dtype").is_string()) {
                (void)parse_dtype_str(pj.at("weight_dtype").get<std::string>(), st.weight_dtype);
            }
            st.gate_op_idx = pj.value("gate_op_idx", -1);
            st.up_op_idx   = pj.value("up_op_idx", -1);
            if (pj.contains("kernel_choices")) st.kernel_choices = kernel_choices_from_json(pj.at("kernel_choices"));
            c.exec_plan.push_back(st);
        }
    }

    if (j.contains("moe_schedules") && j.at("moe_schedules").is_array()) {
        for (const auto& mj : j.at("moe_schedules")) {
            MoeScheduleSpec ms;
            ms.target_fn        = mj.value("target_fn", std::string());
            ms.strategy         = mj.value("strategy", std::string("dropless_grouped_gemm"));
            ms.block_m          = mj.value("block_m", 64);
            ms.fuse_router_topk = mj.value("fuse_router_topk", true);
            ms.fuse_gate_up_act = mj.value("fuse_gate_up_act", true);
            ms.combine_epilogue = mj.value("combine_epilogue", std::string("weighted_reduce"));
            c.moe_schedules.push_back(std::move(ms));
        }
        c.ir.moe_schedules = c.moe_schedules;
    }

    if (j.contains("serving_schedule") && j.at("serving_schedule").is_object()) {
        const auto& sj = j.at("serving_schedule");
        c.serving_schedule.enabled            = sj.value("enabled", false);
        c.serving_schedule.ragged_batch       = sj.value("ragged_batch", false);
        c.serving_schedule.max_total_tokens   = sj.value("max_total_tokens", 8192);
        c.serving_schedule.explicit_pos_ids   = sj.value("explicit_pos_ids", true);
        c.serving_schedule.prefill_kernel     = sj.value("prefill_kernel", std::string("ragged_flash_varlen"));
        c.serving_schedule.decode_kernel      = sj.value("decode_kernel", std::string("paged_split_kv"));
        c.serving_schedule.radix_prefix_cache = sj.value("radix_prefix_cache", true);
        if (sj.contains("cache_specs") && sj.at("cache_specs").is_array()) {
            for (const auto& csj : sj.at("cache_specs")) {
                CacheVirtualSpec cs;
                cs.cache_name          = csj.value("cache_name", std::string());
                cs.kind                = parse_virtual_cache_kind_str(csj.value("kind", std::string("Direct")));
                cs.page_size           = csj.value("page_size", 16);
                cs.window              = csj.value("window", 0);
                cs.max_concurrent_seqs = csj.value("max_concurrent_seqs", 256);
                c.serving_schedule.cache_specs.push_back(std::move(cs));
            }
        }
        c.ir.serving_schedule = c.serving_schedule;
    }

    if (j.contains("compute_schedule") && j.at("compute_schedule").is_object()) {
        const auto& cj = j.at("compute_schedule");
        c.compute_schedule.enabled              = cj.value("enabled", false);
        c.compute_schedule.attn_block_k         = cj.value("attn_block_k", 64);
        c.compute_schedule.ffn_chunk_tokens     = cj.value("ffn_chunk_tokens", 0);
        c.compute_schedule.periodic_eval_layers = cj.value("periodic_eval_layers", 0);
        c.compute_schedule.keep_fp32_weights    = cj.value("keep_fp32_weights", false);
        c.compute_schedule.cache_inputs.clear();
        if (cj.contains("cache_inputs") && cj.at("cache_inputs").is_array()) {
            for (const auto& item : cj.at("cache_inputs")) {
                if (item.is_string()) c.compute_schedule.cache_inputs.push_back(item.get<std::string>());
            }
        }
        if (cj.contains("kv_precision") && cj.at("kv_precision").is_string()) {
            DType dt = DType::F16;
            if (parse_dtype_str(cj.at("kv_precision").get<std::string>(), dt)) {
                c.compute_schedule.kv_precision = dt;
            }
        }
        if (cj.contains("prefill_last_token_only") && cj.at("prefill_last_token_only").is_boolean()) {
            c.compute_schedule.prefill_last_token_only = cj.at("prefill_last_token_only").get<bool>();
        }
        if (cj.contains("fuse_projections") && cj.at("fuse_projections").is_boolean()) {
            c.compute_schedule.fuse_projections = cj.at("fuse_projections").get<bool>();
        }
        if (cj.contains("fuse_epilogues") && cj.at("fuse_epilogues").is_boolean()) {
            c.compute_schedule.fuse_epilogues = cj.at("fuse_epilogues").get<bool>();
        }
        if (cj.contains("flash_attention") && cj.at("flash_attention").is_boolean()) {
            c.compute_schedule.flash_attention = cj.at("flash_attention").get<bool>();
        }
        c.ir.compute_schedule = c.compute_schedule;
    }

    if (j.contains("eos_ids") && j.at("eos_ids").is_array()) {
        c.eos_ids = j.at("eos_ids").get<std::vector<int32_t>>();
    }
    c.raw_ops_before_opt = j.value("raw_ops_before_opt", static_cast<int>(c.ir.ops.size()));
    if (j.contains("folded_custom_blocks") && j.at("folded_custom_blocks").is_array()) {
        c.folded_custom_blocks = j.at("folded_custom_blocks").get<std::vector<std::string>>();
    }

    out = std::move(c);
    return true;
}

nlohmann::json CompiledPhasePlan::to_json() const {
    nlohmann::json meta_j = nlohmann::json::array();
    for (const auto& m : step_meta) meta_j.push_back(m.to_json());
    return {
        {"phase_name",                 phase_name},
        {"nominal_tokens",             nominal_tokens},
        {"compiled",                   serialize_compiled_ir_json(compiled)},
        {"step_meta",                  std::move(meta_j)},
        {"total_estimated_latency_us", total_estimated_latency_us},
        {"estimated_tps",              estimated_tps},
        {"plan_hash",                  plan_hash},
    };
}

bool CompiledPhasePlan::from_json(const nlohmann::json& j, CompiledPhasePlan& out, std::string* out_err) {
    if (!j.is_object()) {
        if (out_err) *out_err = "CompiledPhasePlan JSON must be an object";
        return false;
    }
    CompiledPhasePlan p;
    p.phase_name     = j.value("phase_name", std::string());
    p.nominal_tokens = j.value("nominal_tokens", 1);
    if (j.contains("compiled") && j.at("compiled").is_object()) {
        if (!deserialize_compiled_ir_json(j.at("compiled"), p.compiled, out_err)) {
            return false;
        }
    }
    if (j.contains("step_meta") && j.at("step_meta").is_array()) {
        for (const auto& item : j.at("step_meta")) {
            p.step_meta.push_back(PlannedStepMeta::from_json(item));
        }
    }
    p.total_estimated_latency_us = j.value("total_estimated_latency_us", 0.0);
    p.estimated_tps              = j.value("estimated_tps", 0.0);
    p.plan_hash                  = j.value("plan_hash", std::string());
    out = std::move(p);
    return true;
}

nlohmann::json SharedWeightClass::to_json() const {
    return {
        {"weight_name",       weight_name},
        {"reuse_count",       reuse_count},
        {"layer_indices",     layer_indices},
        {"op_indices",        op_indices},
        {"byte_size",         byte_size},
        {"dtype",             dtype_name(dtype)},
        {"utility_density",   utility_density},
        {"assigned_slave_id", assigned_slave_id},
    };
}

SharedWeightClass SharedWeightClass::from_json(const nlohmann::json& j) {
    SharedWeightClass c;
    c.weight_name = j.value("weight_name", std::string());
    c.reuse_count = j.value("reuse_count", 0);
    if (j.contains("layer_indices") && j.at("layer_indices").is_array()) {
        c.layer_indices = j.at("layer_indices").get<std::vector<int>>();
    }
    if (j.contains("op_indices") && j.at("op_indices").is_array()) {
        c.op_indices = j.at("op_indices").get<std::vector<int>>();
    }
    c.byte_size = j.value("byte_size", size_t{0});
    if (j.contains("dtype") && j.at("dtype").is_string()) {
        (void)parse_dtype_str(j.at("dtype").get<std::string>(), c.dtype);
    }
    c.utility_density   = j.value("utility_density", 0.0);
    c.assigned_slave_id = j.value("assigned_slave_id", std::string());
    return c;
}

nlohmann::json TransportConfig::to_json() const {
    return {
        {"transport",       transport},
        {"ring_capacity",   ring_capacity},
        {"max_frame_bytes", max_frame_bytes},
        {"tcp_nodelay",     tcp_nodelay},
    };
}

TransportConfig TransportConfig::from_json(const nlohmann::json& j) {
    TransportConfig t;
    t.transport       = j.value("transport", std::string("pinned_thread_shm"));
    t.ring_capacity   = j.value("ring_capacity", size_t{8});
    t.max_frame_bytes = j.value("max_frame_bytes", size_t{32ULL * 1024ULL * 1024ULL});
    t.tcp_nodelay     = j.value("tcp_nodelay", true);
    return t;
}

nlohmann::json SlaveSpec::to_json() const {
    return {
        {"slave_id",            slave_id},
        {"slave_artifact_path", slave_artifact_path},
        {"target_machine",      target_machine},
        {"backend_id",          backend_id},
        {"op_begin",            op_begin},
        {"op_end",              op_end},
        {"layer_begin",         layer_begin},
        {"layer_end",           layer_end},
        {"boundary_in_slots",   boundary_in_slots},
        {"boundary_out_slots",  boundary_out_slots},
        {"assigned_weights",    assigned_weights},
        {"assigned_caches",     assigned_caches},
        {"weight_bytes",        weight_bytes},
        {"kv_cache_bytes",      kv_cache_bytes},
        {"workspace_bytes",     workspace_bytes},
        {"stage_prefill_us",    stage_prefill_us},
        {"stage_decode_us",     stage_decode_us},
    };
}

SlaveSpec SlaveSpec::from_json(const nlohmann::json& j) {
    SlaveSpec s;
    s.slave_id            = j.value("slave_id", std::string());
    s.slave_artifact_path = j.value("slave_artifact_path", std::string());
    s.target_machine      = j.value("target_machine", std::string("local"));
    s.backend_id          = j.value("backend_id", std::string());
    s.op_begin            = j.value("op_begin", 0);
    s.op_end              = j.value("op_end", 0);
    s.layer_begin         = j.value("layer_begin", -1);
    s.layer_end           = j.value("layer_end", -1);
    if (j.contains("boundary_in_slots") && j.at("boundary_in_slots").is_array()) {
        s.boundary_in_slots = j.at("boundary_in_slots").get<std::vector<std::string>>();
    }
    if (j.contains("boundary_out_slots") && j.at("boundary_out_slots").is_array()) {
        s.boundary_out_slots = j.at("boundary_out_slots").get<std::vector<std::string>>();
    }
    if (j.contains("assigned_weights") && j.at("assigned_weights").is_array()) {
        s.assigned_weights = j.at("assigned_weights").get<std::vector<std::string>>();
    }
    if (j.contains("assigned_caches") && j.at("assigned_caches").is_array()) {
        s.assigned_caches = j.at("assigned_caches").get<std::vector<std::string>>();
    }
    s.weight_bytes     = j.value("weight_bytes", size_t{0});
    s.kv_cache_bytes   = j.value("kv_cache_bytes", size_t{0});
    s.workspace_bytes  = j.value("workspace_bytes", size_t{0});
    s.stage_prefill_us = j.value("stage_prefill_us", 0.0);
    s.stage_decode_us  = j.value("stage_decode_us", 0.0);
    return s;
}

nlohmann::json MasterTopology::to_json() const {
    nlohmann::json sarr = nlohmann::json::array();
    for (const auto& s : slaves) sarr.push_back(s.to_json());
    return {
        {"slaves",              std::move(sarr)},
        {"transport",           transport.to_json()},
        {"partition_policy",    partition_policy},
        {"partition_rationale", partition_rationale},
        {"is_split_active",     is_split_active},
        {"gpu_layers",          gpu_layers},
        {"cpu_layers",          cpu_layers},
        {"single_gpu_tps",      single_gpu_tps},
        {"pipeline_tps",        pipeline_tps},
    };
}

MasterTopology MasterTopology::from_json(const nlohmann::json& j) {
    MasterTopology t;
    if (j.contains("slaves") && j.at("slaves").is_array()) {
        for (const auto& item : j.at("slaves")) {
            t.slaves.push_back(SlaveSpec::from_json(item));
        }
    }
    if (j.contains("transport") && j.at("transport").is_object()) {
        t.transport = TransportConfig::from_json(j.at("transport"));
    }
    t.partition_policy    = j.value("partition_policy", std::string("A1"));
    t.partition_rationale = j.value("partition_rationale", std::string());
    t.is_split_active     = j.value("is_split_active", false);
    t.gpu_layers          = j.value("gpu_layers", 0);
    t.cpu_layers          = j.value("cpu_layers", 0);
    t.single_gpu_tps      = j.value("single_gpu_tps", 0.0);
    t.pipeline_tps        = j.value("pipeline_tps", 0.0);
    return t;
}

nlohmann::json BottleneckDiagnostic::to_json() const {
    return {
        {"category",               category},
        {"phase",                  phase},
        {"tunable_by_schedule",    tunable_by_schedule},
        {"affected_ops",           affected_ops},
        {"estimated_loss_us",      estimated_loss_us},
        {"gap_share_pct",          gap_share_pct},
        {"summary",                summary},
        {"code_optimization_hint", code_optimization_hint},
    };
}

BottleneckDiagnostic BottleneckDiagnostic::from_json(const nlohmann::json& j) {
    BottleneckDiagnostic d;
    if (!j.is_object()) return d;
    d.category               = j.value("category", std::string());
    d.phase                  = j.value("phase", std::string("both"));
    d.tunable_by_schedule    = j.value("tunable_by_schedule", false);
    d.affected_ops           = j.value("affected_ops", 0);
    d.estimated_loss_us      = j.value("estimated_loss_us", 0.0);
    d.gap_share_pct          = j.value("gap_share_pct", 0.0);
    d.summary                = j.value("summary", std::string());
    d.code_optimization_hint = j.value("code_optimization_hint", std::string());
    return d;
}

std::string AotArtifact::compute_plan_hash() const {
    std::ostringstream oss;
    oss << compile_mode_name(compile_mode) << "|" << artifact_role_name(role) << "|"
        << prefill_plan.plan_hash << "|" << decode_plan.plan_hash << "|"
        << schedule.to_json().dump() << "|";
    for (const auto& s : topology.slaves) {
        oss << s.slave_id << ":" << s.op_begin << ".." << s.op_end << ";";
    }
    return fnv1a_128_hex_str(oss.str());
}

// ============================================================================
// Manifest Construction & Verification
// ============================================================================
std::string compute_manifest_hash(const std::vector<TensorManifestEntry>& tensors, const std::string& arch_name) {
    std::vector<const TensorManifestEntry*> sorted;
    sorted.reserve(tensors.size());
    for (const auto& t : tensors) sorted.push_back(&t);
    std::sort(sorted.begin(), sorted.end(), [](const auto* a, const auto* b) {
        return a->name < b->name;
    });

    std::ostringstream oss;
    oss << "arch=" << arch_name << "|n=" << sorted.size() << "|";
    for (const auto* t : sorted) {
        oss << t->name << ":" << dtype_name(t->dtype) << ":" << t->byte_size << "[";
        for (size_t i = 0; i < t->dims.size(); ++i) {
            if (i > 0) oss << ",";
            oss << t->dims[i];
        }
        oss << "];";
    }
    return fnv1a_128_hex_str(oss.str());
}

ModelManifest build_model_manifest_from_shapes(const ModelConfig&    cfg,
                                               const TensorShapeMap& weight_shapes,
                                               const std::string&    path_hint,
                                               int                   vocab_size) {
    ModelManifest m;
    m.model_path_hint = path_hint;
    m.arch_name       = !cfg.arch.empty() ? cfg.arch : cfg.get_str("arch", "unknown");
    m.model_config    = cfg;
    m.vocab_size      = (vocab_size > 0) ? vocab_size : cfg.get_int("n_vocab", 0);

    std::vector<std::string> names;
    names.reserve(weight_shapes.size());
    for (const auto& kv : weight_shapes) names.push_back(kv.first);
    std::sort(names.begin(), names.end());

    uint64_t running_off = 0;
    size_t   total_b     = 0;
    m.tensors.reserve(names.size());
    for (const auto& nm : names) {
        const auto& sh = weight_shapes.at(nm);
        const size_t b = sh.byte_size();
        m.tensors.push_back(TensorManifestEntry{nm, sh.dims, sh.dtype, b, running_off});
        running_off += b;
        total_b     += b;
    }
    m.total_weight_bytes = total_b;
    m.manifest_hash      = compute_manifest_hash(m.tensors, m.arch_name);
    if (!path_hint.empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(path_hint, ec)) {
            m.file_size_bytes = static_cast<uint64_t>(std::filesystem::file_size(path_hint, ec));
        }
    }
    return m;
}

bool build_model_manifest_from_file(const std::string& model_path,
                                    int                max_ctx,
                                    ModelManifest&     out_manifest,
                                    std::string*       out_err) {
    io::ParsedModel meta;
    std::string err;
    if (!io::inspect_model_metadata_file(model_path, meta, &err)) {
        if (out_err) *out_err = "Failed to inspect model metadata '" + model_path + "': " + err;
        return false;
    }
    if (max_ctx > 0) {
        meta.cfg.set("n_ctx", max_ctx);
    }
    std::error_code ec;
    const std::string canon = std::filesystem::exists(model_path, ec)
                                  ? std::filesystem::weakly_canonical(model_path, ec).string()
                                  : model_path;
    const int vsz = !meta.vocab.tokens.empty()
                        ? static_cast<int>(meta.vocab.tokens.size())
                        : meta.cfg.get_int("n_vocab", 0);
    out_manifest = build_model_manifest_from_shapes(meta.cfg, meta.weight_shapes, canon, vsz);
    out_manifest.format_name = io::model_format_name(meta.format);
    if (std::filesystem::is_regular_file(model_path, ec)) {
        out_manifest.file_size_bytes = static_cast<uint64_t>(std::filesystem::file_size(model_path, ec));
    }
    return true;
}

bool verify_model_manifest(const ModelManifest& manifest,
                           const std::string&   model_path,
                           std::string*         out_err) {
    if (manifest.tensors.empty()) return true;
    ModelManifest actual;
    if (!build_model_manifest_from_file(model_path, 0, actual, out_err)) {
        return false;
    }
    if (actual.manifest_hash != manifest.manifest_hash) {
        if (out_err) {
            std::ostringstream oss;
            oss << "Model manifest hash mismatch for '" << model_path << "': expected "
                << manifest.manifest_hash << " (" << manifest.tensors.size() << " tensors, arch="
                << manifest.arch_name << ") vs actual " << actual.manifest_hash
                << " (" << actual.tensors.size() << " tensors, arch=" << actual.arch_name << ")";
            *out_err = oss.str();
        }
        return false;
    }
    return true;
}

// ============================================================================
// AotArtifact JSON & Binary File I/O
// ============================================================================
bool is_aot_artifact_file(const std::string& path) noexcept {
    if (path.size() >= 7 && path.compare(path.size() - 7, 7, ".llmooc") == 0) {
        return true;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    char magic[8] = {};
    ifs.read(magic, 8);
    return ifs.gcount() == 8 && std::memcmp(magic, kAotArtifactMagic, 8) == 0;
}

nlohmann::json aot_artifact_to_json(const AotArtifact& art) {
    nlohmann::json sw_j = nlohmann::json::array();
    for (const auto& sw : art.shared_weights) sw_j.push_back(sw.to_json());

    nlohmann::json bd_j = nlohmann::json::array();
    for (const auto& d : art.bottleneck_diagnostics) bd_j.push_back(d.to_json());

    return {
        {"format_version",           art.format_version},
        {"role",                     artifact_role_name(art.role)},
        {"compile_mode",             compile_mode_name(art.compile_mode)},
        {"opt_mode",                 opt_mode_name(art.opt_mode)},
        {"artifact_id",              art.artifact_id},
        {"created_at_unix",          art.created_at_unix},
        {"compiler_log",             art.compiler_log},
        {"plan_hash",                art.compute_plan_hash()},
        {"manifest",                 art.manifest.to_json()},
        {"options",                  art.options.to_json()},
        {"schedule",                 art.schedule.to_json()},
        {"platform",                 art.platform.to_json()},
        {"theoretical",              art.theoretical.to_json()},
        {"prefill_plan",             art.prefill_plan.to_json()},
        {"decode_plan",              art.decode_plan.to_json()},
        {"shared_weights",           std::move(sw_j)},
        {"topology",                 art.topology.to_json()},
        {"self_slave",               art.self_slave.to_json()},
        {"opt_metadata",             art.opt_metadata.is_object() ? art.opt_metadata : nlohmann::json::object()},
        {"bottleneck_diagnostics",   std::move(bd_j)},
        {"measured_prefill_tps",     art.measured_prefill_tps},
        {"measured_decode_tps",      art.measured_decode_tps},
        {"measured_prefill_eff_pct", art.measured_prefill_eff_pct},
        {"measured_decode_eff_pct",  art.measured_decode_eff_pct},
        {"has_bundled_weights",      !art.bundled_weights_blob.empty()},
    };
}

bool aot_artifact_from_json(const nlohmann::json& j, AotArtifact& out, std::string* out_err) {
    if (!j.is_object()) {
        if (out_err) *out_err = "AotArtifact JSON root is not an object";
        return false;
    }
    AotArtifact a;
    a.format_version = j.value("format_version", kAotArtifactVersion);
    if (j.contains("role") && j.at("role").is_string()) {
        (void)parse_artifact_role(j.at("role").get<std::string>(), a.role);
    }
    if (j.contains("compile_mode") && j.at("compile_mode").is_string()) {
        (void)parse_compile_mode(j.at("compile_mode").get<std::string>(), a.compile_mode);
    }
    if (j.contains("opt_mode") && j.at("opt_mode").is_string()) {
        (void)parse_opt_mode(j.at("opt_mode").get<std::string>(), a.opt_mode);
    }
    a.artifact_id     = j.value("artifact_id", std::string());
    a.created_at_unix = j.value("created_at_unix", int64_t{0});
    a.compiler_log    = j.value("compiler_log", std::string());

    if (j.contains("manifest") && j.at("manifest").is_object()) {
        a.manifest = ModelManifest::from_json(j.at("manifest"));
    }
    if (j.contains("options") && j.at("options").is_object()) {
        a.options = AotCompileOptions::from_json(j.at("options"));
    }
    if (j.contains("schedule") && j.at("schedule").is_object()) {
        a.schedule = ScheduleOverrides::from_json(j.at("schedule"));
    }
    if (j.contains("platform") && j.at("platform").is_object()) {
        a.platform = PlatformCapabilitiesSummary::from_json(j.at("platform"));
    }
    if (j.contains("theoretical") && j.at("theoretical").is_object()) {
        a.theoretical = TheoreticalPerfSummary::from_json(j.at("theoretical"));
    }
    if (j.contains("prefill_plan") && j.at("prefill_plan").is_object()) {
        if (!CompiledPhasePlan::from_json(j.at("prefill_plan"), a.prefill_plan, out_err)) {
            return false;
        }
    }
    if (j.contains("decode_plan") && j.at("decode_plan").is_object()) {
        if (!CompiledPhasePlan::from_json(j.at("decode_plan"), a.decode_plan, out_err)) {
            return false;
        }
    }
    if (j.contains("shared_weights") && j.at("shared_weights").is_array()) {
        for (const auto& item : j.at("shared_weights")) {
            a.shared_weights.push_back(SharedWeightClass::from_json(item));
        }
    }
    if (j.contains("topology") && j.at("topology").is_object()) {
        a.topology = MasterTopology::from_json(j.at("topology"));
    }
    if (j.contains("self_slave") && j.at("self_slave").is_object()) {
        a.self_slave = SlaveSpec::from_json(j.at("self_slave"));
    }
    if (j.contains("opt_metadata") && j.at("opt_metadata").is_object()) {
        a.opt_metadata = j.at("opt_metadata");
    }
    if (j.contains("bottleneck_diagnostics") && j.at("bottleneck_diagnostics").is_array()) {
        for (const auto& item : j.at("bottleneck_diagnostics")) {
            a.bottleneck_diagnostics.push_back(BottleneckDiagnostic::from_json(item));
        }
    }
    a.measured_prefill_tps     = j.value("measured_prefill_tps", 0.0);
    a.measured_decode_tps      = j.value("measured_decode_tps", 0.0);
    a.measured_prefill_eff_pct = j.value("measured_prefill_eff_pct", 0.0);
    a.measured_decode_eff_pct  = j.value("measured_decode_eff_pct", 0.0);

    out = std::move(a);
    return true;
}

bool save_aot_artifact(const AotArtifact& art, const std::string& path, std::string* out_err) {
    if (path.empty()) {
        if (out_err) *out_err = "save_aot_artifact: empty output path";
        return false;
    }
    std::error_code ec;
    const std::filesystem::path fp(path);
    if (fp.has_parent_path() && !fp.parent_path().empty()) {
        std::filesystem::create_directories(fp.parent_path(), ec);
    }

    const std::string json_bytes = aot_artifact_to_json(art).dump();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (out_err) *out_err = "Failed to open '" + path + "' for writing";
        return false;
    }

    uint8_t len_buf[8] = {};
    write_u64_le(len_buf, static_cast<uint64_t>(json_bytes.size()));

    ofs.write(kAotArtifactMagic, 8);
    ofs.write(reinterpret_cast<const char*>(len_buf), 8);
    ofs.write(json_bytes.data(), static_cast<std::streamsize>(json_bytes.size()));

    if (art.options.bundle_weights && !art.bundled_weights_blob.empty()) {
        uint8_t blob_len[8] = {};
        write_u64_le(blob_len, static_cast<uint64_t>(art.bundled_weights_blob.size()));
        ofs.write(reinterpret_cast<const char*>(blob_len), 8);
        ofs.write(reinterpret_cast<const char*>(art.bundled_weights_blob.data()),
                  static_cast<std::streamsize>(art.bundled_weights_blob.size()));
    }

    if (!ofs.good()) {
        if (out_err) *out_err = "I/O write failure while saving '" + path + "'";
        return false;
    }
    return true;
}

bool load_aot_artifact(const std::string& path, AotArtifact& out, std::string* out_err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_err) *out_err = "Cannot open AOT artifact file: '" + path + "'";
        return false;
    }

    char magic[8] = {};
    uint8_t len_buf[8] = {};
    ifs.read(magic, 8);
    if (ifs.gcount() != 8 || std::memcmp(magic, kAotArtifactMagic, 8) != 0) {
        if (out_err) *out_err = "Invalid AOT artifact magic in '" + path + "' (expected LLMOOC01)";
        return false;
    }
    ifs.read(reinterpret_cast<char*>(len_buf), 8);
    if (ifs.gcount() != 8) {
        if (out_err) *out_err = "Truncated AOT artifact length header in '" + path + "'";
        return false;
    }

    const uint64_t json_len = read_u64_le(len_buf);
    if (json_len == 0 || json_len > (256ULL * 1024ULL * 1024ULL)) {
        if (out_err) *out_err = "Invalid AOT artifact JSON payload size: " + std::to_string(json_len);
        return false;
    }

    std::string json_str(static_cast<size_t>(json_len), '\0');
    ifs.read(json_str.data(), static_cast<std::streamsize>(json_len));
    if (static_cast<uint64_t>(ifs.gcount()) != json_len) {
        if (out_err) *out_err = "Truncated AOT artifact JSON payload in '" + path + "'";
        return false;
    }

    nlohmann::json j;
    try {
        j = nlohmann::json::parse(json_str);
    } catch (const std::exception& ex) {
        if (out_err) *out_err = std::string("Malformed JSON in AOT artifact: ") + ex.what();
        return false;
    }

    AotArtifact art;
    if (!aot_artifact_from_json(j, art, out_err)) {
        return false;
    }

    // Optional bundled weights blob after JSON payload
    uint8_t blob_len_buf[8] = {};
    ifs.read(reinterpret_cast<char*>(blob_len_buf), 8);
    if (ifs.gcount() == 8) {
        const uint64_t blob_len = read_u64_le(blob_len_buf);
        if (blob_len > 0) {
            art.bundled_weights_blob.resize(static_cast<size_t>(blob_len));
            ifs.read(reinterpret_cast<char*>(art.bundled_weights_blob.data()),
                     static_cast<std::streamsize>(blob_len));
            if (static_cast<uint64_t>(ifs.gcount()) != blob_len) {
                if (out_err) *out_err = "Truncated bundled weights blob in '" + path + "'";
                return false;
            }
        }
    }

    out = std::move(art);
    return true;
}

std::string format_bottleneck_diagnostics_section(const AotArtifact& art) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "\n[Roofline Gap & Unresolvable-by-Schedule Bottlenecks]\n";
    if (art.measured_prefill_tps > 0.0 || art.measured_decode_tps > 0.0) {
        oss << "  Measured Perf : Prefill=" << art.measured_prefill_tps << " tok/s ("
            << art.measured_prefill_eff_pct << "% of wall) | Decode=" << art.measured_decode_tps
            << " tok/s (" << art.measured_decode_eff_pct << "% of wall)\n";
    }
    if (art.bottleneck_diagnostics.empty()) {
        oss << "  (no roofline gap diagnostics recorded)\n";
        return oss.str();
    }

    std::vector<BottleneckDiagnostic> sorted = art.bottleneck_diagnostics;
    std::sort(sorted.begin(), sorted.end(), [](const BottleneckDiagnostic& a, const BottleneckDiagnostic& b) {
        if (std::fabs(a.estimated_loss_us - b.estimated_loss_us) > 1e-6) {
            return a.estimated_loss_us > b.estimated_loss_us;
        }
        if (a.tunable_by_schedule != b.tunable_by_schedule) {
            return !a.tunable_by_schedule;
        }
        return a.category < b.category;
    });

    for (const auto& d : sorted) {
        const char* tag = d.tunable_by_schedule
                              ? "[SCHEDULE-TUNABLE]"
                              : "[CODE/HW - NOT TUNABLE BY SCHEDULE]";
        oss << "  • " << tag << " " << d.category
            << " | phase=" << (d.phase.empty() ? "both" : d.phase)
            << " | ops=" << d.affected_ops
            << " | est_loss=" << d.estimated_loss_us << " us"
            << " | gap_share=" << d.gap_share_pct << "%\n";
        if (!d.summary.empty()) {
            oss << "      Summary : " << d.summary << "\n";
        }
        if (!d.code_optimization_hint.empty()) {
            oss << "      Hint    : " << d.code_optimization_hint << "\n";
        }
    }
    return oss.str();
}

std::string format_aot_artifact_info(const AotArtifact& art, bool as_json) {
    auto summarize_plan = [](const CompiledPhasePlan& p) {
        int fused_cnt = 0;
        std::map<std::string, int> kind_counts;
        std::map<std::string, int> var_counts;
        for (size_t i = 0; i < p.compiled.exec_plan.size(); ++i) {
            const auto& st = p.compiled.exec_plan[i];
            if (st.kind != FusedStepKind::SingleOp) ++fused_cnt;
            kind_counts[fused_step_kind_str(st.kind)] += 1;
            if (i < p.step_meta.size() && !p.step_meta[i].kernel_variant.empty()) {
                var_counts[p.step_meta[i].kernel_variant] += 1;
            }
        }
        return nlohmann::json{
            {"phase_name",                  p.phase_name},
            {"nominal_tokens",              p.nominal_tokens},
            {"op_count",                    p.compiled.ir.ops.size()},
            {"exec_step_count",             p.compiled.exec_plan.size()},
            {"fused_step_count",            fused_cnt},
            {"prefill_last_token_slice_op", p.compiled.prefill_last_token_slice_op},
            {"physical_buf_count",          p.compiled.phys_buf_dims.size()},
            {"total_estimated_latency_us",  p.total_estimated_latency_us},
            {"estimated_tps",               p.estimated_tps},
            {"plan_hash",                   p.plan_hash},
            {"step_kinds",                  kind_counts},
            {"kernel_variants",             var_counts},
        };
    };

    if (as_json) {
        nlohmann::json sw_j = nlohmann::json::array();
        for (const auto& sw : art.shared_weights) sw_j.push_back(sw.to_json());

        std::vector<BottleneckDiagnostic> sorted_diags = art.bottleneck_diagnostics;
        std::sort(sorted_diags.begin(), sorted_diags.end(), [](const BottleneckDiagnostic& a, const BottleneckDiagnostic& b) {
            if (std::fabs(a.estimated_loss_us - b.estimated_loss_us) > 1e-6) {
                return a.estimated_loss_us > b.estimated_loss_us;
            }
            if (a.tunable_by_schedule != b.tunable_by_schedule) {
                return !a.tunable_by_schedule;
            }
            return a.category < b.category;
        });
        nlohmann::json bd_j = nlohmann::json::array();
        for (const auto& d : sorted_diags) bd_j.push_back(d.to_json());

        nlohmann::json info = {
            {"format_version",           art.format_version},
            {"magic",                    kAotArtifactMagic},
            {"role",                     artifact_role_name(art.role)},
            {"compile_mode",             compile_mode_name(art.compile_mode)},
            {"opt_mode",                 opt_mode_name(art.opt_mode)},
            {"artifact_id",              art.artifact_id},
            {"created_at_unix",          art.created_at_unix},
            {"plan_hash",                art.compute_plan_hash()},
            {"manifest", {
                {"model_path_hint",    art.manifest.model_path_hint},
                {"arch_name",          art.manifest.arch_name},
                {"format_name",        art.manifest.format_name},
                {"file_size_bytes",    art.manifest.file_size_bytes},
                {"manifest_hash",      art.manifest.manifest_hash},
                {"total_weight_bytes", art.manifest.total_weight_bytes},
                {"tensor_count",       art.manifest.tensors.size()},
                {"vocab_size",         art.manifest.vocab_size},
            }},
            {"options",                  art.options.to_json()},
            {"schedule",                 art.schedule.to_json()},
            {"platform",                 art.platform.to_json()},
            {"theoretical",              art.theoretical.to_json()},
            {"prefill_plan_summary",     summarize_plan(art.prefill_plan)},
            {"decode_plan_summary",      summarize_plan(art.decode_plan)},
            {"shared_weights",           std::move(sw_j)},
            {"topology",                 art.topology.to_json()},
            {"self_slave",               art.self_slave.to_json()},
            {"opt_metadata",             art.opt_metadata},
            {"bottleneck_diagnostics",   std::move(bd_j)},
            {"measured_prefill_tps",     art.measured_prefill_tps},
            {"measured_decode_tps",      art.measured_decode_tps},
            {"measured_prefill_eff_pct", art.measured_prefill_eff_pct},
            {"measured_decode_eff_pct",  art.measured_decode_eff_pct},
            {"has_bundled_weights",      !art.bundled_weights_blob.empty()},
        };
        return info.dump(2);
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "=== llmoo Compiled AOT Artifact (" << kAotArtifactMagic << " v" << art.format_version << ") ===\n";
    oss << "  Artifact ID   : " << (art.artifact_id.empty() ? "<unnamed>" : art.artifact_id) << "\n";
    oss << "  Role / Mode   : " << artifact_role_name(art.role) << " / " << compile_mode_name(art.compile_mode)
        << " (-Opt=" << opt_mode_name(art.opt_mode) << ")\n";
    oss << "  Plan Hash     : " << art.compute_plan_hash() << "\n";
    oss << "  Model         : " << (art.manifest.model_path_hint.empty() ? "<in-memory>" : art.manifest.model_path_hint) << "\n";
    oss << "  Arch / Format : " << art.manifest.arch_name << " / " << art.manifest.format_name
        << " (" << art.manifest.tensors.size() << " tensors, " << fmt_bytes_human(art.manifest.total_weight_bytes)
        << ", hash=" << art.manifest.manifest_hash << ")\n";

    oss << "\n[Platform & Schedule]\n";
    oss << "  Primary Dev   : " << art.platform.primary_device_name << " [" << art.platform.primary_backend << "]"
        << (art.platform.is_unified_memory ? " (Unified Memory)" : " (Discrete VRAM)") << "\n";
    oss << "  Bandwidth     : " << art.platform.sustained_bw_gbps << " GB/s sustained / "
        << art.platform.peak_bw_gbps << " GB/s peak | Compute: " << art.platform.peak_compute_tflops << " TFLOPS\n";
    oss << "  Threading     : multithread=" << (art.options.multithread ? "true" : "false")
        << ", cpu_threads=" << art.platform.configured_cpu_threads
        << " (cores=" << art.platform.cpu_cores << "), concurrency=" << art.options.server_concurrency << "\n";
    oss << "  KV Config     : max_ctx=" << art.options.max_ctx << ", kv_dtype="
        << dtype_name(art.schedule.kv_dtype_override.value_or(art.options.kv_dtype))
        << ", page_size=" << (art.schedule.kv_page_size_override > 0 ? art.schedule.kv_page_size_override : art.options.kv_page_size) << "\n";

    oss << "\n[Theoretical Performance & Memory Accounting]\n";
    oss << "  Prefill Wall  : " << art.theoretical.theo_prefill_tps << " tok/s (L=" << art.options.prefill_len
        << ", DP est=" << art.theoretical.dp_estimated_prefill_us << " us)\n";
    oss << "  Decode Wall   : " << art.theoretical.theo_decode_sustained_tps << " tok/s sustained / "
        << art.theoretical.theo_decode_peak_tps << " tok/s peak (DP est=" << art.theoretical.dp_estimated_decode_us << " us/tok)\n";
    if (art.theoretical.theo_concurrent_pipeline_tps > 0.0) {
        oss << "  Pipeline TPS  : " << art.theoretical.theo_concurrent_pipeline_tps << " tok/s\n";
    }
    oss << "  Memory Usage  : VRAM=" << fmt_bytes_human(art.theoretical.vram_used_bytes)
        << " | RAM=" << fmt_bytes_human(art.theoretical.ram_used_bytes)
        << " | KV=" << fmt_bytes_human(art.theoretical.total_kv_bytes)
        << " | Active/tok=" << fmt_bytes_human(art.theoretical.active_weight_bytes_per_tok) << "\n";

    auto print_phase = [&](const char* label, const CompiledPhasePlan& p) {
        int fused = 0;
        for (const auto& st : p.compiled.exec_plan) {
            if (st.kind != FusedStepKind::SingleOp) ++fused;
        }
        std::string dom_var = "default";
        if (!p.step_meta.empty()) {
            std::map<std::string, int> vc;
            for (const auto& sm : p.step_meta) {
                if (!sm.kernel_variant.empty() && sm.kernel_variant != "default") vc[sm.kernel_variant]++;
            }
            int best_c = 0;
            for (const auto& [k, c] : vc) {
                if (c > best_c) { best_c = c; dom_var = k; }
            }
        }
        oss << "  " << label << " : " << p.compiled.ir.ops.size() << " ops -> "
            << p.compiled.exec_plan.size() << " steps (" << fused << " fused), slice_op="
            << p.compiled.prefill_last_token_slice_op << ", phys_bufs=" << p.compiled.phys_buf_dims.size()
            << ", variant=" << dom_var << ", est=" << p.total_estimated_latency_us << " us\n";
    };
    oss << "\n[Phase Execution Plans]\n";
    print_phase("Prefill Plan ", art.prefill_plan);
    print_phase("Decode Plan  ", art.decode_plan);

    if (!art.shared_weights.empty()) {
        oss << "\n[Shared-Weight Equivalence Classes (" << art.shared_weights.size() << ")]\n";
        for (size_t i = 0; i < std::min<size_t>(art.shared_weights.size(), 8); ++i) {
            const auto& sw = art.shared_weights[i];
            oss << "  • " << sw.weight_name << " : reuse=" << sw.reuse_count << "x, size="
                << fmt_bytes_human(sw.byte_size) << " (" << dtype_name(sw.dtype) << "), slave="
                << (sw.assigned_slave_id.empty() ? "single" : sw.assigned_slave_id) << "\n";
        }
    }

    if (art.role == ArtifactRole::Master || !art.topology.slaves.empty()) {
        oss << "\n[Topology (" << art.topology.partition_policy << ", split="
            << (art.topology.is_split_active ? "active" : "single-device")
            << ", transport=" << art.topology.transport.transport << ")]\n";
        if (!art.topology.partition_rationale.empty()) {
            oss << "  Rationale     : " << art.topology.partition_rationale << "\n";
        }
        for (const auto& s : art.topology.slaves) {
            oss << "  • " << s.slave_id << " [" << s.backend_id << " @ " << s.target_machine << "]: ops ["
                << s.op_begin << ", " << s.op_end << "), layers [" << s.layer_begin << ".." << s.layer_end
                << "], weights=" << fmt_bytes_human(s.weight_bytes)
                << ", KV=" << fmt_bytes_human(s.kv_cache_bytes) << "\n";
        }
    } else if (art.role == ArtifactRole::Slave) {
        const auto& s = art.self_slave;
        oss << "\n[Slave Assignment]\n";
        oss << "  • " << s.slave_id << " [" << s.backend_id << "]: ops [" << s.op_begin << ", " << s.op_end
            << "), layers [" << s.layer_begin << ".." << s.layer_end << "], weights="
            << fmt_bytes_human(s.weight_bytes) << ", KV=" << fmt_bytes_human(s.kv_cache_bytes) << "\n";
    }

    oss << format_bottleneck_diagnostics_section(art);
    return oss.str();
}

} // namespace llmoo
