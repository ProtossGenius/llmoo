#include "tpu_backend.hpp"
#include "llmoo/io/model_io.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <glob.h>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace llmoo {

namespace tpu {

namespace {

std::atomic<const PJRT_Api*> g_inprocess_pjrt_api{nullptr};

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string fmt_f32_mlir(float v) {
    if (!std::isfinite(v)) v = (v > 0.0f) ? 1e30f : -1e30f;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9e", static_cast<double>(v));
    return std::string(buf);
}

std::string format_tensor_type(const std::vector<int64_t>& dims, PJRT_Buffer_Type dtype) {
    std::string out = "tensor<";
    for (int64_t d : dims) {
        out += std::to_string(d);
        out += "x";
    }
    out += pjrt_buffer_type_mlir_name(dtype);
    out += ">";
    return out;
}

std::string join_i64(const std::vector<int64_t>& v, const char* sep = ", ") {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out += sep;
        out += std::to_string(v[i]);
    }
    return out;
}

// Parse `tensor<4x8xf32>` or `tensor<f32>` or `tensor<i32>` or `tensor<2x3xi1>`
bool parse_tensor_type(const std::string& tok, std::vector<int64_t>& out_dims, PJRT_Buffer_Type& out_dtype) {
    std::string s = trim_copy(tok);
    if (s.rfind("tensor<", 0) != 0 || s.back() != '>') return false;
    std::string inner = s.substr(7, s.size() - 8);
    out_dims.clear();
    size_t pos = 0;
    std::vector<std::string> parts;
    while (pos <= inner.size()) {
        size_t x = inner.find('x', pos);
        if (x == std::string::npos) {
            parts.push_back(inner.substr(pos));
            break;
        }
        parts.push_back(inner.substr(pos, x - pos));
        pos = x + 1;
    }
    if (parts.empty()) return false;
    const std::string& dt = parts.back();
    if (dt == "f32")       out_dtype = PJRT_Buffer_Type_F32;
    else if (dt == "bf16") out_dtype = PJRT_Buffer_Type_BF16;
    else if (dt == "f16")  out_dtype = PJRT_Buffer_Type_F16;
    else if (dt == "i8")   out_dtype = PJRT_Buffer_Type_S8;
    else if (dt == "i32")  out_dtype = PJRT_Buffer_Type_S32;
    else if (dt == "i64")  out_dtype = PJRT_Buffer_Type_S64;
    else if (dt == "i1")   out_dtype = PJRT_Buffer_Type_PRED;
    else if (dt == "f64")  out_dtype = PJRT_Buffer_Type_F64;
    else return false;

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        if (parts[i].empty()) return false;
        char* endp = nullptr;
        long long d = std::strtoll(parts[i].c_str(), &endp, 10);
        if (!endp || *endp != '\0' || d < 0) return false;
        out_dims.push_back(static_cast<int64_t>(d));
    }
    return true;
}

std::vector<int64_t> parse_i64_list(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '-' || std::isdigit(static_cast<unsigned char>(s[i]))) {
            char* endp = nullptr;
            long long v = std::strtoll(s.c_str() + i, &endp, 10);
            if (!endp || endp == s.c_str() + i) { ++i; continue; }
            out.push_back(static_cast<int64_t>(v));
            i = static_cast<size_t>(endp - s.c_str());
        } else {
            ++i;
        }
    }
    return out;
}

std::vector<float> parse_f32_list(const std::string& s) {
    std::vector<float> out;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '-' || s[i] == '+' || s[i] == '.' || std::isdigit(static_cast<unsigned char>(s[i]))) {
            char* endp = nullptr;
            double v = std::strtod(s.c_str() + i, &endp);
            if (endp == s.c_str() + i) { ++i; continue; }
            out.push_back(static_cast<float>(v));
            i = static_cast<size_t>(endp - s.c_str());
        } else {
            ++i;
        }
    }
    return out;
}

std::vector<std::string> split_top_level(const std::string& s, char delim = ',') {
    std::vector<std::string> out;
    int depth_paren = 0, depth_brack = 0, depth_angle = 0, depth_brace = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '(') ++depth_paren;
        else if (c == ')') --depth_paren;
        else if (c == '[') ++depth_brack;
        else if (c == ']') --depth_brack;
        else if (c == '<') ++depth_angle;
        else if (c == '>') --depth_angle;
        else if (c == '{') ++depth_brace;
        else if (c == '}') --depth_brace;
        else if (c == delim && depth_paren == 0 && depth_brack == 0 && depth_angle == 0 && depth_brace == 0) {
            out.push_back(trim_copy(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    std::string tail = trim_copy(s.substr(start));
    if (!tail.empty()) out.push_back(std::move(tail));
    return out;
}

// ============================================================================
// Reference StableHLO Bytecode Program + Interpreter
// ============================================================================
enum class RefOpKind : uint8_t {
    Constant,
    Convert,
    Reshape,
    Transpose,
    BroadcastInDim,
    Iota,
    Slice,
    DynamicSlice,
    DynamicUpdateSlice,
    Concatenate,
    Pad,
    Gather,
    DotGeneral,
    Convolution,
    Reduce,
    Negate,
    Abs,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Tanh,
    Cosine,
    Sine,
    Logistic,
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
    Remainder,
    Clamp,
    Compare,
    Select,
    And,
    Or,
    Not,
    While,
};

struct RefInst;

struct RefWhileBody {
    std::vector<int>     init_regs;
    std::vector<int>     iter_regs;
    std::vector<int>     dst_regs;
    std::vector<RefInst> cond_insts;
    int                  cond_ret_reg = -1;
    std::vector<RefInst> body_insts;
    std::vector<int>     body_ret_regs;
};

struct RefInst {
    RefOpKind                     kind = RefOpKind::Constant;
    int                           dst  = -1;
    std::vector<int>              srcs;
    std::vector<int64_t>          out_dims;
    PJRT_Buffer_Type              out_dtype = PJRT_Buffer_Type_F32;

    // Op-specific attributes
    std::vector<float>            const_f32;
    std::vector<int32_t>          const_i32;
    std::vector<int64_t>          dims0; // permutation / broadcast_dims / slice_starts / lhs_batch / low / offset_dims
    std::vector<int64_t>          dims1; // slice_limits / rhs_batch / high / collapsed_slice_dims / stride
    std::vector<int64_t>          dims2; // slice_strides / lhs_contract / interior / start_index_map / pad
    std::vector<int64_t>          dims3; // rhs_contract / slice_sizes / rhs_dilate
    int64_t                       axis       = 0;
    int64_t                       aux_int    = 0; // feature_group_count / compare_dir / reduce_kind / index_vector_dim
    bool                          is_signed  = false;
    std::shared_ptr<RefWhileBody> while_body;
};

// Helpers to read/write numeric elements cleanly across F32 / BF16 / S32 / PRED
inline float read_as_f32(const RefTensor& t, size_t idx) {
    switch (t.dtype) {
        case PJRT_Buffer_Type_F32: {
            float v = 0.0f;
            std::memcpy(&v, t.bytes.data() + idx * 4, 4);
            return v;
        }
        case PJRT_Buffer_Type_BF16: {
            uint16_t b = 0;
            std::memcpy(&b, t.bytes.data() + idx * 2, 2);
            return bf16_to_f32(b);
        }
        case PJRT_Buffer_Type_S8: {
            return static_cast<float>(static_cast<int8_t>(t.bytes[idx]));
        }
        case PJRT_Buffer_Type_S32: {
            int32_t v = 0;
            std::memcpy(&v, t.bytes.data() + idx * 4, 4);
            return static_cast<float>(v);
        }
        case PJRT_Buffer_Type_PRED: {
            return t.bytes[idx] ? 1.0f : 0.0f;
        }
        default:
            return 0.0f;
    }
}

inline int32_t read_as_i32(const RefTensor& t, size_t idx) {
    switch (t.dtype) {
        case PJRT_Buffer_Type_S8:
            return static_cast<int32_t>(static_cast<int8_t>(t.bytes[idx]));
        case PJRT_Buffer_Type_S32: {
            int32_t v = 0;
            std::memcpy(&v, t.bytes.data() + idx * 4, 4);
            return v;
        }
        case PJRT_Buffer_Type_S64: {
            int64_t v = 0;
            std::memcpy(&v, t.bytes.data() + idx * 8, 8);
            return static_cast<int32_t>(v);
        }
        case PJRT_Buffer_Type_F32: {
            float v = 0.0f;
            std::memcpy(&v, t.bytes.data() + idx * 4, 4);
            return static_cast<int32_t>(v);
        }
        case PJRT_Buffer_Type_PRED:
            return t.bytes[idx] ? 1 : 0;
        default:
            return 0;
    }
}

inline void write_from_f32(RefTensor& t, size_t idx, float v) {
    switch (t.dtype) {
        case PJRT_Buffer_Type_F32:
            std::memcpy(t.bytes.data() + idx * 4, &v, 4);
            break;
        case PJRT_Buffer_Type_BF16: {
            uint16_t b = f32_to_bf16(v);
            std::memcpy(t.bytes.data() + idx * 2, &b, 2);
            break;
        }
        case PJRT_Buffer_Type_S8: {
            t.bytes[idx] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(v)), -128, 127)));
            break;
        }
        case PJRT_Buffer_Type_S32: {
            int32_t iv = static_cast<int32_t>(v);
            std::memcpy(t.bytes.data() + idx * 4, &iv, 4);
            break;
        }
        case PJRT_Buffer_Type_PRED:
            t.bytes[idx] = (v != 0.0f) ? 1u : 0u;
            break;
        default:
            break;
    }
}

inline void write_from_i32(RefTensor& t, size_t idx, int32_t v) {
    if (t.dtype == PJRT_Buffer_Type_S32) {
        std::memcpy(t.bytes.data() + idx * 4, &v, 4);
    } else if (t.dtype == PJRT_Buffer_Type_PRED) {
        t.bytes[idx] = (v != 0) ? 1u : 0u;
    } else {
        write_from_f32(t, idx, static_cast<float>(v));
    }
}

inline RefTensor make_tensor(PJRT_Buffer_Type dt, const std::vector<int64_t>& dims) {
    RefTensor t;
    t.dtype = dt;
    t.dims  = dims;
    t.bytes.assign(t.numel() * t.elem_bytes(), 0);
    return t;
}

inline std::vector<size_t> compute_strides(const std::vector<int64_t>& dims) {
    std::vector<size_t> st(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
        st[static_cast<size_t>(i)] = st[static_cast<size_t>(i + 1)] * static_cast<size_t>(dims[static_cast<size_t>(i + 1)]);
    }
    return st;
}

} // namespace

struct RefStableHloProgram {
    std::string                  module_name;
    std::string                  entry_func;
    std::vector<std::vector<int64_t>> arg_dims;
    std::vector<PJRT_Buffer_Type>     arg_dtypes;
    int                          num_regs = 0;
    std::vector<RefInst>         insts;
    std::vector<int>             return_regs;
};

void register_inprocess_pjrt_api(const PJRT_Api* api) {
    g_inprocess_pjrt_api.store(api, std::memory_order_release);
}

const PJRT_Api* get_inprocess_pjrt_api() {
    return g_inprocess_pjrt_api.load(std::memory_order_acquire);
}

HardwareSpec hardware_spec_for_tpu_kind(const std::string& device_kind) {
    HardwareSpec hw;
    hw.device_name = device_kind.empty() ? "TPU" : device_kind;
    const std::string lo = to_lower_copy(device_kind);
    if (lo.find("v6e") != std::string::npos || lo.find("trillium") != std::string::npos) {
        hw.peak_bw_gbps        = 1600.0;
        hw.sustained_bw_gbps   = 1360.0;
        hw.peak_compute_tflops = 918.0;
        hw.compute_units       = 2;
        hw.vram_bytes          = 32ULL << 30;
    } else if (lo.find("v5p") != std::string::npos) {
        hw.peak_bw_gbps        = 2765.0;
        hw.sustained_bw_gbps   = 2350.0;
        hw.peak_compute_tflops = 459.0;
        hw.compute_units       = 2;
        hw.vram_bytes          = 95ULL << 30;
    } else if (lo.find("v5e") != std::string::npos || lo.find("v5 lite") != std::string::npos ||
               lo.find("v5_lite") != std::string::npos || lo.find("v5lite") != std::string::npos) {
        hw.peak_bw_gbps        = 819.0;
        hw.sustained_bw_gbps   = 696.0;
        hw.peak_compute_tflops = 197.0;
        hw.compute_units       = 1;
        hw.vram_bytes          = 16ULL << 30;
    } else if (lo.find("v4") != std::string::npos) {
        hw.peak_bw_gbps        = 1200.0;
        hw.sustained_bw_gbps   = 1020.0;
        hw.peak_compute_tflops = 275.0;
        hw.compute_units       = 2;
        hw.vram_bytes          = 32ULL << 30;
    } else if (lo.find("v3") != std::string::npos) {
        hw.peak_bw_gbps        = 600.0;
        hw.sustained_bw_gbps   = 510.0;
        hw.peak_compute_tflops = 123.0;
        hw.compute_units       = 2;
        hw.vram_bytes          = 16ULL << 30;
    } else if (lo.find("v2") != std::string::npos) {
        hw.peak_bw_gbps        = 600.0;
        hw.sustained_bw_gbps   = 480.0;
        hw.peak_compute_tflops = 45.0;
        hw.compute_units       = 2;
        hw.vram_bytes          = 8ULL << 30;
    } else {
        hw.peak_bw_gbps        = 819.0;
        hw.sustained_bw_gbps   = 696.0;
        hw.peak_compute_tflops = 197.0;
        hw.compute_units       = 1;
        hw.vram_bytes          = 16ULL << 30;
    }
    return hw;
}

// ============================================================================
// StableHLO MLIR Parser & Validator
// ============================================================================
std::shared_ptr<RefStableHloProgram> compile_ref_stablehlo(const std::string&         mlir,
                                                           StableHloValidationReport* out_report) {
    StableHloValidationReport rep;
    auto fail = [&](const std::string& msg) -> std::shared_ptr<RefStableHloProgram> {
        rep.valid = false;
        rep.error = msg;
        if (out_report) *out_report = rep;
        return nullptr;
    };

    auto prog = std::make_shared<RefStableHloProgram>();
    std::unordered_map<std::string, int> reg_of;
    std::unordered_set<std::string> ops_unique;

    auto lookup_reg = [&](const std::string& ssa) -> int {
        std::string k = trim_copy(ssa);
        auto it = reg_of.find(k);
        return (it == reg_of.end()) ? -1 : it->second;
    };

    std::istringstream iss(mlir);
    std::string raw_line;
    bool in_module = false;
    bool in_func   = false;
    bool saw_return = false;
    int  line_no   = 0;

    // Nested single-level stablehlo.while parsing state
    int                     while_phase = 0; // 0=main, 1=expect cond{, 2=in cond, 3=expect do{, 4=in do
    RefWhileBody*           active_while = nullptr;
    std::string             active_while_base;
    std::vector<RefInst>*   cur_insts = &prog->insts;

    while (std::getline(iss, raw_line)) {
        ++line_no;
        // Strip // line comments
        if (size_t cpos = raw_line.find("//"); cpos != std::string::npos) {
            raw_line = raw_line.substr(0, cpos);
        }
        std::string line = trim_copy(raw_line);
        if (line.empty()) continue;

        if (!in_module) {
            if (line.rfind("module ", 0) == 0 && line.find('{') != std::string::npos) {
                size_t at = line.find('@');
                if (at != std::string::npos) {
                    size_t end = at + 1;
                    while (end < line.size() && (std::isalnum(static_cast<unsigned char>(line[end])) || line[end] == '_')) ++end;
                    rep.module_name  = line.substr(at + 1, end - at - 1);
                    prog->module_name = rep.module_name;
                }
                in_module = true;
                continue;
            }
            return fail("Expected `module @... {` at line " + std::to_string(line_no));
        }

        if (!in_func) {
            if (line == "}") {
                in_module = false;
                continue;
            }
            if (line.rfind("func.func ", 0) == 0) {
                size_t at = line.find('@');
                size_t lp = line.find('(', at == std::string::npos ? 0 : at);
                size_t rp = line.find(')', lp == std::string::npos ? 0 : lp);
                if (at == std::string::npos || lp == std::string::npos || rp == std::string::npos) {
                    return fail("Malformed func.func header at line " + std::to_string(line_no));
                }
                rep.entry_func   = trim_copy(line.substr(at + 1, lp - at - 1));
                prog->entry_func = rep.entry_func;

                std::string args_str = trim_copy(line.substr(lp + 1, rp - lp - 1));
                if (!args_str.empty()) {
                    for (const auto& arg_item : split_top_level(args_str, ',')) {
                        size_t col = arg_item.find(':');
                        if (col == std::string::npos) {
                            return fail("Malformed func arg `" + arg_item + "`");
                        }
                        std::string aname = trim_copy(arg_item.substr(0, col));
                        std::string atype_full = trim_copy(arg_item.substr(col + 1));
                        std::string atype = atype_full;
                        if (size_t lb = atype_full.find('{'); lb != std::string::npos) {
                            atype = trim_copy(atype_full.substr(0, lb));
                            if (atype_full.find("tf.aliasing_output", lb) != std::string::npos) {
                                ++rep.aliasing_output_count;
                            }
                        }
                        std::vector<int64_t> dims;
                        PJRT_Buffer_Type dt = PJRT_Buffer_Type_F32;
                        if (!parse_tensor_type(atype, dims, dt)) {
                            return fail("Invalid arg tensor type `" + atype + "`");
                        }
                        int rid = prog->num_regs++;
                        reg_of[aname] = rid;
                        prog->arg_dims.push_back(std::move(dims));
                        prog->arg_dtypes.push_back(dt);
                    }
                }
                rep.num_args = prog->arg_dims.size();
                in_func = true;
                continue;
            }
            return fail("Unexpected top-level statement at line " + std::to_string(line_no) + ": " + line);
        }

        // Handle stablehlo.while region boundaries
        if (while_phase == 1) {
            if (line == "cond {") {
                while_phase = 2;
                cur_insts = &active_while->cond_insts;
                continue;
            }
            return fail("Expected `cond {` after stablehlo.while at line " + std::to_string(line_no));
        }
        if (while_phase == 3) {
            if (line == "do {") {
                while_phase = 4;
                cur_insts = &active_while->body_insts;
                continue;
            }
            return fail("Expected `do {` after stablehlo.while cond at line " + std::to_string(line_no));
        }
        if (while_phase == 2) {
            if (line == "}") {
                while_phase = 3;
                cur_insts = nullptr;
                continue;
            }
            if (line == "} do {") {
                while_phase = 4;
                cur_insts = &active_while->body_insts;
                continue;
            }
            if (line.rfind("stablehlo.return ", 0) == 0) {
                size_t sp  = line.find(' ');
                size_t col = line.find(':', sp);
                if (col == std::string::npos) return fail("Malformed while cond return at line " + std::to_string(line_no));
                std::string vname = trim_copy(line.substr(sp + 1, col - sp - 1));
                int r = lookup_reg(vname);
                if (r < 0) return fail("While cond return references undefined SSA `" + vname + "`");
                active_while->cond_ret_reg = r;
                continue;
            }
        }
        if (while_phase == 4) {
            if (line == "}") {
                if (active_while->dst_regs.size() == 1) {
                    reg_of[active_while_base] = active_while->dst_regs[0];
                }
                for (size_t wi = 0; wi < active_while->dst_regs.size(); ++wi) {
                    reg_of[active_while_base + "#" + std::to_string(wi)] = active_while->dst_regs[wi];
                }
                while_phase = 0;
                active_while = nullptr;
                active_while_base.clear();
                cur_insts = &prog->insts;
                continue;
            }
            if (line.rfind("stablehlo.return ", 0) == 0) {
                size_t sp  = line.find(' ');
                size_t col = line.find(':', sp);
                if (col == std::string::npos) return fail("Malformed while body return at line " + std::to_string(line_no));
                std::string vals_str = trim_copy(line.substr(sp + 1, col - sp - 1));
                for (const auto& vname : split_top_level(vals_str, ',')) {
                    int r = lookup_reg(vname);
                    if (r < 0) return fail("While body return references undefined SSA `" + vname + "`");
                    active_while->body_ret_regs.push_back(r);
                }
                continue;
            }
        }

        if (while_phase == 0 && line == "}") {
            in_func = false;
            continue;
        }

        if (while_phase == 0 && (line.rfind("func.return ", 0) == 0 || line.rfind("return ", 0) == 0)) {
            size_t sp = line.find(' ');
            size_t col = line.find(':', sp);
            if (col == std::string::npos) return fail("Malformed return at line " + std::to_string(line_no));
            std::string vals_str = trim_copy(line.substr(sp + 1, col - sp - 1));
            for (const auto& vname : split_top_level(vals_str, ',')) {
                int r = lookup_reg(vname);
                if (r < 0) return fail("Return references undefined SSA value `" + vname + "`");
                prog->return_regs.push_back(r);
            }
            rep.num_results = prog->return_regs.size();
            saw_return = true;
            continue;
        }

        // Standard SSA assignment: `%dst = <op> ...` (or `%base:N = stablehlo.while(...)`)
        size_t eq = line.find('=');
        if (eq == std::string::npos || line[0] != '%') {
            return fail("Expected SSA assignment at line " + std::to_string(line_no) + ": " + line);
        }
        std::string dst_name = trim_copy(line.substr(0, eq));
        std::string rhs = trim_copy(line.substr(eq + 1));

        // Handle `stablehlo.while` header
        if (rhs.rfind("stablehlo.while", 0) == 0) {
            if (while_phase != 0) return fail("Nested stablehlo.while not supported in reference interpreter");
            if (ops_unique.insert("stablehlo.while").second) rep.ops_seen.push_back("stablehlo.while");
            ++rep.while_count;

            std::string base_nm = dst_name;
            if (size_t cpos = dst_name.find(':'); cpos != std::string::npos) {
                base_nm = trim_copy(dst_name.substr(0, cpos));
            }
            size_t lp = rhs.find('(');
            size_t rp = rhs.find(')', lp == std::string::npos ? 0 : lp);
            if (lp == std::string::npos || rp == std::string::npos) {
                return fail("Malformed stablehlo.while header at line " + std::to_string(line_no));
            }
            auto wb = std::make_shared<RefWhileBody>();
            std::string assigns_str = trim_copy(rhs.substr(lp + 1, rp - lp - 1));
            for (const auto& item : split_top_level(assigns_str, ',')) {
                size_t aeq = item.find('=');
                if (aeq == std::string::npos) return fail("Malformed while iter_arg `" + item + "`");
                std::string iter_nm = trim_copy(item.substr(0, aeq));
                std::string init_nm = trim_copy(item.substr(aeq + 1));
                int init_r = lookup_reg(init_nm);
                if (init_r < 0) return fail("While init references undefined SSA `" + init_nm + "`");
                int iter_r = prog->num_regs++;
                reg_of[iter_nm] = iter_r;
                int dst_r = prog->num_regs++;
                wb->init_regs.push_back(init_r);
                wb->iter_regs.push_back(iter_r);
                wb->dst_regs.push_back(dst_r);
            }
            RefInst winst;
            winst.kind       = RefOpKind::While;
            winst.dst        = wb->dst_regs.empty() ? -1 : wb->dst_regs[0];
            winst.while_body = wb;
            cur_insts->push_back(std::move(winst));
            ++rep.ssa_def_count;
            active_while      = cur_insts->back().while_body.get();
            active_while_base = base_nm;
            if (rhs.find("cond {") != std::string::npos) {
                while_phase = 2;
                cur_insts   = &active_while->cond_insts;
            } else {
                while_phase = 1;
                cur_insts   = nullptr;
            }
            continue;
        }

        if (reg_of.count(dst_name)) {
            return fail("Duplicate SSA definition `" + dst_name + "` at line " + std::to_string(line_no));
        }

        // Extract op name (handles both `stablehlo.foo` and `"stablehlo.foo"`)
        std::string op_name;
        std::string op_rest;
        if (!rhs.empty() && rhs[0] == '"') {
            size_t q2 = rhs.find('"', 1);
            if (q2 == std::string::npos) return fail("Unterminated quoted op at line " + std::to_string(line_no));
            op_name = rhs.substr(1, q2 - 1);
            op_rest = trim_copy(rhs.substr(q2 + 1));
        } else {
            size_t sep = rhs.find_first_of(" (");
            if (sep == std::string::npos) {
                op_name = rhs;
            } else {
                op_name = rhs.substr(0, sep);
                op_rest = trim_copy(rhs.substr(sep));
            }
        }

        if (ops_unique.insert(op_name).second) rep.ops_seen.push_back(op_name);
        if (op_name == "stablehlo.dot_general")          ++rep.dot_general_count;
        if (op_name == "stablehlo.rsqrt")                ++rep.rsqrt_count;
        if (op_name == "stablehlo.dynamic_update_slice") ++rep.dynamic_update_slice_count;
        if (op_name == "stablehlo.reduce")               ++rep.reduce_count;
        if (op_name == "stablehlo.convolution")          ++rep.convolution_count;
        if (op_name == "stablehlo.gather")               ++rep.gather_count;

        // Parse trailing type signature: either `-> tensor<...>` or last `: tensor<...>`
        std::vector<int64_t> out_dims;
        PJRT_Buffer_Type out_dtype = PJRT_Buffer_Type_F32;
        size_t arrow = op_rest.rfind("->");
        size_t last_colon = op_rest.rfind(':');
        if (arrow != std::string::npos) {
            std::string tstr = trim_copy(op_rest.substr(arrow + 2));
            if (!parse_tensor_type(tstr, out_dims, out_dtype)) {
                return fail("Cannot parse result type `" + tstr + "` at line " + std::to_string(line_no));
            }
        } else if (last_colon != std::string::npos) {
            std::string tail = trim_copy(op_rest.substr(last_colon + 1));
            // For `stablehlo.select %p, %t, %f : tensor<...xi1>, tensor<...xf32>`, take last tensor type
            auto tparts = split_top_level(tail, ',');
            if (tparts.empty() || !parse_tensor_type(tparts.back(), out_dims, out_dtype)) {
                return fail("Cannot parse op type `" + tail + "` at line " + std::to_string(line_no));
            }
        } else {
            return fail("Missing type signature at line " + std::to_string(line_no));
        }

        RefInst inst;
        inst.out_dims  = out_dims;
        inst.out_dtype = out_dtype;

        // Helper to extract ordered `%ssa` tokens from a substring
        auto extract_ssa_uses = [&](const std::string& sub) -> bool {
            size_t p = 0;
            while (p < sub.size()) {
                if (sub[p] == '%') {
                    size_t e = p + 1;
                    while (e < sub.size() && (std::isalnum(static_cast<unsigned char>(sub[e])) || sub[e] == '_' || sub[e] == '#')) ++e;
                    std::string tok = sub.substr(p, e - p);
                    int r = lookup_reg(tok);
                    if (r < 0) return false;
                    inst.srcs.push_back(r);
                    p = e;
                } else {
                    ++p;
                }
            }
            return true;
        };

        // Cut body before the trailing type colon (careful with `: i64` inside `{...}`!)
        std::string body = op_rest;
        {
            // Find the last `:` outside `{...}` and `(...)` and `[...]`
            int dp = 0, db = 0, dc = 0, da = 0;
            size_t type_col = std::string::npos;
            for (size_t i = 0; i < op_rest.size(); ++i) {
                char c = op_rest[i];
                if (c == '(') ++dp;
                else if (c == ')') --dp;
                else if (c == '[') ++db;
                else if (c == ']') --db;
                else if (c == '{') ++dc;
                else if (c == '}') --dc;
                else if (c == '<') ++da;
                else if (c == '>') --da;
                else if (c == ':' && dp == 0 && db == 0 && dc == 0 && da == 0) {
                    type_col = i;
                }
            }
            if (type_col != std::string::npos) body = trim_copy(op_rest.substr(0, type_col));
        }

        if (op_name == "stablehlo.constant") {
            inst.kind = RefOpKind::Constant;
            size_t lt = body.find('<');
            size_t gt = body.rfind('>');
            if (lt == std::string::npos || gt == std::string::npos || gt <= lt) {
                return fail("Malformed constant at line " + std::to_string(line_no));
            }
            std::string val_str = trim_copy(body.substr(lt + 1, gt - lt - 1));
            if (out_dtype == PJRT_Buffer_Type_S32 || out_dtype == PJRT_Buffer_Type_S64 || out_dtype == PJRT_Buffer_Type_PRED) {
                if (val_str == "true") inst.const_i32 = {1};
                else if (val_str == "false") inst.const_i32 = {0};
                else {
                    auto iv = parse_i64_list(val_str);
                    inst.const_i32.reserve(iv.size());
                    for (int64_t x : iv) inst.const_i32.push_back(static_cast<int32_t>(x));
                }
            } else {
                inst.const_f32 = parse_f32_list(val_str);
            }
        } else if (op_name == "stablehlo.iota") {
            inst.kind = RefOpKind::Iota;
            size_t eqd = body.find('=');
            if (eqd != std::string::npos) {
                auto v = parse_i64_list(body.substr(eqd + 1));
                if (!v.empty()) inst.axis = v[0];
            }
        } else if (op_name == "stablehlo.convert") {
            inst.kind = RefOpKind::Convert;
            if (!extract_ssa_uses(body) || inst.srcs.size() != 1) return fail("Bad convert at line " + std::to_string(line_no));
        } else if (op_name == "stablehlo.reshape") {
            inst.kind = RefOpKind::Reshape;
            if (!extract_ssa_uses(body) || inst.srcs.size() != 1) return fail("Bad reshape at line " + std::to_string(line_no));
        } else if (op_name == "stablehlo.transpose") {
            inst.kind = RefOpKind::Transpose;
            size_t dm = body.find("dims");
            if (dm == std::string::npos) return fail("Missing dims in transpose");
            if (!extract_ssa_uses(body.substr(0, dm)) || inst.srcs.size() != 1) return fail("Bad transpose src");
            inst.dims0 = parse_i64_list(body.substr(dm));
        } else if (op_name == "stablehlo.broadcast_in_dim") {
            inst.kind = RefOpKind::BroadcastInDim;
            size_t dm = body.find("dims");
            if (dm == std::string::npos) return fail("Missing dims in broadcast_in_dim");
            if (!extract_ssa_uses(body.substr(0, dm)) || inst.srcs.size() != 1) return fail("Bad broadcast src");
            inst.dims0 = parse_i64_list(body.substr(dm));
        } else if (op_name == "stablehlo.slice") {
            inst.kind = RefOpKind::Slice;
            size_t lb = body.find('[');
            size_t rb = body.find(']', lb == std::string::npos ? 0 : lb);
            if (lb == std::string::npos || rb == std::string::npos) return fail("Bad slice syntax");
            if (!extract_ssa_uses(body.substr(0, lb)) || inst.srcs.size() != 1) return fail("Bad slice src");
            for (const auto& seg : split_top_level(body.substr(lb + 1, rb - lb - 1), ',')) {
                auto parts = split_top_level(seg, ':');
                int64_t s = parts.size() >= 1 ? std::strtoll(parts[0].c_str(), nullptr, 10) : 0;
                int64_t e = parts.size() >= 2 ? std::strtoll(parts[1].c_str(), nullptr, 10) : s;
                int64_t st = parts.size() >= 3 ? std::strtoll(parts[2].c_str(), nullptr, 10) : 1;
                inst.dims0.push_back(s);
                inst.dims1.push_back(e);
                inst.dims2.push_back(st);
            }
        } else if (op_name == "stablehlo.dynamic_slice") {
            inst.kind = RefOpKind::DynamicSlice;
            size_t lp = body.find('(');
            size_t rp = body.find(')', lp == std::string::npos ? 0 : lp);
            if (lp == std::string::npos || rp == std::string::npos) return fail("Bad dynamic_slice syntax");
            if (!extract_ssa_uses(body.substr(lp, rp - lp + 1)) || inst.srcs.size() < 2) return fail("Bad dynamic_slice args");
            size_t ss = body.find("slice_sizes");
            if (ss == std::string::npos) return fail("Missing slice_sizes in dynamic_slice");
            size_t col = body.find(':', ss);
            inst.dims3 = parse_i64_list(body.substr(col != std::string::npos ? col + 1 : ss));
        } else if (op_name == "stablehlo.dynamic_update_slice") {
            inst.kind = RefOpKind::DynamicUpdateSlice;
            if (!extract_ssa_uses(body) || inst.srcs.size() < 3) return fail("Bad dynamic_update_slice args");
        } else if (op_name == "stablehlo.concatenate") {
            inst.kind = RefOpKind::Concatenate;
            size_t dm = body.find("dim");
            if (dm == std::string::npos) return fail("Missing dim in concatenate");
            if (!extract_ssa_uses(body.substr(0, dm)) || inst.srcs.empty()) return fail("Bad concatenate args");
            auto v = parse_i64_list(body.substr(dm));
            if (!v.empty()) inst.axis = v[0];
        } else if (op_name == "stablehlo.pad") {
            inst.kind = RefOpKind::Pad;
            size_t lp = body.find("low");
            size_t hp = body.find("high");
            size_t ip = body.find("interior");
            if (lp == std::string::npos || hp == std::string::npos || ip == std::string::npos) return fail("Bad pad syntax");
            if (!extract_ssa_uses(body.substr(0, lp)) || inst.srcs.size() != 2) return fail("Bad pad args");
            inst.dims0 = parse_i64_list(body.substr(lp, hp - lp));
            inst.dims1 = parse_i64_list(body.substr(hp, ip - hp));
            inst.dims2 = parse_i64_list(body.substr(ip));
        } else if (op_name == "stablehlo.gather") {
            inst.kind = RefOpKind::Gather;
            size_t lp = body.find('(');
            size_t rp = body.find(')', lp == std::string::npos ? 0 : lp);
            if (lp == std::string::npos || rp == std::string::npos) return fail("Bad gather syntax");
            if (!extract_ssa_uses(body.substr(lp, rp - lp + 1)) || inst.srcs.size() != 2) return fail("Bad gather args");
            auto parse_named_bracket = [&](const char* key) -> std::vector<int64_t> {
                size_t p = body.find(key);
                if (p == std::string::npos) return {};
                size_t b0 = body.find('[', p);
                size_t b1 = body.find(']', b0 == std::string::npos ? p : b0);
                if (b0 == std::string::npos || b1 == std::string::npos) return {};
                return parse_i64_list(body.substr(b0 + 1, b1 - b0 - 1));
            };
            inst.dims0 = parse_named_bracket("offset_dims");
            inst.dims1 = parse_named_bracket("collapsed_slice_dims");
            inst.dims2 = parse_named_bracket("start_index_map");
            if (size_t ivd = body.find("index_vector_dim"); ivd != std::string::npos) {
                auto v = parse_i64_list(body.substr(ivd));
                if (!v.empty()) inst.aux_int = v[0];
            }
            if (size_t ss = body.find("slice_sizes"); ss != std::string::npos) {
                size_t col = body.find(':', ss);
                size_t gt  = body.find('>', col == std::string::npos ? ss : col);
                if (col != std::string::npos && gt != std::string::npos) {
                    inst.dims3 = parse_i64_list(body.substr(col + 1, gt - col - 1));
                }
            }
        } else if (op_name == "stablehlo.dot_general") {
            inst.kind = RefOpKind::DotGeneral;
            size_t bd = body.find("batching_dims");
            size_t cd = body.find("contracting_dims");
            size_t first_attr = std::min(bd, cd);
            if (first_attr == std::string::npos) return fail("Missing contracting_dims in dot_general");
            if (!extract_ssa_uses(body.substr(0, first_attr)) || inst.srcs.size() != 2) return fail("Bad dot_general args");
            auto parse_pair = [&](size_t pos, size_t end_pos, std::vector<int64_t>& l, std::vector<int64_t>& r) {
                std::string sub = body.substr(pos, end_pos - pos);
                size_t x = sub.find(" x ");
                if (x == std::string::npos) return;
                size_t b0 = sub.find('[');
                size_t b1 = sub.find(']', b0 == std::string::npos ? 0 : b0);
                if (b0 != std::string::npos && b1 != std::string::npos) l = parse_i64_list(sub.substr(b0 + 1, b1 - b0 - 1));
                size_t b2 = sub.find('[', x);
                size_t b3 = sub.find(']', b2 == std::string::npos ? x : b2);
                if (b2 != std::string::npos && b3 != std::string::npos) r = parse_i64_list(sub.substr(b2 + 1, b3 - b2 - 1));
            };
            if (bd != std::string::npos) parse_pair(bd, cd, inst.dims0, inst.dims1);
            if (cd != std::string::npos) parse_pair(cd, body.size(), inst.dims2, inst.dims3);
        } else if (op_name == "stablehlo.convolution") {
            inst.kind = RefOpKind::Convolution;
            size_t lp = body.find('(');
            size_t rp = body.find(')', lp == std::string::npos ? 0 : lp);
            if (lp == std::string::npos || rp == std::string::npos) return fail("Bad convolution syntax");
            if (!extract_ssa_uses(body.substr(lp, rp - lp + 1)) || inst.srcs.size() != 2) return fail("Bad convolution args");
            auto parse_key_list = [&](const char* key) -> std::vector<int64_t> {
                size_t p = body.find(key);
                if (p == std::string::npos) return {};
                size_t b0 = body.find('[', p);
                if (b0 == std::string::npos) return {};
                int d = 0;
                size_t b1 = b0;
                for (; b1 < body.size(); ++b1) {
                    if (body[b1] == '[') ++d;
                    else if (body[b1] == ']') { --d; if (d == 0) break; }
                }
                return parse_i64_list(body.substr(b0, b1 - b0 + 1));
            };
            inst.dims1 = parse_key_list("stride");
            inst.dims2 = parse_key_list("pad");
            inst.dims3 = parse_key_list("rhs_dilate");
            inst.aux_int = 1;
            if (size_t fg = body.find("feature_group_count"); fg != std::string::npos) {
                auto v = parse_i64_list(body.substr(fg));
                if (!v.empty()) inst.aux_int = v[0];
            }
        } else if (op_name == "stablehlo.reduce") {
            inst.kind = RefOpKind::Reduce;
            size_t lp = body.find('(');
            size_t rp = body.find(')', lp == std::string::npos ? 0 : lp);
            if (lp == std::string::npos || rp == std::string::npos) return fail("Bad reduce syntax");
            if (!extract_ssa_uses(body.substr(lp, rp - lp + 1)) || inst.srcs.size() != 2) return fail("Bad reduce args");
            if (body.find("stablehlo.add") != std::string::npos)          inst.aux_int = 0;
            else if (body.find("stablehlo.maximum") != std::string::npos) inst.aux_int = 1;
            else if (body.find("stablehlo.minimum") != std::string::npos) inst.aux_int = 2;
            else return fail("Unsupported reduce combiner at line " + std::to_string(line_no));
            size_t dm = body.find("dimensions");
            if (dm == std::string::npos) return fail("Missing dimensions in reduce");
            inst.dims0 = parse_i64_list(body.substr(dm));
        } else if (op_name == "stablehlo.compare") {
            inst.kind = RefOpKind::Compare;
            // Format: `GT, %a, %b, FLOAT` or `LE, %a, %b, SIGNED`
            size_t c1 = body.find(',');
            if (c1 == std::string::npos) return fail("Bad compare syntax");
            std::string dir = trim_copy(body.substr(0, c1));
            if (dir == "EQ")      inst.aux_int = 0;
            else if (dir == "NE") inst.aux_int = 1;
            else if (dir == "GT") inst.aux_int = 2;
            else if (dir == "GE") inst.aux_int = 3;
            else if (dir == "LT") inst.aux_int = 4;
            else if (dir == "LE") inst.aux_int = 5;
            else return fail("Unknown compare direction: " + dir);
            inst.is_signed = (body.find("SIGNED") != std::string::npos);
            if (!extract_ssa_uses(body.substr(c1 + 1)) || inst.srcs.size() != 2) return fail("Bad compare args");
        } else if (op_name == "stablehlo.select") {
            inst.kind = RefOpKind::Select;
            if (!extract_ssa_uses(body) || inst.srcs.size() != 3) return fail("Bad select args");
        } else if (op_name == "stablehlo.clamp") {
            inst.kind = RefOpKind::Clamp;
            if (!extract_ssa_uses(body) || inst.srcs.size() != 3) return fail("Bad clamp args");
        } else {
            static const std::unordered_map<std::string, std::pair<RefOpKind, size_t>> kSimpleOps = {
                {"stablehlo.negate",      {RefOpKind::Negate,    1}},
                {"stablehlo.abs",         {RefOpKind::Abs,       1}},
                {"stablehlo.exponential", {RefOpKind::Exp,       1}},
                {"stablehlo.log",         {RefOpKind::Log,       1}},
                {"stablehlo.sqrt",        {RefOpKind::Sqrt,      1}},
                {"stablehlo.rsqrt",       {RefOpKind::Rsqrt,     1}},
                {"stablehlo.tanh",        {RefOpKind::Tanh,      1}},
                {"stablehlo.cosine",      {RefOpKind::Cosine,    1}},
                {"stablehlo.sine",        {RefOpKind::Sine,      1}},
                {"stablehlo.logistic",    {RefOpKind::Logistic,  1}},
                {"stablehlo.add",         {RefOpKind::Add,       2}},
                {"stablehlo.subtract",    {RefOpKind::Subtract,  2}},
                {"stablehlo.multiply",    {RefOpKind::Multiply,  2}},
                {"stablehlo.divide",      {RefOpKind::Divide,    2}},
                {"stablehlo.maximum",     {RefOpKind::Maximum,   2}},
                {"stablehlo.minimum",     {RefOpKind::Minimum,   2}},
                {"stablehlo.remainder",   {RefOpKind::Remainder, 2}},
                {"stablehlo.and",         {RefOpKind::And,       2}},
                {"stablehlo.or",          {RefOpKind::Or,        2}},
                {"stablehlo.not",         {RefOpKind::Not,       1}},
            };
            auto oit = kSimpleOps.find(op_name);
            if (oit == kSimpleOps.end()) {
                return fail("Unsupported StableHLO op `" + op_name + "` at line " + std::to_string(line_no));
            }
            inst.kind = oit->second.first;
            if (!extract_ssa_uses(body) || inst.srcs.size() != oit->second.second) {
                return fail("Bad operand count for `" + op_name + "` at line " + std::to_string(line_no));
            }
        }

        int dst_id = prog->num_regs++;
        reg_of[dst_name] = dst_id;
        inst.dst = dst_id;
        cur_insts->push_back(std::move(inst));
        ++rep.ssa_def_count;
    }

    if (prog->module_name.empty()) return fail("Missing `module @...` header");
    if (prog->entry_func.empty())  return fail("Missing `func.func @...` entry");
    if (!saw_return)               return fail("Missing `func.return` terminator");

    rep.valid = true;
    if (out_report) *out_report = rep;
    return prog;
}

StableHloValidationReport validate_stablehlo_mlir(const std::string& mlir) {
    StableHloValidationReport rep;
    compile_ref_stablehlo(mlir, &rep);
    return rep;
}

// ============================================================================
// Reference StableHLO Bytecode Executor (High-Speed CPU Simulation of TPU HBM)
// ============================================================================
namespace {

bool exec_ref_insts(const std::vector<RefInst>& insts,
                    std::vector<RefTensor>&     regs,
                    std::string*                out_error) {
    for (const auto& inst : insts) {
        if (inst.kind == RefOpKind::While) {
            const auto& wb = *inst.while_body;
            const size_t n_vars = wb.iter_regs.size();
            for (size_t k = 0; k < n_vars; ++k) {
                regs[static_cast<size_t>(wb.iter_regs[k])] = regs[static_cast<size_t>(wb.init_regs[k])];
            }
            constexpr int kMaxWhileIters = 100000;
            for (int iter = 0; iter < kMaxWhileIters; ++iter) {
                if (!exec_ref_insts(wb.cond_insts, regs, out_error)) return false;
                if (wb.cond_ret_reg < 0 || read_as_i32(regs[static_cast<size_t>(wb.cond_ret_reg)], 0) == 0) {
                    break;
                }
                if (!exec_ref_insts(wb.body_insts, regs, out_error)) return false;
                std::vector<RefTensor> next_vals(n_vars);
                for (size_t k = 0; k < n_vars; ++k) {
                    next_vals[k] = regs[static_cast<size_t>(wb.body_ret_regs[k])];
                }
                for (size_t k = 0; k < n_vars; ++k) {
                    regs[static_cast<size_t>(wb.iter_regs[k])] = std::move(next_vals[k]);
                }
            }
            for (size_t k = 0; k < n_vars; ++k) {
                regs[static_cast<size_t>(wb.dst_regs[k])] = std::move(regs[static_cast<size_t>(wb.iter_regs[k])]);
            }
            continue;
        }
        RefTensor& dst = regs[static_cast<size_t>(inst.dst)];
        switch (inst.kind) {
            case RefOpKind::Constant: {
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                if (inst.out_dtype == PJRT_Buffer_Type_S32 || inst.out_dtype == PJRT_Buffer_Type_PRED) {
                    for (size_t i = 0; i < n; ++i) {
                        int32_t v = inst.const_i32.empty() ? 0
                                  : (inst.const_i32.size() == 1 ? inst.const_i32[0] : inst.const_i32[i % inst.const_i32.size()]);
                        write_from_i32(dst, i, v);
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        float v = inst.const_f32.empty() ? 0.0f
                                : (inst.const_f32.size() == 1 ? inst.const_f32[0] : inst.const_f32[i % inst.const_f32.size()]);
                        write_from_f32(dst, i, v);
                    }
                }
                break;
            }
            case RefOpKind::Iota: {
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                const auto st = compute_strides(inst.out_dims);
                const size_t ax = static_cast<size_t>(inst.axis);
                const size_t ax_dim = static_cast<size_t>(inst.out_dims[ax]);
                const size_t ax_st  = st[ax];
                for (size_t i = 0; i < n; ++i) {
                    int32_t coord = static_cast<int32_t>((i / ax_st) % ax_dim);
                    write_from_i32(dst, i, coord);
                }
                break;
            }
            case RefOpKind::Convert: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                if (inst.out_dtype == PJRT_Buffer_Type_S32 || inst.out_dtype == PJRT_Buffer_Type_PRED) {
                    for (size_t i = 0; i < n; ++i) write_from_i32(dst, i, read_as_i32(s, i));
                } else {
                    for (size_t i = 0; i < n; ++i) write_from_f32(dst, i, read_as_f32(s, i));
                }
                break;
            }
            case RefOpKind::Reshape: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst.dtype = inst.out_dtype;
                dst.dims  = inst.out_dims;
                dst.bytes = s.bytes;
                break;
            }
            case RefOpKind::Transpose: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t rank = s.dims.size();
                const size_t eb   = dst.elem_bytes();
                const auto src_st = compute_strides(s.dims);
                const auto dst_st = compute_strides(dst.dims);
                const size_t n    = dst.numel();
                std::vector<size_t> inv_src_st(rank, 0);
                for (size_t od = 0; od < rank; ++od) {
                    inv_src_st[od] = src_st[static_cast<size_t>(inst.dims0[od])];
                }
                for (size_t di = 0; di < n; ++di) {
                    size_t rem = di;
                    size_t si  = 0;
                    for (size_t od = 0; od < rank; ++od) {
                        size_t coord = rem / dst_st[od];
                        rem %= dst_st[od];
                        si += coord * inv_src_st[od];
                    }
                    std::memcpy(dst.bytes.data() + di * eb, s.bytes.data() + si * eb, eb);
                }
                break;
            }
            case RefOpKind::BroadcastInDim: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t eb = dst.elem_bytes();
                const size_t n  = dst.numel();
                if (s.dims.empty() || s.numel() == 1) {
                    for (size_t i = 0; i < n; ++i) {
                        std::memcpy(dst.bytes.data() + i * eb, s.bytes.data(), eb);
                    }
                } else {
                    const size_t out_rank = dst.dims.size();
                    const auto src_st = compute_strides(s.dims);
                    const auto dst_st = compute_strides(dst.dims);
                    std::vector<size_t> map_st(out_rank, 0);
                    for (size_t sd = 0; sd < s.dims.size(); ++sd) {
                        const size_t od = static_cast<size_t>(inst.dims0[sd]);
                        if (s.dims[sd] > 1) map_st[od] = src_st[sd];
                    }
                    for (size_t di = 0; di < n; ++di) {
                        size_t rem = di, si = 0;
                        for (size_t od = 0; od < out_rank; ++od) {
                            size_t c = rem / dst_st[od];
                            rem %= dst_st[od];
                            si += c * map_st[od];
                        }
                        std::memcpy(dst.bytes.data() + di * eb, s.bytes.data() + si * eb, eb);
                    }
                }
                break;
            }
            case RefOpKind::Slice: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t rank = s.dims.size();
                const size_t eb   = dst.elem_bytes();
                const auto src_st = compute_strides(s.dims);
                const auto dst_st = compute_strides(dst.dims);
                const size_t n    = dst.numel();
                for (size_t di = 0; di < n; ++di) {
                    size_t rem = di, si = 0;
                    for (size_t d = 0; d < rank; ++d) {
                        size_t c = rem / dst_st[d];
                        rem %= dst_st[d];
                        size_t sc = static_cast<size_t>(inst.dims0[d]) + c * static_cast<size_t>(inst.dims2[d]);
                        si += sc * src_st[d];
                    }
                    std::memcpy(dst.bytes.data() + di * eb, s.bytes.data() + si * eb, eb);
                }
                break;
            }
            case RefOpKind::DynamicSlice: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t rank = s.dims.size();
                const size_t eb   = dst.elem_bytes();
                std::vector<int64_t> starts(rank, 0);
                for (size_t d = 0; d < rank; ++d) {
                    int64_t raw = read_as_i32(regs[static_cast<size_t>(inst.srcs[1 + d])], 0);
                    int64_t max_s = std::max<int64_t>(0, s.dims[d] - dst.dims[d]);
                    starts[d] = std::clamp<int64_t>(raw, 0, max_s);
                }
                const auto src_st = compute_strides(s.dims);
                const auto dst_st = compute_strides(dst.dims);
                const size_t n    = dst.numel();
                for (size_t di = 0; di < n; ++di) {
                    size_t rem = di, si = 0;
                    for (size_t d = 0; d < rank; ++d) {
                        size_t c = rem / dst_st[d];
                        rem %= dst_st[d];
                        si += (static_cast<size_t>(starts[d]) + c) * src_st[d];
                    }
                    std::memcpy(dst.bytes.data() + di * eb, s.bytes.data() + si * eb, eb);
                }
                break;
            }
            case RefOpKind::DynamicUpdateSlice: {
                const RefTensor& base = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& upd  = regs[static_cast<size_t>(inst.srcs[1])];
                dst = base;
                const size_t rank = base.dims.size();
                const size_t eb   = dst.elem_bytes();
                std::vector<int64_t> starts(rank, 0);
                for (size_t d = 0; d < rank; ++d) {
                    int64_t raw = read_as_i32(regs[static_cast<size_t>(inst.srcs[2 + d])], 0);
                    int64_t max_s = std::max<int64_t>(0, base.dims[d] - upd.dims[d]);
                    starts[d] = std::clamp<int64_t>(raw, 0, max_s);
                }
                const auto dst_st = compute_strides(dst.dims);
                const auto upd_st = compute_strides(upd.dims);
                const size_t un   = upd.numel();
                for (size_t ui = 0; ui < un; ++ui) {
                    size_t rem = ui, di = 0;
                    for (size_t d = 0; d < rank; ++d) {
                        size_t c = rem / upd_st[d];
                        rem %= upd_st[d];
                        di += (static_cast<size_t>(starts[d]) + c) * dst_st[d];
                    }
                    std::memcpy(dst.bytes.data() + di * eb, upd.bytes.data() + ui * eb, eb);
                }
                break;
            }
            case RefOpKind::Concatenate: {
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t rank = dst.dims.size();
                const size_t ax   = static_cast<size_t>(inst.axis);
                const size_t eb   = dst.elem_bytes();
                size_t outer = 1, inner = 1;
                for (size_t d = 0; d < ax; ++d) outer *= static_cast<size_t>(dst.dims[d]);
                for (size_t d = ax + 1; d < rank; ++d) inner *= static_cast<size_t>(dst.dims[d]);
                const size_t dst_ax_bytes = static_cast<size_t>(dst.dims[ax]) * inner * eb;
                size_t ax_off = 0;
                for (int sid : inst.srcs) {
                    const RefTensor& s = regs[static_cast<size_t>(sid)];
                    const size_t s_chunk = static_cast<size_t>(s.dims[ax]) * inner * eb;
                    for (size_t o = 0; o < outer; ++o) {
                        std::memcpy(dst.bytes.data() + o * dst_ax_bytes + ax_off,
                                    s.bytes.data() + o * s_chunk, s_chunk);
                    }
                    ax_off += s_chunk;
                }
                break;
            }
            case RefOpKind::Pad: {
                const RefTensor& s  = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& pv = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t eb = dst.elem_bytes();
                const size_t n  = dst.numel();
                for (size_t i = 0; i < n; ++i) std::memcpy(dst.bytes.data() + i * eb, pv.bytes.data(), eb);
                const size_t rank = s.dims.size();
                const auto src_st = compute_strides(s.dims);
                const auto dst_st = compute_strides(dst.dims);
                const size_t sn   = s.numel();
                for (size_t si = 0; si < sn; ++si) {
                    size_t rem = si, di = 0;
                    bool in_bounds = true;
                    for (size_t d = 0; d < rank; ++d) {
                        size_t c = rem / src_st[d];
                        rem %= src_st[d];
                        int64_t dc = inst.dims0[d] + static_cast<int64_t>(c) * (inst.dims2[d] + 1);
                        if (dc < 0 || dc >= dst.dims[d]) { in_bounds = false; break; }
                        di += static_cast<size_t>(dc) * dst_st[d];
                    }
                    if (in_bounds) std::memcpy(dst.bytes.data() + di * eb, s.bytes.data() + si * eb, eb);
                }
                break;
            }
            case RefOpKind::Gather: {
                // Supports standard row/slice gather used by EMBEDDING & Ring/Table indexing
                const RefTensor& op  = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& idx = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t eb = dst.elem_bytes();
                if (op.dims.size() == 2 && inst.dims2.size() == 1 && inst.dims2[0] == 0) {
                    const int64_t V = op.dims[0];
                    const int64_t D = op.dims[1];
                    const size_t n_idx = idx.numel();
                    for (size_t i = 0; i < n_idx; ++i) {
                        int64_t row = std::clamp<int64_t>(read_as_i32(idx, i), 0, std::max<int64_t>(0, V - 1));
                        std::memcpy(dst.bytes.data() + i * static_cast<size_t>(D) * eb,
                                    op.bytes.data() + static_cast<size_t>(row * D) * eb,
                                    static_cast<size_t>(D) * eb);
                    }
                } else if (op.dims.size() == 2 && inst.dims2.size() == 1 && inst.dims2[0] == 1) {
                    // Column gather: op [D, V], idx [L, 1] -> dst [D, L]
                    const int64_t D = op.dims[0];
                    const int64_t V = op.dims[1];
                    const size_t n_idx = idx.numel();
                    for (size_t i = 0; i < n_idx; ++i) {
                        int64_t col = std::clamp<int64_t>(read_as_i32(idx, i), 0, std::max<int64_t>(0, V - 1));
                        for (int64_t d = 0; d < D; ++d) {
                            std::memcpy(dst.bytes.data() + (static_cast<size_t>(d) * n_idx + i) * eb,
                                        op.bytes.data() + static_cast<size_t>(d * V + col) * eb,
                                        eb);
                        }
                    }
                } else {
                    if (out_error) *out_error = "Unsupported gather layout in reference executor";
                    return false;
                }
                break;
            }
            case RefOpKind::DotGeneral: {
                const RefTensor& a = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& b = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                // Fast paths for 2D GEMM and 3D batched GEMM (covers 100% of Linear/MatMul/Attention!)
                if (inst.dims0.empty() && a.dims.size() == 2 && b.dims.size() == 2 &&
                    inst.dims2.size() == 1 && inst.dims3.size() == 1) {
                    const int64_t l_c = inst.dims2[0];
                    const int64_t r_c = inst.dims3[0];
                    const int64_t M   = a.dims[1 - l_c];
                    const int64_t K   = a.dims[l_c];
                    const int64_t N   = b.dims[1 - r_c];
                    if (a.dtype == PJRT_Buffer_Type_F32 && b.dtype == PJRT_Buffer_Type_F32 &&
                        dst.dtype == PJRT_Buffer_Type_F32) {
                        const float* ap = reinterpret_cast<const float*>(a.bytes.data());
                        const float* bp = reinterpret_cast<const float*>(b.bytes.data());
                        float*       dp = reinterpret_cast<float*>(dst.bytes.data());
                        if (l_c == 1 && r_c == 1) {
                            for (int64_t m = 0; m < M; ++m) {
                                const float* ar = ap + m * K;
                                float* dr       = dp + m * N;
                                for (int64_t n = 0; n < N; ++n) {
                                    const float* br = bp + n * K;
                                    float acc = 0.0f;
                                    for (int64_t k = 0; k < K; ++k) acc += ar[k] * br[k];
                                    dr[n] = acc;
                                }
                            }
                        } else if (l_c == 1 && r_c == 0) {
                            for (int64_t m = 0; m < M; ++m) {
                                const float* ar = ap + m * K;
                                float* dr       = dp + m * N;
                                for (int64_t k = 0; k < K; ++k) {
                                    const float av  = ar[k];
                                    const float* br = bp + k * N;
                                    for (int64_t n = 0; n < N; ++n) dr[n] += av * br[n];
                                }
                            }
                        } else if (l_c == 0 && r_c == 0) {
                            // a [K, M]^T @ b [K, N] -> [M, N] (used for dW = dy^T @ x!)
                            for (int64_t k = 0; k < K; ++k) {
                                const float* ar = ap + k * M;
                                const float* br = bp + k * N;
                                for (int64_t m = 0; m < M; ++m) {
                                    const float av = ar[m];
                                    float* dr      = dp + m * N;
                                    for (int64_t n = 0; n < N; ++n) dr[n] += av * br[n];
                                }
                            }
                        } else {
                            // l_c == 0 && r_c == 1: a [K, M]^T @ b [N, K]^T
                            for (int64_t m = 0; m < M; ++m) {
                                for (int64_t n = 0; n < N; ++n) {
                                    float acc = 0.0f;
                                    for (int64_t k = 0; k < K; ++k) acc += ap[k * M + m] * bp[n * K + k];
                                    dp[m * N + n] = acc;
                                }
                            }
                        }
                    } else {
                        // Mixed BF16/F32 path (simulates TPU MXU BF16xBF16->F32)
                        for (int64_t m = 0; m < M; ++m) {
                            for (int64_t n = 0; n < N; ++n) {
                                float acc = 0.0f;
                                for (int64_t k = 0; k < K; ++k) {
                                    size_t ai = (l_c == 1) ? static_cast<size_t>(m * K + k) : static_cast<size_t>(k * M + m);
                                    size_t bi = (r_c == 1) ? static_cast<size_t>(n * K + k) : static_cast<size_t>(k * N + n);
                                    acc += read_as_f32(a, ai) * read_as_f32(b, bi);
                                }
                                write_from_f32(dst, static_cast<size_t>(m * N + n), acc);
                            }
                        }
                    }
                } else if (inst.dims0.size() == 1 && inst.dims0[0] == 0 &&
                           inst.dims1.size() == 1 && inst.dims1[0] == 0 &&
                           a.dims.size() == 3 && b.dims.size() == 3) {
                    const int64_t B   = a.dims[0];
                    const int64_t l_c = inst.dims2[0]; // 1 or 2
                    const int64_t r_c = inst.dims3[0]; // 1 or 2
                    const int64_t M   = a.dims[l_c == 2 ? 1 : 2];
                    const int64_t K   = a.dims[l_c];
                    const int64_t N   = b.dims[r_c == 2 ? 1 : 2];
                    if (a.dtype == PJRT_Buffer_Type_F32 && b.dtype == PJRT_Buffer_Type_F32 &&
                        dst.dtype == PJRT_Buffer_Type_F32) {
                        const float* ap = reinterpret_cast<const float*>(a.bytes.data());
                        const float* bp = reinterpret_cast<const float*>(b.bytes.data());
                        float*       dp = reinterpret_cast<float*>(dst.bytes.data());
                        for (int64_t bi = 0; bi < B; ++bi) {
                            const float* ab = ap + bi * M * K;
                            const float* bb = bp + bi * N * K;
                            float*       db = dp + bi * M * N;
                            if (l_c == 2 && r_c == 2) {
                                for (int64_t m = 0; m < M; ++m) {
                                    for (int64_t n = 0; n < N; ++n) {
                                        float acc = 0.0f;
                                        for (int64_t k = 0; k < K; ++k) acc += ab[m * K + k] * bb[n * K + k];
                                        db[m * N + n] = acc;
                                    }
                                }
                            } else if (l_c == 2 && r_c == 1) {
                                for (int64_t m = 0; m < M; ++m) {
                                    for (int64_t k = 0; k < K; ++k) {
                                        const float av = ab[m * K + k];
                                        for (int64_t n = 0; n < N; ++n) db[m * N + n] += av * bb[k * N + n];
                                    }
                                }
                            } else if (l_c == 1 && r_c == 1) {
                                for (int64_t k = 0; k < K; ++k) {
                                    for (int64_t m = 0; m < M; ++m) {
                                        const float av = ab[k * M + m];
                                        for (int64_t n = 0; n < N; ++n) db[m * N + n] += av * bb[k * N + n];
                                    }
                                }
                            } else {
                                for (int64_t m = 0; m < M; ++m) {
                                    for (int64_t n = 0; n < N; ++n) {
                                        float acc = 0.0f;
                                        for (int64_t k = 0; k < K; ++k) acc += ab[k * M + m] * bb[n * K + k];
                                        db[m * N + n] = acc;
                                    }
                                }
                            }
                        }
                    } else {
                        // Mixed BF16/F32 batched dot_general (simulates TPU MXU BF16xBF16->F32 attention)
                        for (int64_t bi = 0; bi < B; ++bi) {
                            const size_t a_off = static_cast<size_t>(bi * M * K);
                            const size_t b_off = static_cast<size_t>(bi * N * K);
                            const size_t d_off = static_cast<size_t>(bi * M * N);
                            for (int64_t m = 0; m < M; ++m) {
                                for (int64_t n = 0; n < N; ++n) {
                                    float acc = 0.0f;
                                    for (int64_t k = 0; k < K; ++k) {
                                        size_t ai = a_off + static_cast<size_t>((l_c == 2) ? (m * K + k) : (k * M + m));
                                        size_t bi_idx = b_off + static_cast<size_t>((r_c == 2) ? (n * K + k) : (k * N + n));
                                        acc += read_as_f32(a, ai) * read_as_f32(b, bi_idx);
                                    }
                                    write_from_f32(dst, d_off + static_cast<size_t>(m * N + n), acc);
                                }
                            }
                        }
                    }
                } else {
                    if (out_error) {
                        *out_error = "Unsupported dot_general rank/dims: a=" + std::to_string(a.dims.size()) +
                                     " b=" + std::to_string(b.dims.size()) +
                                     " bd=(" + join_i64(inst.dims0) + " x " + join_i64(inst.dims1) + ")" +
                                     " cd=(" + join_i64(inst.dims2) + " x " + join_i64(inst.dims3) + ")";
                    }
                    return false;
                }
                break;
            }
            case RefOpKind::Convolution: {
                const RefTensor& x = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& w = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const int64_t groups = std::max<int64_t>(1, inst.aux_int);
                if (x.dims.size() == 3) {
                    // [N, L_in, C_in] x [K, Cin_g, C_out] -> [N, L_out, C_out]
                    const int64_t N = x.dims[0], Lin = x.dims[1], Cin = x.dims[2];
                    const int64_t K = w.dims[0], w_cin = w.dims[1], Cout = w.dims[2];
                    const int64_t Lout = dst.dims[1];
                    const int64_t st   = inst.dims1.empty() ? 1 : inst.dims1[0];
                    const int64_t pad  = inst.dims2.empty() ? 0 : inst.dims2[0];
                    const int64_t dil  = inst.dims3.empty() ? 1 : inst.dims3[0];
                    const int64_t cin_g  = std::max<int64_t>(1, Cin / groups);
                    const int64_t cout_g = std::max<int64_t>(1, Cout / groups);
                    const int64_t clim   = std::min(w_cin, cin_g);
                    for (int64_t n = 0; n < N; ++n) {
                        for (int64_t t = 0; t < Lout; ++t) {
                            for (int64_t oc = 0; oc < Cout; ++oc) {
                                const int64_t g = std::min(groups - 1, oc / cout_g);
                                float acc = 0.0f;
                                for (int64_t ki = 0; ki < K; ++ki) {
                                    const int64_t tin = t * st - pad + ki * dil;
                                    if (tin < 0 || tin >= Lin) continue;
                                    for (int64_t ci = 0; ci < clim; ++ci) {
                                        float xv = read_as_f32(x, static_cast<size_t>((n * Lin + tin) * Cin + g * cin_g + ci));
                                        float wv = read_as_f32(w, static_cast<size_t>((ki * w_cin + ci) * Cout + oc));
                                        acc += xv * wv;
                                    }
                                }
                                write_from_f32(dst, static_cast<size_t>((n * Lout + t) * Cout + oc), acc);
                            }
                        }
                    }
                } else if (x.dims.size() == 4) {
                    // [N, Hin, Win, Cin] x [KH, KW, Cin_g, Cout] -> [N, Hout, Wout, Cout]
                    const int64_t N = x.dims[0], Hin = x.dims[1], Win = x.dims[2], Cin = x.dims[3];
                    const int64_t KH = w.dims[0], KW = w.dims[1], w_cin = w.dims[2], Cout = w.dims[3];
                    const int64_t Hout = dst.dims[1], Wout = dst.dims[2];
                    const int64_t st_h  = inst.dims1.size() >= 1 ? inst.dims1[0] : 1;
                    const int64_t st_w  = inst.dims1.size() >= 2 ? inst.dims1[1] : st_h;
                    const int64_t pad_h = inst.dims2.size() >= 1 ? inst.dims2[0] : 0;
                    const int64_t pad_w = inst.dims2.size() >= 3 ? inst.dims2[2] : pad_h;
                    const int64_t dil_h = inst.dims3.size() >= 1 ? inst.dims3[0] : 1;
                    const int64_t dil_w = inst.dims3.size() >= 2 ? inst.dims3[1] : dil_h;
                    const int64_t cin_g  = std::max<int64_t>(1, Cin / groups);
                    const int64_t cout_g = std::max<int64_t>(1, Cout / groups);
                    const int64_t clim   = std::min(w_cin, cin_g);
                    for (int64_t n = 0; n < N; ++n) {
                        for (int64_t oh = 0; oh < Hout; ++oh) {
                            for (int64_t ow = 0; ow < Wout; ++ow) {
                                for (int64_t oc = 0; oc < Cout; ++oc) {
                                    const int64_t g = std::min(groups - 1, oc / cout_g);
                                    float acc = 0.0f;
                                    for (int64_t kh = 0; kh < KH; ++kh) {
                                        const int64_t ih = oh * st_h - pad_h + kh * dil_h;
                                        if (ih < 0 || ih >= Hin) continue;
                                        for (int64_t kw = 0; kw < KW; ++kw) {
                                            const int64_t iw = ow * st_w - pad_w + kw * dil_w;
                                            if (iw < 0 || iw >= Win) continue;
                                            for (int64_t ci = 0; ci < clim; ++ci) {
                                                float xv = read_as_f32(x, static_cast<size_t>(((n * Hin + ih) * Win + iw) * Cin + g * cin_g + ci));
                                                float wv = read_as_f32(w, static_cast<size_t>(((kh * KW + kw) * w_cin + ci) * Cout + oc));
                                                acc += xv * wv;
                                            }
                                        }
                                    }
                                    write_from_f32(dst, static_cast<size_t>(((n * Hout + oh) * Wout + ow) * Cout + oc), acc);
                                }
                            }
                        }
                    }
                } else {
                    if (out_error) *out_error = "Unsupported convolution rank";
                    return false;
                }
                break;
            }
            case RefOpKind::Reduce: {
                const RefTensor& s    = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& init = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t out_n = dst.numel();
                const bool is_i32  = (dst.dtype == PJRT_Buffer_Type_S32);
                const int32_t init_i = is_i32 ? read_as_i32(init, 0) : 0;
                const float   init_f = is_i32 ? 0.0f : read_as_f32(init, 0);
                if (is_i32) {
                    for (size_t i = 0; i < out_n; ++i) write_from_i32(dst, i, init_i);
                } else {
                    for (size_t i = 0; i < out_n; ++i) write_from_f32(dst, i, init_f);
                }
                std::vector<bool> reduced(s.dims.size(), false);
                for (int64_t d : inst.dims0) {
                    if (d >= 0 && static_cast<size_t>(d) < reduced.size()) reduced[static_cast<size_t>(d)] = true;
                }
                const auto src_st = compute_strides(s.dims);
                const auto dst_st = compute_strides(dst.dims);
                std::vector<size_t> map_dst_st(s.dims.size(), 0);
                size_t od = 0;
                for (size_t sd = 0; sd < s.dims.size(); ++sd) {
                    if (!reduced[sd]) map_dst_st[sd] = dst_st[od++];
                }
                const size_t sn = s.numel();
                for (size_t si = 0; si < sn; ++si) {
                    size_t rem = si, di = 0;
                    for (size_t sd = 0; sd < s.dims.size(); ++sd) {
                        size_t c = rem / src_st[sd];
                        rem %= src_st[sd];
                        if (!reduced[sd]) di += c * map_dst_st[sd];
                    }
                    if (is_i32) {
                        int32_t cur = read_as_i32(dst, di);
                        int32_t val = read_as_i32(s, si);
                        if (inst.aux_int == 0) cur += val;
                        else if (inst.aux_int == 1) cur = std::max(cur, val);
                        else cur = std::min(cur, val);
                        write_from_i32(dst, di, cur);
                    } else {
                        float cur = read_as_f32(dst, di);
                        float val = read_as_f32(s, si);
                        if (inst.aux_int == 0) cur += val;
                        else if (inst.aux_int == 1) cur = std::max(cur, val);
                        else cur = std::min(cur, val);
                        write_from_f32(dst, di, cur);
                    }
                }
                break;
            }
            case RefOpKind::Negate:
            case RefOpKind::Abs:
            case RefOpKind::Exp:
            case RefOpKind::Log:
            case RefOpKind::Sqrt:
            case RefOpKind::Rsqrt:
            case RefOpKind::Tanh:
            case RefOpKind::Cosine:
            case RefOpKind::Sine:
            case RefOpKind::Logistic: {
                const RefTensor& s = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                for (size_t i = 0; i < n; ++i) {
                    float v = read_as_f32(s, i);
                    float r = v;
                    switch (inst.kind) {
                        case RefOpKind::Negate:   r = -v; break;
                        case RefOpKind::Abs:      r = std::fabs(v); break;
                        case RefOpKind::Exp:      r = std::exp(v); break;
                        case RefOpKind::Log:      r = std::log(v); break;
                        case RefOpKind::Sqrt:     r = std::sqrt(v); break;
                        case RefOpKind::Rsqrt:    r = 1.0f / std::sqrt(v); break;
                        case RefOpKind::Tanh:     r = std::tanh(v); break;
                        case RefOpKind::Cosine:   r = std::cos(v); break;
                        case RefOpKind::Sine:     r = std::sin(v); break;
                        case RefOpKind::Logistic: r = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        default: break;
                    }
                    write_from_f32(dst, i, r);
                }
                break;
            }
            case RefOpKind::Add:
            case RefOpKind::Subtract:
            case RefOpKind::Multiply:
            case RefOpKind::Divide:
            case RefOpKind::Maximum:
            case RefOpKind::Minimum:
            case RefOpKind::Remainder: {
                const RefTensor& a = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& b = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                if (dst.dtype == PJRT_Buffer_Type_S32) {
                    for (size_t i = 0; i < n; ++i) {
                        int32_t av = read_as_i32(a, i), bv = read_as_i32(b, i), rv = 0;
                        switch (inst.kind) {
                            case RefOpKind::Add:       rv = av + bv; break;
                            case RefOpKind::Subtract:  rv = av - bv; break;
                            case RefOpKind::Multiply:  rv = av * bv; break;
                            case RefOpKind::Divide:    rv = (bv != 0) ? (av / bv) : 0; break;
                            case RefOpKind::Maximum:   rv = std::max(av, bv); break;
                            case RefOpKind::Minimum:   rv = std::min(av, bv); break;
                            case RefOpKind::Remainder: rv = (bv != 0) ? (av % bv) : 0; break;
                            default: break;
                        }
                        write_from_i32(dst, i, rv);
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        float av = read_as_f32(a, i), bv = read_as_f32(b, i), rv = 0.0f;
                        switch (inst.kind) {
                            case RefOpKind::Add:       rv = av + bv; break;
                            case RefOpKind::Subtract:  rv = av - bv; break;
                            case RefOpKind::Multiply:  rv = av * bv; break;
                            case RefOpKind::Divide:    rv = av / bv; break;
                            case RefOpKind::Maximum:   rv = std::max(av, bv); break;
                            case RefOpKind::Minimum:   rv = std::min(av, bv); break;
                            case RefOpKind::Remainder: rv = std::fmod(av, bv); break;
                            default: break;
                        }
                        write_from_f32(dst, i, rv);
                    }
                }
                break;
            }
            case RefOpKind::Clamp: {
                const RefTensor& mn = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& x  = regs[static_cast<size_t>(inst.srcs[1])];
                const RefTensor& mx = regs[static_cast<size_t>(inst.srcs[2])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                const bool s_mn = (mn.numel() == 1);
                const bool s_mx = (mx.numel() == 1);
                if (dst.dtype == PJRT_Buffer_Type_S32) {
                    for (size_t i = 0; i < n; ++i) {
                        int32_t lo = read_as_i32(mn, s_mn ? 0 : i);
                        int32_t v  = read_as_i32(x, i);
                        int32_t hi = read_as_i32(mx, s_mx ? 0 : i);
                        write_from_i32(dst, i, std::clamp(v, lo, hi));
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        float lo = read_as_f32(mn, s_mn ? 0 : i);
                        float v  = read_as_f32(x, i);
                        float hi = read_as_f32(mx, s_mx ? 0 : i);
                        write_from_f32(dst, i, std::clamp(v, lo, hi));
                    }
                }
                break;
            }
            case RefOpKind::Compare: {
                const RefTensor& a = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& b = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(PJRT_Buffer_Type_PRED, inst.out_dims);
                const size_t n = dst.numel();
                for (size_t i = 0; i < n; ++i) {
                    bool res = false;
                    if (inst.is_signed || a.dtype == PJRT_Buffer_Type_S32) {
                        int32_t av = read_as_i32(a, i), bv = read_as_i32(b, i);
                        switch (inst.aux_int) {
                            case 0: res = (av == bv); break;
                            case 1: res = (av != bv); break;
                            case 2: res = (av >  bv); break;
                            case 3: res = (av >= bv); break;
                            case 4: res = (av <  bv); break;
                            case 5: res = (av <= bv); break;
                        }
                    } else {
                        float av = read_as_f32(a, i), bv = read_as_f32(b, i);
                        switch (inst.aux_int) {
                            case 0: res = (av == bv); break;
                            case 1: res = (av != bv); break;
                            case 2: res = (av >  bv); break;
                            case 3: res = (av >= bv); break;
                            case 4: res = (av <  bv); break;
                            case 5: res = (av <= bv); break;
                        }
                    }
                    dst.bytes[i] = res ? 1u : 0u;
                }
                break;
            }
            case RefOpKind::Select: {
                const RefTensor& p = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& t = regs[static_cast<size_t>(inst.srcs[1])];
                const RefTensor& f = regs[static_cast<size_t>(inst.srcs[2])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n  = dst.numel();
                const size_t eb = dst.elem_bytes();
                const bool sp   = (p.numel() == 1);
                for (size_t i = 0; i < n; ++i) {
                    bool cond = (p.bytes[sp ? 0 : i] != 0);
                    const RefTensor& src = cond ? t : f;
                    std::memcpy(dst.bytes.data() + i * eb, src.bytes.data() + i * eb, eb);
                }
                break;
            }
            case RefOpKind::And:
            case RefOpKind::Or: {
                const RefTensor& a = regs[static_cast<size_t>(inst.srcs[0])];
                const RefTensor& b = regs[static_cast<size_t>(inst.srcs[1])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                for (size_t i = 0; i < n; ++i) {
                    int32_t av = read_as_i32(a, i), bv = read_as_i32(b, i);
                    int32_t rv = (inst.kind == RefOpKind::And)
                                     ? ((dst.dtype == PJRT_Buffer_Type_PRED) ? ((av != 0 && bv != 0) ? 1 : 0) : (av & bv))
                                     : ((dst.dtype == PJRT_Buffer_Type_PRED) ? ((av != 0 || bv != 0) ? 1 : 0) : (av | bv));
                    write_from_i32(dst, i, rv);
                }
                break;
            }
            case RefOpKind::Not: {
                const RefTensor& a = regs[static_cast<size_t>(inst.srcs[0])];
                dst = make_tensor(inst.out_dtype, inst.out_dims);
                const size_t n = dst.numel();
                for (size_t i = 0; i < n; ++i) {
                    int32_t av = read_as_i32(a, i);
                    write_from_i32(dst, i, (dst.dtype == PJRT_Buffer_Type_PRED) ? (av == 0 ? 1 : 0) : (~av));
                }
                break;
            }
            case RefOpKind::While:
                break;
        }
    }
    return true;
}

} // namespace

bool execute_ref_stablehlo(const RefStableHloProgram&           prog,
                           const std::vector<const RefTensor*>& inputs,
                           std::vector<RefTensor>&              outputs,
                           std::string*                         out_error) {
    if (inputs.size() != prog.arg_dims.size()) {
        if (out_error) *out_error = "Argument count mismatch: got " + std::to_string(inputs.size()) +
                                    ", expected " + std::to_string(prog.arg_dims.size());
        return false;
    }
    std::vector<RefTensor> regs(static_cast<size_t>(prog.num_regs));
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i]) {
            if (out_error) *out_error = "Null input tensor at index " + std::to_string(i);
            return false;
        }
        regs[i] = *inputs[i];
    }

    if (!exec_ref_insts(prog.insts, regs, out_error)) return false;

    outputs.clear();
    outputs.reserve(prog.return_regs.size());
    for (int r : prog.return_regs) {
        outputs.push_back(std::move(regs[static_cast<size_t>(r)]));
    }
    return true;
}

// ============================================================================
// Built-In Reference PJRT C API Plugin (Automatic Local Fallback)
// ============================================================================
namespace builtin_ref {

struct RefError {
    PJRT_Error_Code code = PJRT_Error_Code_INTERNAL;
    std::string     message;
};

struct RefEvent {
    bool ready = true;
};

struct RefDeviceDesc {
    std::string kind = "TPU v5e (llmoo Reference PJRT)";
};

struct RefDevice {
    RefDeviceDesc desc;
};

struct RefClient {
    RefDevice    device;
    PJRT_Device* device_ptrs[1] = {nullptr};
    RefClient() { device_ptrs[0] = reinterpret_cast<PJRT_Device*>(&device); }
};

struct RefBuffer {
    RefTensor tensor;
    bool      deleted = false;
};

struct RefExecutable {
    std::shared_ptr<RefStableHloProgram> prog;
};

struct RefLoadedExecutable {
    RefExecutable exec;
    bool          deleted = false;
};

PJRT_Error* make_err(PJRT_Error_Code c, std::string msg) {
    auto* e = new RefError{c, std::move(msg)};
    return reinterpret_cast<PJRT_Error*>(e);
}

void error_destroy(PJRT_Error_Destroy_Args* args) {
    if (args && args->error) delete reinterpret_cast<RefError*>(args->error);
}

void error_message(PJRT_Error_Message_Args* args) {
    if (!args || !args->error) return;
    const auto* e = reinterpret_cast<const RefError*>(args->error);
    args->message      = e->message.c_str();
    args->message_size = e->message.size();
}

PJRT_Error* error_get_code(PJRT_Error_GetCode_Args* args) {
    if (!args || !args->error) return nullptr;
    args->code = reinterpret_cast<const RefError*>(args->error)->code;
    return nullptr;
}

PJRT_Error* plugin_init(PJRT_Plugin_Initialize_Args*) { return nullptr; }
PJRT_Error* event_destroy(PJRT_Event_Destroy_Args* args) {
    if (args && args->event) delete reinterpret_cast<RefEvent*>(args->event);
    return nullptr;
}
PJRT_Error* event_is_ready(PJRT_Event_IsReady_Args* args) {
    if (args) args->is_ready = true;
    return nullptr;
}
PJRT_Error* event_error(PJRT_Event_Error_Args*) { return nullptr; }
PJRT_Error* event_await(PJRT_Event_Await_Args*) { return nullptr; }

PJRT_Error* client_create(PJRT_Client_Create_Args* args) {
    if (!args) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null args");
    args->client = reinterpret_cast<PJRT_Client*>(new RefClient());
    return nullptr;
}

PJRT_Error* client_destroy(PJRT_Client_Destroy_Args* args) {
    if (args && args->client) delete reinterpret_cast<RefClient*>(args->client);
    return nullptr;
}

PJRT_Error* client_platform_name(PJRT_Client_PlatformName_Args* args) {
    static const char kName[] = "tpu";
    args->platform_name      = kName;
    args->platform_name_size = sizeof(kName) - 1;
    return nullptr;
}

PJRT_Error* client_devices(PJRT_Client_Devices_Args* args) {
    auto* c = reinterpret_cast<RefClient*>(args->client);
    args->devices     = c->device_ptrs;
    args->num_devices = 1;
    return nullptr;
}

PJRT_Error* client_addressable_devices(PJRT_Client_AddressableDevices_Args* args) {
    auto* c = reinterpret_cast<RefClient*>(args->client);
    args->addressable_devices     = c->device_ptrs;
    args->num_addressable_devices = 1;
    return nullptr;
}

PJRT_Error* device_get_desc(PJRT_Device_GetDescription_Args* args) {
    auto* d = reinterpret_cast<RefDevice*>(args->device);
    args->device_description = reinterpret_cast<PJRT_DeviceDescription*>(&d->desc);
    return nullptr;
}

PJRT_Error* device_desc_kind(PJRT_DeviceDescription_Kind_Args* args) {
    auto* dd = reinterpret_cast<RefDeviceDesc*>(args->device_description);
    args->device_kind      = dd->kind.c_str();
    args->device_kind_size = dd->kind.size();
    return nullptr;
}

PJRT_Error* client_buffer_from_host(PJRT_Client_BufferFromHostBuffer_Args* args) {
    if (!args || !args->data) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null host buffer");
    auto* b = new RefBuffer();
    b->tensor.dtype = args->type;
    b->tensor.dims.assign(args->dims, args->dims + args->num_dims);
    const size_t nbytes = b->tensor.numel() * b->tensor.elem_bytes();
    b->tensor.bytes.resize(nbytes);
    if (nbytes > 0) std::memcpy(b->tensor.bytes.data(), args->data, nbytes);
    args->buffer                = reinterpret_cast<PJRT_Buffer*>(b);
    args->done_with_host_buffer = reinterpret_cast<PJRT_Event*>(new RefEvent());
    return nullptr;
}

PJRT_Error* client_compile(PJRT_Client_Compile_Args* args) {
    if (!args || !args->program || !args->program->code) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null PJRT_Program");
    }
    std::string code(args->program->code, args->program->code_size);
    StableHloValidationReport rep;
    auto prog = compile_ref_stablehlo(code, &rep);
    if (!prog) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "StableHLO compile failed: " + rep.error);
    }
    auto* le = new RefLoadedExecutable();
    le->exec.prog = std::move(prog);
    args->executable = reinterpret_cast<PJRT_LoadedExecutable*>(le);
    return nullptr;
}

PJRT_Error* loaded_exec_destroy(PJRT_LoadedExecutable_Destroy_Args* args) {
    if (args && args->executable) delete reinterpret_cast<RefLoadedExecutable*>(args->executable);
    return nullptr;
}

PJRT_Error* loaded_exec_get_exec(PJRT_LoadedExecutable_GetExecutable_Args* args) {
    auto* le = reinterpret_cast<RefLoadedExecutable*>(args->loaded_executable);
    args->executable = reinterpret_cast<PJRT_Executable*>(&le->exec);
    return nullptr;
}

PJRT_Error* exec_num_outputs(PJRT_Executable_NumOutputs_Args* args) {
    auto* e = reinterpret_cast<RefExecutable*>(args->executable);
    args->num_outputs = e->prog->return_regs.size();
    return nullptr;
}

PJRT_Error* loaded_exec_execute(PJRT_LoadedExecutable_Execute_Args* args) {
    auto* le = reinterpret_cast<RefLoadedExecutable*>(args->executable);
    std::vector<const RefTensor*> in_tensors(args->num_args, nullptr);
    for (size_t i = 0; i < args->num_args; ++i) {
        auto* rb = reinterpret_cast<RefBuffer*>(args->argument_lists[0][i]);
        in_tensors[i] = &rb->tensor;
    }
    std::vector<RefTensor> outs;
    std::string err;
    if (!execute_ref_stablehlo(*le->exec.prog, in_tensors, outs, &err)) {
        return make_err(PJRT_Error_Code_INTERNAL, err);
    }
    for (size_t i = 0; i < outs.size(); ++i) {
        auto* ob = new RefBuffer();
        ob->tensor = std::move(outs[i]);
        args->output_lists[0][i] = reinterpret_cast<PJRT_Buffer*>(ob);
    }
    if (args->device_complete_events) {
        args->device_complete_events[0] = reinterpret_cast<PJRT_Event*>(new RefEvent());
    }
    return nullptr;
}

PJRT_Error* buffer_destroy(PJRT_Buffer_Destroy_Args* args) {
    if (args && args->buffer) delete reinterpret_cast<RefBuffer*>(args->buffer);
    return nullptr;
}

PJRT_Error* buffer_element_type(PJRT_Buffer_ElementType_Args* args) {
    args->type = reinterpret_cast<RefBuffer*>(args->buffer)->tensor.dtype;
    return nullptr;
}

PJRT_Error* buffer_dimensions(PJRT_Buffer_Dimensions_Args* args) {
    auto* b = reinterpret_cast<RefBuffer*>(args->buffer);
    args->dims     = b->tensor.dims.data();
    args->num_dims = b->tensor.dims.size();
    return nullptr;
}

PJRT_Error* buffer_on_device_size(PJRT_Buffer_OnDeviceSizeInBytes_Args* args) {
    auto* b = reinterpret_cast<RefBuffer*>(args->buffer);
    args->on_device_size_in_bytes = b->tensor.bytes.size();
    return nullptr;
}

PJRT_Error* buffer_to_host(PJRT_Buffer_ToHostBuffer_Args* args) {
    auto* b = reinterpret_cast<RefBuffer*>(args->src);
    if (!args->dst) {
        args->dst_size = b->tensor.bytes.size();
        return nullptr;
    }
    if (args->dst_size < b->tensor.bytes.size()) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "dst_size too small");
    }
    if (!b->tensor.bytes.empty()) {
        std::memcpy(args->dst, b->tensor.bytes.data(), b->tensor.bytes.size());
    }
    args->event = reinterpret_cast<PJRT_Event*>(new RefEvent());
    return nullptr;
}

PJRT_Api build_api() {
    PJRT_Api api{};
    api.struct_size                         = PJRT_Api_STRUCT_SIZE;
    api.pjrt_api_version.struct_size        = PJRT_Api_Version_STRUCT_SIZE;
    api.pjrt_api_version.major_version      = PJRT_API_MAJOR;
    api.pjrt_api_version.minor_version      = PJRT_API_MINOR;
    api.PJRT_Error_Destroy                  = &error_destroy;
    api.PJRT_Error_Message                  = &error_message;
    api.PJRT_Error_GetCode                  = &error_get_code;
    api.PJRT_Plugin_Initialize              = &plugin_init;
    api.PJRT_Event_Destroy                  = &event_destroy;
    api.PJRT_Event_IsReady                  = &event_is_ready;
    api.PJRT_Event_Error                    = &event_error;
    api.PJRT_Event_Await                    = &event_await;
    api.PJRT_Client_Create                  = &client_create;
    api.PJRT_Client_Destroy                 = &client_destroy;
    api.PJRT_Client_PlatformName            = &client_platform_name;
    api.PJRT_Client_Devices                 = &client_devices;
    api.PJRT_Client_AddressableDevices      = &client_addressable_devices;
    api.PJRT_Client_Compile                 = &client_compile;
    api.PJRT_Client_BufferFromHostBuffer    = &client_buffer_from_host;
    api.PJRT_DeviceDescription_Kind         = &device_desc_kind;
    api.PJRT_Device_GetDescription          = &device_get_desc;
    api.PJRT_Executable_NumOutputs          = &exec_num_outputs;
    api.PJRT_LoadedExecutable_Destroy       = &loaded_exec_destroy;
    api.PJRT_LoadedExecutable_GetExecutable = &loaded_exec_get_exec;
    api.PJRT_LoadedExecutable_Execute       = &loaded_exec_execute;
    api.PJRT_Buffer_Destroy                 = &buffer_destroy;
    api.PJRT_Buffer_ElementType             = &buffer_element_type;
    api.PJRT_Buffer_Dimensions              = &buffer_dimensions;
    api.PJRT_Buffer_OnDeviceSizeInBytes     = &buffer_on_device_size;
    api.PJRT_Buffer_ToHostBuffer            = &buffer_to_host;
    return api;
}

} // namespace builtin_ref

const PJRT_Api* get_builtin_reference_pjrt_api() {
    static const PJRT_Api kApi = builtin_ref::build_api();
    return &kApi;
}

} // namespace tpu

// ============================================================================
// Whole-Graph StableHLO MLIR Builder + Forward & Training Emitters
// ============================================================================
namespace {

struct SsaVal {
    std::string          name;
    std::vector<int64_t> dims;
    PJRT_Buffer_Type     dtype = PJRT_Buffer_Type_F32;

    std::string type_str() const { return tpu::format_tensor_type(dims, dtype); }
    int64_t     rows() const { return dims.size() >= 2 ? dims[0] : 1; }
    int64_t     cols() const { return dims.empty() ? 1 : dims.back(); }
};

struct SlotVal {
    SsaVal      ssa;
    std::string valid_rows_ssa; // non-empty if backed by Append/Ring cache with dynamic valid length
    int64_t     dynamic_cap = 0;
};

struct WeightMeta {
    std::string          canonical_name;
    std::vector<int64_t> logical_dims;
    int                  rows          = 1;
    int                  cols          = 1;
    int                  q_group_size  = 0;
    bool                 q8_transposed = false;
    PJRT_Buffer_Type     pjrt_dtype    = PJRT_Buffer_Type_F32;
};

struct CacheMeta {
    ResolvedCacheSpec spec;
    PJRT_Buffer_Type  pjrt_dtype = PJRT_Buffer_Type_F32;
};

// Low-level StableHLO MLIR instruction builder
class MlirBuilder {
public:
    std::vector<std::pair<std::string, SsaVal>> args;
    std::vector<int>                            arg_alias_output; // -1 = none, >=0 => {tf.aliasing_output = N : i32}
    std::ostringstream                          body;
    std::string                                 indent = "    ";

    SsaVal add_arg(const std::vector<int64_t>& dims, PJRT_Buffer_Type dt, int alias_out = -1) {
        std::string nm = "%arg" + std::to_string(args.size());
        SsaVal v{nm, dims, dt};
        args.push_back({nm, v});
        arg_alias_output.push_back(alias_out);
        return v;
    }

    void set_arg_alias_by_name(const std::string& arg_name, int alias_out) {
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i].first == arg_name) {
                arg_alias_output[i] = alias_out;
                return;
            }
        }
    }

    std::string next_ssa() {
        return "%v" + std::to_string(next_id_++);
    }

    SsaVal const_f32(float val, const std::vector<int64_t>& dims = {}) {
        SsaVal r{next_ssa(), dims, PJRT_Buffer_Type_F32};
        body << indent << r.name << " = stablehlo.constant dense<" << tpu::fmt_f32_mlir(val)
             << "> : " << r.type_str() << "\n";
        return r;
    }

    SsaVal const_f32_vec(const std::vector<float>& vals) {
        SsaVal r{next_ssa(), {static_cast<int64_t>(vals.size())}, PJRT_Buffer_Type_F32};
        body << indent << r.name << " = stablehlo.constant dense<[";
        for (size_t i = 0; i < vals.size(); ++i) {
            if (i > 0) body << ", ";
            body << tpu::fmt_f32_mlir(vals[i]);
        }
        body << "]> : " << r.type_str() << "\n";
        return r;
    }

    SsaVal const_i32(int32_t val, const std::vector<int64_t>& dims = {}) {
        SsaVal r{next_ssa(), dims, PJRT_Buffer_Type_S32};
        body << indent << r.name << " = stablehlo.constant dense<" << val
             << "> : " << r.type_str() << "\n";
        return r;
    }

    SsaVal const_i1(bool val, const std::vector<int64_t>& dims = {}) {
        SsaVal r{next_ssa(), dims, PJRT_Buffer_Type_PRED};
        body << indent << r.name << " = stablehlo.constant dense<" << (val ? "true" : "false")
             << "> : " << r.type_str() << "\n";
        return r;
    }

    SsaVal iota(const std::vector<int64_t>& dims, int64_t dim, PJRT_Buffer_Type dt = PJRT_Buffer_Type_S32) {
        SsaVal r{next_ssa(), dims, dt};
        body << "    " << r.name << " = stablehlo.iota dim = " << dim << " : " << r.type_str() << "\n";
        return r;
    }

    SsaVal convert(const SsaVal& x, PJRT_Buffer_Type target_dt) {
        if (x.dtype == target_dt) return x;
        SsaVal r{next_ssa(), x.dims, target_dt};
        body << "    " << r.name << " = stablehlo.convert " << x.name << " : (" << x.type_str()
             << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal reshape(const SsaVal& x, const std::vector<int64_t>& new_dims) {
        if (x.dims == new_dims) return x;
        SsaVal r{next_ssa(), new_dims, x.dtype};
        body << "    " << r.name << " = stablehlo.reshape " << x.name << " : (" << x.type_str()
             << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal transpose(const SsaVal& x, const std::vector<int64_t>& perm) {
        std::vector<int64_t> nd(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) nd[i] = x.dims[static_cast<size_t>(perm[i])];
        SsaVal r{next_ssa(), nd, x.dtype};
        body << "    " << r.name << " = stablehlo.transpose " << x.name << ", dims = ["
             << tpu::join_i64(perm) << "] : (" << x.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal broadcast_in_dim(const SsaVal& x, const std::vector<int64_t>& out_dims, const std::vector<int64_t>& bdims) {
        if (x.dims == out_dims) return x;
        SsaVal r{next_ssa(), out_dims, x.dtype};
        body << "    " << r.name << " = stablehlo.broadcast_in_dim " << x.name << ", dims = ["
             << tpu::join_i64(bdims) << "] : (" << x.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal slice(const SsaVal& x,
                 const std::vector<int64_t>& starts,
                 const std::vector<int64_t>& limits,
                 const std::vector<int64_t>& strides = {}) {
        std::vector<int64_t> od(starts.size());
        for (size_t i = 0; i < starts.size(); ++i) {
            int64_t st = (i < strides.size()) ? strides[i] : 1;
            od[i] = (limits[i] - starts[i] + st - 1) / st;
        }
        SsaVal r{next_ssa(), od, x.dtype};
        body << "    " << r.name << " = stablehlo.slice " << x.name << " [";
        for (size_t i = 0; i < starts.size(); ++i) {
            if (i > 0) body << ", ";
            body << starts[i] << ":" << limits[i];
            if (i < strides.size() && strides[i] != 1) body << ":" << strides[i];
        }
        body << "] : (" << x.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal dynamic_slice(const SsaVal& x,
                         const std::vector<SsaVal>& indices,
                         const std::vector<int64_t>& sizes) {
        SsaVal r{next_ssa(), sizes, x.dtype};
        body << "    " << r.name << " = \"stablehlo.dynamic_slice\"(" << x.name;
        for (const auto& idx : indices) body << ", " << idx.name;
        body << ") { slice_sizes = array<i64: " << tpu::join_i64(sizes) << "> } : (" << x.type_str();
        for (const auto& idx : indices) body << ", " << idx.type_str();
        body << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal dynamic_update_slice(const SsaVal& dst,
                                const SsaVal& upd,
                                const std::vector<SsaVal>& indices) {
        SsaVal r{next_ssa(), dst.dims, dst.dtype};
        body << "    " << r.name << " = stablehlo.dynamic_update_slice " << dst.name << ", " << upd.name;
        for (const auto& idx : indices) body << ", " << idx.name;
        body << " : (" << dst.type_str() << ", " << upd.type_str();
        for (const auto& idx : indices) body << ", " << idx.type_str();
        body << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal concatenate(const std::vector<SsaVal>& xs, int64_t dim) {
        if (xs.size() == 1) return xs[0];
        std::vector<int64_t> od = xs[0].dims;
        for (size_t i = 1; i < xs.size(); ++i) od[static_cast<size_t>(dim)] += xs[i].dims[static_cast<size_t>(dim)];
        SsaVal r{next_ssa(), od, xs[0].dtype};
        body << "    " << r.name << " = stablehlo.concatenate ";
        for (size_t i = 0; i < xs.size(); ++i) {
            if (i > 0) body << ", ";
            body << xs[i].name;
        }
        body << ", dim = " << dim << " : (";
        for (size_t i = 0; i < xs.size(); ++i) {
            if (i > 0) body << ", ";
            body << xs[i].type_str();
        }
        body << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal pad(const SsaVal& x,
               const SsaVal& pad_val,
               const std::vector<int64_t>& low,
               const std::vector<int64_t>& high,
               const std::vector<int64_t>& interior) {
        std::vector<int64_t> od(x.dims.size());
        for (size_t i = 0; i < x.dims.size(); ++i) {
            od[i] = low[i] + x.dims[i] + std::max<int64_t>(0, x.dims[i] - 1) * interior[i] + high[i];
        }
        SsaVal r{next_ssa(), od, x.dtype};
        body << "    " << r.name << " = stablehlo.pad " << x.name << ", " << pad_val.name
             << ", low = [" << tpu::join_i64(low) << "], high = [" << tpu::join_i64(high)
             << "], interior = [" << tpu::join_i64(interior) << "] : (" << x.type_str()
             << ", " << pad_val.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal gather_rows(const SsaVal& table2d, const SsaVal& indices1d) {
        const int64_t L = indices1d.dims[0];
        const int64_t D = table2d.dims[1];
        SsaVal idx2d = reshape(indices1d, {L, 1});
        SsaVal r{next_ssa(), {L, D}, table2d.dtype};
        body << "    " << r.name << " = \"stablehlo.gather\"(" << table2d.name << ", " << idx2d.name
             << ") { dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], "
                "start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, " << D
             << ">, indices_are_sorted = false } : (" << table2d.type_str() << ", " << idx2d.type_str()
             << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal gather_cols(const SsaVal& table2d, const SsaVal& indices1d) {
        const int64_t D = table2d.dims[0];
        const int64_t L = indices1d.dims[0];
        SsaVal idx2d = reshape(indices1d, {L, 1});
        SsaVal r{next_ssa(), {D, L}, table2d.dtype};
        body << "    " << r.name << " = \"stablehlo.gather\"(" << table2d.name << ", " << idx2d.name
             << ") { dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1], "
                "start_index_map = [1], index_vector_dim = 1>, slice_sizes = array<i64: " << D
             << ", 1>, indices_are_sorted = false } : (" << table2d.type_str() << ", " << idx2d.type_str()
             << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal dot_general(const SsaVal& lhs,
                       const SsaVal& rhs,
                       const std::vector<int64_t>& lhs_batch,
                       const std::vector<int64_t>& rhs_batch,
                       const std::vector<int64_t>& lhs_contract,
                       const std::vector<int64_t>& rhs_contract,
                       const std::vector<int64_t>& out_dims,
                       PJRT_Buffer_Type out_dt = PJRT_Buffer_Type_F32) {
        SsaVal r{next_ssa(), out_dims, out_dt};
        body << "    " << r.name << " = stablehlo.dot_general " << lhs.name << ", " << rhs.name;
        if (!lhs_batch.empty()) {
            body << ", batching_dims = [" << tpu::join_i64(lhs_batch) << "] x [" << tpu::join_i64(rhs_batch) << "]";
        }
        body << ", contracting_dims = [" << tpu::join_i64(lhs_contract) << "] x [" << tpu::join_i64(rhs_contract)
             << "] : (" << lhs.type_str() << ", " << rhs.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal conv1d(const SsaVal& lhs, const SsaVal& rhs,
                  int64_t stride, int64_t pad_val, int64_t dil, int64_t groups,
                  const std::vector<int64_t>& out_dims) {
        SsaVal r{next_ssa(), out_dims, PJRT_Buffer_Type_F32};
        body << "    " << r.name << " = stablehlo.convolution(" << lhs.name << ", " << rhs.name
             << ") dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [" << stride
             << "], pad = [[" << pad_val << ", " << pad_val << "]], lhs_dilate = [1], rhs_dilate = [" << dil
             << "]} {batch_group_count = 1 : i64, feature_group_count = " << groups << " : i64} : ("
             << lhs.type_str() << ", " << rhs.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal conv2d(const SsaVal& lhs, const SsaVal& rhs,
                  int64_t stride, int64_t pad_val, int64_t dil, int64_t groups,
                  const std::vector<int64_t>& out_dims) {
        SsaVal r{next_ssa(), out_dims, PJRT_Buffer_Type_F32};
        body << "    " << r.name << " = stablehlo.convolution(" << lhs.name << ", " << rhs.name
             << ") dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [" << stride << ", " << stride
             << "], pad = [[" << pad_val << ", " << pad_val << "], [" << pad_val << ", " << pad_val
             << "]], lhs_dilate = [1, 1], rhs_dilate = [" << dil << ", " << dil
             << "]} {batch_group_count = 1 : i64, feature_group_count = " << groups << " : i64} : ("
             << lhs.type_str() << ", " << rhs.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal reduce(const SsaVal& x, const SsaVal& init, const char* combiner, const std::vector<int64_t>& dims) {
        std::vector<bool> drop(x.dims.size(), false);
        for (int64_t d : dims) drop[static_cast<size_t>(d)] = true;
        std::vector<int64_t> od;
        for (size_t i = 0; i < x.dims.size(); ++i) {
            if (!drop[i]) od.push_back(x.dims[i]);
        }
        SsaVal r{next_ssa(), od, x.dtype};
        body << "    " << r.name << " = stablehlo.reduce(" << x.name << " init: " << init.name
             << ") applies " << combiner << " across dimensions = [" << tpu::join_i64(dims)
             << "] : (" << x.type_str() << ", " << init.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal unary(const char* op, const SsaVal& x) {
        SsaVal r{next_ssa(), x.dims, x.dtype};
        body << "    " << r.name << " = " << op << " " << x.name << " : " << r.type_str() << "\n";
        return r;
    }

    SsaVal binary(const char* op, const SsaVal& a, const SsaVal& b) {
        SsaVal r{next_ssa(), a.dims, a.dtype};
        body << "    " << r.name << " = " << op << " " << a.name << ", " << b.name << " : " << r.type_str() << "\n";
        return r;
    }

    SsaVal clamp(const SsaVal& lo, const SsaVal& x, const SsaVal& hi) {
        SsaVal r{next_ssa(), x.dims, x.dtype};
        body << "    " << r.name << " = stablehlo.clamp " << lo.name << ", " << x.name << ", " << hi.name
             << " : " << r.type_str() << "\n";
        return r;
    }

    SsaVal compare(const char* dir, const SsaVal& a, const SsaVal& b, const char* cmp_type) {
        SsaVal r{next_ssa(), a.dims, PJRT_Buffer_Type_PRED};
        body << "    " << r.name << " = stablehlo.compare " << dir << ", " << a.name << ", " << b.name
             << ", " << cmp_type << " : (" << a.type_str() << ", " << b.type_str() << ") -> " << r.type_str() << "\n";
        return r;
    }

    SsaVal select(const SsaVal& pred, const SsaVal& t, const SsaVal& f) {
        SsaVal r{next_ssa(), t.dims, t.dtype};
        body << "    " << r.name << " = stablehlo.select " << pred.name << ", " << t.name << ", " << f.name
             << " : " << pred.type_str() << ", " << r.type_str() << "\n";
        return r;
    }

    SsaVal broadcast_2d_pair(const SsaVal& x, int64_t target_r, int64_t target_c) {
        if (x.dims.size() == 2 && x.dims[0] == target_r && x.dims[1] == target_c) return x;
        if (x.dims.empty()) return broadcast_in_dim(x, {target_r, target_c}, {});
        if (x.dims.size() == 1) {
            if (x.dims[0] == 1) {
                return broadcast_in_dim(reshape(x, {}), {target_r, target_c}, {});
            }
            if (x.dims[0] == target_c) {
                return broadcast_in_dim(x, {target_r, target_c}, {1});
            }
            // Modulo tile if 1D weight shorter than target_c
            std::vector<SsaVal> reps;
            int64_t acc = 0;
            while (acc < target_c) {
                int64_t take = std::min(x.dims[0], target_c - acc);
                reps.push_back(take == x.dims[0] ? x : slice(x, {0}, {take}));
                acc += take;
            }
            SsaVal tiled = concatenate(reps, 0);
            return broadcast_in_dim(tiled, {target_r, target_c}, {1});
        }
        // Rank 2 with singleton row or col
        SsaVal cur = x;
        if (cur.dims[0] == 1 && cur.dims[1] == 1) {
            return broadcast_in_dim(reshape(cur, {}), {target_r, target_c}, {});
        }
        if (cur.dims[0] == 1 && cur.dims[1] == target_c) {
            return broadcast_in_dim(reshape(cur, {target_c}), {target_r, target_c}, {1});
        }
        if (cur.dims[1] == 1 && cur.dims[0] == target_r) {
            return broadcast_in_dim(reshape(cur, {target_r}), {target_r, target_c}, {0});
        }
        return cur;
    }

    SsaVal argmax_1d_i32(const SsaVal& vec1d) {
        const int64_t V = vec1d.dims[0];
        SsaVal neg_inf = const_f32(-1e30f);
        SsaVal mx      = reduce(vec1d, neg_inf, "stablehlo.maximum", {0});
        SsaVal mx_b    = broadcast_in_dim(mx, {V}, {});
        SsaVal is_mx   = compare("EQ", vec1d, mx_b, "FLOAT");
        SsaVal ids     = iota({V}, 0, PJRT_Buffer_Type_S32);
        SsaVal big     = const_i32(std::numeric_limits<int32_t>::max(), {V});
        SsaVal cand    = select(is_mx, ids, big);
        SsaVal init_i  = const_i32(std::numeric_limits<int32_t>::max());
        return reduce(cand, init_i, "stablehlo.minimum", {0});
    }

    std::string finish(const std::string& mod_name, const std::vector<SsaVal>& returns) {
        std::ostringstream out;
        out << "module @" << mod_name << " {\n";
        out << "  func.func @main(";
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) out << ", ";
            out << args[i].first << ": " << args[i].second.type_str();
            if (i < arg_alias_output.size() && arg_alias_output[i] >= 0) {
                out << " {tf.aliasing_output = " << arg_alias_output[i] << " : i32}";
            }
        }
        out << ") -> ";
        if (returns.size() == 1) {
            out << returns[0].type_str();
        } else {
            out << "(";
            for (size_t i = 0; i < returns.size(); ++i) {
                if (i > 0) out << ", ";
                out << returns[i].type_str();
            }
            out << ")";
        }
        out << " {\n";
        out << body.str();
        out << "    func.return ";
        for (size_t i = 0; i < returns.size(); ++i) {
            if (i > 0) out << ", ";
            out << returns[i].name;
        }
        out << " : ";
        for (size_t i = 0; i < returns.size(); ++i) {
            if (i > 0) out << ", ";
            out << returns[i].type_str();
        }
        out << "\n  }\n}\n";
        return out.str();
    }

private:
    size_t next_id_ = 0;
};

// ============================================================================
// Whole-Graph StableHLO Forward Emitter (supports all 64 OpTypes + FusedSteps)
// ============================================================================
class StableHloForwardEmitter {
public:
    struct EmitCtx {
        size_t op_idx = 0;
    };

    MlirBuilder                                  mb;
    const CompiledIR&                            compiled;
    const ModelConfig&                           cfg;
    const std::unordered_map<std::string, WeightMeta>& weight_meta;
    const std::unordered_map<std::string, CacheMeta>&  cache_meta;
    int                                          seq_len                = 1;
    bool                                         is_token_mode          = true;
    bool                                         greedy_argmax          = false;
    bool                                         return_all_rows        = false;
    bool                                         record_train           = false;
    bool                                         prefer_bf16_attn       = false;
    bool                                         concat_parallel_weights = false;
    bool                                         use_dynamic_last_idx   = false;

    SsaVal                                       arg_input;
    SsaVal                                       arg_npast;
    SsaVal                                       arg_last_idx;
    SsaVal                                       eff_npast;
    std::vector<std::string>                     weight_arg_names;
    std::vector<std::pair<std::string, bool>>    weight_arg_refs; // (canonical_name, is_scale)
    std::unordered_map<std::string, SsaVal>      weight_ssa;
    std::unordered_map<std::string, SsaVal>      weight_scale_ssa;
    std::vector<std::pair<std::string, int>>     cache_slot_order;
    std::unordered_map<std::string, SsaVal>      cache_ssa;     // key: name + "#" + layer (mutated during ops)
    std::unordered_map<std::string, std::string> cache_arg_name; // original %arg name for tf.aliasing_output
    std::unordered_map<std::string, SlotVal>     slots;

    // Training records (when record_train == true)
    std::vector<SsaVal>                          saved_in0;
    std::vector<SsaVal>                          saved_in1;
    std::vector<SsaVal>                          saved_in2;
    std::vector<SsaVal>                          saved_out;
    std::vector<SsaVal>                          saved_attn_probs;

    StableHloForwardEmitter(const CompiledIR& c,
                            const ModelConfig& mcfg,
                            const std::unordered_map<std::string, WeightMeta>& wm,
                            const std::unordered_map<std::string, CacheMeta>&  cm,
                            int L, bool tok_mode, bool greedy, bool all_rows, bool rec_train = false,
                            bool bf16_attn = false, bool concat_par_w = false, bool dyn_last_idx = false)
        : compiled(c), cfg(mcfg), weight_meta(wm), cache_meta(cm),
          seq_len(L), is_token_mode(tok_mode), greedy_argmax(greedy),
          return_all_rows(all_rows), record_train(rec_train),
          prefer_bf16_attn(bf16_attn), concat_parallel_weights(concat_par_w),
          use_dynamic_last_idx(dyn_last_idx) {}

    const WeightMeta* find_wmeta(const std::string& wname) const {
        auto it = weight_meta.find(wname);
        if (it != weight_meta.end()) return &it->second;
        if (wname == "output.weight") {
            auto e = weight_meta.find("token_embd.weight");
            if (e != weight_meta.end()) return &e->second;
        }
        if (wname == "lm_head.weight") {
            if (auto e = weight_meta.find("model.embed_tokens.weight"); e != weight_meta.end()) return &e->second;
            if (auto e = weight_meta.find("token_embd.weight"); e != weight_meta.end()) return &e->second;
        }
        return nullptr;
    }

    SsaVal get_weight_ssa(const std::string& wname) {
        const WeightMeta* wm = find_wmeta(wname);
        if (!wm) return SsaVal{};
        auto it = weight_ssa.find(wm->canonical_name);
        if (it != weight_ssa.end()) return it->second;
        const bool is_q8_t = (wm->pjrt_dtype == PJRT_Buffer_Type_S8 && wm->q8_transposed);
        std::vector<int64_t> buf_dims = (wm->logical_dims.size() == 1)
                                            ? std::vector<int64_t>{wm->cols}
                                            : (is_q8_t ? std::vector<int64_t>{wm->cols, wm->rows}
                                                       : std::vector<int64_t>{wm->rows, wm->cols});
        SsaVal v = mb.add_arg(buf_dims, wm->pjrt_dtype);
        weight_ssa[wm->canonical_name] = v;
        weight_arg_names.push_back(wm->canonical_name);
        weight_arg_refs.push_back({wm->canonical_name, false});
        if (wm->pjrt_dtype == PJRT_Buffer_Type_S8 && wm->q_group_size > 0 && (wm->cols % wm->q_group_size) == 0) {
            std::vector<int64_t> sc_dims = is_q8_t
                                               ? std::vector<int64_t>{wm->cols / wm->q_group_size, wm->rows}
                                               : std::vector<int64_t>{wm->rows, wm->cols / wm->q_group_size};
            SsaVal sv = mb.add_arg(sc_dims, PJRT_Buffer_Type_BF16);
            weight_scale_ssa[wm->canonical_name] = sv;
            weight_arg_refs.push_back({wm->canonical_name, true});
        }
        return v;
    }

    SsaVal dequant_q8_to_bf16(const SsaVal& wq, const SsaVal& ws, int64_t gsz, bool transposed = false) {
        if (transposed) {
            // TPU 8x128 tile-optimal layout: wq [K, O] -> [G, gsz, O], ws [G, O] -> [G, gsz, O]
            // Minor dim O (multiple of 128) and second-to-minor dim 32 (multiple of 8) => ZERO tile padding!
            const int64_t K = wq.dims[0];
            const int64_t O = wq.dims[1];
            const int64_t G = K / gsz;
            SsaVal wq3 = mb.reshape(wq, {G, gsz, O});
            SsaVal wbf = mb.convert(wq3, PJRT_Buffer_Type_BF16);
            SsaVal ws3 = mb.broadcast_in_dim(ws, {G, gsz, O}, {0, 2});
            SsaVal wd3 = mb.binary("stablehlo.multiply", wbf, ws3);
            return mb.reshape(wd3, {K, O});
        }
        const int64_t O = wq.dims[0];
        const int64_t K = wq.dims[1];
        const int64_t G = K / gsz;
        SsaVal wq3 = mb.reshape(wq, {O, G, gsz});
        SsaVal wbf = mb.convert(wq3, PJRT_Buffer_Type_BF16);
        SsaVal ws3 = mb.broadcast_in_dim(ws, {O, G, gsz}, {0, 1});
        SsaVal wd3 = mb.binary("stablehlo.multiply", wbf, ws3);
        return mb.reshape(wd3, {O, K});
    }

    SsaVal get_weight_for_matmul(const std::string& wname, bool* out_transposed = nullptr) {
        if (out_transposed) *out_transposed = false;
        const WeightMeta* wm = find_wmeta(wname);
        SsaVal w = get_weight_ssa(wname);
        if (w.name.empty() || !wm) return w;
        if (w.dtype == PJRT_Buffer_Type_S8 && wm->q_group_size > 0) {
            if (out_transposed) *out_transposed = wm->q8_transposed;
            return dequant_q8_to_bf16(w, weight_scale_ssa.at(wm->canonical_name), wm->q_group_size, wm->q8_transposed);
        }
        return w;
    }

    SsaVal get_weight_f32(const std::string& wname) {
        bool w_t = false;
        SsaVal w = get_weight_for_matmul(wname, &w_t);
        if (w.name.empty()) return w;
        if (w_t && w.dims.size() == 2) w = mb.transpose(w, {1, 0});
        return mb.convert(w, PJRT_Buffer_Type_F32);
    }

    static std::string cache_key(const std::string& name, int layer) {
        return name + "#" + std::to_string(layer);
    }

    SsaVal get_cache_ssa(const std::string& cname, int layer) {
        std::string k = cache_key(cname, layer);
        auto it = cache_ssa.find(k);
        if (it != cache_ssa.end()) return it->second;
        const auto& cm = cache_meta.at(cname);
        SsaVal v = mb.add_arg({cm.spec.length, cm.spec.feature_dim}, cm.pjrt_dtype);
        cache_ssa[k]      = v;
        cache_arg_name[k] = v.name;
        cache_slot_order.push_back({cname, layer});
        return v;
    }

    void predeclare_weights_and_caches() {
        // Pass 1: Pre-register ALL weights in deterministic IR encounter order
        for (const auto& op : compiled.ir.ops) {
            if (op.op == OpType::CACHE_APPEND || op.op == OpType::CACHE_RING || op.op == OpType::CACHE_SET) {
                continue;
            }
            if (!op.weight.empty() && find_wmeta(op.weight)) get_weight_ssa(op.weight);
            if (!op.bias.empty() && find_wmeta(op.bias))     get_weight_ssa(op.bias);
#ifdef LLMOO_HAS_OPTIMIZE_OPS
            if (op.op == OpType::MOE_DISPATCH) {
                if (op.cache_refs.size() >= 2) {
                    if (find_wmeta(op.cache_refs[0])) get_weight_ssa(op.cache_refs[0]);
                    if (find_wmeta(op.cache_refs[1])) get_weight_ssa(op.cache_refs[1]);
                } else if (!op.weight.empty()) {
                    int E = op.attr.n_experts > 0 ? op.attr.n_experts : cfg.get_int("num_experts", 4);
                    for (int e = 0; e < E; ++e) {
                        std::string ep = op.weight + ".experts." + std::to_string(e) + ".";
                        for (const char* sfx : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
                            if (find_wmeta(ep + sfx)) get_weight_ssa(ep + sfx);
                        }
                    }
                }
            }
#endif
        }
        // Pass 2: Pre-register ALL persistent caches AFTER all weights (matching execute() arg order!)
        if (!record_train) {
            for (const auto& op : compiled.ir.ops) {
                if ((op.op == OpType::CACHE_APPEND || op.op == OpType::CACHE_RING || op.op == OpType::CACHE_SET) &&
                    cache_meta.count(op.weight)) {
                    const auto& spec = cache_meta.at(op.weight).spec;
                    int l = spec.per_layer ? std::max(0, op.layer_idx) : 0;
                    get_cache_ssa(op.weight, l);
                }
            }
        }
    }

    void predeclare_inputs(int in_dim) {
        if (is_token_mode) {
            arg_input = mb.add_arg({seq_len}, PJRT_Buffer_Type_S32);
        } else {
            arg_input = mb.add_arg({seq_len, in_dim}, PJRT_Buffer_Type_F32);
            slots["inputs"] = SlotVal{arg_input, "", 0};
        }
        if (use_dynamic_last_idx) {
            // Packed [n_past, last_idx] into a single 8-byte tensor<2xi32> H2D upload!
            SsaVal meta = mb.add_arg({2}, PJRT_Buffer_Type_S32);
            arg_npast    = mb.reshape(mb.slice(meta, {0}, {1}), {});
            arg_last_idx = mb.reshape(mb.slice(meta, {1}, {2}), {});
        } else {
            arg_npast = mb.add_arg({}, PJRT_Buffer_Type_S32);
        }
        eff_npast = arg_npast;
        predeclare_weights_and_caches();
    }

    SsaVal emit_linear_core(const SsaVal& x, const std::string& wname, const std::string& bname) {
        bool w_t = false;
        SsaVal w = get_weight_for_matmul(wname, &w_t);
        const int64_t out_d = w_t ? w.dims[1] : w.dims[0];
        const int64_t r_cd  = w_t ? 0 : 1;
        SsaVal y;
        if (w.dtype == PJRT_Buffer_Type_BF16) {
            // Native TPU MXU BF16xBF16 -> F32 accumulation (with zero-padding transposed Q8_0 S8->BF16 dequant!)
            SsaVal x_bf16 = mb.convert(x, PJRT_Buffer_Type_BF16);
            y = mb.dot_general(x_bf16, w, {}, {}, {1}, {r_cd}, {x.dims[0], out_d}, PJRT_Buffer_Type_F32);
        } else {
            SsaVal wf = mb.convert(w, PJRT_Buffer_Type_F32);
            y = mb.dot_general(x, wf, {}, {}, {1}, {r_cd}, {x.dims[0], out_d}, PJRT_Buffer_Type_F32);
        }
        if (!bname.empty() && find_wmeta(bname)) {
            SsaVal b = get_weight_f32(bname);
            SsaVal bb = mb.broadcast_2d_pair(b, y.dims[0], y.dims[1]);
            y = mb.binary("stablehlo.add", y, bb);
        }
        return y;
    }

    SsaVal emit_gelu_val(const SsaVal& x) {
        // 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
        SsaVal x2  = mb.binary("stablehlo.multiply", x, x);
        SsaVal x3  = mb.binary("stablehlo.multiply", x2, x);
        SsaVal c1  = mb.const_f32(0.044715f, x.dims);
        SsaVal t1  = mb.binary("stablehlo.add", x, mb.binary("stablehlo.multiply", c1, x3));
        SsaVal c2  = mb.const_f32(0.7978845608f, x.dims);
        SsaVal t2  = mb.unary("stablehlo.tanh", mb.binary("stablehlo.multiply", c2, t1));
        SsaVal one = mb.const_f32(1.0f, x.dims);
        SsaVal hlf = mb.const_f32(0.5f, x.dims);
        return mb.binary("stablehlo.multiply",
                         mb.binary("stablehlo.multiply", hlf, x),
                         mb.binary("stablehlo.add", one, t2));
    }

    SsaVal emit_silu_val(const SsaVal& x) {
        return mb.binary("stablehlo.multiply", x, mb.unary("stablehlo.logistic", x));
    }

    SsaVal emit_elem_op(const OpNode& node, const SsaVal& x) {
        auto get_w_bcast = [&]() -> SsaVal {
            SsaVal w = get_weight_f32(node.weight);
            return mb.broadcast_2d_pair(w, x.dims[0], x.dims[1]);
        };
        switch (node.op) {
            case OpType::RELU:       return mb.binary("stablehlo.maximum", x, mb.const_f32(0.0f, x.dims));
            case OpType::GELU:       return emit_gelu_val(x);
            case OpType::SILU:       return emit_silu_val(x);
            case OpType::SIGMOID:    return mb.unary("stablehlo.logistic", x);
            case OpType::TANH: {
                SsaVal c = mb.clamp(mb.const_f32(-15.0f, x.dims), x, mb.const_f32(15.0f, x.dims));
                return mb.unary("stablehlo.tanh", c);
            }
            case OpType::EXP:        return mb.unary("stablehlo.exponential", x);
            case OpType::LOG:        return mb.unary("stablehlo.log", mb.binary("stablehlo.maximum", x, mb.const_f32(1e-20f, x.dims)));
            case OpType::SQRT:       return mb.unary("stablehlo.sqrt", mb.binary("stablehlo.maximum", x, mb.const_f32(0.0f, x.dims)));
            case OpType::RSQRT:      return mb.unary("stablehlo.rsqrt", mb.binary("stablehlo.maximum", x, mb.const_f32(1e-20f, x.dims)));
            case OpType::SQR:        return mb.binary("stablehlo.multiply", x, x);
            case OpType::ABS:        return mb.unary("stablehlo.abs", x);
            case OpType::NEG:        return mb.unary("stablehlo.negate", x);
            case OpType::COS:        return mb.unary("stablehlo.cosine", x);
            case OpType::SIN:        return mb.unary("stablehlo.sine", x);
            case OpType::CLAMP:      return mb.clamp(mb.const_f32(node.attr.clamp_min, x.dims), x, mb.const_f32(node.attr.clamp_max, x.dims));
            case OpType::SOFTPLUS: {
                SsaVal c20   = mb.const_f32(20.0f, x.dims);
                SsaVal gt20  = mb.compare("GT", x, c20, "FLOAT");
                SsaVal safe  = mb.binary("stablehlo.minimum", x, c20);
                SsaVal sp    = mb.unary("stablehlo.log", mb.binary("stablehlo.add", mb.const_f32(1.0f, x.dims), mb.unary("stablehlo.exponential", safe)));
                return mb.select(gt20, x, sp);
            }
            case OpType::ADD_SCALAR: return mb.binary("stablehlo.add", x, mb.const_f32(node.attr.scalar, x.dims));
            case OpType::SCALE: {
                if (!node.weight.empty() && find_wmeta(node.weight)) {
                    return mb.binary("stablehlo.multiply", x, get_w_bcast());
                }
                return mb.binary("stablehlo.multiply", x, mb.const_f32(node.attr.scale, x.dims));
            }
            case OpType::LOGIT_SOFTCAP: {
                float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
                SsaVal cv = mb.const_f32(cap, x.dims);
                return mb.binary("stablehlo.multiply", cv, mb.unary("stablehlo.tanh", mb.binary("stablehlo.divide", x, cv)));
            }
            case OpType::EW_ADD: return mb.binary("stablehlo.add", x, get_w_bcast());
            case OpType::EW_SUB: return mb.binary("stablehlo.subtract", x, get_w_bcast());
            case OpType::EW_MUL: return mb.binary("stablehlo.multiply", x, get_w_bcast());
            case OpType::EW_DIV: return mb.binary("stablehlo.divide", x, get_w_bcast());
            default: return x;
        }
    }

    // ---- All 64 OpType handlers (compatible with llmoo::dispatch_op) ----
    void op_EMBEDDING(const OpNode& node, EmitCtx&) {
        const WeightMeta* wm = find_wmeta(node.weight);
        SsaVal w = get_weight_ssa(node.weight);
        const bool is_q8_t = (w.dtype == PJRT_Buffer_Type_S8 && wm && wm->q_group_size > 0 && wm->q8_transposed);
        const int64_t V = is_q8_t ? w.dims[1] : w.dims[0];
        SsaVal clamped = mb.clamp(mb.const_i32(0, arg_input.dims), arg_input,
                                  mb.const_i32(static_cast<int32_t>(std::max<int64_t>(0, V - 1)), arg_input.dims));
        SsaVal g;
        if (is_q8_t) {
            // Gather ONLY the L active token columns from transposed [D, V] S8 + [G, V] BF16, then dequantize!
            SsaVal gq = mb.gather_cols(w, clamped);                                        // [D, L] S8
            SsaVal gs = mb.gather_cols(weight_scale_ssa.at(wm->canonical_name), clamped);  // [G, L] BF16
            SsaVal gd = dequant_q8_to_bf16(gq, gs, wm->q_group_size, /*transposed=*/true); // [D, L] BF16
            g = mb.convert(mb.transpose(gd, {1, 0}), PJRT_Buffer_Type_F32);                // [L, D] F32
        } else if (w.dtype == PJRT_Buffer_Type_S8 && wm && wm->q_group_size > 0) {
            // Gather ONLY the L active token rows in S8 + BF16 block scales, then dequantize just L rows!
            SsaVal gq = mb.gather_rows(w, clamped);
            SsaVal gs = mb.gather_rows(weight_scale_ssa.at(wm->canonical_name), clamped);
            g = mb.convert(dequant_q8_to_bf16(gq, gs, wm->q_group_size, false), PJRT_Buffer_Type_F32);
        } else {
            g = mb.convert(mb.gather_rows(w, clamped), PJRT_Buffer_Type_F32);
        }
        slots[node.out] = SlotVal{g, "", 0};
    }

    void op_RMS_NORM(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        const int64_t R = x.dims[0], C = x.dims[1];
        const WeightMeta* wm = node.weight.empty() ? nullptr : find_wmeta(node.weight);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg.get_float("rms_eps", 1e-6f);
        const int64_t norm_d = wm ? wm->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : C);
        const int64_t n_grp  = (norm_d > 0 && C % norm_d == 0) ? (C / norm_d) : 1;
        const int64_t g_dim  = C / n_grp;

        SsaVal xg = (n_grp > 1) ? mb.reshape(x, {R, n_grp, g_dim}) : x;
        int64_t red_dim = (n_grp > 1) ? 2 : 1;
        SsaVal sq   = mb.binary("stablehlo.multiply", xg, xg);
        SsaVal sum  = mb.reduce(sq, mb.const_f32(0.0f), "stablehlo.add", {red_dim});
        SsaVal mean = mb.binary("stablehlo.divide", sum, mb.const_f32(static_cast<float>(g_dim), sum.dims));
        SsaVal inv  = mb.unary("stablehlo.rsqrt", mb.binary("stablehlo.add", mean, mb.const_f32(eps, mean.dims)));
        std::vector<int64_t> bdims = (n_grp > 1) ? std::vector<int64_t>{0, 1} : std::vector<int64_t>{0};
        SsaVal inv_b = mb.broadcast_in_dim(inv, xg.dims, bdims);
        SsaVal y = mb.binary("stablehlo.multiply", xg, inv_b);
        if (wm) {
            SsaVal w = get_weight_f32(node.weight);
            if (node.attr.add_one_weight) {
                w = mb.binary("stablehlo.add", w, mb.const_f32(1.0f, w.dims));
            }
            SsaVal wb = mb.broadcast_in_dim(mb.reshape(w, {g_dim}), xg.dims, {red_dim});
            y = mb.binary("stablehlo.multiply", y, wb);
        }
        if (n_grp > 1) y = mb.reshape(y, {R, C});
        slots[node.out] = SlotVal{y, sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_LINEAR(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        SsaVal y = emit_linear_core(sl.ssa, node.weight, node.bias);
        slots[node.out] = SlotVal{y, sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_ROPE_NEOX(const OpNode& node, EmitCtx& c) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        const int64_t R = x.dims[0], C = x.dims[1];
        const OpShapeInfo* sh = (c.op_idx < compiled.op_shapes.size()) ? &compiled.op_shapes[c.op_idx] : nullptr;
        const int64_t hd = (sh && sh->head_dim > 0) ? sh->head_dim
                         : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg.get_int("head_dim", 64));
        const int64_t nh = std::max<int64_t>(1, C / std::max<int64_t>(1, hd));
        const int64_t rope_dims = std::max<int64_t>(2, static_cast<int64_t>(std::lround(static_cast<double>(hd) * node.attr.rope_rotary)));
        const float rbase = (node.attr.rope_base > 0.0f) ? node.attr.rope_base
                          : ((sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f));

        SsaVal x3 = mb.reshape(x, {R, nh, hd});
        SsaVal x_rot = (rope_dims < hd) ? mb.slice(x3, {0, 0, 0}, {R, nh, rope_dims}) : x3;

        if (node.attr.rope_2d && rope_dims >= 4) {
            int64_t H = node.attr.in_h, W = node.attr.in_w;
            if (H <= 0 && W <= 0) {
                H = std::max<int64_t>(1, static_cast<int64_t>(std::floor(std::sqrt(static_cast<double>(R)))));
                W = std::max<int64_t>(1, R / H);
            } else if (H <= 0) H = std::max<int64_t>(1, R / W);
            else if (W <= 0)   W = std::max<int64_t>(1, R / H);
            const int64_t hw = std::max<int64_t>(1, H * W);
            const int64_t quarter = rope_dims / 4;
            const int64_t axis_dims = quarter * 2;

            std::vector<float> inv_f(static_cast<size_t>(quarter));
            for (int64_t j = 0; j < quarter; ++j) {
                inv_f[static_cast<size_t>(j)] = static_cast<float>(std::pow(static_cast<double>(rbase), -2.0 * j / axis_dims));
            }
            SsaVal freq = mb.const_f32_vec(inv_f);
            if (!node.weight.empty() && find_wmeta(node.weight)) {
                SsaVal fw = mb.slice(mb.reshape(get_weight_f32(node.weight), {find_wmeta(node.weight)->cols}), {0}, {quarter});
                freq = mb.binary("stablehlo.divide", freq, fw);
            }
            SsaVal t_idx = mb.iota({R}, 0, PJRT_Buffer_Type_S32);
            SsaVal pos_f = mb.binary("stablehlo.remainder", t_idx, mb.const_i32(static_cast<int32_t>(hw), {R}));
            SsaVal py    = mb.convert(mb.binary("stablehlo.divide", pos_f, mb.const_i32(static_cast<int32_t>(W), {R})), PJRT_Buffer_Type_F32);
            SsaVal px    = mb.convert(mb.binary("stablehlo.remainder", pos_f, mb.const_i32(static_cast<int32_t>(W), {R})), PJRT_Buffer_Type_F32);

            SsaVal ang_y = mb.binary("stablehlo.multiply", mb.broadcast_in_dim(py, {R, 1, quarter}, {0}), mb.broadcast_in_dim(freq, {R, 1, quarter}, {2}));
            SsaVal ang_x = mb.binary("stablehlo.multiply", mb.broadcast_in_dim(px, {R, 1, quarter}, {0}), mb.broadcast_in_dim(freq, {R, 1, quarter}, {2}));
            SsaVal cy = mb.broadcast_in_dim(mb.unary("stablehlo.cosine", ang_y), {R, nh, quarter}, {0, 1, 2});
            SsaVal sy = mb.broadcast_in_dim(mb.unary("stablehlo.sine",   ang_y), {R, nh, quarter}, {0, 1, 2});
            SsaVal cx = mb.broadcast_in_dim(mb.unary("stablehlo.cosine", ang_x), {R, nh, quarter}, {0, 1, 2});
            SsaVal sx = mb.broadcast_in_dim(mb.unary("stablehlo.sine",   ang_x), {R, nh, quarter}, {0, 1, 2});

            auto rot_axis = [&](const SsaVal& part, const SsaVal& cs, const SsaVal& sn) -> SsaVal {
                if (node.attr.rope_interleaved) {
                    SsaVal p4 = mb.reshape(part, {R, nh, quarter, 2});
                    SsaVal a0 = mb.reshape(mb.slice(p4, {0, 0, 0, 0}, {R, nh, quarter, 1}), {R, nh, quarter});
                    SsaVal a1 = mb.reshape(mb.slice(p4, {0, 0, 0, 1}, {R, nh, quarter, 2}), {R, nh, quarter});
                    SsaVal r0 = mb.binary("stablehlo.subtract", mb.binary("stablehlo.multiply", a0, cs), mb.binary("stablehlo.multiply", a1, sn));
                    SsaVal r1 = mb.binary("stablehlo.add",      mb.binary("stablehlo.multiply", a0, sn), mb.binary("stablehlo.multiply", a1, cs));
                    SsaVal cat = mb.concatenate({mb.reshape(r0, {R, nh, quarter, 1}), mb.reshape(r1, {R, nh, quarter, 1})}, 3);
                    return mb.reshape(cat, {R, nh, axis_dims});
                } else {
                    SsaVal a0 = mb.slice(part, {0, 0, 0}, {R, nh, quarter});
                    SsaVal a1 = mb.slice(part, {0, 0, quarter}, {R, nh, axis_dims});
                    SsaVal r0 = mb.binary("stablehlo.subtract", mb.binary("stablehlo.multiply", a0, cs), mb.binary("stablehlo.multiply", a1, sn));
                    SsaVal r1 = mb.binary("stablehlo.add",      mb.binary("stablehlo.multiply", a0, sn), mb.binary("stablehlo.multiply", a1, cs));
                    return mb.concatenate({r0, r1}, 2);
                }
            };
            SsaVal py_in = mb.slice(x_rot, {0, 0, 0}, {R, nh, axis_dims});
            SsaVal px_in = mb.slice(x_rot, {0, 0, axis_dims}, {R, nh, rope_dims});
            SsaVal y_rot = mb.concatenate({rot_axis(py_in, cy, sy), rot_axis(px_in, cx, sx)}, 2);
            SsaVal y3 = (rope_dims < hd) ? mb.concatenate({y_rot, mb.slice(x3, {0, 0, rope_dims}, {R, nh, hd})}, 2) : y_rot;
            slots[node.out] = SlotVal{mb.reshape(y3, {R, C}), sl.valid_rows_ssa, sl.dynamic_cap};
            return;
        }

        const int64_t half = rope_dims / 2;
        std::vector<float> inv_f(static_cast<size_t>(half));
        for (int64_t i = 0; i < half; ++i) {
            inv_f[static_cast<size_t>(i)] = static_cast<float>(std::pow(static_cast<double>(rbase), -2.0 * i / rope_dims));
        }
        SsaVal freq = mb.const_f32_vec(inv_f);
        if (!node.weight.empty() && find_wmeta(node.weight)) {
            SsaVal fw = mb.slice(mb.reshape(get_weight_f32(node.weight), {find_wmeta(node.weight)->cols}), {0}, {half});
            freq = mb.binary("stablehlo.divide", freq, fw);
        }
        SsaVal pos_i = mb.binary("stablehlo.add", mb.iota({R}, 0, PJRT_Buffer_Type_S32),
                                 mb.broadcast_in_dim(eff_npast, {R}, {}));
        SsaVal pos_f = mb.convert(pos_i, PJRT_Buffer_Type_F32);
        SsaVal ang   = mb.binary("stablehlo.multiply", mb.broadcast_in_dim(pos_f, {R, 1, half}, {0}),
                                 mb.broadcast_in_dim(freq, {R, 1, half}, {2}));
        SsaVal cs = mb.broadcast_in_dim(mb.unary("stablehlo.cosine", ang), {R, nh, half}, {0, 1, 2});
        SsaVal sn = mb.broadcast_in_dim(mb.unary("stablehlo.sine",   ang), {R, nh, half}, {0, 1, 2});

        SsaVal y_rot;
        if (node.attr.rope_interleaved) {
            SsaVal p4 = mb.reshape(x_rot, {R, nh, half, 2});
            SsaVal x0 = mb.reshape(mb.slice(p4, {0, 0, 0, 0}, {R, nh, half, 1}), {R, nh, half});
            SsaVal x1 = mb.reshape(mb.slice(p4, {0, 0, 0, 1}, {R, nh, half, 2}), {R, nh, half});
            SsaVal r0 = mb.binary("stablehlo.subtract", mb.binary("stablehlo.multiply", x0, cs), mb.binary("stablehlo.multiply", x1, sn));
            SsaVal r1 = mb.binary("stablehlo.add",      mb.binary("stablehlo.multiply", x0, sn), mb.binary("stablehlo.multiply", x1, cs));
            SsaVal cat = mb.concatenate({mb.reshape(r0, {R, nh, half, 1}), mb.reshape(r1, {R, nh, half, 1})}, 3);
            y_rot = mb.reshape(cat, {R, nh, rope_dims});
        } else {
            SsaVal x0 = mb.slice(x_rot, {0, 0, 0}, {R, nh, half});
            SsaVal x1 = mb.slice(x_rot, {0, 0, half}, {R, nh, rope_dims});
            SsaVal r0 = mb.binary("stablehlo.subtract", mb.binary("stablehlo.multiply", x0, cs), mb.binary("stablehlo.multiply", x1, sn));
            SsaVal r1 = mb.binary("stablehlo.add",      mb.binary("stablehlo.multiply", x0, sn), mb.binary("stablehlo.multiply", x1, cs));
            y_rot = mb.concatenate({r0, r1}, 2);
        }
        SsaVal y3 = (rope_dims < hd) ? mb.concatenate({y_rot, mb.slice(x3, {0, 0, rope_dims}, {R, nh, hd})}, 2) : y_rot;
        slots[node.out] = SlotVal{mb.reshape(y3, {R, C}), sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_CACHE_APPEND(const OpNode& node, EmitCtx&) {
        const SsaVal& src = slots.at(node.in0).ssa;
        if (record_train) {
            slots[node.out] = SlotVal{src, "", 0};
            return;
        }
        const auto& spec = cache_meta.at(node.weight).spec;
        int l = spec.per_layer ? std::max(0, node.layer_idx) : 0;
        std::string k = cache_key(node.weight, l);
        SsaVal cur_cache = get_cache_ssa(node.weight, l);
        const int64_t L = src.dims[0], D = src.dims[1], C = spec.length;
        SsaVal upd = (L > C) ? mb.slice(src, {L - C, 0}, {L, D}) : src;
        upd = mb.convert(upd, cur_cache.dtype);
        SsaVal c0  = mb.const_i32(0);
        SsaVal nxt = mb.dynamic_update_slice(cur_cache, upd, {arg_npast, c0});
        cache_ssa[k] = nxt;

        SsaVal end_pos = mb.binary("stablehlo.add", arg_npast, mb.const_i32(static_cast<int32_t>(L)));
        SsaVal vlen    = mb.binary("stablehlo.minimum", end_pos, mb.const_i32(static_cast<int32_t>(C)));
        slots[node.out] = SlotVal{nxt, vlen.name, C};
    }

    void op_CACHE_RING(const OpNode& node, EmitCtx&) {
        const SsaVal& src = slots.at(node.in0).ssa;
        if (record_train) {
            slots[node.out] = SlotVal{src, "", 0};
            return;
        }
        const auto& spec = cache_meta.at(node.weight).spec;
        int l = spec.per_layer ? std::max(0, node.layer_idx) : 0;
        std::string k = cache_key(node.weight, l);
        SsaVal cur = get_cache_ssa(node.weight, l);
        const int64_t L = src.dims[0], D = src.dims[1], C = spec.length;
        SsaVal c0  = mb.const_i32(0);
        SsaVal cC  = mb.const_i32(static_cast<int32_t>(C));

        if (L <= 16) {
            SsaVal src_c = mb.convert(src, cur.dtype);
            for (int64_t t = 0; t < L; ++t) {
                SsaVal row = mb.slice(src_c, {t, 0}, {t + 1, D});
                SsaVal pos = mb.binary("stablehlo.add", arg_npast, mb.const_i32(static_cast<int32_t>(t)));
                SsaVal idx = mb.binary("stablehlo.remainder", pos, cC);
                cur = mb.dynamic_update_slice(cur, row, {idx, c0});
            }
        } else {
            // Vectorized O(1)-op Ring overwrite for large prefill L
            const int64_t K = std::min(L, C);
            SsaVal src_tail = (L > C) ? mb.slice(src, {L - C, 0}, {L, D}) : src;
            src_tail = mb.convert(src_tail, cur.dtype);
            SsaVal start_p  = mb.binary("stablehlo.add", arg_npast, mb.const_i32(static_cast<int32_t>(L - K)));
            SsaVal slots_i  = mb.iota({C}, 0, PJRT_Buffer_Type_S32);
            SsaVal diff     = mb.binary("stablehlo.subtract", slots_i, mb.broadcast_in_dim(start_p, {C}, {}));
            SsaVal cC_vec   = mb.const_i32(static_cast<int32_t>(C), {C});
            SsaVal rem1     = mb.binary("stablehlo.remainder", diff, cC_vec);
            SsaVal dist     = mb.binary("stablehlo.remainder", mb.binary("stablehlo.add", rem1, cC_vec), cC_vec);
            SsaVal cK_vec   = mb.const_i32(static_cast<int32_t>(K), {C});
            SsaVal in_upd   = mb.compare("LT", dist, cK_vec, "SIGNED");
            SsaVal safe_idx = mb.clamp(mb.const_i32(0, {C}), dist, mb.const_i32(static_cast<int32_t>(K - 1), {C}));
            SsaVal gathered = mb.gather_rows(src_tail, safe_idx);
            SsaVal mask2d   = mb.broadcast_in_dim(in_upd, {C, D}, {0});
            cur = mb.select(mask2d, gathered, cur);
        }
        cache_ssa[k] = cur;
        SsaVal end_pos = mb.binary("stablehlo.add", arg_npast, mb.const_i32(static_cast<int32_t>(L)));
        SsaVal vlen    = mb.binary("stablehlo.minimum", end_pos, cC);
        slots[node.out] = SlotVal{cur, vlen.name, C};
    }

    void op_CACHE_SET(const OpNode& node, EmitCtx&) {
        const SsaVal& src = slots.at(node.in0).ssa;
        if (record_train) {
            slots[node.out] = SlotVal{src, "", 0};
            return;
        }
        const auto& spec = cache_meta.at(node.weight).spec;
        int l = spec.per_layer ? std::max(0, node.layer_idx) : 0;
        std::string k = cache_key(node.weight, l);
        SsaVal cur = get_cache_ssa(node.weight, l);
        const int64_t rows = std::min<int64_t>(src.dims[0], spec.length);
        const int64_t D    = src.dims[1];
        SsaVal upd = (rows < src.dims[0]) ? mb.slice(src, {0, 0}, {rows, D}) : src;
        upd = mb.convert(upd, cur.dtype);
        SsaVal c0  = mb.const_i32(0);
        SsaVal nxt = mb.dynamic_update_slice(cur, upd, {c0, c0});
        cache_ssa[k] = nxt;
        SsaVal view = (rows < spec.length) ? mb.slice(nxt, {0, 0}, {rows, D}) : nxt;
        slots[node.out] = SlotVal{mb.convert(view, PJRT_Buffer_Type_F32), "", 0};
    }

    void emit_attention_common(const OpNode& node, EmitCtx& c, bool causal) {
        const auto& q_sl = slots.at(node.in0);
        const auto& k_sl = slots.at(node.in1);
        const auto& v_sl = slots.at(node.in2);
        const SsaVal& q = q_sl.ssa;
        const SsaVal& k = k_sl.ssa;
        const SsaVal& v = v_sl.ssa;

        const OpShapeInfo* sh = (c.op_idx < compiled.op_shapes.size()) ? &compiled.op_shapes[c.op_idx] : nullptr;
        const int64_t nh  = (sh && sh->n_head > 0) ? sh->n_head
                          : ((node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg.get_int("n_head", 1)));
        const int64_t hd  = (sh && sh->head_dim > 0) ? sh->head_dim
                          : ((node.attr.head_dim > 0) ? node.attr.head_dim : std::max<int64_t>(1, q.dims[1] / nh));
        const int64_t nkv = (sh && sh->n_head_kv > 0) ? sh->n_head_kv
                          : ((node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max<int64_t>(1, k.dims[1] / hd));
        const float sc    = (sh && sh->scale > 0.0f) ? sh->scale
                          : ((node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd))));
        const int64_t Lq = q.dims[0], Lk = k.dims[0];
        const int64_t grp = std::max<int64_t>(1, nh / nkv);
        const bool bf16_mxu = !record_train && (prefer_bf16_attn || k.dtype == PJRT_Buffer_Type_BF16);

        // Zero-replication GQA: keep K/V as [nkv, Lk, hd] and group Q as [nkv, grp*Lq, hd]!
        // Eliminates grp-x (e.g. 6x on Qwen2.5-1.5B) KV HBM bandwidth replication & boosts MXU M tile!
        SsaVal qh = mb.transpose(mb.reshape(q, {Lq, nh, hd}),  {1, 0, 2}); // [nh, Lq, hd]
        SsaVal kh = mb.transpose(mb.reshape(k, {Lk, nkv, hd}), {1, 0, 2}); // [nkv, Lk, hd]
        SsaVal vh = mb.transpose(mb.reshape(v, {Lk, nkv, hd}), {1, 0, 2}); // [nkv, Lk, hd]

        SsaVal qh_g = (grp > 1) ? mb.reshape(qh, {nkv, grp * Lq, hd}) : qh;
        SsaVal scores_g;
        if (bf16_mxu) {
            SsaVal q_bf = mb.convert(qh_g, PJRT_Buffer_Type_BF16);
            SsaVal k_bf = mb.convert(kh, PJRT_Buffer_Type_BF16);
            scores_g = mb.dot_general(q_bf, k_bf, {0}, {0}, {2}, {2}, {nkv, grp * Lq, Lk}, PJRT_Buffer_Type_F32);
        } else {
            SsaVal q_f = mb.convert(qh_g, PJRT_Buffer_Type_F32);
            SsaVal k_f = mb.convert(kh, PJRT_Buffer_Type_F32);
            scores_g = mb.dot_general(q_f, k_f, {0}, {0}, {2}, {2}, {nkv, grp * Lq, Lk}, PJRT_Buffer_Type_F32);
        }
        SsaVal scores = (grp > 1) ? mb.reshape(scores_g, {nh, Lq, Lk}) : scores_g;
        scores = mb.binary("stablehlo.multiply", scores, mb.const_f32(sc, {nh, Lq, Lk}));

        if (causal) {
            SsaVal q_pos = mb.binary("stablehlo.add", mb.iota({Lq}, 0, PJRT_Buffer_Type_S32),
                                     mb.broadcast_in_dim(eff_npast, {Lq}, {}));
            SsaVal k_pos = mb.iota({Lk}, 0, PJRT_Buffer_Type_S32);
            SsaVal mask2;
            if (node.attr.ring_len > 0) {
                // Exact Ring/SWA causal mask (Gemma 3 sliding window):
                // Each ring slot j holds the latest token written at logical position:
                //   slot_pos(j) = end_m1 - (((end_m1 - j) % Lk + Lk) % Lk)
                // Valid & causal for q_pos iff slot_pos(j) >= 0 && slot_pos(j) <= q_pos.
                SsaVal end_m1 = mb.binary("stablehlo.add", eff_npast, mb.const_i32(static_cast<int32_t>(Lq - 1)));
                SsaVal em1_v  = mb.broadcast_in_dim(end_m1, {Lk}, {});
                SsaVal w_v    = mb.const_i32(static_cast<int32_t>(Lk), {Lk});
                SsaVal diff   = mb.binary("stablehlo.subtract", em1_v, k_pos);
                SsaVal rem1   = mb.binary("stablehlo.remainder", diff, w_v);
                SsaVal age    = mb.binary("stablehlo.remainder", mb.binary("stablehlo.add", rem1, w_v), w_v);
                SsaVal spos   = mb.binary("stablehlo.subtract", em1_v, age);
                SsaVal ge0    = mb.compare("GE", spos, mb.const_i32(0, {Lk}), "SIGNED");
                SsaVal qp2    = mb.broadcast_in_dim(q_pos, {Lq, Lk}, {0});
                SsaVal sp2    = mb.broadcast_in_dim(spos,  {Lq, Lk}, {1});
                SsaVal le_q   = mb.compare("LE", sp2, qp2, "SIGNED");
                SsaVal ge0_2  = mb.broadcast_in_dim(ge0, {Lq, Lk}, {1});
                mask2         = mb.binary("stablehlo.and", ge0_2, le_q);
            } else {
                // Append causal mask: k_pos[j] <= eff_npast + q_t
                SsaVal qp2   = mb.broadcast_in_dim(q_pos, {Lq, Lk}, {0});
                SsaVal kp2   = mb.broadcast_in_dim(k_pos, {Lq, Lk}, {1});
                mask2        = mb.compare("LE", kp2, qp2, "SIGNED");
            }
            SsaVal mask3 = mb.broadcast_in_dim(mask2, {nh, Lq, Lk}, {1, 2});
            scores = mb.select(mask3, scores, mb.const_f32(-1e30f, {nh, Lq, Lk}));
        }

        // Exact F32 softmax
        SsaVal mx    = mb.reduce(scores, mb.const_f32(-1e30f), "stablehlo.maximum", {2});
        SsaVal diff  = mb.binary("stablehlo.subtract", scores, mb.broadcast_in_dim(mx, {nh, Lq, Lk}, {0, 1}));
        SsaVal ex    = mb.unary("stablehlo.exponential", diff);
        SsaVal sm    = mb.reduce(ex, mb.const_f32(0.0f), "stablehlo.add", {2});
        SsaVal probs = mb.binary("stablehlo.divide", ex, mb.broadcast_in_dim(sm, {nh, Lq, Lk}, {0, 1}));
        if (record_train && c.op_idx < saved_attn_probs.size()) {
            saved_attn_probs[c.op_idx] = probs;
        }

        SsaVal probs_g = (grp > 1) ? mb.reshape(probs, {nkv, grp * Lq, Lk}) : probs;
        SsaVal ctx_g;
        if (bf16_mxu) {
            SsaVal p_bf = mb.convert(probs_g, PJRT_Buffer_Type_BF16);
            SsaVal v_bf = mb.convert(vh, PJRT_Buffer_Type_BF16);
            ctx_g = mb.dot_general(p_bf, v_bf, {0}, {0}, {2}, {1}, {nkv, grp * Lq, hd}, PJRT_Buffer_Type_F32);
        } else {
            SsaVal v_f = mb.convert(vh, PJRT_Buffer_Type_F32);
            ctx_g = mb.dot_general(probs_g, v_f, {0}, {0}, {2}, {1}, {nkv, grp * Lq, hd}, PJRT_Buffer_Type_F32);
        }
        SsaVal ctx = (grp > 1) ? mb.reshape(ctx_g, {nh, Lq, hd}) : ctx_g;
        SsaVal out = mb.reshape(mb.transpose(ctx, {1, 0, 2}), {Lq, nh * hd});
        slots[node.out] = SlotVal{out, "", 0};
    }

    void op_GQA_ATTENTION(const OpNode& node, EmitCtx& c)         { emit_attention_common(node, c, true); }
    void op_CASCADE_GQA_ATTENTION(const OpNode& node, EmitCtx& c) { emit_attention_common(node, c, true); }
    void op_BIDIR_ATTENTION(const OpNode& node, EmitCtx& c)       { emit_attention_common(node, c, false); }
    void op_CROSS_ATTENTION(const OpNode& node, EmitCtx& c)       { emit_attention_common(node, c, false); }

    void op_SWIGLU(const OpNode& node, EmitCtx&) {
        const auto& gsl = slots.at(node.in0);
        const SsaVal& g = gsl.ssa;
        const SsaVal& u = slots.at(node.in1).ssa;
        slots[node.out] = SlotVal{mb.binary("stablehlo.multiply", emit_silu_val(g), u), gsl.valid_rows_ssa, gsl.dynamic_cap};
    }

    void op_GEGLU(const OpNode& node, EmitCtx&) {
        const auto& gsl = slots.at(node.in0);
        const SsaVal& g = gsl.ssa;
        const SsaVal& u = slots.at(node.in1).ssa;
        slots[node.out] = SlotVal{mb.binary("stablehlo.multiply", emit_gelu_val(g), u), gsl.valid_rows_ssa, gsl.dynamic_cap};
    }

    void op_LAYER_NORM(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        const int64_t R = x.dims[0], C = x.dims[1];
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        SsaVal mean  = mb.binary("stablehlo.divide", mb.reduce(x, mb.const_f32(0.0f), "stablehlo.add", {1}),
                                 mb.const_f32(static_cast<float>(C), {R}));
        SsaVal diff  = mb.binary("stablehlo.subtract", x, mb.broadcast_in_dim(mean, {R, C}, {0}));
        SsaVal var   = mb.binary("stablehlo.divide",
                                 mb.reduce(mb.binary("stablehlo.multiply", diff, diff), mb.const_f32(0.0f), "stablehlo.add", {1}),
                                 mb.const_f32(static_cast<float>(C), {R}));
        SsaVal inv   = mb.unary("stablehlo.rsqrt", mb.binary("stablehlo.add", var, mb.const_f32(eps, {R})));
        SsaVal y     = mb.binary("stablehlo.multiply", diff, mb.broadcast_in_dim(inv, {R, C}, {0}));
        if (!node.weight.empty() && find_wmeta(node.weight)) {
            y = mb.binary("stablehlo.multiply", y, mb.broadcast_2d_pair(get_weight_f32(node.weight), R, C));
        }
        if (!node.bias.empty() && find_wmeta(node.bias)) {
            y = mb.binary("stablehlo.add", y, mb.broadcast_2d_pair(get_weight_f32(node.bias), R, C));
        }
        slots[node.out] = SlotVal{y, sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_SLICE_QKV(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        const int64_t R = x.dims[0], d = x.dims[1] / 3;
        slots[node.out] = SlotVal{mb.slice(x, {0, 0}, {R, d}), sl.valid_rows_ssa, sl.dynamic_cap};
        if (node.extra_outs.size() >= 2) {
            slots[node.extra_outs[0]] = SlotVal{mb.slice(x, {0, d},     {R, 2 * d}), sl.valid_rows_ssa, sl.dynamic_cap};
            slots[node.extra_outs[1]] = SlotVal{mb.slice(x, {0, 2 * d}, {R, 3 * d}), sl.valid_rows_ssa, sl.dynamic_cap};
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa;
        slots[node.out] = SlotVal{mb.reshape(x, {std::max<int64_t>(1, x.dims[0] / 4), x.dims[1] * 4}), "", 0};
    }

    void op_LOGIT_SOFTCAP(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        slots[node.out] = SlotVal{emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void emit_binary_slot_or_weight(const OpNode& node, const char* op_name) {
        const auto& sl_a = slots.at(node.in0);
        SsaVal a = sl_a.ssa;
        SsaVal b;
        if (!node.in1.empty()) {
            b = slots.at(node.in1).ssa;
        } else if (!node.weight.empty() && find_wmeta(node.weight)) {
            b = get_weight_f32(node.weight);
        } else {
            return;
        }
        int64_t br = (b.dims.size() >= 2) ? b.dims[0] : 1;
        int64_t bc = b.dims.empty() ? 1 : b.dims.back();
        int64_t out_r = std::max(a.dims[0], br);
        int64_t out_c = std::max(a.dims[1], bc);
        SsaVal ab = mb.broadcast_2d_pair(a, out_r, out_c);
        SsaVal bb = mb.broadcast_2d_pair(b, out_r, out_c);
        slots[node.out] = SlotVal{mb.binary(op_name, ab, bb), sl_a.valid_rows_ssa, sl_a.dynamic_cap};
    }

    void op_EW_ADD(const OpNode& node, EmitCtx&)    { emit_binary_slot_or_weight(node, "stablehlo.add"); }
    void op_EW_SUB(const OpNode& node, EmitCtx&)    { emit_binary_slot_or_weight(node, "stablehlo.subtract"); }
    void op_EW_MUL(const OpNode& node, EmitCtx&)    { emit_binary_slot_or_weight(node, "stablehlo.multiply"); }
    void op_EW_DIV(const OpNode& node, EmitCtx&)    { emit_binary_slot_or_weight(node, "stablehlo.divide"); }
    void op_EW_MINMAX(const OpNode& node, EmitCtx&) { emit_binary_slot_or_weight(node, node.attr.is_min ? "stablehlo.minimum" : "stablehlo.maximum"); }

    void op_SCALE(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        slots[node.out] = SlotVal{emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_SLICE(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        slots[node.out] = SlotVal{
            mb.slice(x, {0, node.attr.slice_offset}, {x.dims[0], node.attr.slice_offset + node.attr.slice_len}),
            sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_RELU(const OpNode& node, EmitCtx&)       { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_GELU(const OpNode& node, EmitCtx&)       { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_SILU(const OpNode& node, EmitCtx&)       { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_SIGMOID(const OpNode& node, EmitCtx&)    { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_TANH(const OpNode& node, EmitCtx&)       { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_EXP(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_LOG(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_SQRT(const OpNode& node, EmitCtx&)       { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_RSQRT(const OpNode& node, EmitCtx&)      { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_SQR(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_ABS(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_NEG(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_COS(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_SIN(const OpNode& node, EmitCtx&)        { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_CLAMP(const OpNode& node, EmitCtx&)      { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_SOFTPLUS(const OpNode& node, EmitCtx&)   { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }
    void op_ADD_SCALAR(const OpNode& node, EmitCtx&) { const auto& sl = slots.at(node.in0); slots[node.out] = {emit_elem_op(node, sl.ssa), sl.valid_rows_ssa, sl.dynamic_cap}; }

    void op_CONV1D(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa; // [L, Cin]
        const WeightMeta* wm = find_wmeta(node.weight);
        SsaVal w = get_weight_f32(node.weight);   // [Cout, K*Cin]
        int64_t cin = x.dims[1], K = 1, cout_c = wm->rows;
        if (wm->logical_dims.size() == 3) {
            cin    = wm->logical_dims[0];
            K      = wm->logical_dims[1];
            cout_c = wm->logical_dims[2];
        } else if (wm->cols > 0 && cin > 0 && (wm->cols % cin) == 0) {
            K = wm->cols / cin;
        }
        const int64_t stride = std::max(1, node.attr.stride);
        const int64_t pad    = std::max(0, node.attr.padding);
        const int64_t dil    = std::max(1, node.attr.dilation);
        const int64_t groups = std::max(1, node.attr.groups);
        const int64_t eff_k  = (K - 1) * dil + 1;
        const int64_t l_out  = std::max<int64_t>(1, (x.dims[0] + 2 * pad - eff_k) / stride + 1);

        SsaVal x3 = mb.reshape(x, {1, x.dims[0], x.dims[1]});
        SsaVal w3 = mb.transpose(mb.reshape(w, {cout_c, K, cin}), {1, 2, 0}); // [K, cin, cout_c]
        if (!record_train && prefer_bf16_attn) {
            x3 = mb.convert(x3, PJRT_Buffer_Type_BF16);
            w3 = mb.convert(w3, PJRT_Buffer_Type_BF16);
        }
        SsaVal y3 = mb.conv1d(x3, w3, stride, pad, dil, groups, {1, l_out, cout_c});
        SsaVal y  = mb.reshape(y3, {l_out, cout_c});
        if (!node.bias.empty() && find_wmeta(node.bias)) {
            y = mb.binary("stablehlo.add", y, mb.broadcast_2d_pair(get_weight_f32(node.bias), l_out, cout_c));
        }
        slots[node.out] = SlotVal{y, "", 0};
    }

    void op_MEAN_POOL(const OpNode& node, EmitCtx&) {
        SsaVal x = mb.convert(slots.at(node.in0).ssa, PJRT_Buffer_Type_F32);
        SsaVal sm = mb.reduce(x, mb.const_f32(0.0f), "stablehlo.add", {0});
        SsaVal mn = mb.binary("stablehlo.divide", sm, mb.const_f32(static_cast<float>(x.dims[0]), sm.dims));
        slots[node.out] = SlotVal{mb.reshape(mn, {1, x.dims[1]}), "", 0};
    }

    void op_L2_NORM(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        SsaVal ss  = mb.reduce(mb.binary("stablehlo.multiply", x, x), mb.const_f32(0.0f), "stablehlo.add", {1});
        SsaVal inv = mb.unary("stablehlo.rsqrt", mb.binary("stablehlo.add", ss, mb.const_f32(eps, ss.dims)));
        SsaVal y   = mb.binary("stablehlo.multiply", x, mb.broadcast_in_dim(inv, x.dims, {0}));
        slots[node.out] = SlotVal{y, sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_TRANSPOSE(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa;
        slots[node.out] = SlotVal{mb.transpose(x, {1, 0}), "", 0};
    }

    void op_RESIDUAL_ADD(const OpNode& node, EmitCtx&) {
        const auto& sl0 = slots.at(node.in0);
        const SsaVal& a = sl0.ssa;
        const SsaVal& b = slots.at(node.in1).ssa;
        SsaVal sum = mb.binary("stablehlo.add", a, b);
        SlotVal res{sum, sl0.valid_rows_ssa, sl0.dynamic_cap};
        slots[node.in0] = res; // Preserve llmoo in-place residual semantics!
        slots[node.out] = res;
    }

    void emit_reduce_op(const OpNode& node, int mode) {
        const SsaVal& x = slots.at(node.in0).ssa;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        const int64_t red_ax = axis0 ? 0 : 1;
        const float init_v = (mode == 2) ? -1e30f : 0.0f;
        const char* comb   = (mode == 2) ? "stablehlo.maximum" : "stablehlo.add";
        SsaVal r = mb.reduce(x, mb.const_f32(init_v), comb, {red_ax});
        if (mode == 0) {
            r = mb.binary("stablehlo.divide", r, mb.const_f32(static_cast<float>(x.dims[static_cast<size_t>(red_ax)]), r.dims));
        }
        std::vector<int64_t> out_d = axis0 ? std::vector<int64_t>{1, x.dims[1]} : std::vector<int64_t>{x.dims[0], 1};
        slots[node.out] = SlotVal{mb.reshape(r, out_d), "", 0};
    }

    void op_REDUCE_MEAN(const OpNode& node, EmitCtx&) { emit_reduce_op(node, 0); }
    void op_REDUCE_SUM(const OpNode& node, EmitCtx&)  { emit_reduce_op(node, 1); }
    void op_REDUCE_MAX(const OpNode& node, EmitCtx&)  { emit_reduce_op(node, 2); }

    void op_SOFTMAX(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& x = sl.ssa;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        const int64_t ax = axis0 ? 0 : 1;
        const int64_t keep_ax = axis0 ? 1 : 0;
        SsaVal mx = mb.reduce(x, mb.const_f32(-1e30f), "stablehlo.maximum", {ax});
        SsaVal ex = mb.unary("stablehlo.exponential", mb.binary("stablehlo.subtract", x, mb.broadcast_in_dim(mx, x.dims, {keep_ax})));
        SsaVal sm = mb.reduce(ex, mb.const_f32(0.0f), "stablehlo.add", {ax});
        SsaVal y  = mb.binary("stablehlo.divide", ex, mb.broadcast_in_dim(sm, x.dims, {keep_ax}));
        slots[node.out] = SlotVal{y, sl.valid_rows_ssa, sl.dynamic_cap};
    }

    void op_MATMUL(const OpNode& node, EmitCtx&) {
        const SsaVal& a = slots.at(node.in0).ssa;
        const SsaVal& b = slots.at(node.in1).ssa;
        const int64_t M = a.dims[0];
        const int64_t N = node.attr.transpose_b ? b.dims[0] : b.dims[1];
        SsaVal y = mb.dot_general(a, b, {}, {}, {1}, {node.attr.transpose_b ? 1 : 0}, {M, N});
        slots[node.out] = SlotVal{y, "", 0};
    }

    void op_CONCAT(const OpNode& node, EmitCtx&) {
        std::vector<SsaVal> ins{slots.at(node.in0).ssa};
        if (!node.in1.empty()) ins.push_back(slots.at(node.in1).ssa);
        if (!node.in2.empty()) ins.push_back(slots.at(node.in2).ssa);
        int64_t dim = (node.attr.axis == 0 || node.attr.axis == -2) ? 0 : 1;
        slots[node.out] = SlotVal{mb.concatenate(ins, dim), "", 0};
    }

    void op_REPEAT(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa;
        const int64_t rep  = node.attr.repeats;
        const int64_t rdim = node.attr.reshape_dim;
        const bool axis0   = (node.attr.axis == 0 || node.attr.axis == -2);

        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != x.dims[1])) {
            const int64_t tot = x.dims[0] * x.dims[1];
            slots[node.out] = SlotVal{mb.reshape(x, {std::max<int64_t>(1, tot / rdim), rdim}), "", 0};
            return;
        }
        const int64_t k = std::max<int64_t>(1, rep);
        if (axis0) {
            SsaVal b = mb.broadcast_in_dim(x, {k, x.dims[0], x.dims[1]}, {1, 2});
            slots[node.out] = SlotVal{mb.reshape(b, {k * x.dims[0], x.dims[1]}), "", 0};
            return;
        }
        if (rdim > 0 && k > 1 && (x.dims[1] % rdim) == 0) {
            const int64_t n_blk = x.dims[1] / rdim;
            SsaVal r4 = mb.reshape(x, {x.dims[0], n_blk, 1, rdim});
            SsaVal b4 = mb.broadcast_in_dim(r4, {x.dims[0], n_blk, k, rdim}, {0, 1, 2, 3});
            slots[node.out] = SlotVal{mb.reshape(b4, {x.dims[0], x.dims[1] * k}), "", 0};
            return;
        }
        SsaVal r3 = mb.reshape(x, {x.dims[0], 1, x.dims[1]});
        SsaVal b3 = mb.broadcast_in_dim(r3, {x.dims[0], k, x.dims[1]}, {0, 1, 2});
        slots[node.out] = SlotVal{mb.reshape(b3, {x.dims[0], x.dims[1] * k}), "", 0};
    }

    void op_WHERE(const OpNode& node, EmitCtx&) {
        const SsaVal& cond = slots.at(node.in0).ssa;
        SsaVal tv = node.in1.empty() ? mb.const_f32(node.attr.scalar) : slots.at(node.in1).ssa;
        SsaVal fv = node.in2.empty() ? mb.const_f32(node.attr.scalar) : slots.at(node.in2).ssa;
        int64_t out_r = std::max({cond.rows(), tv.rows(), fv.rows()});
        int64_t out_c = std::max({cond.cols(), tv.cols(), fv.cols()});
        SsaVal cb = mb.broadcast_2d_pair(cond, out_r, out_c);
        SsaVal tb = mb.broadcast_2d_pair(tv, out_r, out_c);
        SsaVal fb = mb.broadcast_2d_pair(fv, out_r, out_c);
        SsaVal pred = mb.compare("GT", cb, mb.const_f32(0.0f, {out_r, out_c}), "FLOAT");
        slots[node.out] = SlotVal{mb.select(pred, tb, fb), "", 0};
    }

    void op_CONV2D(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa;
        const WeightMeta* wm = find_wmeta(node.weight);
        SsaVal w = get_weight_f32(node.weight);

        int64_t H_in = node.attr.in_h, W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max<int64_t>(1, static_cast<int64_t>(std::floor(std::sqrt(static_cast<double>(x.dims[0])))));
            W_in = std::max<int64_t>(1, x.dims[0] / H_in);
        } else if (H_in <= 0) H_in = std::max<int64_t>(1, x.dims[0] / W_in);
        else if (W_in <= 0)   W_in = std::max<int64_t>(1, x.dims[0] / H_in);

        const int64_t N      = std::max<int64_t>(1, x.dims[0] / std::max<int64_t>(1, H_in * W_in));
        const int64_t C_in   = x.dims[1];
        const int64_t groups = std::max(1, node.attr.groups);
        const int64_t cin_g  = std::max<int64_t>(1, C_in / groups);
        int64_t w_cin = cin_g, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = wm->rows;
        const auto& d = wm->logical_dims;
        if (d.size() == 4) {
            w_cin = d[0];
            if (KH <= 0) KH = d[1];
            if (KW <= 0) KW = d[2];
            C_out = d[3];
        } else if (d.size() == 3) {
            w_cin = d[0]; C_out = d[2];
            int64_t kk = d[1];
            if (KH <= 0 && KW <= 0) {
                KH = node.attr.kernel_size > 0 ? node.attr.kernel_size : std::max<int64_t>(1, static_cast<int64_t>(std::floor(std::sqrt(static_cast<double>(kk)))));
                KW = std::max<int64_t>(1, kk / KH);
            } else if (KH <= 0) KH = std::max<int64_t>(1, kk / KW);
            else if (KW <= 0)   KW = std::max<int64_t>(1, kk / KH);
        } else if (d.size() == 2) {
            C_out = d[1];
            int64_t kk = std::max<int64_t>(1, d[0] / cin_g);
            if (KH <= 0 && KW <= 0) {
                KH = node.attr.kernel_size > 0 ? node.attr.kernel_size : std::max<int64_t>(1, static_cast<int64_t>(std::floor(std::sqrt(static_cast<double>(kk)))));
                KW = std::max<int64_t>(1, kk / KH);
            } else if (KH <= 0) KH = std::max<int64_t>(1, kk / KW);
            else if (KW <= 0)   KW = std::max<int64_t>(1, kk / KH);
        }
        if (KH <= 0) KH = node.attr.kernel_size > 0 ? node.attr.kernel_size : 1;
        if (KW <= 0) KW = node.attr.kernel_size > 0 ? node.attr.kernel_size : KH;

        const int64_t st    = std::max(1, node.attr.stride);
        const int64_t pad   = std::max(0, node.attr.padding);
        const int64_t dil   = std::max(1, node.attr.dilation);
        const int64_t H_out = std::max<int64_t>(1, (H_in + 2 * pad - ((KH - 1) * dil + 1)) / st + 1);
        const int64_t W_out = std::max<int64_t>(1, (W_in + 2 * pad - ((KW - 1) * dil + 1)) / st + 1);

        SsaVal x4 = mb.reshape(x, {N, H_in, W_in, C_in});
        SsaVal w4 = mb.transpose(mb.reshape(w, {C_out, KH, KW, w_cin}), {1, 2, 3, 0}); // [KH, KW, w_cin, C_out]
        if (!record_train && prefer_bf16_attn) {
            x4 = mb.convert(x4, PJRT_Buffer_Type_BF16);
            w4 = mb.convert(w4, PJRT_Buffer_Type_BF16);
        }
        SsaVal y4 = mb.conv2d(x4, w4, st, pad, dil, groups, {N, H_out, W_out, C_out});
        SsaVal y  = mb.reshape(y4, {N * H_out * W_out, C_out});
        if (!node.bias.empty() && find_wmeta(node.bias)) {
            y = mb.binary("stablehlo.add", y, mb.broadcast_2d_pair(get_weight_f32(node.bias), y.dims[0], C_out));
        }
        slots[node.out] = SlotVal{y, "", 0};
    }

    void op_GROUP_NORM(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa;
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
        const int64_t C = x.dims[1];
        int64_t G = (node.attr.groups > 0) ? node.attr.groups : 32;
        if (G > C || (C % G) != 0) {
            G = std::min(G, C);
            while (G > 1 && (C % G) != 0) --G;
        }
        const int64_t cpg = std::max<int64_t>(1, C / G);
        int64_t spatial = 1;
        if (node.attr.in_h > 0 || node.attr.in_w > 0) {
            int64_t H = node.attr.in_h > 0 ? node.attr.in_h : std::max<int64_t>(1, x.dims[0] / node.attr.in_w);
            int64_t W = node.attr.in_w > 0 ? node.attr.in_w : std::max<int64_t>(1, x.dims[0] / node.attr.in_h);
            if (H * W > 0 && (x.dims[0] % (H * W)) == 0) spatial = H * W;
        }
        const int64_t N = std::max<int64_t>(1, x.dims[0] / spatial);
        const int64_t g_elems = spatial * cpg;

        SsaVal x4 = mb.transpose(mb.reshape(x, {N, spatial, G, cpg}), {0, 2, 1, 3});
        SsaVal x3 = mb.reshape(x4, {N, G, g_elems});
        SsaVal mean = mb.binary("stablehlo.divide", mb.reduce(x3, mb.const_f32(0.0f), "stablehlo.add", {2}),
                                mb.const_f32(static_cast<float>(g_elems), {N, G}));
        SsaVal diff = mb.binary("stablehlo.subtract", x3, mb.broadcast_in_dim(mean, {N, G, g_elems}, {0, 1}));
        SsaVal var  = mb.binary("stablehlo.divide",
                                mb.reduce(mb.binary("stablehlo.multiply", diff, diff), mb.const_f32(0.0f), "stablehlo.add", {2}),
                                mb.const_f32(static_cast<float>(g_elems), {N, G}));
        SsaVal inv  = mb.unary("stablehlo.rsqrt", mb.binary("stablehlo.add", var, mb.const_f32(eps, {N, G})));
        SsaVal n3   = mb.binary("stablehlo.multiply", diff, mb.broadcast_in_dim(inv, {N, G, g_elems}, {0, 1}));
        SsaVal y    = mb.reshape(mb.transpose(mb.reshape(n3, {N, G, spatial, cpg}), {0, 2, 1, 3}), {N * spatial, C});
        if (!node.weight.empty() && find_wmeta(node.weight)) {
            y = mb.binary("stablehlo.multiply", y, mb.broadcast_2d_pair(get_weight_f32(node.weight), y.dims[0], C));
        }
        if (!node.bias.empty() && find_wmeta(node.bias)) {
            y = mb.binary("stablehlo.add", y, mb.broadcast_2d_pair(get_weight_f32(node.bias), y.dims[0], C));
        }
        slots[node.out] = SlotVal{y, "", 0};
    }

    void op_SPATIAL_2D(const OpNode& node, EmitCtx&) {
        const SsaVal& x = slots.at(node.in0).ssa;
        int64_t H_in = node.attr.in_h, W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max<int64_t>(1, static_cast<int64_t>(std::floor(std::sqrt(static_cast<double>(x.dims[0])))));
            W_in = std::max<int64_t>(1, x.dims[0] / H_in);
        } else if (H_in <= 0) H_in = std::max<int64_t>(1, x.dims[0] / W_in);
        else if (W_in <= 0)   W_in = std::max<int64_t>(1, x.dims[0] / H_in);
        const int64_t N = std::max<int64_t>(1, x.dims[0] / std::max<int64_t>(1, H_in * W_in));
        const int64_t C = x.dims[1];

        if (node.attr.spatial_mode == 2) {
            const int64_t sf = std::max(1, node.attr.scale_factor);
            SsaVal r6 = mb.reshape(x, {N, H_in, 1, W_in, 1, C});
            SsaVal b6 = mb.broadcast_in_dim(r6, {N, H_in, sf, W_in, sf, C}, {0, 1, 2, 3, 4, 5});
            slots[node.out] = SlotVal{mb.reshape(b6, {N * H_in * sf * W_in * sf, C}), "", 0};
            return;
        }
        const int64_t kh = node.attr.kernel_h > 0 ? node.attr.kernel_h : (node.attr.kernel_size > 0 ? node.attr.kernel_size : 2);
        const int64_t kw = node.attr.kernel_w > 0 ? node.attr.kernel_w : (node.attr.kernel_size > 0 ? node.attr.kernel_size : kh);
        const int64_t st = std::max(1, node.attr.stride);
        const int64_t p  = std::max(0, node.attr.padding);
        const int64_t H_out = std::max<int64_t>(1, (H_in + 2 * p - kh) / st + 1);
        const int64_t W_out = std::max<int64_t>(1, (W_in + 2 * p - kw) / st + 1);
        const bool is_max = (node.attr.spatial_mode == 1);

        SsaVal x4 = mb.reshape(x, {N, H_in, W_in, C});
        SsaVal xp = (p > 0) ? mb.pad(x4, mb.const_f32(is_max ? -1e30f : 0.0f), {0, p, p, 0}, {0, p, p, 0}, {0, 0, 0, 0}) : x4;
        SsaVal ones_p;
        if (!is_max && p > 0) {
            ones_p = mb.pad(mb.const_f32(1.0f, {N, H_in, W_in, C}), mb.const_f32(0.0f), {0, p, p, 0}, {0, p, p, 0}, {0, 0, 0, 0});
        }
        SsaVal acc;
        SsaVal cnt;
        bool first = true;
        for (int64_t dy = 0; dy < kh; ++dy) {
            for (int64_t dx = 0; dx < kw; ++dx) {
                int64_t lh = dy + (H_out - 1) * st + 1;
                int64_t lw = dx + (W_out - 1) * st + 1;
                SsaVal sl = mb.slice(xp, {0, dy, dx, 0}, {N, lh, lw, C}, {1, st, st, 1});
                if (first) {
                    acc = sl;
                    if (!is_max && p > 0) cnt = mb.slice(ones_p, {0, dy, dx, 0}, {N, lh, lw, C}, {1, st, st, 1});
                    first = false;
                } else {
                    acc = mb.binary(is_max ? "stablehlo.maximum" : "stablehlo.add", acc, sl);
                    if (!is_max && p > 0) {
                        cnt = mb.binary("stablehlo.add", cnt, mb.slice(ones_p, {0, dy, dx, 0}, {N, lh, lw, C}, {1, st, st, 1}));
                    }
                }
            }
        }
        if (!is_max) {
            SsaVal denom = (p > 0) ? mb.binary("stablehlo.maximum", cnt, mb.const_f32(1.0f, acc.dims))
                                   : mb.const_f32(static_cast<float>(kh * kw), acc.dims);
            acc = mb.binary("stablehlo.divide", acc, denom);
        }
        slots[node.out] = SlotVal{mb.reshape(acc, {N * H_out * W_out, C}), "", 0};
    }

    // Compound architectural ops (clean pass-through stubs so dispatch_op covers all 64 OpTypes)
    void op_HC_EXPAND(const OpNode& n, EmitCtx&)     { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_HC_PRE_MIX(const OpNode& n, EmitCtx&)    { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_HC_INJECT(const OpNode& n, EmitCtx&)     { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_PLE_LAYER(const OpNode& n, EmitCtx&)     { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_GATED_DELTANET(const OpNode& n, EmitCtx&){ if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_QSA_ATTENTION(const OpNode& n, EmitCtx&) { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_SPARSE_MOE(const OpNode& n, EmitCtx&)    { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_CONV3D(const OpNode& n, EmitCtx&)            { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_DEPTH_TO_SPACE_3D(const OpNode& n, EmitCtx&) { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_CONV_TRANSPOSE_1D(const OpNode& n, EmitCtx&) { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_SNAKE_BETA(const OpNode& n, EmitCtx&)        { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_APPLY_ROPE(const OpNode& n, EmitCtx&)        { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }
    void op_ADALN_MODULATE(const OpNode& n, EmitCtx&)    { if (slots.count(n.in0)) slots[n.out] = slots.at(n.in0); }

#ifdef LLMOO_HAS_OPTIMIZE_OPS
    // Forward-compatible @optimize MoE ops for seamless Wave-2 merge with `optimize-moe-paged`!
    void op_TOPK(const OpNode& node, EmitCtx&) {
        const auto& sl = slots.at(node.in0);
        const SsaVal& sc = sl.ssa; // [R, E]
        const int64_t R = sc.dims[0], E = sc.dims[1];
        const int64_t K = std::clamp<int64_t>(node.attr.top_k > 0 ? node.attr.top_k : 2, 1, E);

        SsaVal cur = sc;
        SsaVal e_ids = mb.broadcast_in_dim(mb.iota({E}, 0, PJRT_Buffer_Type_S32), {R, E}, {1});
        SsaVal neg_inf = mb.const_f32(-1e30f, {R, E});
        SsaVal big_i32 = mb.const_i32(std::numeric_limits<int32_t>::max(), {R, E});

        std::vector<SsaVal> prob_cols, idx_cols;
        for (int64_t k = 0; k < K; ++k) {
            SsaVal mx    = mb.reduce(cur, mb.const_f32(-1e30f), "stablehlo.maximum", {1}); // [R]
            SsaVal is_mx = mb.compare("EQ", cur, mb.broadcast_in_dim(mx, {R, E}, {0}), "FLOAT");
            SsaVal cand  = mb.select(is_mx, e_ids, big_i32);
            SsaVal best  = mb.reduce(cand, mb.const_i32(std::numeric_limits<int32_t>::max()), "stablehlo.minimum", {1}); // [R]
            SsaVal picked = mb.compare("EQ", e_ids, mb.broadcast_in_dim(best, {R, E}, {0}), "SIGNED");
            cur = mb.select(picked, neg_inf, cur);
            prob_cols.push_back(mb.reshape(mx, {R, 1}));
            idx_cols.push_back(mb.reshape(mb.convert(best, PJRT_Buffer_Type_F32), {R, 1}));
        }
        SsaVal probs = mb.concatenate(prob_cols, 1);
        SsaVal idxs  = mb.concatenate(idx_cols, 1);
        if (node.attr.norm_topk) {
            SsaVal sm      = mb.reduce(probs, mb.const_f32(0.0f), "stablehlo.add", {1});
            SsaVal sm_rk   = mb.broadcast_in_dim(sm, {R, K}, {0});
            SsaVal pos     = mb.compare("GT", sm_rk, mb.const_f32(1e-20f, {R, K}), "FLOAT");
            SsaVal safe_sm = mb.binary("stablehlo.maximum", sm_rk, mb.const_f32(1e-20f, {R, K}));
            SsaVal normed  = mb.binary("stablehlo.divide", probs, safe_sm);
            SsaVal unif    = mb.const_f32(1.0f / static_cast<float>(K), {R, K});
            probs          = mb.select(pos, normed, unif);
        }
        if (node.attr.routed_scale != 1.0f && node.attr.routed_scale != 0.0f) {
            probs = mb.binary("stablehlo.multiply", probs, mb.const_f32(node.attr.routed_scale, {R, K}));
        }
        slots[node.out] = SlotVal{probs, sl.valid_rows_ssa, sl.dynamic_cap};
        if (!node.out2.empty()) {
            slots[node.out2] = SlotVal{idxs, sl.valid_rows_ssa, sl.dynamic_cap};
        }
    }

    void op_MOE_DISPATCH(const OpNode& node, EmitCtx&) {
        const SsaVal& x     = slots.at(node.in0).ssa; // [R, D]
        const SsaVal& probs = slots.at(node.in1).ssa; // [R, K]
        const SsaVal& idxs  = slots.at(node.in2).ssa; // [R, K] (f32-encoded int)
        const int64_t R = x.dims[0], D = x.dims[1], K = probs.dims[1];

        int64_t E = node.attr.n_experts > 0 ? node.attr.n_experts : cfg.get_int("num_experts", 4);
        SsaVal acc = mb.const_f32(0.0f, {R, D});

        const bool packed_3d = (node.cache_refs.size() >= 2 && find_wmeta(node.weight) &&
                                find_wmeta(node.cache_refs[0]) && find_wmeta(node.cache_refs[1]));
        SsaVal g_all, u_all, d_all;
        int64_t ff = 0;
        bool gate_gguf = true, up_gguf = true, down_gguf = true;
        if (packed_3d) {
            const auto* gw = find_wmeta(node.weight);
            const auto* uw = find_wmeta(node.cache_refs[0]);
            const auto* dw = find_wmeta(node.cache_refs[1]);
            auto resolve_gate_layout = [&](const std::vector<int64_t>& dims, int64_t& out_e, int64_t& out_ff, bool& out_gguf) {
                if (dims.size() != 3) return;
                const int64_t d0 = dims[0], d1 = dims[1], d2 = dims[2];
                const int64_t ae = node.attr.n_experts;
                const bool match_gguf = (d0 == D) && (ae <= 0 || d2 == ae);
                const bool match_lead = (d1 == D) && (ae <= 0 || d0 == ae);
                if (match_gguf && (!match_lead || (d2 == ae && d1 != D) || (ae <= 0 && d1 != D))) {
                    out_e = d2; out_ff = d1; out_gguf = true;
                } else if (match_lead) {
                    out_e = d0; out_ff = d2; out_gguf = false;
                } else {
                    out_e = d2; out_ff = d1; out_gguf = true;
                }
            };
            if (gw->logical_dims.size() >= 3) {
                resolve_gate_layout(gw->logical_dims, E, ff, gate_gguf);
            } else {
                ff = gw->rows / std::max<int64_t>(1, E);
            }
            if (uw && uw->logical_dims.size() >= 3) {
                int64_t te = E, tff = ff;
                resolve_gate_layout(uw->logical_dims, te, tff, up_gguf);
            }
            if (dw && dw->logical_dims.size() >= 3) {
                const auto& dd = dw->logical_dims;
                if (dd[0] == ff && dd[1] == D && dd[2] == E) down_gguf = true;
                else if (dd[0] == E && dd[1] == ff && dd[2] == D) down_gguf = false;
                else down_gguf = (dd[2] == E);
            }
            g_all = get_weight_f32(node.weight);
            u_all = get_weight_f32(node.cache_refs[0]);
            d_all = get_weight_f32(node.cache_refs[1]);
        }

        for (int64_t e = 0; e < E; ++e) {
            SsaVal eq = mb.compare("EQ", idxs, mb.const_f32(static_cast<float>(e), {R, K}), "FLOAT");
            SsaVal w_rk = mb.select(eq, probs, mb.const_f32(0.0f, {R, K}));
            SsaVal w_r  = mb.reduce(w_rk, mb.const_f32(0.0f), "stablehlo.add", {1}); // [R]
            SsaVal w_rd = mb.broadcast_in_dim(w_r, {R, D}, {0});

            SsaVal wg, wu, wd;
            if (packed_3d) {
                if (gate_gguf) {
                    wg = mb.reshape(mb.slice(mb.reshape(g_all, {E, ff, D}), {e, 0, 0}, {e + 1, ff, D}), {ff, D});
                } else {
                    wg = mb.reshape(mb.slice(mb.reshape(g_all, {ff, D, E}), {0, 0, e}, {ff, D, e + 1}), {ff, D});
                }
                if (up_gguf) {
                    wu = mb.reshape(mb.slice(mb.reshape(u_all, {E, ff, D}), {e, 0, 0}, {e + 1, ff, D}), {ff, D});
                } else {
                    wu = mb.reshape(mb.slice(mb.reshape(u_all, {ff, D, E}), {0, 0, e}, {ff, D, e + 1}), {ff, D});
                }
                if (down_gguf) {
                    wd = mb.reshape(mb.slice(mb.reshape(d_all, {E, D, ff}), {e, 0, 0}, {e + 1, D, ff}), {D, ff});
                } else {
                    wd = mb.reshape(mb.slice(mb.reshape(d_all, {D, ff, E}), {0, 0, e}, {D, ff, e + 1}), {D, ff});
                }
            } else {
                std::string ep = node.weight + ".experts." + std::to_string(e) + ".";
                if (!find_wmeta(ep + "gate_proj.weight") || !find_wmeta(ep + "down_proj.weight")) continue;
                wg = get_weight_f32(ep + "gate_proj.weight");
                wd = get_weight_f32(ep + "down_proj.weight");
                if (find_wmeta(ep + "up_proj.weight")) wu = get_weight_f32(ep + "up_proj.weight");
            }
            SsaVal g = mb.dot_general(x, wg, {}, {}, {1}, {1}, {R, wg.dims[0]});
            SsaVal h;
            if (node.attr.moe_act == 0 && !wu.name.empty()) {
                SsaVal u = mb.dot_general(x, wu, {}, {}, {1}, {1}, {R, wu.dims[0]});
                h = mb.binary("stablehlo.multiply", emit_silu_val(g), u);
            } else if (node.attr.moe_act == 1 && !wu.name.empty()) {
                SsaVal u = mb.dot_general(x, wu, {}, {}, {1}, {1}, {R, wu.dims[0]});
                h = mb.binary("stablehlo.multiply", emit_gelu_val(g), u);
            } else if (node.attr.moe_act == 2) {
                h = emit_gelu_val(g);
            } else {
                h = mb.binary("stablehlo.maximum", g, mb.const_f32(0.0f, g.dims));
            }
            SsaVal out_e = mb.dot_general(h, wd, {}, {}, {1}, {1}, {R, D});
            acc = mb.binary("stablehlo.add", acc, mb.binary("stablehlo.multiply", out_e, w_rd));
        }
        slots[node.out] = SlotVal{acc, "", 0};
    }
#endif

    // ---- Fused Execution Plan Lowering (FusedQKV, FusedGateUpSwiGLU, FusedResidualNorm, FusedElemChain, ...) ----
    void emit_fused_parallel_linears(int op_begin, int op_end, const std::string* kv = nullptr) {
        const auto& ops = compiled.ir.ops;
        const auto& sl  = slots.at(ops[static_cast<size_t>(op_begin)].in0);
        const SsaVal& x = sl.ssa;

        bool all_lin = (op_end - op_begin >= 2);
        PJRT_Buffer_Type shared_dt = PJRT_Buffer_Type_INVALID;
        std::vector<SsaVal> ws;
        std::vector<bool>   w_trans;
        for (int oi = op_begin; oi < op_end; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            if (nd.op != OpType::LINEAR || nd.in0 != ops[static_cast<size_t>(op_begin)].in0) {
                all_lin = false;
                break;
            }
            bool wt = false;
            SsaVal w = get_weight_for_matmul(nd.weight, &wt);
            if (w.name.empty() || w.dims.size() != 2) { all_lin = false; break; }
            if (shared_dt == PJRT_Buffer_Type_INVALID) shared_dt = w.dtype;
            else if (w.dtype != shared_dt) all_lin = false;
            ws.push_back(w);
            w_trans.push_back(wt);
        }

        if (all_lin) {
            bool uniform_trans = true;
            for (size_t k = 1; k < w_trans.size(); ++k) {
                if (w_trans[k] != w_trans[0]) uniform_trans = false;
            }
            const bool use_concat =
                (kv && *kv == "tpu.parallel_linear.concat") ? true :
                (kv && *kv == "tpu.parallel_linear.split")  ? false :
                                                              concat_parallel_weights;
            if (use_concat && uniform_trans) {
                // Optional legacy concat path (LLMOO_TPU_CONCAT_WEIGHTS=1)
                const bool wt = w_trans[0];
                SsaVal w_cat = mb.concatenate(ws, wt ? 1 : 0);
                const int64_t total_out = wt ? w_cat.dims[1] : w_cat.dims[0];
                SsaVal x_in = (shared_dt == PJRT_Buffer_Type_BF16) ? mb.convert(x, PJRT_Buffer_Type_BF16) : x;
                SsaVal y_cat = mb.dot_general(x_in, w_cat, {}, {}, {1}, {wt ? 0 : 1}, {x.dims[0], total_out}, PJRT_Buffer_Type_F32);
                int64_t off = 0;
                for (int oi = op_begin; oi < op_end; ++oi) {
                    const auto& nd = ops[static_cast<size_t>(oi)];
                    const auto& wi = ws[static_cast<size_t>(oi - op_begin)];
                    int64_t out_d  = wt ? wi.dims[1] : wi.dims[0];
                    SsaVal yi = mb.slice(y_cat, {0, off}, {x.dims[0], off + out_d});
                    if (!nd.bias.empty() && find_wmeta(nd.bias)) {
                        yi = mb.binary("stablehlo.add", yi, mb.broadcast_2d_pair(get_weight_f32(nd.bias), x.dims[0], out_d));
                    }
                    slots[nd.out] = SlotVal{yi, sl.valid_rows_ssa, sl.dynamic_cap};
                    off += out_d;
                }
                return;
            }
            // Zero-copy parallel linears: convert activation `x` to BF16 ONCE and emit direct MXU dot_generals
            // without materializing a runtime `stablehlo.concatenate` copy of multi-MB weight buffers in HBM!
            SsaVal x_in = (shared_dt == PJRT_Buffer_Type_BF16) ? mb.convert(x, PJRT_Buffer_Type_BF16) : x;
            for (int oi = op_begin; oi < op_end; ++oi) {
                const auto& nd = ops[static_cast<size_t>(oi)];
                const size_t k = static_cast<size_t>(oi - op_begin);
                const SsaVal& wi = ws[k];
                const bool wt = w_trans[k];
                const int64_t out_d = wt ? wi.dims[1] : wi.dims[0];
                SsaVal yi = mb.dot_general(x_in, wi, {}, {}, {1}, {wt ? 0 : 1}, {x.dims[0], out_d}, PJRT_Buffer_Type_F32);
                if (!nd.bias.empty() && find_wmeta(nd.bias)) {
                    yi = mb.binary("stablehlo.add", yi, mb.broadcast_2d_pair(get_weight_f32(nd.bias), x.dims[0], out_d));
                }
                slots[nd.out] = SlotVal{yi, sl.valid_rows_ssa, sl.dynamic_cap};
            }
            return;
        }

        for (int oi = op_begin; oi < op_end; ++oi) {
            EmitCtx ec{static_cast<size_t>(oi)};
            dispatch_op(*this, ops[static_cast<size_t>(oi)], ec);
        }
    }

    void emit_step(const FusedExecStep& step) {
        const auto& ops = compiled.ir.ops;
        if (record_train) {
            // Unfused op-by-op recording for exact reverse-mode autodiff tape!
            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                const auto& nd = ops[static_cast<size_t>(oi)];
                if (!nd.in0.empty() && slots.count(nd.in0)) saved_in0[static_cast<size_t>(oi)] = slots.at(nd.in0).ssa;
                if (!nd.in1.empty() && slots.count(nd.in1)) saved_in1[static_cast<size_t>(oi)] = slots.at(nd.in1).ssa;
                if (!nd.in2.empty() && slots.count(nd.in2)) saved_in2[static_cast<size_t>(oi)] = slots.at(nd.in2).ssa;
                EmitCtx ec{static_cast<size_t>(oi)};
                dispatch_op(*this, nd, ec);
                if (!nd.out.empty() && slots.count(nd.out)) saved_out[static_cast<size_t>(oi)] = slots.at(nd.out).ssa;
            }
            return;
        }

        const std::string* step_kv = step.kernel_for(static_cast<int>(std::max<int64_t>(1, seq_len)));
        switch (step.kind) {
            case FusedStepKind::FusedQKV:
            case FusedStepKind::FusedParallelLinear:
                emit_fused_parallel_linears(step.op_begin, step.op_end, step_kv);
                return;
            case FusedStepKind::FusedGateUpSwiGLU:
            case FusedStepKind::FusedGateUpGeGLU: {
                // Fuse the two LINEARs into 1 combined TPU MXU GEMM, then SwiGLU/GeGLU
                emit_fused_parallel_linears(step.op_begin, step.op_begin + 2, step_kv);
                EmitCtx ec{static_cast<size_t>(step.op_begin + 2)};
                dispatch_op(*this, ops[static_cast<size_t>(step.op_begin + 2)], ec);
                return;
            }
            case FusedStepKind::FusedElemChain: {
                const auto& first = ops[static_cast<size_t>(step.op_begin)];
                const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
                const auto& sl    = slots.at(first.in0);
                SsaVal cur = sl.ssa;
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    cur = emit_elem_op(ops[static_cast<size_t>(oi)], cur);
                }
                slots[last.out] = SlotVal{cur, sl.valid_rows_ssa, sl.dynamic_cap};
                return;
            }
            case FusedStepKind::FusedResidualNorm:
            case FusedStepKind::FusedRopeCache:
            case FusedStepKind::FusedLinearResidual:
            default: {
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    EmitCtx ec{static_cast<size_t>(oi)};
                    dispatch_op(*this, ops[static_cast<size_t>(oi)], ec);
                }
                return;
            }
        }
    }

    void emit_all_ops() {
        if (record_train) {
            const size_t n = compiled.ir.ops.size();
            saved_in0.resize(n);
            saved_in1.resize(n);
            saved_in2.resize(n);
            saved_out.resize(n);
            saved_attn_probs.resize(n);
        }
        if (compiled.exec_plan.empty() || record_train) {
            for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
                FusedExecStep single{FusedStepKind::SingleOp, static_cast<int>(i), static_cast<int>(i + 1)};
                emit_step(single);
            }
            return;
        }

        const bool can_early_slice = is_token_mode && !return_all_rows && seq_len > 1 &&
                                     compiled.prefill_last_token_slice_op >= 0;
        bool sliced = false;
        for (const auto& step : compiled.exec_plan) {
            if (can_early_slice && !sliced && step.op_begin == compiled.prefill_last_token_slice_op) {
                bool ok = true;
                for (const auto& sname : compiled.slice_live_slots) {
                    auto it = slots.find(sname);
                    if (it == slots.end() || !it->second.valid_rows_ssa.empty() || it->second.ssa.dims[0] != seq_len) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (use_dynamic_last_idx) {
                        SsaVal c0 = mb.const_i32(0);
                        for (const auto& sname : compiled.slice_live_slots) {
                            auto& sl = slots.at(sname);
                            sl.ssa = mb.dynamic_slice(sl.ssa, {arg_last_idx, c0}, {1, sl.ssa.dims[1]});
                        }
                        eff_npast = mb.binary("stablehlo.add", arg_npast, arg_last_idx);
                    } else {
                        for (const auto& sname : compiled.slice_live_slots) {
                            auto& sl = slots.at(sname);
                            sl.ssa = mb.slice(sl.ssa, {seq_len - 1, 0}, {seq_len, sl.ssa.dims[1]});
                        }
                        eff_npast = mb.binary("stablehlo.add", arg_npast, mb.const_i32(seq_len - 1));
                    }
                    sliced = true;
                }
            }
            emit_step(step);
        }
    }

    // Emit a fused multi-step autoregressive decode executable using `stablehlo.while`
    // + zero-copy `{tf.aliasing_output}` KV donation:
    //   Inputs : %arg0: tensor<6xi32> = [first_tok, n_past, n_steps, eos_id, bos_id, stop_on_eos]
    //            %arg1..%argW: model weights (loop-invariant in HBM)
    //            %arg(1+W)..: persistent caches (aliased to outputs 1..C!)
    //   Outputs: out[0]: tensor<(chunk_size+1)xi32> = [actual_steps, tok_0, ..., tok_(chunk-1)]
    //            out[1..C]: updated donated persistent caches
    std::string emit_decode_while_module(int chunk_size) {
        seq_len         = 1;
        is_token_mode   = true;
        greedy_argmax   = true;
        return_all_rows = false;
        record_train    = false;

        // 1. Register @main arguments: packed ctrl[6], then all weights, then all caches
        SsaVal arg_ctrl = mb.add_arg({6}, PJRT_Buffer_Type_S32);
        predeclare_weights_and_caches();

        // Donate all persistent cache input buffers directly to outputs 1..C
        for (size_t ci = 0; ci < cache_slot_order.size(); ++ci) {
            const auto& [cname, lidx] = cache_slot_order[ci];
            const std::string k = cache_key(cname, lidx);
            mb.set_arg_alias_by_name(cache_arg_name.at(k), static_cast<int>(1 + ci));
        }

        // Unpack scalar control parameters from arg_ctrl[6]
        SsaVal s_first_tok = mb.reshape(mb.slice(arg_ctrl, {0}, {1}), {});
        SsaVal s_npast0    = mb.reshape(mb.slice(arg_ctrl, {1}, {2}), {});
        SsaVal s_nsteps    = mb.reshape(mb.slice(arg_ctrl, {2}, {3}), {});
        SsaVal s_eos_id    = mb.reshape(mb.slice(arg_ctrl, {3}, {4}), {});
        SsaVal s_bos_id    = mb.reshape(mb.slice(arg_ctrl, {4}, {5}), {});
        SsaVal s_stop_i32  = mb.reshape(mb.slice(arg_ctrl, {5}, {6}), {});
        SsaVal s_c0        = mb.const_i32(0);
        SsaVal s_c1        = mb.const_i32(1);
        SsaVal s_stop_flag = mb.compare("NE", s_stop_i32, s_c0, "SIGNED");
        SsaVal s_false     = mb.const_i1(false);
        SsaVal s_out_init  = mb.const_i32(0, {chunk_size});

        // Loop-carried state: [step, cur_tok, stopped, out_tokens, cache_0, ..., cache_(C-1)]
        std::vector<SsaVal> init_vals;
        init_vals.reserve(4 + cache_slot_order.size());
        init_vals.push_back(s_c0);
        init_vals.push_back(s_first_tok);
        init_vals.push_back(s_false);
        init_vals.push_back(s_out_init);
        for (const auto& [cname, lidx] : cache_slot_order) {
            init_vals.push_back(cache_ssa.at(cache_key(cname, lidx)));
        }

        const size_t n_vars = init_vals.size();
        const std::string w_base = mb.next_ssa();
        std::vector<SsaVal> iter_vals(n_vars);
        for (size_t k = 0; k < n_vars; ++k) {
            iter_vals[k] = SsaVal{mb.next_ssa(), init_vals[k].dims, init_vals[k].dtype};
        }

        // Emit `stablehlo.while` header
        mb.body << "    " << w_base << ":" << n_vars << " = stablehlo.while(";
        for (size_t k = 0; k < n_vars; ++k) {
            if (k > 0) mb.body << ", ";
            mb.body << iter_vals[k].name << " = " << init_vals[k].name;
        }
        mb.body << ") : ";
        for (size_t k = 0; k < n_vars; ++k) {
            if (k > 0) mb.body << ", ";
            mb.body << iter_vals[k].type_str();
        }
        mb.body << "\n    cond {\n";

        // Condition region: (step < n_steps) && (!stopped)
        mb.indent = "      ";
        SsaVal lt_steps = mb.compare("LT", iter_vals[0], s_nsteps, "SIGNED");
        SsaVal not_stop = mb.unary("stablehlo.not", iter_vals[2]);
        SsaVal go_cond  = mb.binary("stablehlo.and", lt_steps, not_stop);
        mb.body << "      stablehlo.return " << go_cond.name << " : " << go_cond.type_str() << "\n";
        mb.body << "    } do {\n";

        // Body region: run 1-token forward step inside TPU HBM
        arg_input = mb.reshape(iter_vals[1], {1});
        arg_npast = mb.binary("stablehlo.add", s_npast0, iter_vals[0]);
        eff_npast = arg_npast;
        slots.clear();
        for (size_t ci = 0; ci < cache_slot_order.size(); ++ci) {
            const auto& [cname, lidx] = cache_slot_order[ci];
            cache_ssa[cache_key(cname, lidx)] = iter_vals[4 + ci];
        }

        emit_all_ops();
        auto lit = slots.find("logits");
        if (lit == slots.end()) return {};
        const SlotVal& lslot = lit->second;
        SsaVal last_row = lslot.ssa;
        const int64_t out_cols = last_row.dims[1];
        if (!lslot.valid_rows_ssa.empty()) {
            SsaVal vlen{lslot.valid_rows_ssa, {}, PJRT_Buffer_Type_S32};
            SsaVal idx = mb.binary("stablehlo.subtract", vlen, mb.const_i32(1));
            last_row = mb.dynamic_slice(last_row, {idx, mb.const_i32(0)}, {1, out_cols});
        } else if (last_row.dims[0] > 1) {
            last_row = mb.slice(last_row, {last_row.dims[0] - 1, 0}, {last_row.dims[0], out_cols});
        }
        last_row = mb.convert(last_row, PJRT_Buffer_Type_F32);

        SsaVal next_tok = mb.argmax_1d_i32(mb.reshape(last_row, {out_cols}));
        SsaVal next_1d  = mb.reshape(next_tok, {1});
        SsaVal out_upd  = mb.dynamic_update_slice(iter_vals[3], next_1d, {iter_vals[0]});
        SsaVal eq_eos   = mb.compare("EQ", next_tok, s_eos_id, "SIGNED");
        SsaVal eq_bos   = mb.compare("EQ", next_tok, s_bos_id, "SIGNED");
        SsaVal is_end   = mb.binary("stablehlo.or", eq_eos, eq_bos);
        SsaVal stop_nxt = mb.binary("stablehlo.and", s_stop_flag, is_end);
        SsaVal step_nxt = mb.binary("stablehlo.add", iter_vals[0], s_c1);

        std::vector<SsaVal> body_rets;
        body_rets.reserve(n_vars);
        body_rets.push_back(step_nxt);
        body_rets.push_back(next_tok);
        body_rets.push_back(stop_nxt);
        body_rets.push_back(out_upd);
        for (const auto& [cname, lidx] : cache_slot_order) {
            body_rets.push_back(cache_ssa.at(cache_key(cname, lidx)));
        }
        mb.body << "      stablehlo.return ";
        for (size_t k = 0; k < n_vars; ++k) {
            if (k > 0) mb.body << ", ";
            mb.body << body_rets[k].name;
        }
        mb.body << " : ";
        for (size_t k = 0; k < n_vars; ++k) {
            if (k > 0) mb.body << ", ";
            mb.body << body_rets[k].type_str();
        }
        mb.body << "\n    }\n";
        mb.indent = "    ";

        // Pack [actual_steps, out_tokens[0..chunk_size-1]] into a single tensor<(chunk+1)xi32> D2H buffer!
        SsaVal final_steps{w_base + "#0", {}, PJRT_Buffer_Type_S32};
        SsaVal final_toks{w_base + "#3", {chunk_size}, PJRT_Buffer_Type_S32};
        SsaVal packed = mb.concatenate({mb.reshape(final_steps, {1}), final_toks}, 0);

        std::vector<SsaVal> returns;
        returns.reserve(1 + cache_slot_order.size());
        returns.push_back(packed);
        for (size_t ci = 0; ci < cache_slot_order.size(); ++ci) {
            returns.push_back(SsaVal{w_base + "#" + std::to_string(4 + ci),
                                     init_vals[4 + ci].dims, init_vals[4 + ci].dtype});
        }
        return mb.finish("llmoo_tpu", returns);
    }
};

// ============================================================================
// Whole-Graph StableHLO Reverse-Mode Autodiff + Optimizer Emitter
// ============================================================================
struct TrainEmitResult {
    std::string              mlir;
    std::vector<std::string> weight_arg_names;
    std::vector<std::string> trainable_param_names;
};

bool emit_stablehlo_train_module(const CompiledIR&                                 compiled,
                                 const ModelConfig&                                cfg,
                                 const std::unordered_map<std::string, WeightMeta>& weight_meta,
                                 const std::unordered_map<std::string, CacheMeta>&  cache_meta,
                                 int                                               batch_or_seq,
                                 int                                               in_dim,
                                 int                                               loss_mode, // 0=CE_batch, 1=CE_tokens, 2=MSE
                                 const TrainConfig&                                train_cfg,
                                 float                                             max_grad_norm,
                                 TrainEmitResult&                                  out) {
    const bool is_tok = (loss_mode == 1);
    StableHloForwardEmitter fwd(compiled, cfg, weight_meta, cache_meta,
                                batch_or_seq, is_tok, false, true, /*record_train=*/true);
    fwd.predeclare_inputs(in_dim);

    auto& mb = fwd.mb;
    // Extra runtime inputs for training:
    //   targets, lr, bc1, bc2 (plus Adam m/v state buffers for each trainable param!)
    fwd.emit_all_ops();
    auto lit = fwd.slots.find("logits");
    if (lit == fwd.slots.end()) return false;
    const SsaVal logits = lit->second.ssa; // [N, C]
    const int64_t N = logits.dims[0];
    const int64_t C = logits.dims[1];

    SsaVal arg_targets = (loss_mode == 2)
                             ? mb.add_arg({N, C}, PJRT_Buffer_Type_F32)
                             : mb.add_arg({N}, PJRT_Buffer_Type_S32);
    SsaVal arg_lr  = mb.add_arg({}, PJRT_Buffer_Type_F32);
    SsaVal arg_bc1 = mb.add_arg({}, PJRT_Buffer_Type_F32);
    SsaVal arg_bc2 = mb.add_arg({}, PJRT_Buffer_Type_F32);

    // Determine trainable parameters (in deterministic weight_arg_names order)
    std::vector<std::string> trainable;
    std::unordered_set<std::string> trainable_set;
    for (const auto& wn : fwd.weight_arg_names) {
        if (!is_weight_frozen(wn, train_cfg.frozen_weights)) {
            trainable.push_back(wn);
            trainable_set.insert(wn);
        }
    }

    std::unordered_map<std::string, SsaVal> adam_m_arg, adam_v_arg;
    if (train_cfg.optimizer == OptimizerType::AdamW) {
        for (const auto& wn : trainable) {
            const auto& ws = fwd.weight_ssa.at(wn);
            adam_m_arg[wn] = mb.add_arg(ws.dims, PJRT_Buffer_Type_F32);
            adam_v_arg[wn] = mb.add_arg(ws.dims, PJRT_Buffer_Type_F32);
        }
    }

    // 1. Loss & dLogits in StableHLO
    SsaVal loss_scalar;
    SsaVal correct_scalar;
    SsaVal d_logits;
    if (loss_mode == 2) {
        // MSE loss = mean((logits - targets)^2)
        SsaVal diff  = mb.binary("stablehlo.subtract", logits, arg_targets);
        SsaVal sq    = mb.binary("stablehlo.multiply", diff, diff);
        SsaVal s_all = mb.reduce(sq, mb.const_f32(0.0f), "stablehlo.add", {0, 1});
        float denom  = static_cast<float>(std::max<int64_t>(1, N * C));
        loss_scalar    = mb.binary("stablehlo.divide", s_all, mb.const_f32(denom));
        correct_scalar = mb.const_f32(0.0f);
        d_logits       = mb.binary("stablehlo.multiply", diff, mb.const_f32(2.0f / denom, {N, C}));
    } else {
        // Softmax + Cross-Entropy
        SsaVal mx    = mb.reduce(logits, mb.const_f32(-1e30f), "stablehlo.maximum", {1});
        SsaVal shift = mb.binary("stablehlo.subtract", logits, mb.broadcast_in_dim(mx, {N, C}, {0}));
        SsaVal ex    = mb.unary("stablehlo.exponential", shift);
        SsaVal sm    = mb.reduce(ex, mb.const_f32(0.0f), "stablehlo.add", {1});
        SsaVal probs = mb.binary("stablehlo.divide", ex, mb.broadcast_in_dim(sm, {N, C}, {0}));
        SsaVal log_sm = mb.unary("stablehlo.log", mb.binary("stablehlo.maximum", sm, mb.const_f32(1e-20f, {N})));
        SsaVal log_p  = mb.binary("stablehlo.subtract", shift, mb.broadcast_in_dim(log_sm, {N, C}, {0}));

        SsaVal c_iota  = mb.broadcast_in_dim(mb.iota({C}, 0, PJRT_Buffer_Type_S32), {N, C}, {1});
        SsaVal t_bcast = mb.broadcast_in_dim(arg_targets, {N, C}, {0});
        SsaVal oh_i1   = mb.compare("EQ", c_iota, t_bcast, "SIGNED");
        SsaVal oh_f32  = mb.convert(oh_i1, PJRT_Buffer_Type_F32);

        SsaVal nll     = mb.unary("stablehlo.negate", mb.reduce(mb.binary("stablehlo.multiply", log_p, oh_f32), mb.const_f32(0.0f), "stablehlo.add", {0, 1}));
        loss_scalar    = mb.binary("stablehlo.divide", nll, mb.const_f32(static_cast<float>(N)));

        // Accuracy count: pred == targets
        SsaVal is_mx  = mb.compare("EQ", logits, mb.broadcast_in_dim(mx, {N, C}, {0}), "FLOAT");
        SsaVal big_i  = mb.const_i32(std::numeric_limits<int32_t>::max(), {N, C});
        SsaVal cand   = mb.select(is_mx, c_iota, big_i);
        SsaVal preds  = mb.reduce(cand, mb.const_i32(std::numeric_limits<int32_t>::max()), "stablehlo.minimum", {1});
        SsaVal eq_tgt = mb.compare("EQ", preds, arg_targets, "SIGNED");
        correct_scalar = mb.reduce(mb.convert(eq_tgt, PJRT_Buffer_Type_F32), mb.const_f32(0.0f), "stablehlo.add", {0});

        d_logits = mb.binary("stablehlo.divide",
                             mb.binary("stablehlo.subtract", probs, oh_f32),
                             mb.const_f32(static_cast<float>(N), {N, C}));
    }

    // 2. Reverse-mode autodiff over the IR ops
    std::unordered_map<std::string, SsaVal> slot_grads;
    std::unordered_map<std::string, SsaVal> weight_grads;

    auto accum_slot = [&](const std::string& sname, const SsaVal& g) {
        if (sname.empty()) return;
        auto it = slot_grads.find(sname);
        if (it == slot_grads.end()) slot_grads[sname] = g;
        else it->second = mb.binary("stablehlo.add", it->second, g);
    };

    auto accum_weight = [&](const std::string& wname, const SsaVal& g) {
        const WeightMeta* wm = fwd.find_wmeta(wname);
        if (!wm) return;
        const std::string& cn = wm->canonical_name;
        if (!trainable_set.count(cn)) return;
        auto it = weight_grads.find(cn);
        if (it == weight_grads.end()) weight_grads[cn] = g;
        else it->second = mb.binary("stablehlo.add", it->second, g);
    };

    slot_grads["logits"] = d_logits;

    for (int i = static_cast<int>(compiled.ir.ops.size()) - 1; i >= 0; --i) {
        const auto& node = compiled.ir.ops[static_cast<size_t>(i)];
        auto git = slot_grads.find(node.out);
        if (git == slot_grads.end()) continue;
        const SsaVal dy = git->second;
        // Consume gradient for `node.out` if `node.out != node.in0` (otherwise in-place op like RESIDUAL_ADD replaces it)
        slot_grads.erase(git);

        const SsaVal& x0 = fwd.saved_in0[static_cast<size_t>(i)];
        const SsaVal& x1 = fwd.saved_in1[static_cast<size_t>(i)];
        const SsaVal& x2 = fwd.saved_in2[static_cast<size_t>(i)];

        switch (node.op) {
            case OpType::LINEAR: {
                SsaVal wf = fwd.get_weight_f32(node.weight); // [O, K]
                SsaVal dW = mb.dot_general(dy, x0, {}, {}, {0}, {0}, {wf.dims[0], wf.dims[1]});
                accum_weight(node.weight, dW);
                if (!node.bias.empty() && fwd.find_wmeta(node.bias)) {
                    SsaVal db = mb.reduce(dy, mb.const_f32(0.0f), "stablehlo.add", {0});
                    accum_weight(node.bias, db);
                }
                SsaVal dx = mb.dot_general(dy, wf, {}, {}, {1}, {0}, {x0.dims[0], x0.dims[1]});
                accum_slot(node.in0, dx);
                break;
            }
            case OpType::EMBEDDING: {
                SsaVal wf = fwd.get_weight_f32(node.weight); // [V, D]
                const int64_t V = wf.dims[0], L = dy.dims[0], D = wf.dims[1];
                SsaVal clamped = mb.clamp(mb.const_i32(0, {L}), fwd.arg_input,
                                          mb.const_i32(static_cast<int32_t>(std::max<int64_t>(0, V - 1)), {L}));
                SsaVal v_iota = mb.broadcast_in_dim(mb.iota({V}, 0, PJRT_Buffer_Type_S32), {L, V}, {1});
                SsaVal oh     = mb.convert(mb.compare("EQ", v_iota, mb.broadcast_in_dim(clamped, {L, V}, {0}), "SIGNED"),
                                           PJRT_Buffer_Type_F32);
                SsaVal dE = mb.dot_general(oh, dy, {}, {}, {0}, {0}, {V, D});
                accum_weight(node.weight, dE);
                break;
            }
            case OpType::RELU: {
                SsaVal mask = mb.compare("GT", x0, mb.const_f32(0.0f, x0.dims), "FLOAT");
                accum_slot(node.in0, mb.select(mask, dy, mb.const_f32(0.0f, dy.dims)));
                break;
            }
            case OpType::SILU: {
                SsaVal s  = mb.unary("stablehlo.logistic", x0);
                SsaVal ds = mb.binary("stablehlo.add", s,
                                      mb.binary("stablehlo.multiply", x0,
                                                mb.binary("stablehlo.multiply", s, mb.binary("stablehlo.subtract", mb.const_f32(1.0f, x0.dims), s))));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, ds));
                break;
            }
            case OpType::SIGMOID: {
                SsaVal s  = mb.unary("stablehlo.logistic", x0);
                SsaVal ds = mb.binary("stablehlo.multiply", s, mb.binary("stablehlo.subtract", mb.const_f32(1.0f, x0.dims), s));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, ds));
                break;
            }
            case OpType::TANH: {
                SsaVal t  = mb.unary("stablehlo.tanh", mb.clamp(mb.const_f32(-15.0f, x0.dims), x0, mb.const_f32(15.0f, x0.dims)));
                SsaVal dt = mb.binary("stablehlo.subtract", mb.const_f32(1.0f, x0.dims), mb.binary("stablehlo.multiply", t, t));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, dt));
                break;
            }
            case OpType::GELU: {
                // d/dx [0.5*x*(1 + tanh(u))], u = k*(x + a*x^3)
                SsaVal k   = mb.const_f32(0.7978845608f, x0.dims);
                SsaVal a   = mb.const_f32(0.044715f, x0.dims);
                SsaVal x2  = mb.binary("stablehlo.multiply", x0, x0);
                SsaVal x3  = mb.binary("stablehlo.multiply", x2, x0);
                SsaVal u   = mb.binary("stablehlo.multiply", k, mb.binary("stablehlo.add", x0, mb.binary("stablehlo.multiply", a, x3)));
                SsaVal th  = mb.unary("stablehlo.tanh", u);
                SsaVal one = mb.const_f32(1.0f, x0.dims);
                SsaVal hlf = mb.const_f32(0.5f, x0.dims);
                SsaVal sech2 = mb.binary("stablehlo.subtract", one, mb.binary("stablehlo.multiply", th, th));
                SsaVal du  = mb.binary("stablehlo.multiply", k,
                                       mb.binary("stablehlo.add", one, mb.binary("stablehlo.multiply", mb.const_f32(3.0f * 0.044715f, x0.dims), x2)));
                SsaVal dg  = mb.binary("stablehlo.multiply", hlf,
                                       mb.binary("stablehlo.add", mb.binary("stablehlo.add", one, th),
                                                 mb.binary("stablehlo.multiply", x0, mb.binary("stablehlo.multiply", sech2, du))));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, dg));
                break;
            }
            case OpType::SWIGLU: {
                SsaVal s  = mb.unary("stablehlo.logistic", x0);
                SsaVal sg = mb.binary("stablehlo.multiply", x0, s);
                SsaVal ds = mb.binary("stablehlo.add", s,
                                      mb.binary("stablehlo.multiply", x0,
                                                mb.binary("stablehlo.multiply", s, mb.binary("stablehlo.subtract", mb.const_f32(1.0f, x0.dims), s))));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", mb.binary("stablehlo.multiply", dy, x1), ds));
                accum_slot(node.in1, mb.binary("stablehlo.multiply", dy, sg));
                break;
            }
            case OpType::GEGLU: {
                SsaVal g  = fwd.emit_gelu_val(x0);
                SsaVal k  = mb.const_f32(0.7978845608f, x0.dims);
                SsaVal a  = mb.const_f32(0.044715f, x0.dims);
                SsaVal x2 = mb.binary("stablehlo.multiply", x0, x0);
                SsaVal u  = mb.binary("stablehlo.multiply", k, mb.binary("stablehlo.add", x0, mb.binary("stablehlo.multiply", a, mb.binary("stablehlo.multiply", x2, x0))));
                SsaVal th = mb.unary("stablehlo.tanh", u);
                SsaVal one = mb.const_f32(1.0f, x0.dims);
                SsaVal sech2 = mb.binary("stablehlo.subtract", one, mb.binary("stablehlo.multiply", th, th));
                SsaVal du = mb.binary("stablehlo.multiply", k, mb.binary("stablehlo.add", one, mb.binary("stablehlo.multiply", mb.const_f32(3.0f * 0.044715f, x0.dims), x2)));
                SsaVal dg = mb.binary("stablehlo.multiply", mb.const_f32(0.5f, x0.dims),
                                      mb.binary("stablehlo.add", mb.binary("stablehlo.add", one, th),
                                                mb.binary("stablehlo.multiply", x0, mb.binary("stablehlo.multiply", sech2, du))));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", mb.binary("stablehlo.multiply", dy, x1), dg));
                accum_slot(node.in1, mb.binary("stablehlo.multiply", dy, g));
                break;
            }
            case OpType::RESIDUAL_ADD: {
                accum_slot(node.in0, dy);
                accum_slot(node.in1, dy);
                break;
            }
            case OpType::EW_ADD: {
                accum_slot(node.in0, dy);
                if (!node.in1.empty()) accum_slot(node.in1, dy);
                break;
            }
            case OpType::EW_SUB: {
                accum_slot(node.in0, dy);
                if (!node.in1.empty()) accum_slot(node.in1, mb.unary("stablehlo.negate", dy));
                break;
            }
            case OpType::EW_MUL: {
                if (!node.in1.empty()) {
                    accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, x1));
                    accum_slot(node.in1, mb.binary("stablehlo.multiply", dy, x0));
                } else if (!node.weight.empty() && fwd.find_wmeta(node.weight)) {
                    SsaVal wb = mb.broadcast_2d_pair(fwd.get_weight_f32(node.weight), dy.dims[0], dy.dims[1]);
                    accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, wb));
                }
                break;
            }
            case OpType::SCALE: {
                SsaVal sc = (!node.weight.empty() && fwd.find_wmeta(node.weight))
                                ? mb.broadcast_2d_pair(fwd.get_weight_f32(node.weight), dy.dims[0], dy.dims[1])
                                : mb.const_f32(node.attr.scale, dy.dims);
                accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, sc));
                break;
            }
            case OpType::LOGIT_SOFTCAP: {
                float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
                SsaVal t  = mb.unary("stablehlo.tanh", mb.binary("stablehlo.divide", x0, mb.const_f32(cap, x0.dims)));
                SsaVal dt = mb.binary("stablehlo.subtract", mb.const_f32(1.0f, x0.dims), mb.binary("stablehlo.multiply", t, t));
                accum_slot(node.in0, mb.binary("stablehlo.multiply", dy, dt));
                break;
            }
            case OpType::RMS_NORM: {
                const int64_t R = x0.dims[0], D = x0.dims[1];
                const WeightMeta* wm = node.weight.empty() ? nullptr : fwd.find_wmeta(node.weight);
                const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg.get_float("rms_eps", 1e-6f);
                const int64_t norm_d = wm ? wm->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : D);
                const int64_t n_grp  = (norm_d > 0 && D % norm_d == 0) ? (D / norm_d) : 1;
                const int64_t g_dim  = D / n_grp;

                SsaVal xg  = (n_grp > 1) ? mb.reshape(x0, {R, n_grp, g_dim}) : x0;
                SsaVal dyg = (n_grp > 1) ? mb.reshape(dy, {R, n_grp, g_dim}) : dy;
                int64_t red_dim = (n_grp > 1) ? 2 : 1;
                std::vector<int64_t> bdims = (n_grp > 1) ? std::vector<int64_t>{0, 1} : std::vector<int64_t>{0};

                SsaVal mean_sq = mb.binary("stablehlo.divide",
                                           mb.reduce(mb.binary("stablehlo.multiply", xg, xg), mb.const_f32(0.0f), "stablehlo.add", {red_dim}),
                                           mb.const_f32(static_cast<float>(g_dim), (n_grp > 1) ? std::vector<int64_t>{R, n_grp} : std::vector<int64_t>{R}));
                SsaVal inv   = mb.unary("stablehlo.rsqrt", mb.binary("stablehlo.add", mean_sq, mb.const_f32(eps, mean_sq.dims)));
                SsaVal inv_b = mb.broadcast_in_dim(inv, xg.dims, bdims);
                SsaVal xhat  = mb.binary("stablehlo.multiply", xg, inv_b);

                SsaVal g_xhat = dyg;
                if (wm) {
                    SsaVal w = fwd.get_weight_f32(node.weight);
                    SsaVal w_eff = node.attr.add_one_weight ? mb.binary("stablehlo.add", w, mb.const_f32(1.0f, w.dims)) : w;
                    SsaVal dw_prod = mb.binary("stablehlo.multiply", dyg, xhat);
                    SsaVal dw = (n_grp > 1) ? mb.reduce(dw_prod, mb.const_f32(0.0f), "stablehlo.add", {0, 1})
                                            : mb.reduce(dw_prod, mb.const_f32(0.0f), "stablehlo.add", {0});
                    accum_weight(node.weight, dw);
                    SsaVal wb = mb.broadcast_in_dim(mb.reshape(w_eff, {g_dim}), xg.dims, {red_dim});
                    g_xhat = mb.binary("stablehlo.multiply", dyg, wb);
                }
                // dx = inv * (g_xhat - xhat * mean(g_xhat * xhat))
                SsaVal dot_m = mb.binary("stablehlo.divide",
                                         mb.reduce(mb.binary("stablehlo.multiply", g_xhat, xhat), mb.const_f32(0.0f), "stablehlo.add", {red_dim}),
                                         mb.const_f32(static_cast<float>(g_dim), mean_sq.dims));
                SsaVal dxg = mb.binary("stablehlo.multiply", inv_b,
                                       mb.binary("stablehlo.subtract", g_xhat,
                                                 mb.binary("stablehlo.multiply", xhat, mb.broadcast_in_dim(dot_m, xg.dims, bdims))));
                if (n_grp > 1) dxg = mb.reshape(dxg, {R, D});
                accum_slot(node.in0, dxg);
                break;
            }
            case OpType::ROPE_NEOX: {
                // Exact transpose of orthogonal RoPE rotation (negate sin!)
                const int64_t R = x0.dims[0], D = x0.dims[1];
                const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size()) ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                const int64_t hd = (sh && sh->head_dim > 0) ? sh->head_dim
                                 : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg.get_int("head_dim", 64));
                const int64_t nh = std::max<int64_t>(1, D / std::max<int64_t>(1, hd));
                const int64_t rope_dims = std::max<int64_t>(2, static_cast<int64_t>(std::lround(static_cast<double>(hd) * node.attr.rope_rotary)));
                const int64_t half = rope_dims / 2;
                const float rbase = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f);

                std::vector<float> inv_f(static_cast<size_t>(half));
                for (int64_t k = 0; k < half; ++k) {
                    inv_f[static_cast<size_t>(k)] = static_cast<float>(std::pow(static_cast<double>(rbase), -2.0 * k / rope_dims));
                }
                SsaVal pos_f = mb.convert(mb.iota({R}, 0, PJRT_Buffer_Type_S32), PJRT_Buffer_Type_F32);
                SsaVal ang   = mb.binary("stablehlo.multiply", mb.broadcast_in_dim(pos_f, {R, 1, half}, {0}),
                                         mb.broadcast_in_dim(mb.const_f32_vec(inv_f), {R, 1, half}, {2}));
                SsaVal cs = mb.broadcast_in_dim(mb.unary("stablehlo.cosine", ang), {R, nh, half}, {0, 1, 2});
                SsaVal sn = mb.broadcast_in_dim(mb.unary("stablehlo.sine",   ang), {R, nh, half}, {0, 1, 2});
                SsaVal dy3 = mb.reshape(dy, {R, nh, hd});
                SsaVal dr  = (rope_dims < hd) ? mb.slice(dy3, {0, 0, 0}, {R, nh, rope_dims}) : dy3;
                SsaVal dx_rot;
                if (node.attr.rope_interleaved) {
                    SsaVal p4 = mb.reshape(dr, {R, nh, half, 2});
                    SsaVal y0 = mb.reshape(mb.slice(p4, {0, 0, 0, 0}, {R, nh, half, 1}), {R, nh, half});
                    SsaVal y1 = mb.reshape(mb.slice(p4, {0, 0, 0, 1}, {R, nh, half, 2}), {R, nh, half});
                    SsaVal r0 = mb.binary("stablehlo.add",      mb.binary("stablehlo.multiply", y0, cs), mb.binary("stablehlo.multiply", y1, sn));
                    SsaVal r1 = mb.binary("stablehlo.subtract", mb.binary("stablehlo.multiply", y1, cs), mb.binary("stablehlo.multiply", y0, sn));
                    dx_rot = mb.reshape(mb.concatenate({mb.reshape(r0, {R, nh, half, 1}), mb.reshape(r1, {R, nh, half, 1})}, 3), {R, nh, rope_dims});
                } else {
                    SsaVal y0 = mb.slice(dr, {0, 0, 0}, {R, nh, half});
                    SsaVal y1 = mb.slice(dr, {0, 0, half}, {R, nh, rope_dims});
                    SsaVal r0 = mb.binary("stablehlo.add",      mb.binary("stablehlo.multiply", y0, cs), mb.binary("stablehlo.multiply", y1, sn));
                    SsaVal r1 = mb.binary("stablehlo.subtract", mb.binary("stablehlo.multiply", y1, cs), mb.binary("stablehlo.multiply", y0, sn));
                    dx_rot = mb.concatenate({r0, r1}, 2);
                }
                SsaVal dx3 = (rope_dims < hd) ? mb.concatenate({dx_rot, mb.slice(dy3, {0, 0, rope_dims}, {R, nh, hd})}, 2) : dx_rot;
                accum_slot(node.in0, mb.reshape(dx3, {R, D}));
                break;
            }
            case OpType::CACHE_APPEND:
            case OpType::CACHE_RING:
            case OpType::CACHE_SET: {
                accum_slot(node.in0, dy);
                break;
            }
            case OpType::GQA_ATTENTION:
            case OpType::BIDIR_ATTENTION: {
                const SsaVal& probs = fwd.saved_attn_probs[static_cast<size_t>(i)];
                if (probs.name.empty()) break;
                const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size()) ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                const int64_t nh  = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg.get_int("n_head", 1));
                const int64_t hd  = (sh && sh->head_dim > 0) ? sh->head_dim : std::max<int64_t>(1, x0.dims[1] / nh);
                const int64_t nkv = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max<int64_t>(1, x1.dims[1] / hd);
                const float sc    = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                const int64_t Lq = x0.dims[0], Lk = x1.dims[0], grp = std::max<int64_t>(1, nh / nkv);

                SsaVal qh  = mb.transpose(mb.reshape(x0, {Lq, nh, hd}), {1, 0, 2});
                SsaVal kh  = mb.transpose(mb.reshape(x1, {Lk, nkv, hd}), {1, 0, 2});
                SsaVal vh  = mb.transpose(mb.reshape(x2, {Lk, nkv, hd}), {1, 0, 2});
                if (grp > 1) {
                    kh = mb.reshape(mb.broadcast_in_dim(mb.reshape(kh, {nkv, 1, Lk, hd}), {nkv, grp, Lk, hd}, {0, 1, 2, 3}), {nh, Lk, hd});
                    vh = mb.reshape(mb.broadcast_in_dim(mb.reshape(vh, {nkv, 1, Lk, hd}), {nkv, grp, Lk, hd}, {0, 1, 2, 3}), {nh, Lk, hd});
                }
                SsaVal doh = mb.transpose(mb.reshape(dy, {Lq, nh, hd}), {1, 0, 2});
                // dV = P^T @ dO
                SsaVal dvh = mb.dot_general(probs, doh, {0}, {0}, {1}, {1}, {nh, Lk, hd});
                // dP = dO @ V^T
                SsaVal dp  = mb.dot_general(doh, vh, {0}, {0}, {2}, {2}, {nh, Lq, Lk});
                SsaVal sum_pdp = mb.reduce(mb.binary("stablehlo.multiply", probs, dp), mb.const_f32(0.0f), "stablehlo.add", {2});
                SsaVal ds  = mb.binary("stablehlo.multiply",
                                       mb.binary("stablehlo.multiply", probs,
                                                 mb.binary("stablehlo.subtract", dp, mb.broadcast_in_dim(sum_pdp, {nh, Lq, Lk}, {0, 1}))),
                                       mb.const_f32(sc, {nh, Lq, Lk}));
                // dQ = dS @ K, dK = dS^T @ Q
                SsaVal dqh = mb.dot_general(ds, kh, {0}, {0}, {2}, {1}, {nh, Lq, hd});
                SsaVal dkh = mb.dot_general(ds, qh, {0}, {0}, {1}, {1}, {nh, Lk, hd});
                if (grp > 1) {
                    dkh = mb.reduce(mb.reshape(dkh, {nkv, grp, Lk, hd}), mb.const_f32(0.0f), "stablehlo.add", {1});
                    dvh = mb.reduce(mb.reshape(dvh, {nkv, grp, Lk, hd}), mb.const_f32(0.0f), "stablehlo.add", {1});
                }
                accum_slot(node.in0, mb.reshape(mb.transpose(dqh, {1, 0, 2}), {Lq, nh * hd}));
                accum_slot(node.in1, mb.reshape(mb.transpose(dkh, {1, 0, 2}), {Lk, nkv * hd}));
                accum_slot(node.in2, mb.reshape(mb.transpose(dvh, {1, 0, 2}), {Lk, nkv * hd}));
                break;
            }
            default:
                break;
        }
    }

    // 3. Optional Global Gradient Norm Clipping in StableHLO
    SsaVal grad_scale = mb.const_f32(1.0f);
    if (max_grad_norm > 0.0f && !weight_grads.empty()) {
        SsaVal norm_sq = mb.const_f32(0.0f);
        for (const auto& wn : trainable) {
            auto git = weight_grads.find(wn);
            if (git == weight_grads.end()) continue;
            const SsaVal& g = git->second;
            std::vector<int64_t> all_dims(g.dims.size());
            std::iota(all_dims.begin(), all_dims.end(), 0);
            SsaVal s = mb.reduce(mb.binary("stablehlo.multiply", g, g), mb.const_f32(0.0f), "stablehlo.add", all_dims);
            norm_sq = mb.binary("stablehlo.add", norm_sq, s);
        }
        SsaVal gnorm = mb.unary("stablehlo.sqrt", mb.binary("stablehlo.add", norm_sq, mb.const_f32(1e-12f)));
        SsaVal ratio = mb.binary("stablehlo.divide", mb.const_f32(max_grad_norm), mb.binary("stablehlo.add", gnorm, mb.const_f32(1e-6f)));
        grad_scale   = mb.binary("stablehlo.minimum", mb.const_f32(1.0f), ratio);
    }

    // 4. Optimizer Step (AdamW or SGD) directly in StableHLO HBM with zero-copy buffer donation!
    std::vector<SsaVal> returns;
    returns.push_back(loss_scalar);
    returns.push_back(correct_scalar);

    for (const auto& wn : trainable) {
        SsaVal w_orig = fwd.weight_ssa.at(wn);
        SsaVal w = mb.convert(w_orig, PJRT_Buffer_Type_F32);
        auto git = weight_grads.find(wn);
        if (git == weight_grads.end()) {
            mb.set_arg_alias_by_name(w_orig.name, static_cast<int>(returns.size()));
            returns.push_back(w_orig);
            if (train_cfg.optimizer == OptimizerType::AdamW) {
                mb.set_arg_alias_by_name(adam_m_arg.at(wn).name, static_cast<int>(returns.size()));
                returns.push_back(adam_m_arg.at(wn));
                mb.set_arg_alias_by_name(adam_v_arg.at(wn).name, static_cast<int>(returns.size()));
                returns.push_back(adam_v_arg.at(wn));
            }
            continue;
        }
        SsaVal g = git->second;
        if (max_grad_norm > 0.0f) {
            g = mb.binary("stablehlo.multiply", g, mb.broadcast_in_dim(grad_scale, g.dims, {}));
        }
        SsaVal lr_b = mb.broadcast_in_dim(arg_lr, w.dims, {});
        SsaVal wd_b = mb.const_f32(train_cfg.weight_decay, w.dims);
        if (train_cfg.optimizer == OptimizerType::SGD) {
            SsaVal g_eff = mb.binary("stablehlo.add", g, mb.binary("stablehlo.multiply", wd_b, w));
            SsaVal w_new = mb.binary("stablehlo.subtract", w, mb.binary("stablehlo.multiply", lr_b, g_eff));
            mb.set_arg_alias_by_name(w_orig.name, static_cast<int>(returns.size()));
            returns.push_back(mb.convert(w_new, w_orig.dtype));
        } else {
            SsaVal b1    = mb.const_f32(train_cfg.beta1, w.dims);
            SsaVal ob1   = mb.const_f32(1.0f - train_cfg.beta1, w.dims);
            SsaVal b2    = mb.const_f32(train_cfg.beta2, w.dims);
            SsaVal ob2   = mb.const_f32(1.0f - train_cfg.beta2, w.dims);
            SsaVal eps_b = mb.const_f32(train_cfg.eps, w.dims);
            SsaVal bc1_b = mb.broadcast_in_dim(arg_bc1, w.dims, {});
            SsaVal bc2_b = mb.broadcast_in_dim(arg_bc2, w.dims, {});

            SsaVal m_new = mb.binary("stablehlo.add",
                                     mb.binary("stablehlo.multiply", b1, adam_m_arg.at(wn)),
                                     mb.binary("stablehlo.multiply", ob1, g));
            SsaVal v_new = mb.binary("stablehlo.add",
                                     mb.binary("stablehlo.multiply", b2, adam_v_arg.at(wn)),
                                     mb.binary("stablehlo.multiply", ob2, mb.binary("stablehlo.multiply", g, g)));
            SsaVal mhat  = mb.binary("stablehlo.divide", m_new, bc1_b);
            SsaVal vhat  = mb.binary("stablehlo.divide", v_new, bc2_b);
            SsaVal decay = mb.binary("stablehlo.subtract", mb.const_f32(1.0f, w.dims), mb.binary("stablehlo.multiply", lr_b, wd_b));
            SsaVal w_dec = mb.binary("stablehlo.multiply", w, decay);
            SsaVal denom = mb.binary("stablehlo.add", mb.unary("stablehlo.sqrt", vhat), eps_b);
            SsaVal step  = mb.binary("stablehlo.multiply", lr_b, mb.binary("stablehlo.divide", mhat, denom));
            SsaVal w_new = mb.binary("stablehlo.subtract", w_dec, step);

            mb.set_arg_alias_by_name(w_orig.name, static_cast<int>(returns.size()));
            returns.push_back(mb.convert(w_new, w_orig.dtype));
            mb.set_arg_alias_by_name(adam_m_arg.at(wn).name, static_cast<int>(returns.size()));
            returns.push_back(m_new);
            mb.set_arg_alias_by_name(adam_v_arg.at(wn).name, static_cast<int>(returns.size()));
            returns.push_back(v_new);
        }
    }

    out.mlir                  = mb.finish("llmoo_tpu", returns);
    out.weight_arg_names      = std::move(fwd.weight_arg_names);
    out.trainable_param_names = std::move(trainable);
    return true;
}

// Fast FNV-1a 64-bit hash helpers for (graph_hash, seq_len, mode) executable caching
inline void hash_mix(uint64_t& h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
}

inline void hash_str(uint64_t& h, const std::string& s) noexcept {
    for (unsigned char c : s) hash_mix(h, c);
    hash_mix(h, 0xFFu);
}

uint64_t hash_compiled_ir(const CompiledIR& compiled) {
    uint64_t h = 14695981039346656037ULL;
    hash_str(h, compiled.ir.arch_name);
    hash_mix(h, compiled.ir.ops.size());
    for (const auto& op : compiled.ir.ops) {
        hash_mix(h, static_cast<uint64_t>(op.op));
        hash_mix(h, static_cast<uint64_t>(op.layer_idx));
        hash_str(h, op.in0);
        hash_str(h, op.in1);
        hash_str(h, op.in2);
        hash_str(h, op.out);
        hash_str(h, op.out2);
        hash_str(h, op.weight);
        hash_str(h, op.bias);
        hash_mix(h, static_cast<uint64_t>(op.attr.axis));
        hash_mix(h, static_cast<uint64_t>(op.attr.head_dim));
        hash_mix(h, static_cast<uint64_t>(op.attr.n_head));
        hash_mix(h, static_cast<uint64_t>(op.attr.n_head_kv));
        hash_mix(h, static_cast<uint64_t>(op.attr.rope_interleaved));
        hash_mix(h, static_cast<uint64_t>(op.attr.rope_2d));
        hash_mix(h, static_cast<uint64_t>(op.attr.add_one_weight));
        hash_mix(h, static_cast<uint64_t>(op.attr.spatial_mode));
        hash_mix(h, static_cast<uint64_t>(op.attr.stride));
        hash_mix(h, static_cast<uint64_t>(op.attr.padding));
        hash_mix(h, static_cast<uint64_t>(op.attr.groups));
        hash_mix(h, static_cast<uint64_t>(op.attr.repeats));
        hash_mix(h, static_cast<uint64_t>(op.attr.reshape_dim));
        hash_mix(h, static_cast<uint64_t>(op.attr.transpose_b));
        hash_mix(h, static_cast<uint64_t>(op.attr.is_min));
        uint32_t sc_bits = 0;
        std::memcpy(&sc_bits, &op.attr.scalar, 4);
        hash_mix(h, sc_bits);
        std::memcpy(&sc_bits, &op.attr.scale, 4);
        hash_mix(h, sc_bits);
        std::memcpy(&sc_bits, &op.attr.eps, 4);
        hash_mix(h, sc_bits);
        std::memcpy(&sc_bits, &op.attr.softcap, 4);
        hash_mix(h, sc_bits);
    }
    hash_mix(h, compiled.exec_plan.size());
    for (const auto& st : compiled.exec_plan) {
        hash_mix(h, static_cast<uint64_t>(st.kind));
        hash_mix(h, static_cast<uint64_t>(st.op_begin));
        hash_mix(h, static_cast<uint64_t>(st.op_end));
        hash_mix(h, st.kernel_choices.size());
        for (const auto& kc : st.kernel_choices) {
            hash_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(kc.m_max)));
            hash_str(h, kc.id);
        }
    }
    for (const auto& c : compiled.caches) {
        hash_str(h, c.name);
        hash_mix(h, static_cast<uint64_t>(c.length));
        hash_mix(h, static_cast<uint64_t>(c.feature_dim));
        hash_mix(h, static_cast<uint64_t>(c.n_layers));
    }
    return h;
}

std::vector<std::string> glob_paths(const char* pattern) {
    std::vector<std::string> out;
    glob_t g{};
    if (glob(pattern, 0, nullptr, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc; ++i) {
            if (g.gl_pathv[i]) out.emplace_back(g.gl_pathv[i]);
        }
    }
    globfree(&g);
    return out;
}

} // namespace

// ============================================================================
// TpuBackend Implementation
// ============================================================================
TpuBackend::TpuBackend() {
    init_pjrt();

    // Configure precision & TPU Roofline optimization defaults:
    // - Real hardware `libtpu.so`: default to native BF16 MXU weights + BF16 KV cache + bucketed prefill!
    // - Built-in/in-process Reference PJRT: default to F32 for exact numerical unit tests (quantized/BF16 weights still BF16).
    prefer_bf16_weights_     = using_hardware_pjrt_;
    force_f32_weights_       = false;
    use_bf16_kv_             = using_hardware_pjrt_;
    q8_on_device_            = using_hardware_pjrt_;
    q8_transpose_mode_       = -1; // auto: transpose Q8_0 when (cols % 256 == 0) on hardware TPU
    enable_prefill_buckets_  = using_hardware_pjrt_;
    concat_parallel_weights_ = false;
    decode_chunk_size_       = 64;

    if (const char* dt = std::getenv("LLMOO_TPU_DTYPE")) {
        std::string v = tpu::to_lower_copy(dt);
        if (v == "bf16" || v == "bfloat16") {
            prefer_bf16_weights_ = true;
            force_f32_weights_   = false;
        } else if (v == "f32" || v == "fp32" || v == "float32") {
            prefer_bf16_weights_ = false;
            force_f32_weights_   = true;
            use_bf16_kv_         = false;
            q8_on_device_        = false;
        }
    }
    if (const char* q8 = std::getenv("LLMOO_TPU_Q8")) {
        q8_on_device_ = (std::strcmp(q8, "0") != 0);
    }
    if (const char* q8t = std::getenv("LLMOO_TPU_Q8_TRANSPOSE")) {
        q8_transpose_mode_ = (std::strcmp(q8t, "0") != 0) ? 1 : 0;
    }
    if (const char* kvd = std::getenv("LLMOO_TPU_KV_DTYPE")) {
        std::string v = tpu::to_lower_copy(kvd);
        if (v == "bf16" || v == "bfloat16") use_bf16_kv_ = true;
        else if (v == "f32" || v == "fp32" || v == "float32") use_bf16_kv_ = false;
    }
    if (const char* pb = std::getenv("LLMOO_TPU_PREFILL_BUCKETS")) {
        enable_prefill_buckets_ = (std::strcmp(pb, "0") != 0);
    }
    if (const char* cw = std::getenv("LLMOO_TPU_CONCAT_WEIGHTS")) {
        concat_parallel_weights_ = (std::strcmp(cw, "1") == 0);
    }
    if (const char* ch = std::getenv("LLMOO_TPU_DECODE_CHUNK")) {
        int v = std::atoi(ch);
        if (v >= 1 && v <= 512) decode_chunk_size_ = v;
    }
}

TpuBackend::~TpuBackend() {
    clear_exec_cache();
    clear_caches();
    clear_weights();
    shutdown_pjrt();
}

bool TpuBackend::check_pjrt_error(PJRT_Error* err, const char* context) const {
    if (!err) return true;
    std::string msg = "unknown PJRT error";
    if (api_ && api_->PJRT_Error_Message) {
        PJRT_Error_Message_Args margs{};
        margs.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
        margs.error       = err;
        api_->PJRT_Error_Message(&margs);
        if (margs.message && margs.message_size > 0) {
            msg.assign(margs.message, margs.message_size);
        }
    }
    std::fprintf(stderr, "[llmoo/tpu] PJRT error in %s: %s\n", context, msg.c_str());
    if (api_ && api_->PJRT_Error_Destroy) {
        PJRT_Error_Destroy_Args dargs{};
        dargs.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
        dargs.error       = err;
        api_->PJRT_Error_Destroy(&dargs);
    }
    return false;
}

bool TpuBackend::await_and_destroy_event(PJRT_Event* ev, const char* context) const {
    if (!ev || !api_) return true;
    bool ok = true;
    if (api_->PJRT_Event_Await) {
        PJRT_Event_Await_Args a{};
        a.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
        a.event       = ev;
        ok = check_pjrt_error(api_->PJRT_Event_Await(&a), context);
    }
    if (api_->PJRT_Event_Destroy) {
        PJRT_Event_Destroy_Args d{};
        d.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
        d.event       = ev;
        check_pjrt_error(api_->PJRT_Event_Destroy(&d), "PJRT_Event_Destroy");
    }
    return ok;
}

namespace {

// Process-wide singleton for physical hardware `libtpu.so`.
// Google's `libtpu.so` owns process-exclusive `/dev/accel*` DMA handles and absl globals;
// calling `dlclose()` and re-opening it in the same process causes SIGSEGV.
// In-process mock/reference PJRT plugins bypass this and use per-instance lifecycles.
struct HardwarePjrtSingleton {
    std::mutex      mu;
    bool            initialized = false;
    void*           dl_handle   = nullptr;
    const PJRT_Api* api         = nullptr;
    PJRT_Client*    client      = nullptr;
    PJRT_Device*    device      = nullptr;
    size_t          num_devices = 0;
    std::string     plugin_path;
    std::string     platform_name;
    std::string     device_kind;
};

HardwarePjrtSingleton& hardware_pjrt_singleton() {
    static HardwarePjrtSingleton s;
    return s;
}

} // namespace

bool TpuBackend::init_pjrt() {
    // 1. Check registered in-process PJRT API (unit testing hook)
    if (const PJRT_Api* inproc = tpu::get_inprocess_pjrt_api()) {
        api_                 = inproc;
        loaded_plugin_path_  = "<in-process>";
        using_hardware_pjrt_ = false;
    } else {
        // 2. Reuse already-initialized process-wide hardware `libtpu.so` client if present
        auto& hw_s = hardware_pjrt_singleton();
        std::lock_guard<std::mutex> lk(hw_s.mu);
        if (hw_s.initialized && hw_s.api && hw_s.client && hw_s.device) {
            api_                 = hw_s.api;
            client_              = hw_s.client;
            device_              = hw_s.device;
            num_devices_         = hw_s.num_devices;
            loaded_plugin_path_  = hw_s.plugin_path;
            platform_name_       = hw_s.platform_name;
            device_kind_         = hw_s.device_kind;
            using_hardware_pjrt_ = true;
            pjrt_ready_          = true;
            return true;
        }

        // 3. Dynamic discovery of `libtpu.so` via dlopen (RTLD_NODELETE prevents unload crash)
        auto try_dlopen = [&](const std::string& path) -> bool {
            if (path.empty()) return false;
            int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
            flags |= RTLD_NODELETE;
#endif
            void* h = dlopen(path.c_str(), flags);
            if (!h) return false;
            auto get_fn = reinterpret_cast<PJRT_GetPjrtApiFn>(dlsym(h, "GetPjrtApi"));
            if (!get_fn) {
                dlclose(h);
                return false;
            }
            const PJRT_Api* loaded = get_fn();
            if (!loaded || loaded->struct_size < offsetof(PJRT_Api, PJRT_Buffer_ToHostBuffer) + sizeof(void*)) {
                dlclose(h);
                return false;
            }
            dl_handle_           = h;
            api_                 = loaded;
            loaded_plugin_path_  = path;
            using_hardware_pjrt_ = true;
            return true;
        };

        if (const char* explicit_path = std::getenv("LLMOO_PJRT_PLUGIN_PATH");
            explicit_path && explicit_path[0] != '\0') {
            if (!try_dlopen(explicit_path)) {
                std::fprintf(stderr, "[llmoo/tpu] Failed to load explicit LLMOO_PJRT_PLUGIN_PATH='%s': %s\n",
                             explicit_path, dlerror() ? dlerror() : "GetPjrtApi missing");
                pjrt_ready_ = false;
                return false;
            }
        } else {
            std::vector<std::string> candidates;
            if (const char* tpu_lib = std::getenv("TPU_LIBRARY_PATH"); tpu_lib && tpu_lib[0] != '\0') {
                candidates.emplace_back(tpu_lib);
            }
            candidates.emplace_back("/lib/libtpu.so");
            candidates.emplace_back("/usr/lib/libtpu.so");
            candidates.emplace_back("/usr/local/lib/libtpu.so");
            for (const char* pat : {
                     "/usr/local/lib/python*/dist-packages/libtpu/libtpu.so",
                     "/usr/lib/python*/dist-packages/libtpu/libtpu.so",
                     "/usr/local/lib/python*/site-packages/libtpu/libtpu.so",
                     "/usr/lib/python*/site-packages/libtpu/libtpu.so"}) {
                auto matches = glob_paths(pat);
                candidates.insert(candidates.end(), matches.begin(), matches.end());
            }
            candidates.emplace_back("libtpu.so");

            for (const auto& c : candidates) {
                if (try_dlopen(c)) break;
            }
        }

        // 4. Fallback to built-in Reference PJRT plugin when no physical libtpu.so exists
        if (!api_) {
            const char* strict = std::getenv("LLMOO_TPU_STRICT");
            if (strict && std::strcmp(strict, "1") == 0) {
                std::fprintf(stderr, "[llmoo/tpu] LLMOO_TPU_STRICT=1 and no libtpu.so found.\n");
                pjrt_ready_ = false;
                return false;
            }
            static std::once_flag once_warn;
            std::call_once(once_warn, []() {
                std::fprintf(stderr, "[llmoo/tpu] No libtpu.so detected; using built-in Reference PJRT StableHLO runtime "
                                     "(set LLMOO_PJRT_PLUGIN_PATH or LLMOO_TPU_STRICT=1 for hardware TPU).\n");
            });
            api_                 = tpu::get_builtin_reference_pjrt_api();
            loaded_plugin_path_  = "<builtin-reference-pjrt>";
            using_hardware_pjrt_ = false;
        }
    }

    // 5. PJRT_Plugin_Initialize
    if (api_->PJRT_Plugin_Initialize) {
        PJRT_Plugin_Initialize_Args pinit{};
        pinit.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
        if (!check_pjrt_error(api_->PJRT_Plugin_Initialize(&pinit), "PJRT_Plugin_Initialize")) {
            return false;
        }
    }

    // 6. PJRT_Client_Create
    if (!api_->PJRT_Client_Create) return false;
    {
        PJRT_Client_Create_Args cargs{};
        // Use full sizeof(PJRT_Client_Create_Args) (88B) for PJRT >= 0.54/0.116 compatibility
        cargs.struct_size = sizeof(PJRT_Client_Create_Args);
        if (!check_pjrt_error(api_->PJRT_Client_Create(&cargs), "PJRT_Client_Create") || !cargs.client) {
            return false;
        }
        client_ = cargs.client;
    }

    // 7. Query platform name
    if (api_->PJRT_Client_PlatformName) {
        PJRT_Client_PlatformName_Args pargs{};
        pargs.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
        pargs.client      = client_;
        if (check_pjrt_error(api_->PJRT_Client_PlatformName(&pargs), "PJRT_Client_PlatformName") && pargs.platform_name) {
            platform_name_.assign(pargs.platform_name, pargs.platform_name_size);
        }
    }

    // 8. Query addressable devices (fallback to all devices)
    if (api_->PJRT_Client_AddressableDevices) {
        PJRT_Client_AddressableDevices_Args dargs{};
        dargs.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
        dargs.client      = client_;
        if (check_pjrt_error(api_->PJRT_Client_AddressableDevices(&dargs), "PJRT_Client_AddressableDevices") &&
            dargs.num_addressable_devices > 0 && dargs.addressable_devices) {
            device_      = dargs.addressable_devices[0];
            num_devices_ = dargs.num_addressable_devices;
        }
    }
    if (!device_ && api_->PJRT_Client_Devices) {
        PJRT_Client_Devices_Args dargs{};
        dargs.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
        dargs.client      = client_;
        if (check_pjrt_error(api_->PJRT_Client_Devices(&dargs), "PJRT_Client_Devices") &&
            dargs.num_devices > 0 && dargs.devices) {
            device_      = dargs.devices[0];
            num_devices_ = dargs.num_devices;
        }
    }
    if (!device_) return false;

    // 9. Query device kind via PJRT_Device_GetDescription -> PJRT_DeviceDescription_Kind
    if (api_->PJRT_Device_GetDescription && api_->PJRT_DeviceDescription_Kind) {
        PJRT_Device_GetDescription_Args gd{};
        gd.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
        gd.device      = device_;
        if (check_pjrt_error(api_->PJRT_Device_GetDescription(&gd), "PJRT_Device_GetDescription") && gd.device_description) {
            PJRT_DeviceDescription_Kind_Args ka{};
            ka.struct_size        = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE;
            ka.device_description = gd.device_description;
            if (check_pjrt_error(api_->PJRT_DeviceDescription_Kind(&ka), "PJRT_DeviceDescription_Kind") && ka.device_kind) {
                device_kind_.assign(ka.device_kind, ka.device_kind_size);
            }
        }
    }
    if (device_kind_.empty()) device_kind_ = "TPU";

    if (using_hardware_pjrt_) {
        auto& hw_s = hardware_pjrt_singleton();
        std::lock_guard<std::mutex> lk(hw_s.mu);
        hw_s.initialized   = true;
        hw_s.dl_handle     = dl_handle_;
        hw_s.api           = api_;
        hw_s.client        = client_;
        hw_s.device        = device_;
        hw_s.num_devices   = num_devices_;
        hw_s.plugin_path   = loaded_plugin_path_;
        hw_s.platform_name = platform_name_;
        hw_s.device_kind   = device_kind_;
    }

    pjrt_ready_ = true;
    return true;
}

void TpuBackend::shutdown_pjrt() {
    if (!using_hardware_pjrt_) {
        if (client_ && api_ && api_->PJRT_Client_Destroy) {
            PJRT_Client_Destroy_Args d{};
            d.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
            d.client      = client_;
            check_pjrt_error(api_->PJRT_Client_Destroy(&d), "PJRT_Client_Destroy");
        }
        if (dl_handle_) {
            dlclose(dl_handle_);
        }
    }
    // Note: hardware libtpu.so PJRT_Client & dl_handle stay alive in HardwarePjrtSingleton
    // so multi-model processes (e.g. save+reload, multimodal suites, server swaps) never crash.
    client_    = nullptr;
    device_    = nullptr;
    api_       = nullptr;
    dl_handle_ = nullptr;
    pjrt_ready_ = false;
}

void TpuBackend::destroy_buffer(PJRT_Buffer*& buf) const {
    if (!buf || !api_ || !api_->PJRT_Buffer_Destroy) {
        buf = nullptr;
        return;
    }
    PJRT_Buffer_Destroy_Args d{};
    d.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
    d.buffer      = buf;
    check_pjrt_error(api_->PJRT_Buffer_Destroy(&d), "PJRT_Buffer_Destroy");
    buf = nullptr;
}

PJRT_Buffer* TpuBackend::upload_buffer(const void*                 data,
                                       PJRT_Buffer_Type            dtype,
                                       const std::vector<int64_t>& dims) const {
    if (!pjrt_ready_ || !api_->PJRT_Client_BufferFromHostBuffer) return nullptr;
    PJRT_Client_BufferFromHostBuffer_Args args{};
    args.struct_size           = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    args.client                = client_;
    args.data                  = data;
    args.type                  = dtype;
    args.dims                  = dims.empty() ? nullptr : dims.data();
    args.num_dims              = dims.size();
    args.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    args.device                = device_;
    if (!check_pjrt_error(api_->PJRT_Client_BufferFromHostBuffer(&args), "PJRT_Client_BufferFromHostBuffer")) {
        return nullptr;
    }
    if (args.done_with_host_buffer) {
        await_and_destroy_event(args.done_with_host_buffer, "BufferFromHostBuffer event");
    }
    return args.buffer;
}

bool TpuBackend::download_buffer(PJRT_Buffer* buf, void* dst, size_t dst_bytes) const {
    if (!pjrt_ready_ || !buf || !api_->PJRT_Buffer_ToHostBuffer) return false;
    PJRT_Buffer_ToHostBuffer_Args args{};
    args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    args.src         = buf;
    args.dst         = dst;
    args.dst_size    = dst_bytes;
    if (!check_pjrt_error(api_->PJRT_Buffer_ToHostBuffer(&args), "PJRT_Buffer_ToHostBuffer")) {
        return false;
    }
    if (args.event) {
        if (!await_and_destroy_event(args.event, "ToHostBuffer event")) return false;
    }
    return true;
}

bool TpuBackend::download_buffer_row_major(PJRT_Buffer*     buf,
                                           PJRT_Buffer_Type dtype,
                                           int64_t          rows,
                                           int64_t          cols,
                                           void*            dst,
                                           size_t           dst_bytes) const {
    if (!pjrt_ready_ || !buf) return false;
    if (!using_hardware_pjrt_ || rows <= 1 || cols <= 1 || !api_->PJRT_Client_Compile) {
        return download_buffer(buf, dst, dst_bytes);
    }
    // Flatten 2D [rows, cols] -> 1D [rows*cols] inside TPU HBM so XLA guarantees exact C row-major
    // linearization regardless of the on-device physical TPU tile/dimension layout (e.g. {0, 1})!
    const char* dt_name = tpu::pjrt_buffer_type_mlir_name(dtype);
    const int64_t flat_n = rows * cols;
    std::ostringstream oss;
    oss << "module @llmoo_flat {\n"
        << "  func.func @main(%arg0: tensor<" << rows << "x" << cols << "x" << dt_name
        << ">) -> tensor<" << flat_n << "x" << dt_name << "> {\n"
        << "    %y = stablehlo.reshape %arg0 : (tensor<" << rows << "x" << cols << "x" << dt_name
        << ">) -> tensor<" << flat_n << "x" << dt_name << ">\n"
        << "    func.return %y : tensor<" << flat_n << "x" << dt_name << ">\n"
        << "  }\n}\n";
    const std::string mlir = oss.str();
    const auto compile_opts = tpu::build_compile_options_proto(1, 1);

    PJRT_Program prog{};
    prog.struct_size = PJRT_Program_STRUCT_SIZE;
    prog.code        = const_cast<char*>(mlir.data());
    prog.code_size   = mlir.size();
    prog.format      = "mlir";
    prog.format_size = 4;

    PJRT_Client_Compile_Args cargs{};
    cargs.struct_size          = PJRT_Client_Compile_Args_STRUCT_SIZE;
    cargs.client               = client_;
    cargs.program              = &prog;
    cargs.compile_options      = reinterpret_cast<const char*>(compile_opts.data());
    cargs.compile_options_size = compile_opts.size();
    if (!check_pjrt_error(api_->PJRT_Client_Compile(&cargs), "PJRT_Client_Compile(flatten)") || !cargs.executable) {
        return false;
    }

    PJRT_Buffer* in_arr[1]  = {buf};
    PJRT_Buffer* out_arr[1] = {nullptr};
    PJRT_Buffer* const* arg_lists[1] = {in_arr};
    PJRT_Buffer**       out_lists[1] = {out_arr};
    PJRT_Event*         done_ev      = nullptr;

    PJRT_ExecuteOptions opts{};
    opts.struct_size = sizeof(PJRT_ExecuteOptions);

    PJRT_LoadedExecutable_Execute_Args ex{};
    ex.struct_size            = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex.executable             = cargs.executable;
    ex.options                = &opts;
    ex.argument_lists         = arg_lists;
    ex.num_devices            = 1;
    ex.num_args               = 1;
    ex.output_lists           = out_lists;
    ex.device_complete_events = &done_ev;

    const bool ok = check_pjrt_error(api_->PJRT_LoadedExecutable_Execute(&ex), "PJRT_LoadedExecutable_Execute(flatten)");
    if (done_ev) await_and_destroy_event(done_ev, "Execute(flatten) event");

    bool dl_ok = false;
    if (ok && out_arr[0]) {
        dl_ok = download_buffer(out_arr[0], dst, dst_bytes);
    }
    destroy_buffer(out_arr[0]);
    if (api_->PJRT_LoadedExecutable_Destroy) {
        PJRT_LoadedExecutable_Destroy_Args ed{};
        ed.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
        ed.executable  = cargs.executable;
        check_pjrt_error(api_->PJRT_LoadedExecutable_Destroy(&ed), "PJRT_LoadedExecutable_Destroy(flatten)");
    }
    return dl_ok;
}

size_t TpuBackend::buffer_on_device_bytes(PJRT_Buffer* buf) const {
    if (!pjrt_ready_ || !buf || !api_->PJRT_Buffer_OnDeviceSizeInBytes) return 0;
    PJRT_Buffer_OnDeviceSizeInBytes_Args args{};
    args.struct_size = PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE;
    args.buffer      = buf;
    if (!check_pjrt_error(api_->PJRT_Buffer_OnDeviceSizeInBytes(&args), "PJRT_Buffer_OnDeviceSizeInBytes")) return 0;
    return args.on_device_size_in_bytes;
}

void TpuBackend::clear_weights() {
    for (auto& [_, wb] : weights_) {
        destroy_buffer(wb.device_buf);
        destroy_buffer(wb.scale_buf);
        destroy_buffer(wb.adam_m_buf);
        destroy_buffer(wb.adam_v_buf);
    }
    weights_.clear();
    weight_order_.clear();
    adam_step_ = 0;
    ++weight_generation_;
}

void TpuBackend::clear_caches() {
    for (auto& [_, bank] : caches_) {
        for (auto*& b : bank.layer_bufs) destroy_buffer(b);
    }
    caches_.clear();
}

void TpuBackend::clear_exec_cache() {
    if (api_ && api_->PJRT_LoadedExecutable_Destroy) {
        for (auto& [_, ent] : exec_cache_) {
            if (ent.executable) {
                PJRT_LoadedExecutable_Destroy_Args d{};
                d.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
                d.executable  = ent.executable;
                check_pjrt_error(api_->PJRT_LoadedExecutable_Destroy(&d), "PJRT_LoadedExecutable_Destroy");
            }
        }
        for (auto& [_, ent] : decode_loop_cache_) {
            if (ent.executable) {
                PJRT_LoadedExecutable_Destroy_Args d{};
                d.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
                d.executable  = ent.executable;
                check_pjrt_error(api_->PJRT_LoadedExecutable_Destroy(&d), "PJRT_LoadedExecutable_Destroy");
            }
        }
        for (auto& [_, ent] : train_cache_) {
            if (ent.executable) {
                PJRT_LoadedExecutable_Destroy_Args d{};
                d.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
                d.executable  = ent.executable;
                check_pjrt_error(api_->PJRT_LoadedExecutable_Destroy(&d), "PJRT_LoadedExecutable_Destroy");
            }
        }
    }
    exec_cache_.clear();
    decode_loop_cache_.clear();
    train_cache_.clear();
}

void TpuBackend::release_unused_cache() {
    clear_exec_cache();
}

TargetCapabilities TpuBackend::capabilities() const {
    TargetCapabilities caps;
    caps.target_name              = "TPU";
    caps.supported_ops_mask       = all_ops_mask();
    caps.disallow_op(OpType::CONV3D);
    caps.disallow_op(OpType::DEPTH_TO_SPACE_3D);
    caps.disallow_op(OpType::CONV_TRANSPOSE_1D);
    caps.disallow_op(OpType::SNAKE_BETA);
    caps.disallow_op(OpType::APPLY_ROPE);
    caps.disallow_op(OpType::ADALN_MODULATE);
    caps.has_fp16_tensor_core     = true;
    caps.fuse_qkv                 = true;
    caps.fuse_parallel_linear     = true;
    caps.fuse_gate_up_swiglu      = true;
    caps.fuse_gate_up_geglu       = true;
    caps.fuse_residual_norm       = true;
    caps.fuse_rope_cache          = true;
    caps.fuse_linear_residual     = true;
    caps.fuse_elem_chain          = true;
    caps.allow_mixed_quant_fusion = true;
    caps.preferred_kv_dtype       = use_bf16_kv_ ? DType::BF16 : DType::F32;
    // TPU 原生保持 Q8_0 设备端 INT8 反量化 MXU，其余量化格式在宿主端展开为 BF16
    caps.fast_quant_mask          = dtype_bit(DType::F32) | dtype_bit(DType::BF16) |
                                    dtype_bit(DType::F16) | dtype_bit(DType::Q8_0);
    const uint32_t par_cls        = kernel_op_class_bit(KernelOpClass::GateUp) |
                                    kernel_op_class_bit(KernelOpClass::QKV);
    caps.kernel_catalog           = {
        KernelVariantDesc{"tpu.parallel_linear.split",  par_cls, 0u, 1, INT_MAX, 1},
        KernelVariantDesc{"tpu.parallel_linear.concat", par_cls, 0u, 1, INT_MAX, 1},
    };
    return caps;
}

HardwareSpec TpuBackend::hardware_spec() const {
    return tpu::hardware_spec_for_tpu_kind(device_kind_);
}

const TpuBackend::WeightBuffer* TpuBackend::find_weight(const std::string& name) const {
    auto it = weights_.find(name);
    if (it != weights_.end()) return &it->second;
    if (name == "output.weight") {
        auto e = weights_.find("token_embd.weight");
        if (e != weights_.end()) return &e->second;
    }
    if (name == "lm_head.weight") {
        if (auto e = weights_.find("model.embed_tokens.weight"); e != weights_.end()) return &e->second;
        if (auto e = weights_.find("token_embd.weight"); e != weights_.end()) return &e->second;
    }
    return nullptr;
}

size_t TpuBackend::weight_buffer_device_bytes(const std::string& name) const {
    const auto* wb = find_weight(name);
    if (!wb) return 0;
    return buffer_on_device_bytes(wb->device_buf) +
           (wb->scale_buf ? buffer_on_device_bytes(wb->scale_buf) : 0u);
}

PJRT_Buffer_Type TpuBackend::weight_buffer_type(const std::string& name) const {
    const auto* wb = find_weight(name);
    return wb ? wb->pjrt_dtype : PJRT_Buffer_Type_INVALID;
}

bool TpuBackend::upload_weight_from_f32(const std::string&          name,
                                        const std::vector<int64_t>& dims,
                                        int                         rows,
                                        int                         cols,
                                        DType                       orig_dtype,
                                        const std::vector<float>&   f32_data,
                                        bool                        store_bf16) {
    if (!pjrt_ready_) return false;
    std::vector<int64_t> buf_dims = (dims.size() == 1)
                                        ? std::vector<int64_t>{cols}
                                        : std::vector<int64_t>{rows, cols};

    PJRT_Buffer* dev_buf = nullptr;
    PJRT_Buffer_Type ptype = store_bf16 ? PJRT_Buffer_Type_BF16 : PJRT_Buffer_Type_F32;
    if (store_bf16) {
        std::vector<uint16_t> bf16(f32_data.size());
        for (size_t i = 0; i < f32_data.size(); ++i) bf16[i] = tpu::f32_to_bf16(f32_data[i]);
        dev_buf = upload_buffer(bf16.data(), PJRT_Buffer_Type_BF16, buf_dims);
    } else {
        dev_buf = upload_buffer(f32_data.data(), PJRT_Buffer_Type_F32, buf_dims);
    }
    if (!dev_buf) return false;

    WeightBuffer wb;
    wb.name         = name;
    wb.logical_dims = dims;
    wb.rows         = rows;
    wb.cols         = cols;
    wb.orig_dtype   = orig_dtype;
    wb.pjrt_dtype   = ptype;
    wb.device_buf   = dev_buf;
    weights_[name]  = std::move(wb);
    weight_order_.push_back(name);
    return true;
}

bool TpuBackend::load_parsed_model(const io::ParsedModel& parsed,
                                   ModelConfig&           out_cfg,
                                   VocabData&             out_vocab,
                                   TensorShapeMap&        out_weight_shapes) {
    if (!pjrt_ready_) return false;
    cfg_      = parsed.cfg;
    out_cfg   = cfg_;
    out_vocab = parsed.vocab;

    clear_exec_cache();
    clear_weights();
    out_weight_shapes.clear();

    for (const auto& raw_t : parsed.tensors) {
        int rows = 1, cols = 1;
        if (raw_t.dims.size() == 1) {
            cols = static_cast<int>(raw_t.dims[0]);
            rows = 1;
        } else if (raw_t.dims.size() == 2) {
            cols = static_cast<int>(raw_t.dims[0]);
            rows = static_cast<int>(raw_t.dims[1]);
        } else if (raw_t.dims.size() == 3) {
            cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1]);
            rows = static_cast<int>(raw_t.dims[2]);
        } else if (raw_t.dims.size() == 4) {
            cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1] * raw_t.dims[2]);
            rows = static_cast<int>(raw_t.dims[3]);
        } else {
            return false;
        }

        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const bool is_2d = (raw_t.dims.size() == 2);

        // Fast native on-device Q8_0 path: unpack directly into HBM S8 [rows, cols] + BF16 [rows, cols/32]
        // (1.0625 B/param vs 2.0 B/param BF16 — nearly 2x less HBM decode traffic + 2x larger models in 16 GB HBM!)
        if (q8_on_device_ && !force_f32_weights_ && is_2d && raw_t.dtype == DType::Q8_0 &&
            (cols % 32) == 0 && raw_t.bytes.size() == (n / 32) * 34) {
            auto f16_to_f32 = [](uint16_t h) -> float {
                uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
                uint32_t exp  = (h >> 10) & 0x1Fu;
                uint32_t mant = h & 0x03FFu;
                uint32_t u = 0;
                if (exp == 0) {
                    if (mant == 0) {
                        u = sign;
                    } else {
                        exp = 1;
                        while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
                        mant &= 0x03FFu;
                        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
                    }
                } else if (exp == 31) {
                    u = sign | 0x7F800000u | (mant << 13);
                } else {
                    u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &u, 4);
                return f;
            };
            const size_t n_blk = n / 32;
            const size_t G     = static_cast<size_t>(cols) / 32;
            const size_t R     = static_cast<size_t>(rows);
            std::vector<int8_t>   q_data(n);
            std::vector<uint16_t> s_data(n_blk);
            const uint8_t* src = raw_t.bytes.data();
            PJRT_Buffer* q_buf = nullptr;
            PJRT_Buffer* s_buf = nullptr;
            const int model_embd = cfg_.get_int("n_embd", 0);
            const bool use_transpose = (q8_transpose_mode_ >= 0)
                                           ? (q8_transpose_mode_ != 0)
                                           : (!using_hardware_pjrt_ ||
                                              ((cols % 256) == 0 && (model_embd <= 0 || (model_embd % 256) == 0)));
            if (use_transpose) {
                // Cache-blocked L1 transpose to TPU 8x128 tile-optimal layout:
                //   q_data: S8   [cols, rows]  (reshaped to [G, 32, rows] — minor dim rows, 2nd minor 32!)
                //   s_data: BF16 [G, rows]     (minor dim rows — zero 128-lane padding!)
                constexpr size_t kRowTile = 64;
                int8_t tmp[kRowTile][32];
                for (size_t r0 = 0; r0 < R; r0 += kRowTile) {
                    const size_t nr = std::min(kRowTile, R - r0);
                    for (size_t g = 0; g < G; ++g) {
                        uint16_t* s_dst = s_data.data() + g * R + r0;
                        for (size_t dr = 0; dr < nr; ++dr) {
                            const uint8_t* bp = src + ((r0 + dr) * G + g) * 34;
                            uint16_t d_f16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                            s_dst[dr] = tpu::f32_to_bf16(f16_to_f32(d_f16));
                            std::memcpy(tmp[dr], bp + 2, 32);
                        }
                        for (size_t j = 0; j < 32; ++j) {
                            int8_t* q_dst = q_data.data() + (g * 32 + j) * R + r0;
                            for (size_t dr = 0; dr < nr; ++dr) q_dst[dr] = tmp[dr][j];
                        }
                    }
                }
                q_buf = upload_buffer(q_data.data(), PJRT_Buffer_Type_S8, {cols, rows});
                s_buf = upload_buffer(s_data.data(), PJRT_Buffer_Type_BF16, {static_cast<int64_t>(G), rows});
            } else {
                for (size_t b = 0; b < n_blk; ++b) {
                    const uint8_t* bp = src + b * 34;
                    uint16_t d_f16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                    s_data[b] = tpu::f32_to_bf16(f16_to_f32(d_f16));
                    std::memcpy(q_data.data() + b * 32, bp + 2, 32);
                }
                q_buf = upload_buffer(q_data.data(), PJRT_Buffer_Type_S8, {rows, cols});
                s_buf = upload_buffer(s_data.data(), PJRT_Buffer_Type_BF16, {rows, static_cast<int64_t>(G)});
            }
            if (!q_buf || !s_buf) {
                destroy_buffer(q_buf);
                destroy_buffer(s_buf);
                return false;
            }
            WeightBuffer wb;
            wb.name          = raw_t.name;
            wb.logical_dims  = raw_t.dims;
            wb.rows          = rows;
            wb.cols          = cols;
            wb.q_group_size  = 32;
            wb.q8_transposed = use_transpose;
            wb.orig_dtype    = raw_t.dtype;
            wb.pjrt_dtype    = PJRT_Buffer_Type_S8;
            wb.device_buf    = q_buf;
            wb.scale_buf     = s_buf;
            weights_[raw_t.name] = std::move(wb);
            weight_order_.push_back(raw_t.name);
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, DType::Q8_0, n + n_blk * 2u};
            continue;
        }

        std::vector<float> f32_data;
        std::string dec_err;
        if (!io::decode_tensor_f32(raw_t, f32_data, &dec_err)) {
            std::fprintf(stderr, "[llmoo/tpu] Failed to decode tensor '%s': %s\n",
                         raw_t.name.c_str(), dec_err.c_str());
            return false;
        }
        if (f32_data.size() != n) return false;

        // Quantized 2D weights & BF16 weights upload cleanly to TPU-native BF16 (unless LLMOO_TPU_DTYPE=f32)
        const bool store_bf16 = !force_f32_weights_ && is_2d &&
                                (prefer_bf16_weights_ || raw_t.dtype == DType::BF16 ||
                                 dtype_is_quantized(raw_t.dtype));
        if (!upload_weight_from_f32(raw_t.name, raw_t.dims, rows, cols, raw_t.dtype, f32_data, store_bf16)) {
            return false;
        }
        const DType  stored_dt = store_bf16 ? DType::BF16 : DType::F32;
        const size_t stored_b  = n * (store_bf16 ? 2u : 4u);
        out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, stored_dt, stored_b};
    }
    return true;
}

bool TpuBackend::load_gguf(const char*     gguf_path,
                           int             max_ctx,
                           ModelConfig&    out_cfg,
                           VocabData&      out_vocab,
                           TensorShapeMap& out_weight_shapes) {
    io::ParsedModel parsed;
    std::string err;
    if (!io::load_model_file(gguf_path ? std::string(gguf_path) : std::string(), max_ctx, parsed, &err)) {
        std::fprintf(stderr, "[llmoo/tpu] Failed to load model '%s': %s\n",
                     gguf_path ? gguf_path : "", err.c_str());
        return false;
    }
    return load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes);
}

bool TpuBackend::load_raw_tensors(const ModelConfig&                cfg,
                                  const std::vector<RawTensorView>& tensors,
                                  TensorShapeMap&                   out_weight_shapes) {
    io::ParsedModel pm;
    pm.format = io::ModelFileFormat::LlmooNative;
    pm.cfg    = cfg;
    for (const auto& rv : tensors) {
        io::RawTensorData rt;
        rt.name  = rv.name;
        rt.dims  = rv.dims;
        rt.dtype = rv.dtype;
        rt.bytes.resize(rv.bytes);
        if (rv.bytes > 0 && rv.data) std::memcpy(rt.bytes.data(), rv.data, rv.bytes);
        pm.tensors.push_back(std::move(rt));
    }
    ModelConfig out_cfg;
    VocabData   out_vocab;
    return load_parsed_model(pm, out_cfg, out_vocab, out_weight_shapes);
}

bool TpuBackend::init_empty(const ModelConfig&            cfg,
                            const std::vector<ParamSpec>& params,
                            uint64_t                      seed,
                            TensorShapeMap&               out_weight_shapes) {
    if (!pjrt_ready_) return false;
    cfg_ = cfg;
    clear_exec_cache();
    clear_weights();
    out_weight_shapes.clear();

    std::mt19937_64 rng(seed);
    for (const auto& p : params) {
        int rows = 1, cols = 1;
        if (p.shape.size() == 1) {
            cols = static_cast<int>(p.shape[0]);
            rows = 1;
        } else if (p.shape.size() == 2) {
            cols = static_cast<int>(p.shape[0]);
            rows = static_cast<int>(p.shape[1]);
        } else if (p.shape.size() == 3) {
            cols = static_cast<int>(p.shape[0] * p.shape[1]);
            rows = static_cast<int>(p.shape[2]);
        } else if (p.shape.size() == 4) {
            cols = static_cast<int>(p.shape[0] * p.shape[1] * p.shape[2]);
            rows = static_cast<int>(p.shape[3]);
        } else {
            return false;
        }

        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        std::vector<float> data(n, 0.0f);
        const float fan_in  = static_cast<float>(std::max(1, cols));
        const float fan_out = static_cast<float>(std::max(1, rows));
        if (p.init == InitType::HeNormal) {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
            for (float& v : data) v = dist(rng);
        } else if (p.init == InitType::HeUniform) {
            float lim = std::sqrt(6.0f / fan_in);
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : data) v = dist(rng);
        } else if (p.init == InitType::XavierUniform) {
            float lim = std::sqrt(6.0f / (fan_in + fan_out));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : data) v = dist(rng);
        } else if (p.init == InitType::XavierNormal) {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / (fan_in + fan_out)));
            for (float& v : data) v = dist(rng);
        } else if (p.init == InitType::Ones) {
            std::fill(data.begin(), data.end(), 1.0f);
        } else if (p.init == InitType::Normal) {
            std::normal_distribution<float> dist(0.0f, 0.02f);
            for (float& v : data) v = dist(rng);
        } else if (p.init == InitType::Uniform) {
            std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
            for (float& v : data) v = dist(rng);
        }

        const bool store_bf16 = !force_f32_weights_ && (p.shape.size() == 2) &&
                                (prefer_bf16_weights_ || p.dtype == DType::BF16);
        if (!upload_weight_from_f32(p.name, p.shape, rows, cols, p.dtype, data, store_bf16)) {
            return false;
        }
        out_weight_shapes[p.name] = TensorShape{p.shape, store_bf16 ? DType::BF16 : DType::F32, n * (store_bf16 ? 2u : 4u)};
    }
    return true;
}

bool TpuBackend::init_caches(const CompiledIR& compiled) {
    if (!pjrt_ready_) return false;
    clear_caches();
    for (const auto& spec : compiled.caches) {
        CacheBank bank;
        bank.spec       = spec;
        const bool bf16 = use_bf16_kv_ && (spec.mode == CacheMode::Append || spec.mode == CacheMode::Ring);
        bank.pjrt_dtype = bf16 ? PJRT_Buffer_Type_BF16 : PJRT_Buffer_Type_F32;
        bank.layer_bufs.resize(static_cast<size_t>(spec.n_layers), nullptr);
        bank.filled.assign(static_cast<size_t>(spec.n_layers), 0);
        const size_t n_elems = static_cast<size_t>(spec.length) * static_cast<size_t>(spec.feature_dim);
        const size_t n_bytes = n_elems * (bf16 ? sizeof(uint16_t) : sizeof(float));
        std::vector<uint8_t> zeros(n_bytes, 0);
        for (int l = 0; l < spec.n_layers; ++l) {
            bank.layer_bufs[static_cast<size_t>(l)] =
                upload_buffer(zeros.data(), bank.pjrt_dtype, {spec.length, spec.feature_dim});
            if (!bank.layer_bufs[static_cast<size_t>(l)]) return false;
        }
        caches_.emplace(spec.name, std::move(bank));
    }
    return true;
}

void TpuBackend::reset_caches() {
    for (auto& [_, bank] : caches_) {
        const size_t n_elems = static_cast<size_t>(bank.spec.length) * static_cast<size_t>(bank.spec.feature_dim);
        const size_t n_bytes = n_elems * ((bank.pjrt_dtype == PJRT_Buffer_Type_BF16) ? sizeof(uint16_t) : sizeof(float));
        std::vector<uint8_t> zeros(n_bytes, 0);
        for (size_t l = 0; l < bank.layer_bufs.size(); ++l) {
            destroy_buffer(bank.layer_bufs[l]);
            bank.layer_bufs[l] = upload_buffer(zeros.data(), bank.pjrt_dtype,
                                               {bank.spec.length, bank.spec.feature_dim});
        }
        std::fill(bank.filled.begin(), bank.filled.end(), 0);
    }
}

void TpuBackend::truncate_caches(int n_past) {
    for (auto& [_, bank] : caches_) {
        for (int& f : bank.filled) f = std::min(f, std::max(0, n_past));
    }
}

bool TpuBackend::supports_prefix_truncate() const {
    for (const auto& [_, bank] : caches_) {
        if (bank.spec.mode == CacheMode::Set) return false;
    }
    return true;
}

int TpuBackend::resolve_input_dim(const CompiledIR& compiled) const {
    if (auto it = compiled.slot_feature_dims.find("inputs");
        it != compiled.slot_feature_dims.end() && it->second > 0) {
        return it->second;
    }
    return cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
}

namespace {

// Check whether a causal Append-KV model can safely pad variable prefill lengths to power-of-2 buckets
// (trailing padded tokens cannot influence positions 0..L-1 under causal attention, and are overwritten by decode).
bool can_bucket_prefill_ir(const CompiledIR& compiled) {
    bool has_append = false;
    for (const auto& c : compiled.caches) {
        if (c.mode == CacheMode::Append) has_append = true;
        else return false;
    }
    if (!has_append) return false;
    for (const auto& op : compiled.ir.ops) {
        switch (op.op) {
            case OpType::CACHE_RING:
            case OpType::CACHE_SET:
            case OpType::BIDIR_ATTENTION:
            case OpType::CROSS_ATTENTION:
            case OpType::MEAN_POOL:
            case OpType::CONV1D:
            case OpType::CONV2D:
            case OpType::CONV3D:
            case OpType::DEPTH_TO_SPACE_3D:
            case OpType::CONV_TRANSPOSE_1D:
            case OpType::SNAKE_BETA:
            case OpType::SPATIAL_2D:
            case OpType::SPATIAL_MERGE:
            case OpType::REDUCE_MEAN:
            case OpType::REDUCE_SUM:
            case OpType::REDUCE_MAX:
                return false;
            case OpType::ROPE_NEOX:
                if (op.attr.rope_2d) return false;
                break;
            default:
                break;
        }
    }
    return true;
}

int choose_prefill_bucket(int L) {
    if (L <= 1) return 1;
    int b = 16;
    while (b < L && b < 4096) b <<= 1;
    return (b >= L) ? b : L;
}

} // namespace

TpuBackend::CompiledExecEntry* TpuBackend::get_or_compile_forward(const CompiledIR& compiled,
                                                                  int               seq_len,
                                                                  bool              is_token_mode,
                                                                  bool              greedy_argmax,
                                                                  bool              return_all_rows,
                                                                  bool              use_dynamic_last_idx) {
    if (!pjrt_ready_ || !api_->PJRT_Client_Compile) return nullptr;

    uint64_t key = hash_compiled_ir(compiled);
    hash_mix(key, weight_generation_);
    hash_mix(key, static_cast<uint64_t>(seq_len));
    hash_mix(key, (is_token_mode ? 1ULL : 0ULL) | (greedy_argmax ? 2ULL : 0ULL) |
                  (return_all_rows ? 4ULL : 0ULL) | (use_dynamic_last_idx ? 8ULL : 0ULL) |
                  (use_bf16_kv_ ? 16ULL : 0ULL) | (concat_parallel_weights_ ? 32ULL : 0ULL));

    if (auto it = exec_cache_.find(key); it != exec_cache_.end()) {
        last_emitted_mlir_ = it->second.mlir_source;
        return &it->second;
    }

    std::unordered_map<std::string, WeightMeta> wm;
    for (const auto& [wname, wb] : weights_) {
        wm[wname] = WeightMeta{wb.name, wb.logical_dims, wb.rows, wb.cols, wb.q_group_size, wb.q8_transposed, wb.pjrt_dtype};
    }
    std::unordered_map<std::string, CacheMeta> cm;
    for (const auto& [cname, cb] : caches_) {
        cm[cname] = CacheMeta{cb.spec, cb.pjrt_dtype};
    }

    const bool bf16_attn = prefer_bf16_weights_ || use_bf16_kv_;
    StableHloForwardEmitter emitter(compiled, cfg_, wm, cm, seq_len, is_token_mode, greedy_argmax,
                                    return_all_rows, /*record_train=*/false,
                                    bf16_attn, concat_parallel_weights_, use_dynamic_last_idx);
    emitter.predeclare_inputs(is_token_mode ? 0 : resolve_input_dim(compiled));
    emitter.emit_all_ops();

    auto lit = emitter.slots.find("logits");
    if (lit == emitter.slots.end()) return nullptr;
    const SlotVal& lslot = lit->second;

    SsaVal primary_out = lslot.ssa;
    int    out_rows    = static_cast<int>(primary_out.dims[0]);
    int    out_cols    = static_cast<int>(primary_out.dims[1]);

    if (!return_all_rows) {
        // Extract ONLY the last real token's logits row!
        SsaVal last_row;
        if (!lslot.valid_rows_ssa.empty()) {
            SsaVal vlen{lslot.valid_rows_ssa, {}, PJRT_Buffer_Type_S32};
            SsaVal idx = emitter.mb.binary("stablehlo.subtract", vlen, emitter.mb.const_i32(1));
            last_row = emitter.mb.dynamic_slice(primary_out, {idx, emitter.mb.const_i32(0)}, {1, out_cols});
        } else if (primary_out.dims[0] > 1) {
            if (use_dynamic_last_idx) {
                last_row = emitter.mb.dynamic_slice(primary_out, {emitter.arg_last_idx, emitter.mb.const_i32(0)}, {1, out_cols});
            } else {
                last_row = emitter.mb.slice(primary_out, {primary_out.dims[0] - 1, 0}, {primary_out.dims[0], out_cols});
            }
        } else {
            last_row = primary_out;
        }
        last_row = emitter.mb.convert(last_row, PJRT_Buffer_Type_F32);
        if (greedy_argmax) {
            primary_out = emitter.mb.argmax_1d_i32(emitter.mb.reshape(last_row, {out_cols}));
            out_rows    = 1;
            out_cols    = 1;
        } else {
            // Flatten [1, out_cols] -> 1D [out_cols] so TPU D2H has zero 2D layout ambiguity!
            primary_out = emitter.mb.reshape(last_row, {out_cols});
            out_rows    = 1;
        }
    } else {
        // Flatten 2D [R, C] -> 1D [R*C] inside TPU HBM so XLA guarantees exact C row-major D2H!
        primary_out = emitter.mb.convert(primary_out, PJRT_Buffer_Type_F32);
        primary_out = emitter.mb.reshape(primary_out, {static_cast<int64_t>(out_rows) * static_cast<int64_t>(out_cols)});
    }

    // Donate ALL persistent cache HBM buffers in-place via `{tf.aliasing_output = (1 + i) : i32}`!
    std::vector<SsaVal> returns;
    returns.push_back(primary_out);
    for (size_t ci = 0; ci < emitter.cache_slot_order.size(); ++ci) {
        const auto& [cname, lidx] = emitter.cache_slot_order[ci];
        const std::string k = StableHloForwardEmitter::cache_key(cname, lidx);
        emitter.mb.set_arg_alias_by_name(emitter.cache_arg_name.at(k), static_cast<int>(1 + ci));
        returns.push_back(emitter.cache_ssa.at(k));
    }

    std::string mlir = emitter.mb.finish("llmoo_tpu", returns);
    last_emitted_mlir_ = mlir;

    const auto compile_opts = tpu::build_compile_options_proto(1, 1);
    PJRT_Program prog{};
    prog.struct_size = PJRT_Program_STRUCT_SIZE;
    prog.code        = mlir.data();
    prog.code_size   = mlir.size();
    prog.format      = "mlir";
    prog.format_size = 4;

    PJRT_Client_Compile_Args cargs{};
    cargs.struct_size          = PJRT_Client_Compile_Args_STRUCT_SIZE;
    cargs.client               = client_;
    cargs.program              = &prog;
    cargs.compile_options      = reinterpret_cast<const char*>(compile_opts.data());
    cargs.compile_options_size = compile_opts.size();

    if (!check_pjrt_error(api_->PJRT_Client_Compile(&cargs), "PJRT_Client_Compile") || !cargs.executable) {
        return nullptr;
    }

    CompiledExecEntry ent;
    ent.executable                   = cargs.executable;
    ent.mlir_source                  = std::move(mlir);
    for (const auto& [wn, is_sc] : emitter.weight_arg_refs) {
        ent.weight_args.push_back(WeightArgRef{wn, is_sc});
    }
    ent.padded_seq_len               = seq_len;
    ent.uses_last_idx_arg            = use_dynamic_last_idx;
    ent.output_rows                  = out_rows;
    ent.output_cols                  = out_cols;
    ent.output_is_dynamic_cache_rows = return_all_rows && !lslot.valid_rows_ssa.empty();
    ent.dynamic_cache_cap            = static_cast<int>(lslot.dynamic_cap);
    for (const auto& [cname, lidx] : emitter.cache_slot_order) {
        ent.cache_slots.push_back(CacheSlotRef{cname, lidx});
    }

    auto [it, _] = exec_cache_.emplace(key, std::move(ent));
    return &it->second;
}

TpuBackend::CompiledDecodeLoopEntry* TpuBackend::get_or_compile_decode_loop(const CompiledIR& compiled,
                                                                            int               chunk_size) {
    if (!pjrt_ready_ || !api_->PJRT_Client_Compile || chunk_size <= 0) return nullptr;

    uint64_t key = hash_compiled_ir(compiled);
    hash_mix(key, weight_generation_);
    hash_mix(key, static_cast<uint64_t>(chunk_size));
    hash_mix(key, 0xDEADBEEF0001ULL ^ (use_bf16_kv_ ? 16ULL : 0ULL) ^ (concat_parallel_weights_ ? 32ULL : 0ULL));

    if (auto it = decode_loop_cache_.find(key); it != decode_loop_cache_.end()) {
        last_emitted_mlir_ = it->second.mlir_source;
        return &it->second;
    }

    std::unordered_map<std::string, WeightMeta> wm;
    for (const auto& [wname, wb] : weights_) {
        wm[wname] = WeightMeta{wb.name, wb.logical_dims, wb.rows, wb.cols, wb.q_group_size, wb.q8_transposed, wb.pjrt_dtype};
    }
    std::unordered_map<std::string, CacheMeta> cm;
    for (const auto& [cname, cb] : caches_) {
        cm[cname] = CacheMeta{cb.spec, cb.pjrt_dtype};
    }

    const bool bf16_attn = prefer_bf16_weights_ || use_bf16_kv_;
    StableHloForwardEmitter emitter(compiled, cfg_, wm, cm, /*L=*/1, /*tok_mode=*/true,
                                    /*greedy=*/true, /*all_rows=*/false, /*record_train=*/false,
                                    bf16_attn, concat_parallel_weights_, /*dyn_last_idx=*/false);
    std::string mlir = emitter.emit_decode_while_module(chunk_size);
    if (mlir.empty()) return nullptr;
    last_emitted_mlir_ = mlir;

    const auto compile_opts = tpu::build_compile_options_proto(1, 1);
    PJRT_Program prog{};
    prog.struct_size = PJRT_Program_STRUCT_SIZE;
    prog.code        = mlir.data();
    prog.code_size   = mlir.size();
    prog.format      = "mlir";
    prog.format_size = 4;

    PJRT_Client_Compile_Args cargs{};
    cargs.struct_size          = PJRT_Client_Compile_Args_STRUCT_SIZE;
    cargs.client               = client_;
    cargs.program              = &prog;
    cargs.compile_options      = reinterpret_cast<const char*>(compile_opts.data());
    cargs.compile_options_size = compile_opts.size();

    if (!check_pjrt_error(api_->PJRT_Client_Compile(&cargs), "PJRT_Client_Compile(decode_while)") || !cargs.executable) {
        return nullptr;
    }

    CompiledDecodeLoopEntry ent;
    ent.executable       = cargs.executable;
    ent.mlir_source      = std::move(mlir);
    for (const auto& [wn, is_sc] : emitter.weight_arg_refs) {
        ent.weight_args.push_back(WeightArgRef{wn, is_sc});
    }
    ent.chunk_size       = chunk_size;
    for (const auto& [cname, lidx] : emitter.cache_slot_order) {
        ent.cache_slots.push_back(CacheSlotRef{cname, lidx});
    }
    auto [it, _] = decode_loop_cache_.emplace(key, std::move(ent));
    return &it->second;
}

bool TpuBackend::execute(const CompiledIR&           compiled,
                         const std::vector<int32_t>& tokens,
                         int                         n_past,
                         std::vector<float>&         out_logits) {
    if (!pjrt_ready_ || tokens.empty()) return false;
    const int L = static_cast<int>(tokens.size());
    int L_pad = L;
    bool use_dyn_last = false;
    if (enable_prefill_buckets_ && L > 1 && can_bucket_prefill_ir(compiled)) {
        int cand = choose_prefill_bucket(L);
        int min_cap = std::numeric_limits<int>::max();
        for (const auto& [_, bank] : caches_) min_cap = std::min(min_cap, bank.spec.length);
        if (cand > L && n_past + cand <= min_cap) {
            L_pad        = cand;
            use_dyn_last = true;
        }
    }

    auto* entry = get_or_compile_forward(compiled, L_pad, /*is_token_mode=*/true,
                                         /*greedy_argmax=*/false, /*return_all_rows=*/false,
                                         use_dyn_last);
    if (!entry) return false;

    std::vector<int32_t> padded_toks;
    const int32_t* tok_ptr = tokens.data();
    if (L_pad > L) {
        padded_toks.assign(static_cast<size_t>(L_pad), tokens.back());
        std::copy(tokens.begin(), tokens.end(), padded_toks.begin());
        tok_ptr = padded_toks.data();
    }

    PJRT_Buffer* tok_buf  = upload_buffer(tok_ptr, PJRT_Buffer_Type_S32, {L_pad});
    PJRT_Buffer* meta_buf = nullptr;
    if (use_dyn_last) {
        int32_t meta[2] = {static_cast<int32_t>(n_past), static_cast<int32_t>(L - 1)};
        meta_buf = upload_buffer(meta, PJRT_Buffer_Type_S32, {2});
    } else {
        int32_t npast_val = static_cast<int32_t>(n_past);
        meta_buf = upload_buffer(&npast_val, PJRT_Buffer_Type_S32, {});
    }
    if (!tok_buf || !meta_buf) {
        destroy_buffer(tok_buf);
        destroy_buffer(meta_buf);
        return false;
    }

    std::vector<PJRT_Buffer*> args;
    args.reserve(2 + entry->weight_args.size() + entry->cache_slots.size());
    args.push_back(tok_buf);
    args.push_back(meta_buf);
    for (const auto& wa : entry->weight_args) {
        const auto& wb = weights_.at(wa.name);
        args.push_back(wa.is_scale ? wb.scale_buf : wb.device_buf);
    }
    for (const auto& cs : entry->cache_slots) args.push_back(caches_.at(cs.name).layer_bufs[static_cast<size_t>(cs.layer_idx)]);

    const size_t n_outs = 1 + entry->cache_slots.size();
    std::vector<PJRT_Buffer*> out_bufs(n_outs, nullptr);
    PJRT_Buffer* const* arg_lists[1] = {args.data()};
    PJRT_Buffer**       out_lists[1] = {out_bufs.data()};
    PJRT_Event*         done_ev      = nullptr;

    PJRT_ExecuteOptions opts{};
    opts.struct_size = sizeof(PJRT_ExecuteOptions);

    PJRT_LoadedExecutable_Execute_Args ex{};
    ex.struct_size            = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex.executable             = entry->executable;
    ex.options                = &opts;
    ex.argument_lists         = arg_lists;
    ex.num_devices            = 1;
    ex.num_args               = args.size();
    ex.output_lists           = out_lists;
    ex.device_complete_events = &done_ev;

    const bool ok = check_pjrt_error(api_->PJRT_LoadedExecutable_Execute(&ex), "PJRT_LoadedExecutable_Execute");
    if (done_ev) await_and_destroy_event(done_ev, "Execute event");
    destroy_buffer(tok_buf);
    destroy_buffer(meta_buf);
    if (!ok || !out_bufs[0]) {
        for (auto*& ob : out_bufs) destroy_buffer(ob);
        return false;
    }

    // Replace resident HBM cache buffers in-place (zero-copy donated HBM buffers!)
    for (size_t i = 0; i < entry->cache_slots.size(); ++i) {
        const auto& cs = entry->cache_slots[i];
        auto& bank = caches_.at(cs.name);
        destroy_buffer(bank.layer_bufs[static_cast<size_t>(cs.layer_idx)]);
        bank.layer_bufs[static_cast<size_t>(cs.layer_idx)] = out_bufs[1 + i];
        bank.filled[static_cast<size_t>(cs.layer_idx)] =
            (bank.spec.mode == CacheMode::Set) ? std::min(L, bank.spec.length)
                                               : std::min(bank.spec.length, n_past + L);
    }

    out_logits.resize(static_cast<size_t>(entry->output_cols));
    const bool dl_ok = download_buffer(out_bufs[0], out_logits.data(), out_logits.size() * sizeof(float));
    destroy_buffer(out_bufs[0]);
    return dl_ok;
}

bool TpuBackend::execute_greedy(const CompiledIR&           compiled,
                                const std::vector<int32_t>& tokens,
                                int                         n_past,
                                int32_t&                    out_next_token) {
    if (!pjrt_ready_ || tokens.empty()) return false;
    const int L = static_cast<int>(tokens.size());
    int L_pad = L;
    bool use_dyn_last = false;
    if (enable_prefill_buckets_ && L > 1 && can_bucket_prefill_ir(compiled)) {
        int cand = choose_prefill_bucket(L);
        int min_cap = std::numeric_limits<int>::max();
        for (const auto& [_, bank] : caches_) min_cap = std::min(min_cap, bank.spec.length);
        if (cand > L && n_past + cand <= min_cap) {
            L_pad        = cand;
            use_dyn_last = true;
        }
    }

    auto* entry = get_or_compile_forward(compiled, L_pad, /*is_token_mode=*/true,
                                         /*greedy_argmax=*/true, /*return_all_rows=*/false,
                                         use_dyn_last);
    if (!entry) return false;

    std::vector<int32_t> padded_toks;
    const int32_t* tok_ptr = tokens.data();
    if (L_pad > L) {
        padded_toks.assign(static_cast<size_t>(L_pad), tokens.back());
        std::copy(tokens.begin(), tokens.end(), padded_toks.begin());
        tok_ptr = padded_toks.data();
    }

    PJRT_Buffer* tok_buf  = upload_buffer(tok_ptr, PJRT_Buffer_Type_S32, {L_pad});
    PJRT_Buffer* meta_buf = nullptr;
    if (use_dyn_last) {
        int32_t meta[2] = {static_cast<int32_t>(n_past), static_cast<int32_t>(L - 1)};
        meta_buf = upload_buffer(meta, PJRT_Buffer_Type_S32, {2});
    } else {
        int32_t npast_val = static_cast<int32_t>(n_past);
        meta_buf = upload_buffer(&npast_val, PJRT_Buffer_Type_S32, {});
    }
    if (!tok_buf || !meta_buf) {
        destroy_buffer(tok_buf);
        destroy_buffer(meta_buf);
        return false;
    }

    std::vector<PJRT_Buffer*> args;
    args.reserve(2 + entry->weight_args.size() + entry->cache_slots.size());
    args.push_back(tok_buf);
    args.push_back(meta_buf);
    for (const auto& wa : entry->weight_args) {
        const auto& wb = weights_.at(wa.name);
        args.push_back(wa.is_scale ? wb.scale_buf : wb.device_buf);
    }
    for (const auto& cs : entry->cache_slots) args.push_back(caches_.at(cs.name).layer_bufs[static_cast<size_t>(cs.layer_idx)]);

    const size_t n_outs = 1 + entry->cache_slots.size();
    std::vector<PJRT_Buffer*> out_bufs(n_outs, nullptr);
    PJRT_Buffer* const* arg_lists[1] = {args.data()};
    PJRT_Buffer**       out_lists[1] = {out_bufs.data()};
    PJRT_Event*         done_ev      = nullptr;

    PJRT_ExecuteOptions opts{};
    opts.struct_size = sizeof(PJRT_ExecuteOptions);

    PJRT_LoadedExecutable_Execute_Args ex{};
    ex.struct_size            = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex.executable             = entry->executable;
    ex.options                = &opts;
    ex.argument_lists         = arg_lists;
    ex.num_devices            = 1;
    ex.num_args               = args.size();
    ex.output_lists           = out_lists;
    ex.device_complete_events = &done_ev;

    const bool ok = check_pjrt_error(api_->PJRT_LoadedExecutable_Execute(&ex), "PJRT_LoadedExecutable_Execute(greedy)");
    if (done_ev) await_and_destroy_event(done_ev, "Execute(greedy) event");
    destroy_buffer(tok_buf);
    destroy_buffer(meta_buf);
    if (!ok || !out_bufs[0]) {
        for (auto*& ob : out_bufs) destroy_buffer(ob);
        return false;
    }

    for (size_t i = 0; i < entry->cache_slots.size(); ++i) {
        const auto& cs = entry->cache_slots[i];
        auto& bank = caches_.at(cs.name);
        destroy_buffer(bank.layer_bufs[static_cast<size_t>(cs.layer_idx)]);
        bank.layer_bufs[static_cast<size_t>(cs.layer_idx)] = out_bufs[1 + i];
        bank.filled[static_cast<size_t>(cs.layer_idx)] =
            (bank.spec.mode == CacheMode::Set) ? std::min(L, bank.spec.length)
                                               : std::min(bank.spec.length, n_past + L);
    }

    int32_t tok = 0;
    const bool dl_ok = download_buffer(out_bufs[0], &tok, sizeof(int32_t));
    destroy_buffer(out_bufs[0]);
    if (dl_ok) out_next_token = tok;
    return dl_ok;
}

bool TpuBackend::decode_greedy_steps(const CompiledIR&     compiled,
                                     int32_t               first_token,
                                     int                   n_past,
                                     int                   n_steps,
                                     int                   eos_id,
                                     int                   bos_id,
                                     bool                  stop_on_eos,
                                     std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (!pjrt_ready_) return false;
    if (n_steps <= 0) return true;
    if (n_steps == 1 || decode_chunk_size_ <= 1) {
        return Backend::decode_greedy_steps(compiled, first_token, n_past, n_steps,
                                            eos_id, bos_id, stop_on_eos, out_tokens);
    }

    const int chunk = decode_chunk_size_;
    auto* entry = get_or_compile_decode_loop(compiled, chunk);
    if (!entry) {
        return Backend::decode_greedy_steps(compiled, first_token, n_past, n_steps,
                                            eos_id, bos_id, stop_on_eos, out_tokens);
    }

    out_tokens.reserve(static_cast<size_t>(n_steps));
    std::vector<int32_t> host_packed(static_cast<size_t>(chunk + 1), 0);
    std::vector<PJRT_Buffer*> args;
    args.reserve(1 + entry->weight_args.size() + entry->cache_slots.size());
    const size_t n_outs = 1 + entry->cache_slots.size();
    std::vector<PJRT_Buffer*> out_bufs(n_outs, nullptr);

    int32_t cur_tok  = first_token;
    int     cur_past = n_past;
    int     rem      = n_steps;

    while (rem > 0) {
        const int run_steps = std::min(rem, chunk);
        int32_t ctrl[6] = {
            cur_tok,
            static_cast<int32_t>(cur_past),
            static_cast<int32_t>(run_steps),
            static_cast<int32_t>(eos_id),
            static_cast<int32_t>(bos_id),
            stop_on_eos ? 1 : 0,
        };
        PJRT_Buffer* ctrl_buf = upload_buffer(ctrl, PJRT_Buffer_Type_S32, {6});
        if (!ctrl_buf) return false;

        args.clear();
        args.push_back(ctrl_buf);
        for (const auto& wa : entry->weight_args) {
            const auto& wb = weights_.at(wa.name);
            args.push_back(wa.is_scale ? wb.scale_buf : wb.device_buf);
        }
        for (const auto& cs : entry->cache_slots) args.push_back(caches_.at(cs.name).layer_bufs[static_cast<size_t>(cs.layer_idx)]);

        std::fill(out_bufs.begin(), out_bufs.end(), nullptr);
        PJRT_Buffer* const* arg_lists[1] = {args.data()};
        PJRT_Buffer**       out_lists[1] = {out_bufs.data()};
        PJRT_Event*         done_ev      = nullptr;

        PJRT_ExecuteOptions opts{};
        opts.struct_size = sizeof(PJRT_ExecuteOptions);

        PJRT_LoadedExecutable_Execute_Args ex{};
        ex.struct_size            = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
        ex.executable             = entry->executable;
        ex.options                = &opts;
        ex.argument_lists         = arg_lists;
        ex.num_devices            = 1;
        ex.num_args               = args.size();
        ex.output_lists           = out_lists;
        ex.device_complete_events = &done_ev;

        const bool ok = check_pjrt_error(api_->PJRT_LoadedExecutable_Execute(&ex),
                                         "PJRT_LoadedExecutable_Execute(decode_while)");
        if (done_ev) await_and_destroy_event(done_ev, "Execute(decode_while) event");
        destroy_buffer(ctrl_buf);
        if (!ok || !out_bufs[0]) {
            for (auto*& ob : out_bufs) destroy_buffer(ob);
            return false;
        }

        // Download compact [actual_steps, tok_0..tok_(chunk-1)] (260 bytes for chunk=64!)
        const bool dl_ok = download_buffer(out_bufs[0], host_packed.data(),
                                           host_packed.size() * sizeof(int32_t));
        destroy_buffer(out_bufs[0]);

        const int actual_steps = dl_ok ? std::clamp<int>(host_packed[0], 0, run_steps) : 0;

        // Swap donated HBM cache buffers in-place (zero host copy!)
        for (size_t i = 0; i < entry->cache_slots.size(); ++i) {
            const auto& cs = entry->cache_slots[i];
            auto& bank = caches_.at(cs.name);
            destroy_buffer(bank.layer_bufs[static_cast<size_t>(cs.layer_idx)]);
            bank.layer_bufs[static_cast<size_t>(cs.layer_idx)] = out_bufs[1 + i];
            bank.filled[static_cast<size_t>(cs.layer_idx)] =
                (bank.spec.mode == CacheMode::Set) ? std::min(1, bank.spec.length)
                                                   : std::min(bank.spec.length, cur_past + actual_steps);
        }
        if (!dl_ok) return false;

        auto is_eos_tok = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int32_t e : compiled.eos_ids) {
                if (tid == e) return true;
            }
            return false;
        };

        bool hit_eos = false;
        for (int s = 0; s < actual_steps; ++s) {
            const int32_t t = host_packed[static_cast<size_t>(1 + s)];
            out_tokens.push_back(t);
            cur_tok = t;
            if (stop_on_eos && is_eos_tok(t)) {
                hit_eos = true;
                break;
            }
        }
        cur_past += actual_steps;
        rem      -= actual_steps;
        if (hit_eos || actual_steps < run_steps) break;
    }
    return true;
}

bool TpuBackend::forward_batch(const CompiledIR&         compiled,
                               const std::vector<float>& inputs,
                               int                       batch_size,
                               std::vector<float>&       out_logits) {
    const int in_dim = resolve_input_dim(compiled);
    if (!pjrt_ready_ || batch_size <= 0 || in_dim <= 0) return false;
    auto* entry = get_or_compile_forward(compiled, batch_size, /*is_token_mode=*/false,
                                         /*greedy_argmax=*/false, /*return_all_rows=*/true);
    if (!entry) return false;

    PJRT_Buffer* in_buf    = upload_buffer(inputs.data(), PJRT_Buffer_Type_F32, {batch_size, in_dim});
    int32_t npast_val      = 0;
    PJRT_Buffer* npast_buf = upload_buffer(&npast_val, PJRT_Buffer_Type_S32, {});
    if (!in_buf || !npast_buf) {
        destroy_buffer(in_buf);
        destroy_buffer(npast_buf);
        return false;
    }

    std::vector<PJRT_Buffer*> args;
    args.reserve(2 + entry->weight_args.size() + entry->cache_slots.size());
    args.push_back(in_buf);
    args.push_back(npast_buf);
    for (const auto& wa : entry->weight_args) {
        const auto& wb = weights_.at(wa.name);
        args.push_back(wa.is_scale ? wb.scale_buf : wb.device_buf);
    }
    for (const auto& cs : entry->cache_slots) args.push_back(caches_.at(cs.name).layer_bufs[static_cast<size_t>(cs.layer_idx)]);

    const size_t n_outs = 1 + entry->cache_slots.size();
    std::vector<PJRT_Buffer*> out_bufs(n_outs, nullptr);
    PJRT_Buffer* const* arg_lists[1] = {args.data()};
    PJRT_Buffer**       out_lists[1] = {out_bufs.data()};
    PJRT_Event*         done_ev      = nullptr;

    PJRT_ExecuteOptions opts{};
    opts.struct_size = sizeof(PJRT_ExecuteOptions);

    PJRT_LoadedExecutable_Execute_Args ex{};
    ex.struct_size            = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex.executable             = entry->executable;
    ex.options                = &opts;
    ex.argument_lists         = arg_lists;
    ex.num_devices            = 1;
    ex.num_args               = args.size();
    ex.output_lists           = out_lists;
    ex.device_complete_events = &done_ev;

    const bool ok = check_pjrt_error(api_->PJRT_LoadedExecutable_Execute(&ex), "PJRT_LoadedExecutable_Execute(batch)");
    if (done_ev) await_and_destroy_event(done_ev, "Execute(batch) event");
    destroy_buffer(in_buf);
    destroy_buffer(npast_buf);
    if (!ok || !out_bufs[0]) {
        for (auto*& ob : out_bufs) destroy_buffer(ob);
        return false;
    }

    for (size_t i = 0; i < entry->cache_slots.size(); ++i) {
        const auto& cs = entry->cache_slots[i];
        auto& bank = caches_.at(cs.name);
        destroy_buffer(bank.layer_bufs[static_cast<size_t>(cs.layer_idx)]);
        bank.layer_bufs[static_cast<size_t>(cs.layer_idx)] = out_bufs[1 + i];
        bank.filled[static_cast<size_t>(cs.layer_idx)] = std::min(bank.spec.length, batch_size);
    }

    std::vector<float> raw_out(static_cast<size_t>(entry->output_rows) * static_cast<size_t>(entry->output_cols));
    const bool dl_ok = download_buffer(out_bufs[0], raw_out.data(), raw_out.size() * sizeof(float));
    destroy_buffer(out_bufs[0]);
    if (!dl_ok) return false;

    if (entry->output_is_dynamic_cache_rows && entry->dynamic_cache_cap > 0) {
        const int valid_r = std::min(entry->dynamic_cache_cap, batch_size);
        raw_out.resize(static_cast<size_t>(valid_r) * static_cast<size_t>(entry->output_cols));
    }
    out_logits = std::move(raw_out);
    return true;
}

// ============================================================================
// Whole-Graph TPU Training (Forward + Loss + Reverse-Mode Autodiff + AdamW/SGD)
// ============================================================================
TpuBackend::CompiledTrainEntry* TpuBackend::get_or_compile_train(const CompiledIR&  compiled,
                                                                 int                batch_or_seq,
                                                                 int                loss_mode,
                                                                 const TrainConfig& train_cfg,
                                                                 float              max_grad_norm) {
    if (!pjrt_ready_ || !api_->PJRT_Client_Compile) return nullptr;

    uint64_t key = hash_compiled_ir(compiled);
    hash_mix(key, weight_generation_);
    hash_mix(key, static_cast<uint64_t>(batch_or_seq));
    hash_mix(key, static_cast<uint64_t>(loss_mode));
    hash_mix(key, static_cast<uint64_t>(train_cfg.optimizer));
    uint32_t fb = 0;
    std::memcpy(&fb, &train_cfg.weight_decay, 4); hash_mix(key, fb);
    std::memcpy(&fb, &train_cfg.beta1, 4);        hash_mix(key, fb);
    std::memcpy(&fb, &train_cfg.beta2, 4);        hash_mix(key, fb);
    std::memcpy(&fb, &train_cfg.eps, 4);          hash_mix(key, fb);
    std::memcpy(&fb, &max_grad_norm, 4);          hash_mix(key, fb);
    hash_mix(key, train_cfg.frozen_weights.invert ? 1ULL : 0ULL);
    for (const auto& p : train_cfg.frozen_weights.patterns) hash_str(key, p);

    if (auto it = train_cache_.find(key); it != train_cache_.end()) {
        last_emitted_mlir_ = it->second.mlir_source;
        return &it->second;
    }

    std::unordered_map<std::string, WeightMeta> wm;
    for (const auto& [wname, wb] : weights_) {
        wm[wname] = WeightMeta{wb.name, wb.logical_dims, wb.rows, wb.cols, wb.q_group_size, wb.q8_transposed, wb.pjrt_dtype};
    }
    TrainEmitResult tr;
    const int in_dim = (loss_mode == 1) ? 0 : resolve_input_dim(compiled);
    std::unordered_map<std::string, CacheMeta> cm_train;
    for (const auto& [cname, cb] : caches_) {
        cm_train[cname] = CacheMeta{cb.spec, cb.pjrt_dtype};
    }
    if (!emit_stablehlo_train_module(compiled, cfg_, wm, cm_train, batch_or_seq, in_dim,
                                     loss_mode, train_cfg, max_grad_norm, tr)) {
        return nullptr;
    }
    last_emitted_mlir_ = tr.mlir;

    const auto compile_opts = tpu::build_compile_options_proto(1, 1);
    PJRT_Program prog{};
    prog.struct_size = PJRT_Program_STRUCT_SIZE;
    prog.code        = tr.mlir.data();
    prog.code_size   = tr.mlir.size();
    prog.format      = "mlir";
    prog.format_size = 4;

    PJRT_Client_Compile_Args cargs{};
    cargs.struct_size          = PJRT_Client_Compile_Args_STRUCT_SIZE;
    cargs.client               = client_;
    cargs.program              = &prog;
    cargs.compile_options      = reinterpret_cast<const char*>(compile_opts.data());
    cargs.compile_options_size = compile_opts.size();

    if (!check_pjrt_error(api_->PJRT_Client_Compile(&cargs), "PJRT_Client_Compile(train)") || !cargs.executable) {
        return nullptr;
    }

    CompiledTrainEntry ent;
    ent.executable            = cargs.executable;
    ent.mlir_source           = std::move(tr.mlir);
    ent.weight_arg_names      = std::move(tr.weight_arg_names);
    ent.trainable_param_names = std::move(tr.trainable_param_names);
    auto [it, _] = train_cache_.emplace(key, std::move(ent));
    return &it->second;
}

bool TpuBackend::run_train_common(const CompiledIR&           compiled,
                                  const void*                 x_data,
                                  PJRT_Buffer_Type            x_dtype,
                                  const std::vector<int64_t>& x_dims,
                                  const void*                 y_data,
                                  PJRT_Buffer_Type            y_dtype,
                                  const std::vector<int64_t>& y_dims,
                                  int                         n_items,
                                  int                         loss_mode,
                                  const TrainConfig&          train_cfg,
                                  float                       max_grad_norm,
                                  TrainMetrics&               out_metrics) {
    if (!pjrt_ready_ || n_items <= 0) return false;
    auto* entry = get_or_compile_train(compiled, n_items, loss_mode, train_cfg, max_grad_norm);
    if (!entry) return false;

    // Lazily allocate HBM AdamW moment buffers (zero-initialized once!)
    const bool is_adam = (train_cfg.optimizer == OptimizerType::AdamW);
    if (is_adam) {
        for (const auto& pn : entry->trainable_param_names) {
            auto& wb = weights_.at(pn);
            if (!wb.adam_m_buf || !wb.adam_v_buf) {
                std::vector<int64_t> bdims = (wb.logical_dims.size() == 1)
                                                 ? std::vector<int64_t>{wb.cols}
                                                 : std::vector<int64_t>{wb.rows, wb.cols};
                std::vector<float> zeros(static_cast<size_t>(wb.rows) * static_cast<size_t>(wb.cols), 0.0f);
                if (!wb.adam_m_buf) wb.adam_m_buf = upload_buffer(zeros.data(), PJRT_Buffer_Type_F32, bdims);
                if (!wb.adam_v_buf) wb.adam_v_buf = upload_buffer(zeros.data(), PJRT_Buffer_Type_F32, bdims);
                if (!wb.adam_m_buf || !wb.adam_v_buf) return false;
            }
        }
    }

    adam_step_ += 1;
    const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step_));
    const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step_));
    int32_t npast0  = 0;

    PJRT_Buffer* x_buf   = upload_buffer(x_data, x_dtype, x_dims);
    PJRT_Buffer* np_buf  = upload_buffer(&npast0, PJRT_Buffer_Type_S32, {});
    PJRT_Buffer* y_buf   = upload_buffer(y_data, y_dtype, y_dims);
    PJRT_Buffer* lr_buf  = upload_buffer(&train_cfg.lr, PJRT_Buffer_Type_F32, {});
    PJRT_Buffer* bc1_buf = upload_buffer(&bc1, PJRT_Buffer_Type_F32, {});
    PJRT_Buffer* bc2_buf = upload_buffer(&bc2, PJRT_Buffer_Type_F32, {});

    auto free_tmps = [&]() {
        destroy_buffer(x_buf);
        destroy_buffer(np_buf);
        destroy_buffer(y_buf);
        destroy_buffer(lr_buf);
        destroy_buffer(bc1_buf);
        destroy_buffer(bc2_buf);
    };
    if (!x_buf || !np_buf || !y_buf || !lr_buf || !bc1_buf || !bc2_buf) {
        free_tmps();
        return false;
    }

    std::vector<PJRT_Buffer*> args;
    args.push_back(x_buf);
    args.push_back(np_buf);
    for (const auto& wn : entry->weight_arg_names) args.push_back(weights_.at(wn).device_buf);
    args.push_back(y_buf);
    args.push_back(lr_buf);
    args.push_back(bc1_buf);
    args.push_back(bc2_buf);
    if (is_adam) {
        for (const auto& pn : entry->trainable_param_names) {
            auto& wb = weights_.at(pn);
            args.push_back(wb.adam_m_buf);
            args.push_back(wb.adam_v_buf);
        }
    }

    const size_t per_param_outs = is_adam ? 3u : 1u;
    const size_t n_outs = 2u + entry->trainable_param_names.size() * per_param_outs;
    std::vector<PJRT_Buffer*> out_bufs(n_outs, nullptr);
    PJRT_Buffer* const* arg_lists[1] = {args.data()};
    PJRT_Buffer**       out_lists[1] = {out_bufs.data()};
    PJRT_Event*         done_ev      = nullptr;

    PJRT_ExecuteOptions opts{};
    opts.struct_size = sizeof(PJRT_ExecuteOptions);

    PJRT_LoadedExecutable_Execute_Args ex{};
    ex.struct_size            = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex.executable             = entry->executable;
    ex.options                = &opts;
    ex.argument_lists         = arg_lists;
    ex.num_devices            = 1;
    ex.num_args               = args.size();
    ex.output_lists           = out_lists;
    ex.device_complete_events = &done_ev;

    const bool ok = check_pjrt_error(api_->PJRT_LoadedExecutable_Execute(&ex), "PJRT_LoadedExecutable_Execute(train)");
    if (done_ev) await_and_destroy_event(done_ev, "Execute(train) event");
    free_tmps();
    if (!ok || !out_bufs[0] || !out_bufs[1]) {
        for (auto*& ob : out_bufs) destroy_buffer(ob);
        return false;
    }

    // Swap updated weights & Adam states in HBM (zero host copy for weights!)
    size_t oidx = 2;
    for (const auto& pn : entry->trainable_param_names) {
        auto& wb = weights_.at(pn);
        destroy_buffer(wb.device_buf);
        wb.device_buf = out_bufs[oidx++];
        if (is_adam) {
            destroy_buffer(wb.adam_m_buf);
            destroy_buffer(wb.adam_v_buf);
            wb.adam_m_buf = out_bufs[oidx++];
            wb.adam_v_buf = out_bufs[oidx++];
        }
    }

    float loss_val = 0.0f, correct_val = 0.0f;
    const bool dl0 = download_buffer(out_bufs[0], &loss_val, sizeof(float));
    const bool dl1 = download_buffer(out_bufs[1], &correct_val, sizeof(float));
    destroy_buffer(out_bufs[0]);
    destroy_buffer(out_bufs[1]);
    if (!dl0 || !dl1) return false;

    out_metrics.total    = n_items;
    out_metrics.correct  = static_cast<int>(std::lround(correct_val));
    out_metrics.loss     = static_cast<double>(loss_val);
    out_metrics.accuracy = (n_items > 0) ? (static_cast<double>(out_metrics.correct) / static_cast<double>(n_items)) : 0.0;
    return true;
}

static bool tpu_check_differentiable_ir(const CompiledIR& compiled) {
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto op = compiled.ir.ops[i].op;
        switch (op) {
            case OpType::WHERE:
            case OpType::TOPK:
            case OpType::MOE_DISPATCH:
            case OpType::SPARSE_MOE:
            case OpType::QSA_ATTENTION:
            case OpType::GATED_DELTANET:
            case OpType::PLE_LAYER:
            case OpType::HC_EXPAND:
            case OpType::HC_PRE_MIX:
            case OpType::HC_INJECT:
            case OpType::CASCADE_GQA_ATTENTION:
                std::fprintf(stderr,
                             "[llmoo/tpu] Backward error: operator '%s' (op #%zu) is non-differentiable or unsupported in autograd\n",
                             op_type_name(op), i);
                return false;
            default:
                break;
        }
    }
    return true;
}

static bool tpu_can_emit_native_backward(const CompiledIR& compiled) {
    for (const auto& nd : compiled.ir.ops) {
        switch (nd.op) {
            case OpType::LINEAR:
            case OpType::EMBEDDING:
            case OpType::RELU:
            case OpType::SILU:
            case OpType::SIGMOID:
            case OpType::TANH:
            case OpType::GELU:
            case OpType::SWIGLU:
            case OpType::GEGLU:
            case OpType::RESIDUAL_ADD:
            case OpType::LOGIT_SOFTCAP:
            case OpType::RMS_NORM:
            case OpType::ROPE_NEOX:
            case OpType::CACHE_APPEND:
            case OpType::CACHE_RING:
            case OpType::CACHE_SET:
            case OpType::GQA_ATTENTION:
            case OpType::BIDIR_ATTENTION:
                break;
            case OpType::EW_ADD:
            case OpType::EW_SUB:
            case OpType::EW_MUL:
            case OpType::SCALE:
                // Learned-weight or broadcast EW ops use full-coverage reverse autodiff path
                if (!nd.weight.empty()) return false;
                break;
            default:
                return false;
        }
    }
    return true;
}

bool TpuBackend::sync_cpu_train_fallback(const CompiledIR& compiled) {
    if (!pjrt_ready_) return false;
    if (!cpu_train_fallback_ || cpu_fallback_gen_ != weight_generation_) {
        std::vector<io::ExportTensorF32> cur_weights;
        if (!export_weights_f32(cur_weights)) return false;
        io::ParsedModel pm;
        pm.format = io::ModelFileFormat::LlmooNative;
        pm.cfg    = cfg_;
        for (const auto& t : cur_weights) {
            io::RawTensorData rt;
            rt.name  = t.name;
            rt.dims  = t.dims;
            rt.dtype = DType::F32;
            rt.bytes.resize(t.data.size() * sizeof(float));
            if (!t.data.empty()) std::memcpy(rt.bytes.data(), t.data.data(), rt.bytes.size());
            pm.tensors.push_back(std::move(rt));
        }
        cpu_train_fallback_ = create_cpu_backend();
        if (!cpu_train_fallback_) return false;
        ModelConfig oc;
        VocabData ov;
        TensorShapeMap os;
        if (!cpu_train_fallback_->load_parsed_model(pm, oc, ov, os)) return false;
        if (!cpu_train_fallback_->init_caches(compiled)) return false;
        cpu_fallback_gen_ = weight_generation_;
    }
    return true;
}

bool TpuBackend::upload_updated_weights_from_cpu() {
    if (!cpu_train_fallback_) return false;
    std::vector<io::ExportTensorF32> updated;
    if (!cpu_train_fallback_->export_weights_f32(updated)) return false;
    for (const auto& t : updated) {
        auto it = weights_.find(t.name);
        if (it == weights_.end()) continue;
        auto& wb = it->second;
        std::vector<int64_t> bdims = (wb.logical_dims.size() == 1)
                                         ? std::vector<int64_t>{wb.cols}
                                         : std::vector<int64_t>{wb.rows, wb.cols};
        PJRT_Buffer* new_buf = nullptr;
        if (wb.pjrt_dtype == PJRT_Buffer_Type_BF16) {
            std::vector<uint16_t> bf16(t.data.size());
            for (size_t k = 0; k < t.data.size(); ++k) bf16[k] = tpu::f32_to_bf16(t.data[k]);
            new_buf = upload_buffer(bf16.data(), PJRT_Buffer_Type_BF16, bdims);
        } else {
            new_buf = upload_buffer(t.data.data(), PJRT_Buffer_Type_F32, bdims);
            wb.pjrt_dtype = PJRT_Buffer_Type_F32;
            if (wb.scale_buf) destroy_buffer(wb.scale_buf);
        }
        if (!new_buf) return false;
        destroy_buffer(wb.device_buf);
        wb.device_buf = new_buf;
    }
    return true;
}

bool TpuBackend::train_step(const CompiledIR&           compiled,
                            const std::vector<float>&   inputs,
                            const std::vector<int32_t>& labels,
                            int                         batch_size,
                            const TrainConfig&          train_cfg,
                            TrainMetrics&               out_metrics) {
    if (!tpu_check_differentiable_ir(compiled)) return false;
    const int in_dim = resolve_input_dim(compiled);
    if (batch_size <= 0 || in_dim <= 0) return false;
    if (!tpu_can_emit_native_backward(compiled)) {
        if (!sync_cpu_train_fallback(compiled)) return false;
        if (!cpu_train_fallback_->train_step(compiled, inputs, labels, batch_size, train_cfg, out_metrics)) return false;
        return upload_updated_weights_from_cpu();
    }
    return run_train_common(compiled,
                            inputs.data(), PJRT_Buffer_Type_F32, {batch_size, in_dim},
                            labels.data(), PJRT_Buffer_Type_S32, {batch_size},
                            batch_size, /*loss_mode=*/0, train_cfg, 0.0f, out_metrics);
}

bool TpuBackend::train_step_tokens(const CompiledIR&           compiled,
                                   const std::vector<int32_t>& tokens,
                                   const std::vector<int32_t>& targets,
                                   const TrainConfig&          train_cfg,
                                   TrainMetrics&               out_metrics,
                                   float                       max_grad_norm) {
    if (!tpu_check_differentiable_ir(compiled)) return false;
    if (tokens.empty() || tokens.size() != targets.size()) return false;
    if (!tpu_can_emit_native_backward(compiled)) {
        if (!sync_cpu_train_fallback(compiled)) return false;
        if (!cpu_train_fallback_->train_step_tokens(compiled, tokens, targets, train_cfg, out_metrics, max_grad_norm)) return false;
        return upload_updated_weights_from_cpu();
    }
    const int L = static_cast<int>(tokens.size());
    return run_train_common(compiled,
                            tokens.data(), PJRT_Buffer_Type_S32, {L},
                            targets.data(), PJRT_Buffer_Type_S32, {L},
                            L, /*loss_mode=*/1, train_cfg, max_grad_norm, out_metrics);
}

bool TpuBackend::train_step_mse(const CompiledIR&         compiled,
                                const std::vector<float>& inputs,
                                const std::vector<float>& targets,
                                int                       batch_size,
                                const TrainConfig&        train_cfg,
                                TrainMetrics&             out_metrics,
                                float                     max_grad_norm) {
    if (!tpu_check_differentiable_ir(compiled)) return false;
    const int in_dim = resolve_input_dim(compiled);
    if (batch_size <= 0 || in_dim <= 0 || targets.empty()) return false;
    if (!tpu_can_emit_native_backward(compiled) ||
        (targets.size() % static_cast<size_t>(batch_size) != 0)) {
        if (!sync_cpu_train_fallback(compiled)) return false;
        if (!cpu_train_fallback_->train_step_mse(compiled, inputs, targets, batch_size, train_cfg, out_metrics, max_grad_norm)) return false;
        return upload_updated_weights_from_cpu();
    }
    const int out_dim = static_cast<int>(targets.size()) / batch_size;
    return run_train_common(compiled,
                            inputs.data(), PJRT_Buffer_Type_F32, {batch_size, in_dim},
                            targets.data(), PJRT_Buffer_Type_F32, {batch_size, out_dim},
                            batch_size, /*loss_mode=*/2, train_cfg, max_grad_norm, out_metrics);
}

bool TpuBackend::export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const {
    if (!pjrt_ready_ || weight_order_.empty()) return false;
    out_tensors.clear();
    out_tensors.reserve(weight_order_.size());
    for (const auto& name : weight_order_) {
        const auto& wb = weights_.at(name);
        const size_t n = static_cast<size_t>(wb.rows) * static_cast<size_t>(wb.cols);
        std::vector<float> data(n, 0.0f);
        if (wb.pjrt_dtype == PJRT_Buffer_Type_S8 && wb.scale_buf && wb.q_group_size > 0) {
            std::vector<int8_t>   qs(n, 0);
            const int64_t G = wb.cols / wb.q_group_size;
            std::vector<uint16_t> sc(n / static_cast<size_t>(wb.q_group_size), 0);
            if (wb.q8_transposed) {
                if (!download_buffer_row_major(wb.device_buf, PJRT_Buffer_Type_S8, wb.cols, wb.rows, qs.data(), n)) return false;
                if (!download_buffer_row_major(wb.scale_buf, PJRT_Buffer_Type_BF16, G, wb.rows, sc.data(), sc.size() * sizeof(uint16_t))) return false;
            } else {
                if (!download_buffer_row_major(wb.device_buf, PJRT_Buffer_Type_S8, wb.rows, wb.cols, qs.data(), n)) return false;
                if (!download_buffer_row_major(wb.scale_buf, PJRT_Buffer_Type_BF16, wb.rows, G, sc.data(), sc.size() * sizeof(uint16_t))) return false;
            }
            const size_t gsz = static_cast<size_t>(wb.q_group_size);
            if (wb.q8_transposed) {
                const size_t R = static_cast<size_t>(wb.rows);
                const size_t K = static_cast<size_t>(wb.cols);
                for (size_t r = 0; r < R; ++r) {
                    for (size_t k = 0; k < K; ++k) {
                        data[r * K + k] = static_cast<float>(qs[k * R + r]) * tpu::bf16_to_f32(sc[(k / gsz) * R + r]);
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    data[i] = static_cast<float>(qs[i]) * tpu::bf16_to_f32(sc[i / gsz]);
                }
            }
        } else if (wb.pjrt_dtype == PJRT_Buffer_Type_BF16) {
            std::vector<uint16_t> bf16(n, 0);
            if (!download_buffer_row_major(wb.device_buf, PJRT_Buffer_Type_BF16, wb.rows, wb.cols, bf16.data(), n * sizeof(uint16_t))) return false;
            for (size_t i = 0; i < n; ++i) data[i] = tpu::bf16_to_f32(bf16[i]);
        } else {
            if (!download_buffer_row_major(wb.device_buf, PJRT_Buffer_Type_F32, wb.rows, wb.cols, data.data(), n * sizeof(float))) return false;
        }
        std::vector<int64_t> dims = wb.logical_dims;
        if (dims.empty()) dims = (wb.rows == 1) ? std::vector<int64_t>{wb.cols} : std::vector<int64_t>{wb.cols, wb.rows};
        out_tensors.push_back(io::ExportTensorF32{name, std::move(dims), std::move(data)});
    }
    return true;
}

bool TpuBackend::save_gguf(const char* gguf_path, const ModelConfig& cfg) const {
    std::vector<io::ExportTensorF32> tensors;
    if (!export_weights_f32(tensors)) return false;
    return io::save_model_file(gguf_path ? std::string(gguf_path) : std::string(),
                               io::ModelFileFormat::GGUF, cfg, VocabData{}, tensors);
}

#ifdef LLMOO_HAS_SERVING_SCHEDULE
bool TpuBackend::execute_ragged_paged(const CompiledIR&          compiled,
                                      const RaggedBatchEnvelope& env,
                                      PagedKvPool&               pool,
                                      std::vector<float>&        out_seq_last_logits) {
    if (!pjrt_ready_ || env.cu_seqlens.size() < 2) return false;
    const size_t B = env.cu_seqlens.size() - 1;
    out_seq_last_logits.clear();

    auto upload_cache_f32 = [&](const CacheBank& bank, const std::vector<float>& host_f32) -> PJRT_Buffer* {
        const std::vector<int64_t> dims = {bank.spec.length, bank.spec.feature_dim};
        if (bank.pjrt_dtype == PJRT_Buffer_Type_BF16) {
            std::vector<uint16_t> bf(host_f32.size());
            for (size_t i = 0; i < host_f32.size(); ++i) bf[i] = tpu::f32_to_bf16(host_f32[i]);
            return upload_buffer(bf.data(), PJRT_Buffer_Type_BF16, dims);
        }
        return upload_buffer(host_f32.data(), PJRT_Buffer_Type_F32, dims);
    };
    auto download_cache_f32 = [&](const CacheBank& bank, PJRT_Buffer* buf, std::vector<float>& host_f32) {
        if (bank.pjrt_dtype == PJRT_Buffer_Type_BF16) {
            std::vector<uint16_t> bf(host_f32.size(), 0);
            download_buffer_row_major(buf, PJRT_Buffer_Type_BF16, bank.spec.length, bank.spec.feature_dim,
                                      bf.data(), bf.size() * sizeof(uint16_t));
            for (size_t i = 0; i < host_f32.size(); ++i) host_f32[i] = tpu::bf16_to_f32(bf[i]);
        } else {
            download_buffer_row_major(buf, PJRT_Buffer_Type_F32, bank.spec.length, bank.spec.feature_dim,
                                      host_f32.data(), host_f32.size() * sizeof(float));
        }
    };

    for (size_t b = 0; b < B; ++b) {
        const int32_t t0 = env.cu_seqlens[b];
        const int32_t t1 = env.cu_seqlens[b + 1];
        if (t1 <= t0) continue;
        const int n_past_start = (static_cast<size_t>(t0) < env.pos_ids.size())
                                     ? env.pos_ids[static_cast<size_t>(t0)]
                                     : 0;
        const std::vector<int> empty_pt;
        const auto& pt = (b < env.page_tables.size()) ? env.page_tables[b] : empty_pt;
        const int32_t state_slot = (b < env.state_slots.size()) ? env.state_slots[b] : -1;

        // 1. Hydrate TPU HBM caches directly from PagedKvPool physical pages & SlotState!
        for (auto& [cname, bank] : caches_) {
            const int C = bank.spec.length;
            const int D = bank.spec.feature_dim;
            const size_t n_elems = static_cast<size_t>(C) * static_cast<size_t>(D);

            if (auto* pb = pool.find_paged_bank(cname)) {
                const int ps = pb->page_size;
                for (size_t l = 0; l < bank.layer_bufs.size() && l < pb->layers.size(); ++l) {
                    std::vector<float> host_buf(n_elems, 0.0f);
                    if (bank.spec.mode == CacheMode::Ring || pb->kind == VirtualCacheKind::PagedRing) {
                        const int p_begin = std::max(0, n_past_start - C);
                        for (int p = p_begin; p < n_past_start; ++p) {
                            const int lp  = p / ps;
                            const int off = p % ps;
                            if (lp >= 0 && static_cast<size_t>(lp) < pt.size() && pt[static_cast<size_t>(lp)] >= 0) {
                                const int phys = pt[static_cast<size_t>(lp)];
                                const float* src = pb->layers[l].data() +
                                                   (static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off)) * static_cast<size_t>(D);
                                std::copy_n(src, D, host_buf.data() + static_cast<size_t>(p % C) * static_cast<size_t>(D));
                            }
                        }
                        if (l < bank.filled.size()) bank.filled[l] = std::min(n_past_start, C);
                    } else {
                        const int p_end = std::min(n_past_start, C);
                        for (int p = 0; p < p_end; ++p) {
                            const int lp  = p / ps;
                            const int off = p % ps;
                            if (lp >= 0 && static_cast<size_t>(lp) < pt.size() && pt[static_cast<size_t>(lp)] >= 0) {
                                const int phys = pt[static_cast<size_t>(lp)];
                                const float* src = pb->layers[l].data() +
                                                   (static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off)) * static_cast<size_t>(D);
                                std::copy_n(src, D, host_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D));
                            }
                        }
                        if (l < bank.filled.size()) bank.filled[l] = p_end;
                    }
                    destroy_buffer(bank.layer_bufs[l]);
                    bank.layer_bufs[l] = upload_cache_f32(bank, host_buf);
                }
            } else if (auto* sb = pool.find_slot_bank(cname);
                       sb && state_slot >= 0 && state_slot < sb->max_concurrent_seqs) {
                const int slen = std::min(C, sb->state_len);
                const size_t stride = static_cast<size_t>(sb->state_len) * static_cast<size_t>(D);
                for (size_t l = 0; l < bank.layer_bufs.size() && l < sb->layers.size(); ++l) {
                    std::vector<float> host_buf(n_elems, 0.0f);
                    std::copy_n(sb->layers[l].data() + static_cast<size_t>(state_slot) * stride,
                                static_cast<size_t>(slen) * static_cast<size_t>(D), host_buf.data());
                    destroy_buffer(bank.layer_bufs[l]);
                    bank.layer_bufs[l] = upload_cache_f32(bank, host_buf);
                    if (l < bank.filled.size()) bank.filled[l] = (n_past_start > 0) ? C : 0;
                }
            } else {
                std::vector<float> zeros(n_elems, 0.0f);
                for (size_t l = 0; l < bank.layer_bufs.size(); ++l) {
                    destroy_buffer(bank.layer_bufs[l]);
                    bank.layer_bufs[l] = upload_cache_f32(bank, zeros);
                    if (l < bank.filled.size()) bank.filled[l] = 0;
                }
            }
        }

        // 2. Execute tokens for sequence b (reusing cached L=1 PJRT_LoadedExecutable) and sync Ring pages per step
        std::vector<float> seq_logits;
        for (int32_t t = t0; t < t1; ++t) {
            const int pos = (static_cast<size_t>(t) < env.pos_ids.size())
                                ? env.pos_ids[static_cast<size_t>(t)]
                                : (n_past_start + (t - t0));
            if (!execute(compiled, {env.tokens_flat[static_cast<size_t>(t)]}, pos, seq_logits)) {
                return false;
            }
            // Write Ring cache row for `pos` into PagedKvPool before later positions overwrite ring slot `pos % C`
            for (const auto& [cname, bank] : caches_) {
                if (bank.spec.mode != CacheMode::Ring) continue;
                auto* pb = pool.find_paged_bank(cname);
                if (!pb) continue;
                const int C  = bank.spec.length;
                const int D  = bank.spec.feature_dim;
                const int ps = pb->page_size;
                const int lp = pos / ps;
                const int off = pos % ps;
                if (lp < 0 || static_cast<size_t>(lp) >= pt.size() || pt[static_cast<size_t>(lp)] < 0) continue;
                const int phys = pt[static_cast<size_t>(lp)];
                std::vector<float> host_buf(static_cast<size_t>(C) * static_cast<size_t>(D));
                for (size_t l = 0; l < bank.layer_bufs.size() && l < pb->layers.size(); ++l) {
                    download_cache_f32(bank, bank.layer_bufs[l], host_buf);
                    float* dst = pb->layers[l].data() +
                                 (static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off)) * static_cast<size_t>(D);
                    std::copy_n(host_buf.data() + static_cast<size_t>(pos % C) * static_cast<size_t>(D), D, dst);
                }
            }
        }
        out_seq_last_logits.insert(out_seq_last_logits.end(), seq_logits.begin(), seq_logits.end());

        // 3. Scatter newly written Append pages & SlotState back into PagedKvPool
        for (const auto& [cname, bank] : caches_) {
            const int C = bank.spec.length;
            const int D = bank.spec.feature_dim;
            const size_t n_elems = static_cast<size_t>(C) * static_cast<size_t>(D);

            if (auto* pb = pool.find_paged_bank(cname)) {
                if (bank.spec.mode == CacheMode::Ring) continue; // already synced per token
                const int ps = pb->page_size;
                std::vector<float> host_buf(n_elems);
                for (size_t l = 0; l < bank.layer_bufs.size() && l < pb->layers.size(); ++l) {
                    download_cache_f32(bank, bank.layer_bufs[l], host_buf);
                    for (int32_t t = t0; t < t1; ++t) {
                        const int pos = (static_cast<size_t>(t) < env.pos_ids.size())
                                            ? env.pos_ids[static_cast<size_t>(t)]
                                            : (n_past_start + (t - t0));
                        if (pos < 0 || pos >= C) continue;
                        const int lp  = pos / ps;
                        const int off = pos % ps;
                        if (lp < 0 || static_cast<size_t>(lp) >= pt.size() || pt[static_cast<size_t>(lp)] < 0) continue;
                        const int phys = pt[static_cast<size_t>(lp)];
                        float* dst = pb->layers[l].data() +
                                     (static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off)) * static_cast<size_t>(D);
                        std::copy_n(host_buf.data() + static_cast<size_t>(pos) * static_cast<size_t>(D), D, dst);
                    }
                }
            } else if (auto* sb = pool.find_slot_bank(cname);
                       sb && state_slot >= 0 && state_slot < sb->max_concurrent_seqs) {
                const int slen = std::min(C, sb->state_len);
                const size_t stride = static_cast<size_t>(sb->state_len) * static_cast<size_t>(D);
                std::vector<float> host_buf(n_elems);
                for (size_t l = 0; l < bank.layer_bufs.size() && l < sb->layers.size(); ++l) {
                    download_cache_f32(bank, bank.layer_bufs[l], host_buf);
                    std::copy_n(host_buf.data(), static_cast<size_t>(slen) * static_cast<size_t>(D),
                                sb->layers[l].data() + static_cast<size_t>(state_slot) * stride);
                }
            }
        }
    }
    return true;
}
#endif

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<TpuBackend>();
}

} // namespace llmoo
