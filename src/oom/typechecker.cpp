#include "llmoo/oom/typechecker.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <queue>
#include <sstream>
#include <unordered_set>

namespace llmoo::oom {

std::string OomType::to_string() const {
    auto fmt_dims = [&](const std::vector<SymDim>& ds) {
        std::string s = "[";
        for (size_t i = 0; i < ds.size(); ++i) {
            if (i > 0) s += ", ";
            s += ds[i].to_string();
        }
        s += "]";
        return s;
    };

    switch (kind) {
        case Kind::Unknown:        return "unknown";
        case Kind::Error:          return "<error>";
        case Kind::Int:            return "int";
        case Kind::Float:          return "float";
        case Kind::Bool:           return "bool";
        case Kind::String:         return "string";
        case Kind::IntList:        return "int[]";
        case Kind::FloatList:      return "float[]";
        case Kind::StrList:        return "string[]";
        case Kind::Config:         return "Config";
        case Kind::Arch:           return "Arch";
        case Kind::LayerRef:       return "Layer<" + ref_name + ">";
        case Kind::Prefix:         return "prefix";
        case Kind::Block:          return ref_name.empty() ? "Block" : ("Block<" + ref_name + ">");
        case Kind::Weight:         return "weight<" + oom_dtype_str(dtype) + fmt_dims(dims) + ">";
        case Kind::Cache: {
            std::string s = std::string(cache_mode_name(cache_mode)) + "<" + oom_dtype_str(dtype) + ">";
            s += fmt_dims(dims);
            return s;
        }
        case Kind::Tensor:         return oom_dtype_str(dtype) + fmt_dims(dims);
        case Kind::Tuple: {
            std::string s = "(";
            for (size_t i = 0; i < tuple_elems.size(); ++i) {
                if (i > 0) s += ", ";
                s += tuple_elems[i].to_string();
            }
            s += ")";
            return s;
        }
        case Kind::DatasetSpec:    return "DatasetSpec";
        case Kind::OptimizerSpec:  return "OptimizerSpec";
        case Kind::CheckpointSpec: return "CheckpointSpec";
        case Kind::TrainSpec:      return "TrainSpec";
        case Kind::MoeSchedule:     return "MoeSchedule";
        case Kind::ServingSchedule: return "ServingSchedule";
        case Kind::ComputeSchedule: return "ComputeSchedule";
        case Kind::Request:         return "Request";
        case Kind::State:           return "State";
        case Kind::Response:        return "Response";
        case Kind::Bytes:           return "bytes";
        case Kind::Dict:            return "dict";
        case Kind::WeightsHandle:   return ref_name.empty() ? "Weights" : ("Weights<" + ref_name + ">");
        case Kind::ModuleHandle:    return ref_name.empty() ? "Module" : ("Module<" + ref_name + ">");
        case Kind::CppCodecHandle:  return ref_name.empty() ? "CppCodec" : ("CppCodec<" + ref_name + ">");
    }
    return "unknown";
}

std::string OomType::human_type_label() const {
    switch (kind) {
        case Kind::Unknown:        return "unknown";
        case Kind::Error:          return "<error>";
        case Kind::Int:            return "int";
        case Kind::Float:          return "float";
        case Kind::Bool:           return "bool";
        case Kind::String:         return "string";
        case Kind::IntList:        return "int[]";
        case Kind::FloatList:      return "float[]";
        case Kind::StrList:        return "string[]";
        case Kind::Config:         return "Config";
        case Kind::Arch:           return "Arch";
        case Kind::LayerRef:       return "LayerStack";
        case Kind::Prefix:         return "WeightPrefix";
        case Kind::Block:          return "Block";
        case Kind::Weight: {
            std::string label;
            if (dtype_is_quantized(dtype)) label += "Quant ";
            if (!dims.empty()) label += std::to_string(dims.size()) + "D ";
            label += "Weight";
            return label;
        }
        case Kind::Cache:
            return (cache_mode == CacheMode::Set) ? "State Cache" : "KV Cache";
        case Kind::Tensor: {
            const bool is_token = (dtype == DType::I32 || dtype == DType::I64);
            if (dims.empty()) return is_token ? "Token Tensor" : "Tensor";
            if (dims.front().is_ellipsis) {
                return is_token ? "N-D Token Tensor" : "N-D Tensor";
            }
            return std::to_string(dims.size()) + (is_token ? "D Token Tensor" : "D Tensor");
        }
        case Kind::Tuple:          return "Tuple";
        case Kind::DatasetSpec:    return "DatasetSpec";
        case Kind::OptimizerSpec:  return "OptimizerSpec";
        case Kind::CheckpointSpec: return "CheckpointSpec";
        case Kind::TrainSpec:      return "TrainSpec";
        case Kind::MoeSchedule:     return "MoeSchedule";
        case Kind::ServingSchedule: return "ServingSchedule";
        case Kind::ComputeSchedule: return "ComputeSchedule";
        case Kind::Request:         return "Request";
        case Kind::State:           return "State";
        case Kind::Response:        return "Response";
        case Kind::Bytes:           return "Bytes";
        case Kind::Dict:            return "Dict";
        case Kind::WeightsHandle:   return "Weights";
        case Kind::ModuleHandle:    return "Sub-OOM Module";
        case Kind::CppCodecHandle:  return "C++ Codec";
    }
    return "unknown";
}

std::string OomType::human_detail() const {
    auto fmt_dims = [&](const std::vector<SymDim>& ds) {
        std::string s = "[";
        for (size_t i = 0; i < ds.size(); ++i) {
            if (i > 0) s += ", ";
            s += ds[i].to_string();
        }
        s += "]";
        return s;
    };

    switch (kind) {
        case Kind::Tensor:
            return human_type_label() + " · " + to_string();
        case Kind::Weight:
            return human_type_label() + " · " + oom_dtype_str(dtype) + fmt_dims(dims);
        case Kind::Cache:
            return human_type_label() + " · " + to_string();
        case Kind::LayerRef:
            return ref_name.empty() ? "LayerStack" : ("LayerStack<" + ref_name + ">");
        case Kind::Prefix:
            return ref_name.empty() ? "WeightPrefix" : ("WeightPrefix · " + ref_name);
        case Kind::Block:
            return ref_name.empty() ? "Block" : ("Block · " + ref_name);
        case Kind::Tuple:
            return "Tuple · " + to_string();
        default:
            return human_type_label();
    }
}

const std::vector<BuiltinOpDoc>& oom_builtin_op_docs() {
    static const std::vector<BuiltinOpDoc> kDocs = {
        {"embedding", "i32[B, L] >> embedding(weight: W[D, V]) -> f32[B, L, D]",
         "Token embedding table lookup.", "embedding(${1:a.token_embd})", {"weight"}},
        {"linear", "T[.., In] >> linear(weight: W[In, Out], bias?: W[Out]) -> T[.., Out]",
         "Matrix multiplication with optional bias.", "linear(${1:w})", {"weight", "bias"}},
        {"rmsnorm", "T[.., D] >> rmsnorm(weight?: W[D], eps?, add_one?, head_dim?) -> T[.., D]",
         "Root Mean Square Layer Normalization (supports Gemma add_one=true and per-head QK/V norm).",
         "rmsnorm(${1:w})", {"weight", "eps", "add_one", "head_dim"}},
        {"layernorm", "T[.., D] >> layernorm(weight?: W[D], bias?: W[D], eps?) -> T[.., D]",
         "Standard Layer Normalization with optional affine weight and bias.", "layernorm(${1:w}, ${2:b})", {"weight", "bias", "eps"}},
        {"rope_neox", "T[B, L, D] >> rope_neox(freqs?, n_head?, head_dim?, rope_base?, rotary_factor?, interleaved?) -> T[B, L, D]",
         "Rotary Positional Embedding (NeoX split-half default; set interleaved=true for Llama/Mistral/llama2.c).",
         "rope_neox()", {"freqs", "n_head", "head_dim", "rope_base", "rotary_factor", "interleaved"}},
        {"cache_append", "T[B, L, D] >> cache_append(cache: Append<C>[Len, D]) -> T[B, L_cache, D]",
         "Append current K/V tokens to a persistent sequential cache.", "cache_append(${1:a.k_cache})", {"cache"}},
        {"cache_ring", "T[B, L, D] >> cache_ring(cache: Ring<C>[Len, D], ring_len?) -> T[B, L_cache, D]",
         "Write current tokens into a fixed-length sliding-window ring cache.", "cache_ring(${1:a.k_swa_cache})", {"cache", "ring_len"}},
        {"cache_set", "T[B, L, D] >> cache_set(cache: Set<C>[Len, D]) -> T[B, L, D]",
         "Overwrite recurrent state cache (SSM/RNN).", "cache_set(${1:a.ssm_state})", {"cache"}},
        {"gqa_attention", "T[B, L, QDim] >> gqa_attention(k, v, n_head?, n_head_kv?, head_dim?, scale?, ring_len?) -> T[B, L, QDim]",
         "Causal Grouped-Query Attention (supports SWA ring_len and custom scale).",
         "gqa_attention(${1:k}, ${2:v})", {"k", "v", "n_head", "n_head_kv", "head_dim", "scale", "ring_len"}},
        {"bidir_attention", "T[B, L, QDim] >> bidir_attention(k, v, n_head?, head_dim?, scale?) -> T[B, L, QDim]",
         "Bidirectional Multi-Head Self-Attention (Vision / Encoder / Audio).",
         "bidir_attention(${1:k}, ${2:v})", {"k", "v", "n_head", "head_dim", "scale"}},
        {"cascade_gqa_attention", "T[B, L, QDim] >> cascade_gqa_attention(prefix_k, prefix_v, suffix_k, suffix_v) -> T[B, L, QDim]",
         "Two-stage shared-prefix Cascade GQA Attention.",
         "cascade_gqa_attention(${1:pk}, ${2:pv}, ${3:k}, ${4:v})", {"prefix_k", "prefix_v", "suffix_k", "suffix_v"}},
        {"cross_attention", "T[B, Lq, QDim] >> cross_attention(k, v, n_head?, n_head_kv?, head_dim?, scale?) -> T[B, Lq, QDim]",
         "Cross-Attention attending from decoder queries to encoder key/value tensors.",
         "cross_attention(${1:k}, ${2:v})", {"k", "v", "n_head", "n_head_kv", "head_dim", "scale"}},
        {"swiglu", "T[..S] >> swiglu(gate: T[..S]) -> T[..S]",
         "SiLU(gate) * up gated activation.", "swiglu(${1:gate})", {"gate"}},
        {"geglu", "T[..S] >> geglu(gate: T[..S]) -> T[..S]",
         "GELU(gate) * up gated activation.", "geglu(${1:gate})", {"gate"}},
        {"relu", "T[..S] >> relu() -> T[..S]", "Rectified Linear Unit activation.", "relu()", {}},
        {"gelu", "T[..S] >> gelu(tanh?: bool) -> T[..S]", "Gaussian Error Linear Unit activation (set tanh=true for tanh approximation).", "gelu()", {"tanh"}},
        {"silu", "T[..S] >> silu() -> T[..S]", "Sigmoid Linear Unit (Swish) activation.", "silu()", {}},
        {"sigmoid", "T[..S] >> sigmoid() -> T[..S]", "Logistic sigmoid activation: 1 / (1 + exp(-x)).", "sigmoid()", {}},
        {"add", "T[..S] >> add(other: T[..S]|W[D]|float) -> T[..S]",
         "Elementwise tensor addition with broadcast / 1D weight / scalar support (auto-promotes to residual add).", "add(${1:x})", {"other"}},
        {"sub", "T[..S] >> sub(other: T[..S]|W[D]|float) -> T[..S]",
         "Elementwise tensor subtraction with broadcast / 1D weight / scalar support.", "sub(${1:other})", {"other"}},
        {"mul", "T[..S] >> mul(other: T[..S]|W[D]|float) -> T[..S]",
         "Elementwise tensor multiplication with broadcast / 1D weight / scalar support.", "mul(${1:other})", {"other"}},
        {"div", "T[..S] >> div(other: T[..S]|W[D]|float) -> T[..S]",
         "Elementwise tensor division with broadcast / 1D weight / scalar support.", "div(${1:other})", {"other"}},
        {"maximum", "T[..S] >> maximum(other: T[..S]|W[D]) -> T[..S]",
         "Elementwise maximum of two tensors (with broadcast).", "maximum(${1:other})", {"other"}},
        {"minimum", "T[..S] >> minimum(other: T[..S]|W[D]) -> T[..S]",
         "Elementwise minimum of two tensors (with broadcast).", "minimum(${1:other})", {"other"}},
        {"tanh", "T[..S] >> tanh() -> T[..S]", "Hyperbolic tangent activation: tanh(x).", "tanh()", {}},
        {"exp", "T[..S] >> exp() -> T[..S]", "Elementwise exponential: exp(x).", "exp()", {}},
        {"log", "T[..S] >> log() -> T[..S]", "Elementwise natural logarithm: ln(x).", "log()", {}},
        {"rsqrt", "T[..S] >> rsqrt() -> T[..S]", "Elementwise reciprocal square root: 1 / sqrt(x).", "rsqrt()", {}},
        {"sqr", "T[..S] >> sqr() -> T[..S]", "Elementwise square: x * x.", "sqr()", {}},
        {"square", "T[..S] >> square() -> T[..S]", "Elementwise square alias: x * x.", "square()", {}},
        {"abs", "T[..S] >> abs() -> T[..S]", "Elementwise absolute value: |x|.", "abs()", {}},
        {"neg", "T[..S] >> neg() -> T[..S]", "Elementwise negation: -x.", "neg()", {}},
        {"cos", "T[..S] >> cos() -> T[..S]", "Elementwise cosine: cos(x).", "cos()", {}},
        {"sin", "T[..S] >> sin() -> T[..S]", "Elementwise sine: sin(x).", "sin()", {}},
        {"clamp", "T[..S] >> clamp(min?: float, max?: float) -> T[..S]",
         "Clamp tensor elements into [min, max].", "clamp(${1:-1.0}, ${2:1.0})", {"min", "max"}},
        {"softplus", "T[..S] >> softplus() -> T[..S]", "Smooth ReLU: log(1 + exp(x)).", "softplus()", {}},
        {"add_scalar", "T[..S] >> add_scalar(val: float) -> T[..S]",
         "Add a scalar constant to every tensor element.", "add_scalar(${1:1e-5})", {"val"}},
        {"reduce_mean", "T[..S] >> reduce_mean(axis?: int, keepdim?: bool) -> T[..S']",
         "Mean reduction along axis (default axis=-1, keepdim=true).", "reduce_mean(axis=${1:-1}, keepdim=${2:true})", {"axis", "keepdim"}},
        {"reduce_sum", "T[..S] >> reduce_sum(axis?: int, keepdim?: bool) -> T[..S']",
         "Sum reduction along axis (default axis=-1, keepdim=true).", "reduce_sum(axis=${1:-1}, keepdim=${2:true})", {"axis", "keepdim"}},
        {"reduce_max", "T[..S] >> reduce_max(axis?: int, keepdim?: bool) -> T[..S']",
         "Max reduction along axis (default axis=-1, keepdim=true).", "reduce_max(axis=${1:-1}, keepdim=${2:true})", {"axis", "keepdim"}},
        {"softmax", "T[..S] >> softmax(axis?: int) -> T[..S]",
         "Numerically stable softmax along axis (default axis=-1).", "softmax(axis=${1:-1})", {"axis"}},
        {"matmul", "T[.., M, K] >> matmul(other: T[.., K, N], transpose_b?: bool) -> T[.., M, N]",
         "Batched matrix multiplication (set transpose_b=true for [.., M, K] @ [.., N, K]^T).",
         "matmul(${1:other})", {"other", "transpose_b"}},
        {"concat", "T[.., D1] >> concat(other: T[.., D2], third?: T[.., D3], axis?: int) -> T[.., D1 + D2]",
         "Concatenate two or three tensors along axis (default axis=-1).", "concat(${1:other}, axis=${2:-1})", {"other", "third", "axis"}},
        {"reshape", "T[..S] >> reshape(dim: int | dims: int[]) -> T[..S']",
         "Reshape trailing feature dimension or full N-D shape (supports `-1` infer, `0` preserve leading dims, and `grid_b/t/h/w()`).",
         "reshape(${1:dim})", {"dim", "dims", "shape"}},
        {"permute", "T[..S] >> permute(axes: int[]) -> T[..S']",
         "General N-D axis permutation (up to 8D).",
         "permute([${1:0, 2, 1}])", {"axes"}},
        {"pad", "T[..S] >> pad(left, right, mode?) | pad(t=[..], h=[..], w=[..], mode?) -> T[..S']",
         "General 1D sequence or 3D spatiotemporal padding (constant / replicate / reflect).",
         "pad(${1:1}, ${2:1}, mode=\"${3:replicate}\")", {"left", "right", "t", "h", "w", "pairs", "mode", "value"}},
        {"gather", "T[..R, D] >> gather(indices: T[..L], axis?: int) -> T[..L, D]",
         "Index-gather slices along an axis (default axis=-2 sequence/row axis).",
         "gather(${1:idx})", {"indices", "idx", "axis"}},
        {"repeat", "T[..S] >> repeat(times: int, axis?: int, block?: int) -> T[..S']",
         "Repeat tensor elements along axis (set block=1 to interleave-repeat each element `times` times).", "repeat(${1:2}, axis=${2:-1})", {"times", "axis", "block"}},
        {"where_cond", "C[..S] >> where_cond(then_val: T[..S], else_val: T[..S]) -> T[..S]",
         "Elementwise ternary select: cond > 0 ? then_val : else_val.",
         "where_cond(${1:a}, ${2:b})", {"then_val", "else_val"}},
        {"conv2d", "T[B, HW, Cin] >> conv2d(weight, bias?, stride?, padding?, dilation?, groups?, in_h?, in_w?, kernel_h?, kernel_w?) -> T[B, HW_out, Cout]",
         "2D Spatial Convolution over flattened [H*W, C] feature maps (supports depthwise groups=Cin).",
         "conv2d(${1:w}, ${2:b}, stride=${3:1}, padding=${4:1})",
         {"weight", "bias", "stride", "padding", "dilation", "groups", "in_h", "in_w", "kernel_h", "kernel_w"}},
        {"groupnorm", "T[.., C] >> groupnorm(weight?: W[C], bias?: W[C], groups?: int, eps?: float) -> T[.., C]",
         "Group Normalization across channel groups (default groups=32).",
         "groupnorm(${1:w}, ${2:b}, groups=${3:32})", {"weight", "bias", "groups", "eps"}},
        {"avg_pool2d", "T[B, HW, C] >> avg_pool2d(kernel?: int, stride?: int, padding?: int, in_h?: int, in_w?: int) -> T[B, HW_out, C]",
         "2D spatial average pooling.", "avg_pool2d(kernel=${1:2}, stride=${2:2})", {"kernel", "stride", "padding", "in_h", "in_w"}},
        {"max_pool2d", "T[B, HW, C] >> max_pool2d(kernel?: int, stride?: int, padding?: int, in_h?: int, in_w?: int) -> T[B, HW_out, C]",
         "2D spatial max pooling.", "max_pool2d(kernel=${1:2}, stride=${2:2})", {"kernel", "stride", "padding", "in_h", "in_w"}},
        {"upsample2d", "T[B, HW, C] >> upsample2d(scale?: int, in_h?: int, in_w?: int) -> T[B, HW_out, C]",
         "2D nearest-neighbor spatial upsampling.", "upsample2d(scale=${1:2})", {"scale", "in_h", "in_w"}},
        {"rope_2d", "T[B, HW, D] >> rope_2d(freqs?, n_head?, head_dim?, rope_base?, in_h?, in_w?) -> T[B, HW, D]",
         "2D Spatial Rotary Positional Embedding for Vision / Diffusion Transformers.",
         "rope_2d(n_head=${1:a.n_head}, head_dim=${2:a.head_dim})", {"freqs", "n_head", "head_dim", "rope_base", "in_h", "in_w"}},
        {"rope_3d", "T[B, THW, D] >> rope_3d(freqs?, n_head?, head_dim?, rope_base?, in_t?, in_h?, in_w?, rope_dim_t?, rope_dim_h?, rope_dim_w?, scale_t?, scale_h?, scale_w?, interleaved?) -> T[B, THW, D]",
         "3D Spatiotemporal Axial / Fractional Rotary Positional Embedding for Video Diffusion Transformers (Wan2.1 / LTX-Video).",
         "rope_3d(n_head=${1:a.n_head}, head_dim=${2:a.head_dim})", {"freqs", "n_head", "head_dim", "rope_base", "in_t", "in_h", "in_w", "rope_dim_t", "rope_dim_h", "rope_dim_w", "scale_t", "scale_h", "scale_w", "interleaved"}},
        {"scale", "T[..S] >> scale(factor_or_weight) -> T[..S]",
         "Multiply tensor by a scalar constant or learned scalar weight.", "scale(${1:1.0})", {"factor"}},
        {"cast", "T[..S] >> cast(dtype: string) -> D[..S]",
         "Explicitly cast activation tensor dtype (\"f32\", \"f16\", \"bf16\").",
         "cast(\"${1:bf16}\")", {"dtype"}},
        {"pad", "T[..S] >> pad(before, after, mode?, value?) | pad(t=[tb,ta], h=[hb,ha], w=[wb,wa], mode?, value?) -> T[..S']",
         "Explicit 1D sequence or 3D spatiotemporal padding (modes: \"constant\", \"replicate\", \"reflect\").",
         "pad(${1:1}, ${2:1}, mode=\"${3:replicate}\")", {"before", "after", "t", "h", "w", "mode", "value", "in_t", "in_h", "in_w"}},
        {"gather", "T[.., R, D] >> gather(idx, axis?) -> T[.., S, D]",
         "Index-gather rows/slices along axis (default axis=-2).",
         "gather(${1:idx}, axis=${2:-2})", {"idx", "axis"}},
        {"permute", "T[..S] >> permute([axes...]) -> T[..S']",
         "General N-D axis permutation (up to 8D).",
         "permute([${1:0, 2, 1}])", {"axes"}},
        {"slice", "T[..S] >> slice(offset: int, len: int, axis?: int) -> T[..S']",
         "Slice along axis (default axis=-1; len=0 slices to end, len<0 trims from end).", "slice(${1:0}, ${2:dim})", {"offset", "len", "axis"}},
        {"slice_rows", "T[.., S, D] >> slice_rows(offset_or_range, len?) -> T[.., S', D]",
         "Slice along the sequence/row axis using static (offset, len) or a dynamic [offset, len] range tensor.",
         "slice_rows(${1:0}, ${2:len})", {"offset", "len"}},
        {"split", "T[.., D] >> split(n: int) -> (T[.., D/n], ...)",
         "Split tensor equally into N parts along the last dimension (e.g. QKV split).",
         "split(${1:3})", {"n"}},
        {"slice_qkv", "T[.., 3*D] >> slice_qkv(head_dim?: int) -> (T[.., D], T[.., D], T[.., D])",
         "Split fused QKV tensor into (q, k, v) tuple (set head_dim > 0 for head-interleaved [H, 3, D] layout).", "slice_qkv()", {"head_dim"}},
        {"conv3d", "T[B, THW, Cin] >> conv3d(weight, bias?, stride_t?, stride_h?, stride_w?, pad_t?, pad_h?, pad_w?, dilation?, groups?) -> T[B, THW_out, Cout]",
         "3D Spatiotemporal Convolution over flattened [T*H*W, C] volumes with live 3D grid tracking (use explicit pad(...) for non-zero padding).",
         "conv3d(${1:w}, ${2:b}, pad_t=${3:1}, pad_h=${4:1}, pad_w=${5:1})",
         {"weight", "bias", "stride", "stride_t", "stride_h", "stride_w", "padding", "pad", "pad_t", "pad_h", "pad_w", "dilation", "groups", "kernel_t", "kernel_h", "kernel_w", "in_t", "in_h", "in_w"}},
        {"conv_transpose1d", "T[B, L, Cin] >> conv_transpose1d(weight, bias?, stride?, padding?, dilation?, groups?) -> T[B, L_out, Cout]",
         "1D Transposed Convolution for audio/waveform upsampling.",
         "conv_transpose1d(${1:w}, ${2:b}, stride=${3:2}, padding=${4:1})",
         {"weight", "bias", "stride", "padding", "dilation", "groups"}},
        {"weight_tensor", "weight_tensor(weight: W[...], reshape_dim?: int, scale?: float) -> T[..]",
         "Materialize a declared weight (e.g. learnable register tokens) as an activation tensor slot.",
         "weight_tensor(${1:a.registers})",
         {"weight", "reshape_dim", "scale"}},
        {"conv1d", "T[B, L, Cin] >> conv1d(weight: W[Cin, K, Cout], bias?, stride?, padding?, dilation?, groups?) -> T[B, L_out, Cout]",
         "1D Convolution over sequence dimension.", "conv1d(${1:w}, ${2:b}, stride=${3:1}, padding=${4:1})",
         {"weight", "bias", "stride", "padding", "dilation", "groups"}},
        {"mean_pool", "T[B, L, D] >> mean_pool() -> T[B, D]",
         "Mean pooling across the sequence dimension.", "mean_pool()", {}},
        {"l2_norm", "T[.., D] >> l2_norm(eps?) -> T[.., D]",
         "L2 normalization along the last dimension.", "l2_norm()", {"eps"}},
        {"transpose", "T[..S] >> transpose(dim0?: int, dim1?: int, groups?: int) -> T[..S']",
         "Swap two tensor axes, or when groups > 1 transpose trailing feature blocks [.., groups, D/groups] -> [.., D/groups, groups].",
         "transpose(${1:1}, ${2:2})", {"dim0", "dim1", "groups"}},
        {"hc_expand", "T[B, L, D] >> hc_expand() -> T[B, L, D * hc_count]",
         "Expand hidden state into multi-stream Hyper-Connections.", "hc_expand()", {}},
        {"hc_pre_mix", "T[B, L, D*H] >> hc_pre_mix(prefix) -> (T[B, L, D], T[B, L, H])",
         "Hyper-Connection pre-branch mixer returning (mixed, inject_w).", "hc_pre_mix(${1:b.attn_hc})", {"prefix"}},
        {"hc_final_mix", "T[B, L, D*H] >> hc_final_mix(prefix) -> T[B, L, D]",
         "Final Hyper-Connection stream merger.", "hc_final_mix(${1:a.hc_mixer})", {"prefix"}},
        {"hc_inject", "T[B, L, D] >> hc_inject(target, inject_w) -> T[B, L, D*H]",
         "Inject branch output back into Hyper-Connection residual stream.",
         "hc_inject(${1:hyper}, ${2:inject_w})", {"target", "inject_w"}},
        {"ple_layer", "T[B, L, DH] >> ple_layer(prefix, tokens, tok_hist, conv_state) -> T[B, L, DH]",
         "Per-Layer N-gram Embedding update.", "ple_layer(${1:b.ple}, ${2:tokens}, ${3:a.ple_tok_hist}, ${4:a.ple_conv})",
         {"prefix", "tokens", "tok_hist", "conv_state"}},
        {"gated_deltanet", "T[B, L, D] >> gated_deltanet(prefix, conv_state, ssm_state) -> T[B, L, D]",
         "Gated DeltaNet linear attention block.", "gated_deltanet(${1:b.linear_attn}, ${2:a.ssm_conv}, ${3:a.ssm_state})",
         {"prefix", "conv_state", "ssm_state"}},
        {"qsa_attention", "T[B, L, D] >> qsa_attention(prefix, k_cache, v_cache, idx_k_cache) -> T[B, L, D]",
         "Qwen Sparse Attention block.", "qsa_attention(${1:b.self_attn}, ${2:a.k_cache}, ${3:a.v_cache}, ${4:a.idx_k_cache})",
         {"prefix", "k_cache", "v_cache", "idx_k_cache"}},
        {"sparse_moe", "T[B, L, D] >> sparse_moe(prefix) -> T[B, L, D]",
         "Top-K Sparse Mixture-of-Experts with optional shared expert.", "sparse_moe(${1:b.mlp})", {"prefix"}},
        {"topk", "T[.., E] >> topk(k: int, normalize?: bool, scale?: float) -> (f32[.., K], i32[.., K])",
         "Select top-K router scores and expert indices per token, with optional probability normalization and scaling.",
         "topk(k=${1:2}, normalize=${2:true}, scale=${3:1.0})", {"k", "normalize", "scale"}},
        {"dispatch_experts", "T[.., D] >> dispatch_experts(idx: i32[.., K], probs: f32[.., K], experts_or_prefix, act?: string) -> T[.., D]",
         "Route token hidden states to selected top-K experts (via 3 packed weights gate_w, up_w, down_w OR a layer prefix like b.mlp) and combine weighted outputs.",
         "dispatch_experts(${1:idx}, ${2:probs}, ${3:b.mlp}, act=\"${4:swiglu}\")",
         {"idx", "probs", "gate_w_or_prefix", "up_w", "down_w", "act"}},
        {"exists", "exists(weight_or_slot) -> bool",
         "Check whether a weight tensor exists in the loaded checkpoint (or a mutable tensor slot is initialized).",
         "exists(${1:w})", {"target"}},
        {"dim", "dim(weight, axis: int, fallback?: int) -> int",
         "Read concrete dimension of a loaded weight tensor at `axis` (returns `fallback` if absent).",
         "dim(${1:w}, ${2:0})", {"weight", "axis", "fallback"}},
        {"uninit", "uninit() -> T[...]",
         "Create an uninitialized mutable tensor slot (requires explicit `: dtype[dims...]` type annotation).",
         "uninit()", {}},
        {"sqrt", "sqrt(x: int|float) -> float", "Square root of a scalar.", "sqrt(${1:x})", {"x"}},
        {"max", "max(a, b) -> int|float", "Maximum of two scalars.", "max(${1:a}, ${2:b})", {"a", "b"}},
        {"min", "min(a, b) -> int|float", "Minimum of two scalars.", "min(${1:a}, ${2:b})", {"a", "b"}},
    };
    return kDocs;
}

const std::vector<BuiltinOpDoc>& oom_train_builtin_docs() {
    static const std::vector<BuiltinOpDoc> kTrainDocs = {
        {"dataset",
         "dataset(format: string, <key=value>...) -> DatasetSpec",
         "Declare an extensible training/validation dataset specification. Built-in formats: "
         "\"idx\", \"token_bin\", \"text_tokens\", \"csv\", \"jsonl\", or any custom registered loader format. "
         "Accepts arbitrary key=value attributes of type string, int, float, bool, or string/number arrays.",
         "dataset(format=\"${1:idx}\", ${2:path=\"...\"})",
         {"format", "path", "val_path", "images", "labels", "val_images", "val_labels", "normalize", "num_classes", "seq_len"}},
        {"optimizer",
         "optimizer(type?: \"adamw\"|\"sgd\", lr?: float, weight_decay?: float, beta1?: float, beta2?: float, "
         "grad_clip?: float, schedule?: \"constant\"|\"cosine\"|\"linear_warmup\", warmup_steps?: int) -> OptimizerSpec",
         "Declare optimizer and learning-rate schedule hyperparameters.",
         "optimizer(type=\"${1:adamw}\", lr=${2:0.001}, weight_decay=${3:0.0001})",
         {"type", "lr", "weight_decay", "beta1", "beta2", "grad_clip", "schedule", "warmup_steps"}},
        {"checkpoint",
         "checkpoint(path?: string, format?: \"auto\"|\"gguf\"|\"safetensors\"|\"llama2c\"|\"llmoo\", "
         "save_best?: bool, save_every_epochs?: int) -> CheckpointSpec",
         "Declare checkpoint export destination, format, and save policy.",
         "checkpoint(path=\"${1:model.gguf}\", format=\"${2:gguf}\", save_best=${3:true})",
         {"path", "format", "save_best", "save_every_epochs"}},
        {"train_spec",
         "train_spec(data: DatasetSpec, optimizer?: OptimizerSpec, loss?: \"cross_entropy\"|\"causal_lm\"|\"mse\", "
         "epochs?: int, batch_size?: int, seed?: int, log_every?: int, log_format?: string, "
         "metrics?: string[], checkpoint?: CheckpointSpec) -> TrainSpec",
         "Combine dataset, optimizer, loss, logging, and checkpoint specifications into the return value of `fn train`.",
         "train_spec(data=${1:data}, optimizer=${2:opt}, checkpoint=${3:ckpt}, loss=\"${4:cross_entropy}\", epochs=${5:5}, batch_size=${6:64})",
         {"data", "optimizer", "loss", "epochs", "batch_size", "seed", "log_every", "log_format", "metrics", "checkpoint"}},
    };
    return kTrainDocs;
}

const std::vector<BuiltinOpDoc>& oom_moe_schedule_method_docs() {
    static const std::vector<BuiltinOpDoc> kDocs = {
        {"strategy", "s.strategy(mode: \"dropless_grouped_gemm\"|\"bucketed_grouped_gemm\"|\"token_choice\"|\"expert_choice\"|\"reference\")",
         "Select the MoE expert execution strategy for the target MoE sub-function.",
         "strategy(\"${1:dropless_grouped_gemm}\")", {"mode"}},
        {"tile_align", "s.tile_align(block_m: int)",
         "Align token buckets to block_m rows for coalesced grouped GEMM execution.",
         "tile_align(block_m=${1:64})", {"block_m"}},
        {"fuse_router_topk", "s.fuse_router_topk(enabled?: bool)",
         "Fuse router scoring pointwise ops and Top-K selection into a single FusedMoeRouterTopK kernel.",
         "fuse_router_topk(${1:true})", {"enabled"}},
        {"fuse_gate_up_act", "s.fuse_gate_up_act(enabled?: bool)",
         "Fuse expert gate/up projections and gated activation (SwiGLU/GeGLU) inside grouped GEMM.",
         "fuse_gate_up_act(${1:true})", {"enabled"}},
        {"combine_epilogue", "s.combine_epilogue(mode: \"weighted_reduce\"|\"scatter_add\"|\"atomic_add\"|\"fused_residual\")",
         "Configure the weighted expert output scatter/reduce epilogue.",
         "combine_epilogue(\"${1:weighted_reduce}\")", {"mode"}},
    };
    return kDocs;
}

const std::vector<BuiltinOpDoc>& oom_serving_schedule_method_docs() {
    static const std::vector<BuiltinOpDoc> kDocs = {
        {"ragged_batch", "s.ragged_batch(flatten?: bool, max_total_tokens?: int, explicit_pos_ids?: bool)",
         "Enable continuous ragged batching across variable-length concurrent sequences.",
         "ragged_batch(flatten=${1:true}, max_total_tokens=${2:8192}, explicit_pos_ids=${3:true})",
         {"flatten", "max_total_tokens", "explicit_pos_ids"}},
        {"page_cache", "s.page_cache(caches...: Append<T>, page_size?: int)",
         "Virtualize Append KV caches into fixed-size physical pages (statically rejects Ring/Set caches with E060).",
         "page_cache(${1:a.k_cache}, ${2:a.v_cache}, page_size=${3:16})",
         {"k_cache", "v_cache", "page_size"}},
        {"page_ring_cache", "s.page_ring_cache(caches...: Ring<T>, page_size?: int, window?: int)",
         "Virtualize Ring sliding-window caches into paged ring blocks (statically rejects Append/Set caches with E060).",
         "page_ring_cache(${1:a.k_swa_cache}, ${2:a.v_swa_cache}, page_size=${3:16}, window=${4:a.sliding_window})",
         {"k_swa_cache", "v_swa_cache", "page_size", "window"}},
        {"slot_state_cache", "s.slot_state_cache(caches...: Set<T>|Ring<T>, max_concurrent_seqs?: int)",
         "Assign per-sequence physical state slots for Set/Ring recurrent/SSM caches (rejects Append caches with E060).",
         "slot_state_cache(${1:a.ssm_conv}, ${2:a.ssm_state}, max_concurrent_seqs=${3:256})",
         {"state_cache", "max_concurrent_seqs"}},
        {"attention_kernel", "s.attention_kernel(prefill?: string, decode?: string, radix_prefix_cache?: bool)",
         "Configure prefill/decode attention kernels and Radix prefix-tree page sharing.",
         "attention_kernel(prefill=\"${1:ragged_flash_varlen}\", decode=\"${2:paged_split_kv}\", radix_prefix_cache=${3:true})",
         {"prefill", "decode", "radix_prefix_cache"}},
    };
    return kDocs;
}

const std::vector<BuiltinOpDoc>& oom_compute_schedule_method_docs() {
    static const std::vector<BuiltinOpDoc> kDocs = {
        {"kv_precision", "s.kv_precision(dtype: \"f16\"|\"bf16\"|\"f32\")",
         "Override KV cache storage precision for float Append/Ring caches during IR compilation.",
         "kv_precision(\"${1:f16}\")", {"dtype"}},
        {"prefill_last_token_only", "s.prefill_last_token_only(enabled?: bool)",
         "Enable or disable last-token hidden-state slicing before final norm and LM head during L > 1 prefill.",
         "prefill_last_token_only(${1:true})", {"enabled"}},
        {"fuse_projections", "s.fuse_projections(enabled?: bool)",
         "Toggle projection fusions (FusedQKV, FusedParallelLinear, FusedGateUpSwiGLU, FusedGateUpGeGLU) in compile_ir.",
         "fuse_projections(${1:true})", {"enabled"}},
        {"fuse_epilogues", "s.fuse_epilogues(enabled?: bool)",
         "Toggle epilogue fusions (FusedResidualNorm, FusedRopeCache, FusedLinearResidual, FusedElemChain) in compile_ir.",
         "fuse_epilogues(${1:true})", {"enabled"}},
        {"flash_attention", "s.flash_attention(enabled?: bool, block_k?: int)",
         "Configure tiled flash attention preference and KV block size (block_k) in ComputeSchedule.",
         "flash_attention(${1:true}, block_k=${2:64})", {"enabled", "block_k"}},
        {"ffn_chunk_tokens", "s.ffn_chunk_tokens(tokens: int)",
         "Chunk large DiT/Transformer FFN linear projections along the token axis (0 disables chunking).",
         "ffn_chunk_tokens(${1:8192})", {"tokens"}},
        {"periodic_eval_layers", "s.periodic_eval_layers(layers: int)",
         "Materialize/flush lazy execution graphs every N layers to bound peak intermediate memory.",
         "periodic_eval_layers(${1:4})", {"layers"}},
        {"keep_fp32_weights", "s.keep_fp32_weights(enabled?: bool)",
         "Preserve F32 weights and F32 input slots in IEEE-754 float32 (disabling TF32/BF16 downcast on precision islands).",
         "keep_fp32_weights(${1:true})", {"enabled"}},
        {"cache_inputs", "s.cache_inputs(input_name: string, ...)",
         "Memoize pure stateless subgraph ops depending solely on the specified loop-invariant conditioning inputs across steps.",
         "cache_inputs(\"${1:ctx}\")", {}},
    };
    return kDocs;
}

namespace {

bool is_float_dtype(DType dt) {
    return dt == DType::F32 || dt == DType::F16 || dt == DType::BF16;
}

bool is_int_dtype(DType dt) {
    return dt == DType::I32 || dt == DType::I64;
}

bool is_numeric_type(const OomType& t) {
    return t.kind == OomType::Kind::Int || t.kind == OomType::Kind::Float;
}

bool is_dataset_attr_value_type(const OomType& t) {
    return t.kind == OomType::Kind::String ||
           t.kind == OomType::Kind::Int ||
           t.kind == OomType::Kind::Float ||
           t.kind == OomType::Kind::Bool ||
           t.kind == OomType::Kind::StrList ||
           t.kind == OomType::Kind::IntList ||
           t.kind == OomType::Kind::FloatList ||
           t.kind == OomType::Kind::Error;
}

std::string trim_ws(std::string s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_valid_hl_span(const SourceSpan& sp) {
    if (sp.line < 0 || sp.col < 0 || sp.end_line < sp.line) return false;
    if (sp.end_line == sp.line && sp.end_col <= sp.col) return false;
    return true;
}

SourceSpan trim_member_ident_span(const SourceSpan& sp, const std::string& sym_name) {
    const int n = static_cast<int>(sym_name.size());
    if (n <= 0) return sp;
    if (sp.line == sp.end_line) {
        if (sp.end_col - sp.col > n) {
            return SourceSpan{sp.end_line, sp.end_col - n, sp.end_line, sp.end_col};
        }
        return sp;
    }
    if (sp.end_col >= n) {
        return SourceSpan{sp.end_line, sp.end_col - n, sp.end_line, sp.end_col};
    }
    return sp;
}

void sort_and_dedup_spans(std::vector<SourceSpan>& spans) {
    spans.erase(
        std::remove_if(spans.begin(), spans.end(), [](const SourceSpan& s) { return !is_valid_hl_span(s); }),
        spans.end());
    std::sort(spans.begin(), spans.end(), [](const SourceSpan& a, const SourceSpan& b) {
        if (a.line != b.line) return a.line < b.line;
        if (a.col != b.col) return a.col < b.col;
        if (a.end_line != b.end_line) return a.end_line < b.end_line;
        return a.end_col < b.end_col;
    });
    spans.erase(
        std::unique(spans.begin(), spans.end(), [](const SourceSpan& a, const SourceSpan& b) {
            return a.line == b.line && a.col == b.col && a.end_line == b.end_line && a.end_col == b.end_col;
        }),
        spans.end());
}

void collect_expr_idents(const ExprPtr& e, std::vector<std::string>& out) {
    if (!e) return;
    if (e->kind == Expr::Kind::Ident) {
        out.push_back(e->str_val);
        return;
    }
    if (e->kind == Expr::Kind::Member) {
        collect_expr_idents(e->lhs, out);
        if (!e->str_val.empty()) out.push_back(e->str_val);
        return;
    }
    collect_expr_idents(e->lhs, out);
    collect_expr_idents(e->rhs, out);
    collect_expr_idents(e->cond, out);
    for (const auto& a : e->args) collect_expr_idents(a.value, out);
    for (const auto& el : e->elements) collect_expr_idents(el, out);
}

double compute_arch_hue_seed(const OomModule& mod) {
    const std::string key = !mod.arch_names.empty() ? mod.arch_names.front() : "default_arch";
    uint32_t h = 2166136261u;
    for (unsigned char c : key) {
        h ^= c;
        h *= 16777619u;
    }
    return std::fmod(static_cast<double>(h % 36000u) / 100.0, 360.0);
}

std::string hsl_to_hex(double h, double s, double l) {
    h = std::fmod(h, 360.0);
    if (h < 0.0) h += 360.0;
    const double c  = (1.0 - std::fabs(2.0 * l - 1.0)) * s;
    const double hp = h / 60.0;
    const double x  = c * (1.0 - std::fabs(std::fmod(hp, 2.0) - 1.0));
    double r1 = 0.0, g1 = 0.0, b1 = 0.0;
    if (hp < 1.0)      { r1 = c; g1 = x; b1 = 0.0; }
    else if (hp < 2.0) { r1 = x; g1 = c; b1 = 0.0; }
    else if (hp < 3.0) { r1 = 0.0; g1 = c; b1 = x; }
    else if (hp < 4.0) { r1 = 0.0; g1 = x; b1 = c; }
    else if (hp < 5.0) { r1 = x; g1 = 0.0; b1 = c; }
    else               { r1 = c; g1 = 0.0; b1 = x; }
    const double m = l - c / 2.0;
    auto to_byte = [](double v) -> int {
        int b = static_cast<int>(std::lround(v * 255.0));
        return std::max(0, std::min(255, b));
    };
    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%02x%02x%02x",
                  to_byte(r1 + m), to_byte(g1 + m), to_byte(b1 + m));
    return std::string(buf);
}

size_t levenshtein(const std::string& a, const std::string& b) {
    const size_t n = a.size(), m = b.size();
    if (n == 0) return m;
    if (m == 0) return n;
    std::vector<size_t> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            size_t cost = (std::tolower(static_cast<unsigned char>(a[i - 1])) ==
                           std::tolower(static_cast<unsigned char>(b[j - 1]))) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

std::string suggest_closest(const std::string& needle, const std::vector<std::string>& candidates) {
    if (needle.empty() || candidates.empty()) return "";
    const size_t max_dist = (needle.size() >= 7) ? 3 : 2;
    size_t best_dist = max_dist + 1;
    std::string best;
    for (const auto& c : candidates) {
        if (c.empty() || c == needle) continue;
        size_t d = levenshtein(needle, c);
        if (d < best_dist) {
            best_dist = d;
            best = c;
        }
    }
    return best;
}

std::string strip_vfs_scheme(const std::string& p) {
    if (p.rfind("vfs:///", 0) == 0) return p.substr(7);
    if (p.rfind("vfs://", 0) == 0) return p.substr(6);
    return p;
}

std::optional<OomType> parse_scalar_type_ann(const std::string& name) {
    if (name == "int")            return OomType::scalar(OomType::Kind::Int);
    if (name == "float")          return OomType::scalar(OomType::Kind::Float);
    if (name == "bool")           return OomType::scalar(OomType::Kind::Bool);
    if (name == "string")         return OomType::scalar(OomType::Kind::String);
    if (name == "Config")         return OomType::scalar(OomType::Kind::Config);
    if (name == "Arch")           return OomType::scalar(OomType::Kind::Arch);
    if (name == "DatasetSpec")     return OomType::scalar(OomType::Kind::DatasetSpec);
    if (name == "OptimizerSpec")   return OomType::scalar(OomType::Kind::OptimizerSpec);
    if (name == "CheckpointSpec")  return OomType::scalar(OomType::Kind::CheckpointSpec);
    if (name == "TrainSpec")       return OomType::scalar(OomType::Kind::TrainSpec);
    if (name == "MoeSchedule")     return OomType::scalar(OomType::Kind::MoeSchedule);
    if (name == "ServingSchedule") return OomType::scalar(OomType::Kind::ServingSchedule);
    return std::nullopt;
}

struct VarBinding {
    OomType                type;
    bool                   is_mut     = false;
    size_t                 symbol_idx = 0;
    std::string            sym_expr; // normalized symbolic expression if scalar
    std::optional<int64_t> const_int;
    std::optional<double>  const_double;
    std::optional<std::string> const_str;
};

struct InheritedScalar {
    OomType                    type;
    std::string                sym_expr;
    std::optional<int64_t>     const_int;
    std::optional<double>      const_double;
    std::optional<std::string> const_str;
    bool                       is_from_parent_arch = false;
};

struct ImportedBlockWeight {
    std::string name;        // identifier in sub-module fn arch
    std::string default_key; // default tensor/cache/prefix key
    std::string type_str;    // e.g. "f32[n_embd, n_ff]" or "Append<f16>[0, n_embd]"
    bool        is_cache  = false;
    bool        is_prefix = false;
};

struct ImportedOpInfo {
    std::string                                  alias;
    std::string                                  path;
    std::string                                  disk_path;
    std::string                                  target_path;
    std::string                                  sub_base_dir;
    std::string                                  resolved_id;
    OomModule                                    sub_mod;
    SourceSpan                                   forward_name_span;
    bool                                         has_weights_or_caches = false;
    std::vector<ImportedBlockWeight>             declared_weights_caches;
    std::unordered_set<std::string>              arch_weight_dim_params;
    std::unordered_map<std::string, OomType>     cfg_keys;
    std::unordered_set<std::string>              arch_dim_names;
    size_t                                       symbol_idx = 0;
    OomType                                      input_type;
    std::vector<std::pair<std::string, OomType>> extra_tensor_params;
    OomType                                      return_type;
    BuiltinOpDoc                                 doc;
};

struct BlockInstanceInfo {
    std::string                                      id;           // "ffn" or "blk.swiglu_ffn"
    std::string                                      name;         // "ffn" or "swiglu_ffn"
    std::string                                      layer_name;   // "" for top-level, "blk" for layer
    std::string                                      layer_prefix; // "" or "blk.{l}."
    std::string                                      sub_prefix;   // evaluated const string of prefix_expr
    std::string                                      import_alias;
    const BlockDecl*                                 decl       = nullptr;
    size_t                                           symbol_idx = 0;
    std::vector<std::pair<std::string, std::string>> expanded_keys; // {src_key, resolved_key}
    std::string                                      hover_md;
};

std::string replace_all_str(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string resolve_block_key_static(const std::string&                 k0,
                                     const std::string&                 w_name,
                                     bool                               is_cache,
                                     const std::string&                 inst_name,
                                     const std::vector<WeightMapEntry>& mapping,
                                     const std::string&                 sub_prefix,
                                     const std::string&                 layer_prefix) {
    std::string out = k0;
    bool matched = false;
    for (const auto& m : mapping) {
        if (m.from == k0 || (!w_name.empty() && m.from == w_name)) {
            out = m.to;
            matched = true;
            break;
        }
    }
    if (!matched) {
        for (const auto& m : mapping) {
            if (!m.from.empty() && m.from.back() == '*') {
                const std::string pfx = m.from.substr(0, m.from.size() - 1);
                if (out.rfind(pfx, 0) == 0) {
                    const std::string rep = (!m.to.empty() && m.to.back() == '*')
                                                ? m.to.substr(0, m.to.size() - 1)
                                                : m.to;
                    out = rep + out.substr(pfx.size());
                    matched = true;
                    break;
                }
            } else if (!m.from.empty() && m.from.back() == '.') {
                if (out.rfind(m.from, 0) == 0) {
                    out = m.to + out.substr(m.from.size());
                    matched = true;
                    break;
                }
            }
        }
    }
    if (is_cache && !matched) {
        out = inst_name + "." + out;
    }
    const bool used_prefix_ph = (out.find("{prefix}") != std::string::npos);
    if (used_prefix_ph) {
        out = replace_all_str(std::move(out), "{prefix}", layer_prefix + sub_prefix);
        return out;
    }
    const bool is_abs = (matched && !out.empty() && out.front() == '/');
    if (!sub_prefix.empty() && !is_abs && out.rfind(sub_prefix, 0) != 0) {
        out = sub_prefix + out;
    }
    if (!layer_prefix.empty() && !is_abs && out.rfind(layer_prefix, 0) != 0) {
        out = layer_prefix + out;
    }
    return out;
}

bool mapping_key_matches_block(const std::string&                      from,
                               const std::vector<ImportedBlockWeight>& weights) {
    if (from.empty()) return false;
    for (const auto& w : weights) {
        if (from == w.default_key || (!w.name.empty() && from == w.name)) {
            return true;
        }
    }
    if (from.back() == '*') {
        const std::string pfx = from.substr(0, from.size() - 1);
        for (const auto& w : weights) {
            if (w.default_key.rfind(pfx, 0) == 0 || w.name.rfind(pfx, 0) == 0) return true;
        }
    } else if (from.back() == '.') {
        for (const auto& w : weights) {
            if (w.default_key.rfind(from, 0) == 0) return true;
        }
    }
    return false;
}

void collect_module_declared_weights_caches(const OomModule&                  sub_mod,
                                            const TypeCheckResult&            sub_res,
                                            const std::string&                sub_base_dir,
                                            std::vector<ImportedBlockWeight>& out_entries,
                                            std::unordered_set<std::string>&  out_dim_params,
                                            std::unordered_set<std::string>&  visited_ids) {
    if (!sub_mod.arch_fn.present) return;

    // Collect arch let names, their cfg.int keys, and param dependencies so parent arch dims link cleanly
    std::unordered_map<std::string, std::string> let_const_str;
    std::unordered_map<std::string, std::unordered_set<std::string>> let_deps;
    std::unordered_map<std::string, std::string> let_cfg_key;
    std::unordered_set<std::string> arch_let_names;

    for (const auto& st : sub_mod.arch_fn.body) {
        if (!st || st->kind != Stmt::Kind::Let || st->name.empty()) continue;
        arch_let_names.insert(st->name);
        if (st->expr && st->expr->kind == Expr::Kind::StringLit) {
            let_const_str[st->name] = st->expr->str_val;
        }
        // Check `cfg.int("key", ...)`
        if (st->expr && st->expr->kind == Expr::Kind::Call &&
            st->expr->lhs && st->expr->lhs->kind == Expr::Kind::Member &&
            st->expr->lhs->str_val == "int" && !st->expr->args.empty() &&
            st->expr->args[0].value && st->expr->args[0].value->kind == Expr::Kind::StringLit) {
            let_cfg_key[st->name] = st->expr->args[0].value->str_val;
        }
        std::vector<std::string> ids;
        collect_expr_idents(st->expr, ids);
        for (const auto& id : ids) {
            if (id != st->name) let_deps[st->name].insert(id);
        }
    }

    auto eval_str_lit = [&](const ExprPtr& e, const std::string& fallback) -> std::string {
        if (!e) return fallback;
        if (e->kind == Expr::Kind::StringLit) return e->str_val;
        if (e->kind == Expr::Kind::Ident) {
            auto it = let_const_str.find(e->str_val);
            if (it != let_const_str.end()) return it->second;
        }
        return fallback;
    };

    auto record_dim_expr_params = [&](const ExprPtr& e) {
        std::vector<std::string> ids;
        collect_expr_idents(e, ids);
        std::queue<std::string> q;
        for (const auto& id : ids) {
            if (arch_let_names.count(id)) q.push(id);
        }
        std::unordered_set<std::string> seen;
        while (!q.empty()) {
            std::string cur = std::move(q.front());
            q.pop();
            if (!seen.insert(cur).second) continue;
            out_dim_params.insert(cur);
            if (auto kit = let_cfg_key.find(cur); kit != let_cfg_key.end() && !kit->second.empty()) {
                out_dim_params.insert(kit->second);
            }
            if (auto dit = let_deps.find(cur); dit != let_deps.end()) {
                for (const auto& dep : dit->second) {
                    if (arch_let_names.count(dep)) q.push(dep);
                }
            }
        }
    };

    auto record_tensor_type_dims = [&](const TensorTypeNode& tt) {
        for (const auto& d : tt.dims) {
            record_dim_expr_params(d.expr);
            record_dim_expr_params(d.default_expr);
        }
    };

    auto fmt_weight_type = [&](const std::string& member_name, const WeightDecl& wd, const std::string& layer_name) -> std::string {
        if (layer_name.empty()) {
            auto it = sub_res.arch_members.find(member_name);
            if (it != sub_res.arch_members.end()) {
                return oom_dtype_str(it->second.type.dtype) + "[" + [&]() {
                    std::string s;
                    for (size_t i = 0; i < it->second.type.dims.size(); ++i) {
                        if (i > 0) s += ", ";
                        s += it->second.type.dims[i].to_string();
                    }
                    return s;
                }() + "]";
            }
        } else {
            auto lit = sub_res.layer_members.find(layer_name);
            if (lit != sub_res.layer_members.end()) {
                for (const auto& m : lit->second) {
                    if (m.name == member_name) {
                        std::string s = oom_dtype_str(m.type.dtype) + "[";
                        for (size_t i = 0; i < m.type.dims.size(); ++i) {
                            if (i > 0) s += ", ";
                            s += m.type.dims[i].to_string();
                        }
                        s += "]";
                        return s;
                    }
                }
            }
        }
        return oom_dtype_str(wd.type.dtype) + "[...]";
    };

    std::unordered_map<std::string, const ImportDecl*> sub_imports;
    for (const auto& imp : sub_mod.imports) sub_imports[imp.alias] = &imp;

    auto expand_nested_block = [&](const BlockDecl& bd, const std::string& outer_layer_prefix) {
        auto iit = sub_imports.find(bd.import_alias);
        if (iit == sub_imports.end()) return;
        std::string nsrc, nid, ndisk;
        if (!resolve_oom_import(iit->second->path, sub_base_dir, nsrc, nid, &ndisk)) return;
        if (!visited_ids.insert(nid).second) return;
        OomModule nmod;
        std::vector<Diagnostic> ndiags;
        if (!parse_oom(nsrc, nmod, ndiags)) return;
        std::string ndir = sub_base_dir;
        if (!ndisk.empty() && ndisk.rfind("virtual://", 0) != 0) {
            ndir = std::filesystem::path(strip_vfs_scheme(ndisk)).parent_path().string();
        }
        TypeCheckResult nres = typecheck_oom(nmod, ndir);
        std::vector<ImportedBlockWeight> nested_entries;
        collect_module_declared_weights_caches(nmod, nres, ndir, nested_entries, out_dim_params, visited_ids);
        const std::string sub_pfx = eval_str_lit(bd.prefix_expr, "");
        for (auto& ne : nested_entries) {
            ne.default_key = resolve_block_key_static(ne.default_key, ne.name, ne.is_cache,
                                                      bd.name, bd.mapping, sub_pfx, outer_layer_prefix);
            out_entries.push_back(std::move(ne));
        }
    };

    for (const auto& st : sub_mod.arch_fn.body) {
        if (!st) continue;
        switch (st->kind) {
            case Stmt::Kind::Weight: {
                const auto& wd = st->weight_decl;
                std::string k0 = eval_str_lit(wd.tensor_name_expr, wd.name);
                record_tensor_type_dims(wd.type);
                out_entries.push_back({wd.name, k0, fmt_weight_type(wd.name, wd, ""), false, false});
                break;
            }
            case Stmt::Kind::Cache: {
                const auto& cd = st->cache_decl;
                record_dim_expr_params(cd.len_expr);
                record_dim_expr_params(cd.dim_expr.expr);
                record_dim_expr_params(cd.dim_expr.default_expr);
                std::string tstr = "cache";
                if (auto it = sub_res.arch_members.find(cd.name); it != sub_res.arch_members.end()) {
                    tstr = it->second.type.to_string();
                }
                out_entries.push_back({cd.name, cd.name, tstr, true, false});
                break;
            }
            case Stmt::Kind::Prefix: {
                const auto& pd = st->prefix_decl;
                std::string p0 = eval_str_lit(pd.prefix_expr, pd.name);
                out_entries.push_back({pd.name, p0, "prefix", false, true});
                break;
            }
            case Stmt::Kind::Block: {
                expand_nested_block(st->block_decl, "");
                break;
            }
            case Stmt::Kind::Layer: {
                const auto& ld = st->layer_decl;
                record_dim_expr_params(ld.count_expr);
                const std::string lpfx = eval_str_lit(ld.prefix_expr, "");
                for (const auto& wd : ld.weights) {
                    std::string k0 = lpfx + eval_str_lit(wd.tensor_name_expr, wd.name);
                    record_tensor_type_dims(wd.type);
                    out_entries.push_back({wd.name, k0, fmt_weight_type(wd.name, wd, ld.name), false, false});
                }
                for (const auto& pd : ld.prefixes) {
                    std::string p0 = lpfx + eval_str_lit(pd.prefix_expr, pd.name);
                    out_entries.push_back({pd.name, p0, "prefix", false, true});
                }
                for (const auto& bd : ld.blocks) {
                    expand_nested_block(bd, lpfx);
                }
                break;
            }
            default:
                break;
        }
    }
}

struct HelperFnInfo {
    const HelperFn*         fn = nullptr;
    size_t                  symbol_idx = 0;
    int                     primary_tensor_param_idx = -1;
    OomType                 primary_input_type;
    std::vector<OomType>    param_types; // 1-to-1 with fn->params
    OomType                 return_type;
    BuiltinOpDoc            doc;
};

class TypeChecker {
public:
    TypeChecker(const OomModule&                                        mod,
                std::string                                             base_dir          = "",
                std::vector<std::string>                                import_stack      = {},
                std::unordered_map<std::string, InheritedScalar>        inherited_scalars = {})
        : mod_(mod),
          base_dir_(std::move(base_dir)),
          import_stack_(std::move(import_stack)),
          inherited_scalars_(std::move(inherited_scalars)) {}

    TypeCheckResult run() {
        // Strict separation between Normal .oom (computation graph) and Executable .oom (pipeline orchestrator):
        // - Normal .oom forbids `importcpp`, `weights`, `module`, `@pipeline`, `@service`, `@bundle`, `fn main` (E063).
        // - Executable .oom forbids `fn arch`, `fn forward`, `fn train`, raw `weight`/`cache`/`layer`/`block` (E064).
        const bool is_exec = mod_.is_executable();
        const bool has_pipe_decls = mod_.has_pipeline_decls();
        const bool has_graph = mod_.has_graph_decls();

        if (has_graph && !mod_.cpp_imports.empty()) {
            for (const auto& ci : mod_.cpp_imports) {
                error(ci.span,
                      "'importcpp' is only allowed in an executable pipeline .oom (with 'fn main'), not in a computation-graph .oom",
                      "E063",
                      "importcpp forbidden in normal .oom",
                      "move `importcpp \"" + ci.spec + "\";` into an executable .oom file that imports this .oom and orchestrates dataflow in `fn main`");
            }
        }
        if (has_graph && !is_exec && (!mod_.weights_decls.empty() || !mod_.module_decls.empty())) {
            for (const auto& wd : mod_.weights_decls) {
                error(wd.span,
                      "'weights' binding is only allowed in an executable pipeline .oom (with 'fn main'), not in a computation-graph .oom",
                      "E063",
                      "weights binding forbidden in normal .oom",
                      "move checkpoint bindings into an executable pipeline .oom");
            }
            for (const auto& md : mod_.module_decls) {
                error(md.span,
                      "'module' instantiation is only allowed in an executable pipeline .oom (with 'fn main'), not in a computation-graph .oom",
                      "E063",
                      "module instantiation forbidden in normal .oom",
                      "move `module` bindings into an executable pipeline .oom");
            }
        }
        if (is_exec && has_graph) {
            if (mod_.arch_fn.present) {
                error(mod_.arch_fn.name_span,
                      "Executable .oom must only import sub-.oom modules and C++ codecs and orchestrate dataflow in 'fn main'; 'fn arch' is not allowed here",
                      "E064",
                      "fn arch forbidden in executable .oom",
                      "move `fn arch` and `fn forward` into a separate normal .oom file and import it with `import \"...\"`");
            }
            if (mod_.forward_fn.present) {
                error(mod_.forward_fn.name_span,
                      "Executable .oom must only import sub-.oom modules and C++ codecs and orchestrate dataflow in 'fn main'; 'fn forward' is not allowed here",
                      "E064",
                      "fn forward forbidden in executable .oom",
                      "move `fn forward` into a separate normal .oom file and invoke it via `module` inside `fn main`");
            }
            if (mod_.train_fn.present) {
                error(mod_.train_fn.name_span,
                      "Executable .oom must only orchestrate inference/dataflow in 'fn main'; 'fn train' belongs in a normal .oom",
                      "E064",
                      "fn train forbidden in executable .oom",
                      "keep `fn train` in the normal model .oom file");
            }
        }

        if (is_exec || (has_pipe_decls && !has_graph)) {
            res_.is_executable = true;
            check_executable_module();
            res_.ok = true;
            for (const auto& d : res_.diagnostics) {
                if (d.severity == Diagnostic::Severity::Error) {
                    res_.ok = false;
                    break;
                }
            }
            return std::move(res_);
        }

        if (!mod_.arch_fn.present) {
            error({0, 0, 0, 0},
                  "Missing required 'fn arch(cfg: Config) -> Arch' definition",
                  "E025",
                  "no 'fn arch' found in module",
                  "define `fn arch(cfg: Config) -> Arch { ... }` declaring model config, weights, and caches");
        }
        if (!mod_.forward_fn.present) {
            error({0, 0, 0, 0},
                  "Missing required 'fn forward(a: Arch, ...) -> dtype[dims...]' definition",
                  "E025",
                  "no 'fn forward' found in module",
                  "define `fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] { ... }`");
        }

        check_config_directives();

        // Check `fn arch` non-block declarations BEFORE imports so parent `let` scalar bindings
        // are available to imported submodules, then resolve `import`s, then validate `block` decls
        // inside `fn arch` / `layer` and fallbacks.
        if (mod_.arch_fn.present) {
            check_arch_fn_decls();
        }
        check_imports();
        if (mod_.arch_fn.present) {
            check_arch_fn_blocks_and_fallbacks();
        }
        check_helper_fns();
        if (mod_.forward_fn.present) {
            check_forward_fn();
        }
        if (mod_.train_fn.present) {
            res_.has_train_fn = true;
            check_train_fn();
            if (mod_.forward_fn.present) {
                check_train_differentiability();
            }
        }
        check_optimize_fns();
        build_arch_highlights();

        res_.ok = true;
        for (const auto& d : res_.diagnostics) {
            if (d.severity == Diagnostic::Severity::Error) {
                res_.ok = false;
                break;
            }
        }
        return std::move(res_);
    }

private:
    static std::string escape_hover_str(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 4);
        for (char c : s) {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else out.push_back(c);
        }
        return out;
    }

    void check_config_directives() {
        for (const auto& cd : mod_.config_directives) {
            if (cd.key == "encoder_plugin" || cd.key == "decoder_plugin") {
                std::string sig = "@config(" + cd.key;
                for (const auto& v : cd.str_values) {
                    sig += ", \"" + escape_hover_str(v) + "\"";
                }
                sig += ")";
                std::string md = "```oom\n" + sig + "\n```\n"
                                 "**Codec Plugin Binding** (`@config(" + cd.key + ", \"...\")`)\n\n"
                                 "Binds a default static or dynamic (`.so`/`.dylib`) encoder/decoder codec plugin ID or path to this model architecture.";
                res_.hovers.push_back({cd.span, std::move(md)});
                continue;
            }
            if (cd.key != "llm_end_flag") continue;
            std::string sig = "@config(llm_end_flag";
            for (const auto& v : cd.str_values) {
                sig += ", \"" + escape_hover_str(v) + "\"";
            }
            sig += ")";

            std::string md = "```oom\n" + sig + "\n```\n"
                             "**LLM End / Stop Flags** (`@config(llm_end_flag, ...)`)\n\n"
                             "Configures default stop tokens and text stop sequences for this model architecture:\n"
                             "- Single-token flags matching the model vocabulary are promoted to `eos_ids` for zero-overhead greedy decode stopping.\n"
                             "- Multi-token / text flags are merged into default `stop_sequences` with holdback truncation across `Model::generate`, `Model::generate_stream`, CLI, OpenAI server, and Web Studio.";
            if (!mod_.llm_end_flags.empty()) {
                md += "\n\n**Effective merged flags:** ";
                for (size_t i = 0; i < mod_.llm_end_flags.size(); ++i) {
                    if (i > 0) md += ", ";
                    md += "`\"" + escape_hover_str(mod_.llm_end_flags[i]) + "\"`";
                }
            }
            res_.hovers.push_back({cd.span, std::move(md)});
        }
    }

    static bool is_non_differentiable_op_name(const std::string& name) {
        static const std::unordered_set<std::string> kNonDiff = {
            "topk",
            "dispatch_experts",
            "sparse_moe",
            "where_cond",
            "qsa_attention",
            "gated_deltanet",
            "gated_delta_net",
            "ple_layer",
            "ple_layer_input",
            "hc_expand",
            "hc_pre_mix",
            "hc_final_mix",
            "hc_inject",
            "cascade_gqa_attention",
        };
        return kNonDiff.count(name) > 0;
    }

    // Recursively inspect an imported OomModule (including its helpers and nested imports) for any
    // non-differentiable operator reachable from its `fn forward`. Returns the first offending op name.
    static std::string find_non_diff_in_module(const OomModule&                  sub_mod,
                                               const std::string&                sub_base_dir,
                                               std::unordered_set<std::string>&  visited_modules) {
        std::unordered_map<std::string, const HelperFn*> sub_helpers;
        for (const auto& hf : sub_mod.helper_fns) sub_helpers[hf.name] = &hf;
        std::unordered_map<std::string, const ImportDecl*> sub_imports;
        for (const auto& imp : sub_mod.imports) sub_imports[imp.alias] = &imp;
        std::unordered_set<std::string> visited_helpers;

        std::unordered_map<std::string, std::string> sub_block_aliases;
        if (sub_mod.arch_fn.present) {
            for (const auto& st : sub_mod.arch_fn.body) {
                if (!st) continue;
                if (st->kind == Stmt::Kind::Block) {
                    sub_block_aliases[st->block_decl.name] = st->block_decl.import_alias;
                } else if (st->kind == Stmt::Kind::Layer) {
                    for (const auto& bd : st->layer_decl.blocks) {
                        sub_block_aliases[bd.name] = bd.import_alias;
                    }
                }
            }
        }

        std::function<std::string(const ExprPtr&)> scan_expr;
        std::function<std::string(const std::vector<StmtPtr>&)> scan_stmts;

        auto scan_imported_alias = [&](const std::string& imp_alias) -> std::string {
            auto iit = sub_imports.find(imp_alias);
            if (iit == sub_imports.end()) return "";
            std::string nested_src, nested_id, nested_disk;
            if (resolve_oom_import(iit->second->path, sub_base_dir, nested_src, nested_id, &nested_disk) &&
                visited_modules.insert(nested_id).second) {
                OomModule nested_mod;
                std::vector<Diagnostic> nested_diags;
                if (parse_oom(nested_src, nested_mod, nested_diags)) {
                    std::string next_dir = sub_base_dir;
                    if (!nested_disk.empty() && nested_disk.rfind("virtual://", 0) != 0) {
                        next_dir = std::filesystem::path(strip_vfs_scheme(nested_disk)).parent_path().string();
                    }
                    if (auto r = find_non_diff_in_module(nested_mod, next_dir, visited_modules); !r.empty()) {
                        return r;
                    }
                }
            }
            return "";
        };

        scan_expr = [&](const ExprPtr& e) -> std::string {
            if (!e) return "";
            if (e->kind == Expr::Kind::Pipe) {
                if (auto r = scan_expr(e->lhs); !r.empty()) return r;
                if (e->rhs && e->rhs->kind == Expr::Kind::Call) {
                    const std::string& op = e->rhs->str_val;
                    if (is_non_differentiable_op_name(op)) return op;
                    for (const auto& a : e->rhs->args) {
                        if (auto r = scan_expr(a.value); !r.empty()) return r;
                    }
                    if (e->rhs->lhs && e->rhs->lhs->kind == Expr::Kind::Member) {
                        const std::string& m = e->rhs->lhs->str_val;
                        if (auto bit = sub_block_aliases.find(m); bit != sub_block_aliases.end()) {
                            if (auto r = scan_imported_alias(bit->second); !r.empty()) return r;
                        }
                    } else {
                        if (auto hit = sub_helpers.find(op); hit != sub_helpers.end()) {
                            if (visited_helpers.insert(op).second) {
                                if (auto r = scan_stmts(hit->second->body); !r.empty()) return r;
                            }
                        }
                        if (auto bit = sub_block_aliases.find(op); bit != sub_block_aliases.end()) {
                            if (auto r = scan_imported_alias(bit->second); !r.empty()) return r;
                        }
                        if (auto r = scan_imported_alias(op); !r.empty()) return r;
                    }
                }
                return "";
            }
            if (e->kind == Expr::Kind::Call) {
                if (is_non_differentiable_op_name(e->str_val)) return e->str_val;
                for (const auto& a : e->args) {
                    if (auto r = scan_expr(a.value); !r.empty()) return r;
                }
                if (e->lhs) {
                    if (auto r = scan_expr(e->lhs); !r.empty()) return r;
                }
                return "";
            }
            if (auto r = scan_expr(e->lhs); !r.empty()) return r;
            if (auto r = scan_expr(e->rhs); !r.empty()) return r;
            if (auto r = scan_expr(e->cond); !r.empty()) return r;
            for (const auto& el : e->elements) {
                if (auto r = scan_expr(el); !r.empty()) return r;
            }
            return "";
        };

        scan_stmts = [&](const std::vector<StmtPtr>& stmts) -> std::string {
            for (const auto& st : stmts) {
                if (!st) continue;
                if (auto r = scan_expr(st->expr); !r.empty()) return r;
                if (auto r = scan_expr(st->range_start); !r.empty()) return r;
                if (auto r = scan_expr(st->range_end); !r.empty()) return r;
                if (auto r = scan_stmts(st->body); !r.empty()) return r;
                if (auto r = scan_stmts(st->else_body); !r.empty()) return r;
            }
            return "";
        };

        if (!sub_mod.forward_fn.present) return "";
        return scan_stmts(sub_mod.forward_fn.body);
    }

    // Static differentiability verification (`E061`): when `fn train` is present, reject any
    // non-differentiable / discrete-routing operator reachable from `fn forward` (including through
    // local helper functions and imported `.oom` blocks).
    void check_train_differentiability() {
        std::unordered_set<std::string> visited_helpers;
        std::unordered_map<std::string, std::string> imported_non_diff_cache;

        auto get_imported_non_diff = [&](const std::string& alias) -> std::string {
            if (auto it = imported_non_diff_cache.find(alias); it != imported_non_diff_cache.end()) {
                return it->second;
            }
            auto iit = imported_ops_.find(alias);
            if (iit == imported_ops_.end()) return "";
            std::unordered_set<std::string> visited_mods;
            if (!iit->second.resolved_id.empty()) visited_mods.insert(iit->second.resolved_id);
            std::string found = find_non_diff_in_module(iit->second.sub_mod, iit->second.sub_base_dir, visited_mods);
            imported_non_diff_cache[alias] = found;
            return found;
        };

        std::function<void(const ExprPtr&, const std::string&)> visit_expr;
        std::function<void(const std::vector<StmtPtr>&, const std::string&)> visit_stmts;

        visit_expr = [&](const ExprPtr& e, const std::string& ctx_fn) {
            if (!e) return;
            if (e->kind == Expr::Kind::Pipe) {
                visit_expr(e->lhs, ctx_fn);
                if (e->rhs && e->rhs->kind == Expr::Kind::Call) {
                    const auto& call = e->rhs;
                    const std::string& op = call->str_val;
                    if (is_non_differentiable_op_name(op)) {
                        error(call->span,
                              "Non-differentiable operator '" + op + "' cannot be used in '" + ctx_fn +
                                  "' when 'fn train' is present",
                              "E061",
                              "cannot compute automatic backpropagation for '" + op + "'",
                              "remove '" + op + "' from training graphs (operators using discrete routing/selection "
                              "cannot compute automatic backpropagation in .oom; keep them for inference-only models or native built-ins)");
                    } else if (auto hit = helper_fns_.find(op); hit != helper_fns_.end() && hit->second.fn) {
                        if (visited_helpers.insert(op).second) {
                            visit_stmts(hit->second.fn->body, "fn " + op);
                        }
                    } else if (call->lhs && call->lhs->kind == Expr::Kind::Member) {
                        const std::string& m = call->lhs->str_val;
                        std::string imp_alias;
                        if (auto bit = arch_blocks_.find(m); bit != arch_blocks_.end()) {
                            imp_alias = bit->second.import_alias;
                        } else {
                            for (const auto& [ln, bmap] : layer_blocks_) {
                                if (auto lbit = bmap.find(m); lbit != bmap.end()) {
                                    imp_alias = lbit->second.import_alias;
                                    break;
                                }
                            }
                        }
                        if (!imp_alias.empty() && imported_ops_.count(imp_alias)) {
                            const std::string bad_op = get_imported_non_diff(imp_alias);
                            if (!bad_op.empty()) {
                                error(call->span,
                                      "Block '" + m + "' (imported from '" + imp_alias +
                                          "') transitively uses non-differentiable operator '" + bad_op +
                                          "' in '" + ctx_fn + "' while 'fn train' is present",
                                      "E061",
                                      "imported block uses non-differentiable op '" + bad_op + "'",
                                      "remove non-differentiable operator '" + bad_op + "' from '" +
                                          imported_ops_.at(imp_alias).path + "' or omit 'fn train' for inference-only graphs");
                            }
                        }
                    } else if (auto bit = arch_blocks_.find(op); bit != arch_blocks_.end() && imported_ops_.count(bit->second.import_alias)) {
                        const std::string& imp_alias = bit->second.import_alias;
                        const std::string bad_op = get_imported_non_diff(imp_alias);
                        if (!bad_op.empty()) {
                            error(call->span,
                                  "Block '" + op + "' (imported from '" + imp_alias +
                                      "') transitively uses non-differentiable operator '" + bad_op +
                                      "' in '" + ctx_fn + "' while 'fn train' is present",
                                  "E061",
                                  "imported block uses non-differentiable op '" + bad_op + "'",
                                  "remove non-differentiable operator '" + bad_op + "' from '" +
                                      imported_ops_.at(imp_alias).path + "' or omit 'fn train' for inference-only graphs");
                        }
                    } else if (imported_ops_.count(op)) {
                        const std::string bad_op = get_imported_non_diff(op);
                        if (!bad_op.empty()) {
                            error(call->span,
                                  "Imported operator '" + op + "' transitively uses non-differentiable operator '" +
                                      bad_op + "' in '" + ctx_fn + "' while 'fn train' is present",
                                  "E061",
                                  "imported module uses non-differentiable op '" + bad_op + "'",
                                  "remove non-differentiable operator '" + bad_op + "' from '" +
                                      imported_ops_.at(op).path + "' or omit 'fn train' for inference-only graphs");
                        }
                    }
                    for (const auto& a : call->args) {
                        visit_expr(a.value, ctx_fn);
                    }
                }
                return;
            }
            if (e->kind == Expr::Kind::Call) {
                if (is_non_differentiable_op_name(e->str_val)) {
                    error(e->span,
                          "Non-differentiable operator '" + e->str_val + "' cannot be used in '" + ctx_fn +
                              "' when 'fn train' is present",
                          "E061",
                          "cannot compute automatic backpropagation for '" + e->str_val + "'",
                          "non-differentiable operators cannot compute automatic backpropagation in .oom training graphs");
                }
                if (e->lhs) visit_expr(e->lhs, ctx_fn);
                for (const auto& a : e->args) visit_expr(a.value, ctx_fn);
                return;
            }
            visit_expr(e->lhs, ctx_fn);
            visit_expr(e->rhs, ctx_fn);
            visit_expr(e->cond, ctx_fn);
            for (const auto& el : e->elements) visit_expr(el, ctx_fn);
        };

        visit_stmts = [&](const std::vector<StmtPtr>& stmts, const std::string& ctx_fn) {
            for (const auto& st : stmts) {
                if (!st) continue;
                visit_expr(st->expr, ctx_fn);
                visit_expr(st->range_start, ctx_fn);
                visit_expr(st->range_end, ctx_fn);
                visit_stmts(st->body, ctx_fn);
                visit_stmts(st->else_body, ctx_fn);
            }
        };

        visit_stmts(mod_.forward_fn.body, "fn forward");
    }

    static bool is_builtin_op_name(const std::string& name) {
        for (const auto& doc : oom_builtin_op_docs()) {
            if (doc.name == name) return true;
        }
        for (const auto& doc : oom_train_builtin_docs()) {
            if (doc.name == name) return true;
        }
        return false;
    }

    static bool is_pipeline_only_op_name(const std::string& name) {
        if (name == "exists" || name == "dim" || name == "uninit" ||
            name == "sqrt" || name == "max" || name == "min") {
            return false;
        }
        for (const auto& doc : oom_builtin_op_docs()) {
            if (doc.name == name) return true;
        }
        return false;
    }

    static bool is_train_builtin_name(const std::string& name) {
        return name == "dataset" || name == "optimizer" || name == "checkpoint" || name == "train_spec";
    }

    std::unordered_map<std::string, InheritedScalar> effective_arch_scalars() const {
        auto out = inherited_scalars_;
        for (const auto& [k, v] : own_arch_scalars_) {
            out[k] = v;
        }
        return out;
    }

    void check_imports() {
        namespace fs = std::filesystem;
        const auto parent_scalars = effective_arch_scalars();
        for (const auto& imp : mod_.imports) {
            if (imp.alias.empty() || !is_valid_oom_ident(imp.alias)) {
                // Parser already emitted E013 if alias is invalid.
                continue;
            }
            if (is_builtin_op_name(imp.alias)) {
                error(imp.alias_span,
                      "Import alias '" + imp.alias + "' collides with built-in operator",
                      "E022",
                      "reserved built-in operator name",
                      "choose a different alias, e.g. `import \"" + imp.path + "\" as custom_" + imp.alias + "`");
                continue;
            }
            if (imported_ops_.count(imp.alias)) {
                error(imp.alias_span,
                      "Duplicate import alias '" + imp.alias + "'",
                      "E022",
                      "alias already imported above",
                      "use a distinct alias with `as <unique_alias>` if importing the same sub-graph multiple times");
                continue;
            }

            std::string sub_src, resolved_id, disk_path;
            if (!resolve_oom_import(imp.path, base_dir_, sub_src, resolved_id, &disk_path)) {
                error(imp.path_span,
                      "Cannot resolve imported .oom file '" + imp.path + "'",
                      "E020",
                      "imported file not found",
                      "check the relative path from this file (or `arch/` / virtual files), e.g. `import \"blocks/swiglu_ffn.oom\"`");
                continue;
            }

            if (std::find(import_stack_.begin(), import_stack_.end(), resolved_id) != import_stack_.end()) {
                error(imp.path_span,
                      "Circular import detected involving '" + imp.path + "'",
                      "E021",
                      "import cycle detected here",
                      "break the cycle by extracting shared blocks into a separate leaf .oom file");
                continue;
            }

            OomModule sub_mod;
            std::vector<Diagnostic> sub_pdiags;
            if (!parse_oom(sub_src, sub_mod, sub_pdiags)) {
                std::string first_msg = sub_pdiags.empty() ? "syntax error" : sub_pdiags.front().message;
                error(imp.path_span,
                      "Failed to parse imported .oom file '" + imp.path + "': " + first_msg,
                      "E023",
                      "syntax error in imported module",
                      "open '" + imp.path + "' and fix the syntax error before importing it");
                continue;
            }

            std::string sub_base_dir = base_dir_;
            if (!disk_path.empty() && disk_path.rfind("virtual://", 0) != 0) {
                sub_base_dir = fs::path(strip_vfs_scheme(disk_path)).parent_path().string();
            }
            auto next_stack = import_stack_;
            next_stack.push_back(resolved_id);

            TypeChecker sub_tc(sub_mod, sub_base_dir, next_stack, parent_scalars);
            TypeCheckResult sub_res = sub_tc.run();
            if (!sub_res.ok) {
                std::string first_msg = "type error";
                for (const auto& d : sub_res.diagnostics) {
                    if (d.severity == Diagnostic::Severity::Error) {
                        first_msg = d.message;
                        break;
                    }
                }
                error(imp.path_span,
                      "Errors in imported .oom file '" + imp.path + "': " + first_msg,
                      "E023",
                      "type error in imported module",
                      "open '" + imp.path + "' and resolve its type/shape diagnostics");
                continue;
            }

            const bool valid_ret =
                (sub_res.forward_return_type.kind == OomType::Kind::Tensor) ||
                (sub_res.forward_return_type.kind == OomType::Kind::Tuple &&
                 !sub_res.forward_return_type.tuple_elems.empty());
            if (sub_res.forward_tensor_params.empty() || !valid_ret) {
                error(imp.path_span,
                      "Imported .oom file '" + imp.path +
                      "' must declare 'fn forward' with at least one tensor input and return tensor type",
                      "E024",
                      "imported module is not callable as a pipeline operator",
                      "ensure '" + imp.path + "' defines `fn forward(a: Arch, x: f32[...]) -> f32[...]`");
                continue;
            }

            ImportedOpInfo info;
            info.alias                 = imp.alias;
            info.path                  = imp.path;
            info.disk_path             = disk_path;
            info.target_path           = !disk_path.empty() ? disk_path : resolved_id;
            info.sub_base_dir          = sub_base_dir;
            info.resolved_id           = resolved_id;
            info.forward_name_span     = sub_mod.forward_fn.present ? sub_mod.forward_fn.name_span : SourceSpan{0, 0, 0, 0};
            info.sub_mod               = std::move(sub_mod);
            info.has_weights_or_caches = sub_res.has_weights_or_caches;
            info.cfg_keys              = sub_res.cfg_keys;
            info.input_type            = sub_res.forward_tensor_params[0].second;
            info.return_type           = sub_res.forward_return_type;
            for (const auto& [mname, msym] : sub_res.arch_members) {
                if (msym.type.kind == OomType::Kind::Int) {
                    info.arch_dim_names.insert(mname);
                }
            }
            {
                std::unordered_set<std::string> visited_w;
                visited_w.insert(resolved_id);
                collect_module_declared_weights_caches(info.sub_mod, sub_res, sub_base_dir,
                                                       info.declared_weights_caches,
                                                       info.arch_weight_dim_params,
                                                       visited_w);
                std::vector<ImportedWeightKeyDoc> key_docs;
                key_docs.reserve(info.declared_weights_caches.size());
                for (const auto& w : info.declared_weights_caches) {
                    key_docs.push_back({w.default_key, w.name, w.type_str, w.is_cache});
                }
                res_.imported_block_keys[imp.alias] = std::move(key_docs);
            }

            for (const auto& [ck, cty] : sub_res.cfg_keys) {
                res_.cfg_keys.emplace(ck, cty);
            }

            std::string arg_sig;
            std::vector<std::string> param_names;
            for (size_t i = 1; i < sub_res.forward_tensor_params.size(); ++i) {
                info.extra_tensor_params.push_back(sub_res.forward_tensor_params[i]);
                if (!arg_sig.empty()) arg_sig += ", ";
                arg_sig += sub_res.forward_tensor_params[i].first + ": " +
                           sub_res.forward_tensor_params[i].second.to_string();
                param_names.push_back(sub_res.forward_tensor_params[i].first);
            }
            if (!arg_sig.empty()) arg_sig += ", ";
            arg_sig += "prefix?: Layer|int|string";
            param_names.push_back("prefix?");

            info.doc.name      = imp.alias;
            info.doc.signature = info.input_type.to_string() + " >> " + imp.alias + "(" + arg_sig + ") -> " +
                                 info.return_type.to_string();
            info.doc.summary   = "Imported .oom sub-graph operator from \"" + imp.path + "\"";
            if (!info.extra_tensor_params.empty()) {
                std::string snip = imp.alias + "(";
                for (size_t i = 0; i < info.extra_tensor_params.size(); ++i) {
                    if (i > 0) snip += ", ";
                    snip += "${" + std::to_string(i + 1) + ":" + info.extra_tensor_params[i].first + "}";
                }
                snip += ")";
                info.doc.snippet = std::move(snip);
            } else {
                info.doc.snippet = imp.alias + "($0)";
            }
            info.doc.params    = std::move(param_names);

            SymbolInfo sym{imp.alias, "", SymbolInfo::Kind::Function, info.return_type,
                           info.doc.summary + "\n```oom\n" + info.doc.signature + "\n```", imp.alias_span};
            info.symbol_idx = add_symbol(sym);
            add_hover(imp.path_span, "```oom\n" + info.doc.signature + "\n```\n" + info.doc.summary);
            if (!info.target_path.empty()) {
                res_.import_links.push_back({imp.path_span, info.target_path, imp.path, {0, 0, 0, 0}});
                if (imp.has_explicit_alias) {
                    res_.import_links.push_back({imp.alias_span, info.target_path, imp.path, info.forward_name_span});
                }
            }
            res_.imported_op_docs.push_back(info.doc);
            imported_ops_[imp.alias] = std::move(info);
        }
    }

    void error(const SourceSpan& sp, const std::string& msg,
               const std::string& code = "E030",
               const std::string& detail = "",
               const std::string& hint = "") {
        res_.diagnostics.push_back({Diagnostic::Severity::Error, sp, msg, code, detail, hint});
    }

    void warn(const SourceSpan& sp, const std::string& msg,
              const std::string& code = "W001",
              const std::string& detail = "",
              const std::string& hint = "") {
        res_.diagnostics.push_back({Diagnostic::Severity::Warning, sp, msg, code, detail, hint});
    }

    static bool expr_has_causal_attn(const ExprPtr& e) {
        if (!e) return false;
        if (e->kind == Expr::Kind::Pipe && e->rhs && e->rhs->kind == Expr::Kind::Call) {
            if (e->rhs->str_val == "gqa_attention" || e->rhs->str_val == "cascade_gqa_attention") {
                return true;
            }
        }
        if (expr_has_causal_attn(e->lhs) || expr_has_causal_attn(e->rhs) || expr_has_causal_attn(e->cond)) {
            return true;
        }
        for (const auto& a : e->args) {
            if (expr_has_causal_attn(a.value)) return true;
        }
        for (const auto& el : e->elements) {
            if (expr_has_causal_attn(el)) return true;
        }
        return false;
    }

    static bool stmts_have_causal_attn(const std::vector<StmtPtr>& stmts) {
        for (const auto& st : stmts) {
            if (!st) continue;
            if (expr_has_causal_attn(st->expr) ||
                expr_has_causal_attn(st->range_start) ||
                expr_has_causal_attn(st->range_end)) {
                return true;
            }
            if (stmts_have_causal_attn(st->body) || stmts_have_causal_attn(st->else_body)) {
                return true;
            }
        }
        return false;
    }

    static bool expr_has_causal_lm_loss(const ExprPtr& e,
                                        const std::unordered_map<std::string, std::string>& str_vars) {
        if (!e) return false;
        if (e->kind == Expr::Kind::Call && e->str_val == "train_spec") {
            for (const auto& a : e->args) {
                if (a.name == "loss" && a.value) {
                    if (a.value->kind == Expr::Kind::StringLit && a.value->str_val == "causal_lm") {
                        return true;
                    }
                    if (a.value->kind == Expr::Kind::Ident) {
                        auto it = str_vars.find(a.value->str_val);
                        if (it != str_vars.end() && it->second == "causal_lm") return true;
                    }
                }
            }
        }
        if (expr_has_causal_lm_loss(e->lhs, str_vars) ||
            expr_has_causal_lm_loss(e->rhs, str_vars) ||
            expr_has_causal_lm_loss(e->cond, str_vars)) {
            return true;
        }
        for (const auto& a : e->args) {
            if (expr_has_causal_lm_loss(a.value, str_vars)) return true;
        }
        return false;
    }

    static bool stmts_have_causal_lm_loss(const std::vector<StmtPtr>& stmts,
                                          std::unordered_map<std::string, std::string>& str_vars) {
        for (const auto& st : stmts) {
            if (!st) continue;
            if (st->kind == Stmt::Kind::Let && st->expr && st->expr->kind == Expr::Kind::StringLit) {
                str_vars[st->name] = st->expr->str_val;
            }
            if (expr_has_causal_lm_loss(st->expr, str_vars)) return true;
            if (stmts_have_causal_lm_loss(st->body, str_vars) ||
                stmts_have_causal_lm_loss(st->else_body, str_vars)) {
                return true;
            }
        }
        return false;
    }

    bool is_autoregressive_causal_lm_transformer() const {
        if (!mod_.train_fn.present || !mod_.forward_fn.present) return false;
        std::unordered_map<std::string, std::string> str_vars;
        return stmts_have_causal_lm_loss(mod_.train_fn.body, str_vars) &&
               stmts_have_causal_attn(mod_.forward_fn.body);
    }

    static std::string format_symbol_hover(const SymbolInfo& sym) {
        if (sym.kind == SymbolInfo::Kind::Block && !sym.detail.empty()) {
            return sym.detail;
        }
        std::string md = "```oom\n" + sym.name + ": " + sym.type.to_string() + "\n```";
        const std::string hd = sym.type.human_detail();
        if (!hd.empty() && hd != sym.type.to_string()) {
            md += "\n" + hd;
            if (!sym.detail.empty()) md += " — " + sym.detail;
        } else if (!sym.detail.empty()) {
            md += "\n" + sym.detail;
        }
        return md;
    }

    size_t add_symbol(SymbolInfo sym) {
        size_t idx = res_.symbols.size();
        res_.hovers.push_back({sym.def_span, format_symbol_hover(sym)});
        res_.symbols.push_back(std::move(sym));
        return idx;
    }

    void add_ref(const SourceSpan& sp, size_t sym_idx, bool is_member_ref = false) {
        if (sym_idx >= res_.symbols.size()) return;
        res_.references.push_back({sp, sym_idx, is_member_ref});
        const auto& sym = res_.symbols[sym_idx];
        res_.hovers.push_back({sp, format_symbol_hover(sym)});
    }

    void add_hover(const SourceSpan& sp, const std::string& md) {
        res_.hovers.push_back({sp, md});
    }

    void add_inlay(const SourceSpan& name_span, const OomType& ty) {
        if (ty.kind == OomType::Kind::Error || ty.kind == OomType::Kind::Unknown) return;
        res_.inlay_hints.push_back({name_span.end_line, name_span.end_col, ": " + ty.to_string()});
    }

    void push_scope() { scopes_.emplace_back(); }
    void pop_scope()  { if (!scopes_.empty()) scopes_.pop_back(); }

    void define_var(const std::string& name, VarBinding vb) {
        if (scopes_.empty()) push_scope();
        scopes_.back()[name] = std::move(vb);
    }

    VarBinding* lookup_var(const std::string& name) {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            auto f = it->find(name);
            if (f != it->end()) return &f->second;
        }
        return nullptr;
    }

    std::vector<std::string> collect_visible_ident_names() const {
        std::vector<std::string> out;
        for (const auto& sc : scopes_) {
            for (const auto& kv : sc) out.push_back(kv.first);
        }
        for (const auto& kv : res_.arch_members) out.push_back(kv.first);
        return out;
    }

    bool is_cfg_method_call(const ExprPtr& e, const char* method_name, std::string& out_key) {
        if (!e || e->kind != Expr::Kind::Call || !e->lhs || e->lhs->kind != Expr::Kind::Member) {
            return false;
        }
        if (e->lhs->str_val != method_name || e->args.empty()) return false;
        const ExprPtr& obj = e->lhs->lhs;
        if (!obj || obj->kind != Expr::Kind::Ident) return false;
        auto* vb = lookup_var(obj->str_val);
        if (!vb || vb->type.kind != OomType::Kind::Config) return false;
        auto key_opt = try_const_str(e->args[0].value);
        if (!key_opt.has_value() || key_opt->empty()) return false;
        out_key = *key_opt;
        return true;
    }

    std::optional<double> try_const_double(const ExprPtr& e) {
        if (!e) return std::nullopt;
        if (e->kind == Expr::Kind::IntLit) return static_cast<double>(e->int_val);
        if (e->kind == Expr::Kind::FloatLit) return e->float_val;
        if (e->kind == Expr::Kind::Unary && e->op == TokenKind::Minus) {
            if (auto sub = try_const_double(e->lhs)) return -(*sub);
            return std::nullopt;
        }
        if (e->kind == Expr::Kind::Ident) {
            if (auto* vb = lookup_var(e->str_val)) {
                if (vb->const_double.has_value()) return vb->const_double;
                if (vb->const_int.has_value()) return static_cast<double>(*vb->const_int);
            }
        }
        std::string cfg_key;
        if (is_cfg_method_call(e, "float", cfg_key)) {
            if (auto it = inherited_scalars_.find(cfg_key); it != inherited_scalars_.end()) {
                if (it->second.const_double.has_value()) return it->second.const_double;
                if (it->second.const_int.has_value()) return static_cast<double>(*it->second.const_int);
            }
        } else if (is_cfg_method_call(e, "int", cfg_key)) {
            if (auto it = inherited_scalars_.find(cfg_key); it != inherited_scalars_.end()) {
                if (it->second.const_int.has_value()) return static_cast<double>(*it->second.const_int);
            }
        }
        return std::nullopt;
    }

    std::optional<int64_t> try_const_int(const ExprPtr& e) {
        if (!e) return std::nullopt;
        if (e->kind == Expr::Kind::IntLit) return e->int_val;
        if (e->kind == Expr::Kind::Unary && e->op == TokenKind::Minus) {
            if (auto sub = try_const_int(e->lhs)) return -(*sub);
            return std::nullopt;
        }
        if (e->kind == Expr::Kind::Ident) {
            if (auto* vb = lookup_var(e->str_val)) {
                if (vb->const_int.has_value()) return vb->const_int;
            }
        }
        std::string cfg_key;
        if (is_cfg_method_call(e, "int", cfg_key)) {
            if (auto it = inherited_scalars_.find(cfg_key); it != inherited_scalars_.end()) {
                if (it->second.const_int.has_value()) return it->second.const_int;
            }
        }
        return std::nullopt;
    }

    std::optional<std::string> try_const_str(const ExprPtr& e) {
        if (!e) return std::nullopt;
        if (e->kind == Expr::Kind::StringLit) return e->str_val;
        if (e->kind == Expr::Kind::Ident) {
            if (auto* vb = lookup_var(e->str_val)) {
                if (vb->const_str.has_value()) return vb->const_str;
            }
        }
        std::string cfg_key;
        if (is_cfg_method_call(e, "str", cfg_key)) {
            if (auto it = inherited_scalars_.find(cfg_key); it != inherited_scalars_.end()) {
                if (it->second.const_str.has_value()) return it->second.const_str;
            }
        }
        return std::nullopt;
    }

    // Format expression into canonical symbolic string (stripping `<arch_param>.` prefix)
    std::string expr_to_sym(const ExprPtr& e, std::optional<int64_t>* out_const = nullptr) {
        if (!e) return "_";
        switch (e->kind) {
            case Expr::Kind::IntLit:
                if (out_const) *out_const = e->int_val;
                return std::to_string(e->int_val);
            case Expr::Kind::Ident: {
                if (auto* vb = lookup_var(e->str_val)) {
                    if (out_const && vb->const_int.has_value()) *out_const = vb->const_int;
                }
                if (auto it = arch_const_ints_.find(e->str_val); it != arch_const_ints_.end()) {
                    if (out_const) *out_const = it->second;
                }
                if (auto oit = inherited_sym_overrides_.find(e->str_val); oit != inherited_sym_overrides_.end()) {
                    return oit->second;
                }
                return e->str_val;
            }
            case Expr::Kind::Member: {
                if (e->lhs && e->lhs->kind == Expr::Kind::Ident && e->lhs->str_val == arch_param_name_) {
                    if (auto it = arch_const_ints_.find(e->str_val); it != arch_const_ints_.end()) {
                        if (out_const) *out_const = it->second;
                    }
                    if (auto oit = inherited_sym_overrides_.find(e->str_val); oit != inherited_sym_overrides_.end()) {
                        return oit->second;
                    }
                    return e->str_val;
                }
                return expr_to_sym(e->lhs) + "." + e->str_val;
            }
            case Expr::Kind::Call: {
                std::string cfg_key;
                if (is_cfg_method_call(e, "int", cfg_key)) {
                    if (auto it = inherited_scalars_.find(cfg_key); it != inherited_scalars_.end()) {
                        if (it->second.const_int.has_value()) {
                            if (out_const) *out_const = it->second.const_int;
                            return std::to_string(*it->second.const_int);
                        }
                        if (!it->second.sym_expr.empty() && it->second.sym_expr != "_") {
                            return it->second.sym_expr;
                        }
                    }
                }
                return "_";
            }
            case Expr::Kind::Unary: {
                std::optional<int64_t> sub_c;
                std::string s = expr_to_sym(e->lhs, &sub_c);
                if (e->op == TokenKind::Minus) {
                    if (sub_c && out_const) *out_const = -(*sub_c);
                    return "-" + s;
                }
                return "!" + s;
            }
            case Expr::Kind::Binary: {
                std::optional<int64_t> lc, rc;
                std::string ls = expr_to_sym(e->lhs, &lc);
                std::string rs = expr_to_sym(e->rhs, &rc);
                if (lc && rc) {
                    int64_t v = 0;
                    bool valid = true;
                    switch (e->op) {
                        case TokenKind::Plus:    v = *lc + *rc; break;
                        case TokenKind::Minus:   v = *lc - *rc; break;
                        case TokenKind::Star:    v = *lc * *rc; break;
                        case TokenKind::Slash:   if (*rc != 0) v = *lc / *rc; else valid = false; break;
                        case TokenKind::Percent: if (*rc != 0) v = *lc % *rc; else valid = false; break;
                        default: valid = false; break;
                    }
                    if (valid) {
                        if (out_const) *out_const = v;
                        return std::to_string(v);
                    }
                }
                const char* ops = "?";
                switch (e->op) {
                    case TokenKind::Plus:    ops = " + "; break;
                    case TokenKind::Minus:   ops = " - "; break;
                    case TokenKind::Star:    ops = " * "; break;
                    case TokenKind::Slash:   ops = " / "; break;
                    case TokenKind::Percent: ops = " % "; break;
                    default: ops = " ? "; break;
                }
                return ls + ops + rs;
            }
            default:
                return "_";
        }
    }

    SymDim eval_dim_expr(const DimExpr& de, bool allow_free_dim_symbols) {
        if (de.is_ellipsis) {
            return SymDim::ellipsis();
        }
        if (de.is_wildcard) {
            if (de.default_expr) {
                (void)check_expr(de.default_expr);
            }
            return SymDim::unknown();
        }
        if (!de.expr) return SymDim::unknown();

        if (de.expr->kind == Expr::Kind::Ident) {
            const std::string& nm = de.expr->str_val;
            if (auto* vb = lookup_var(nm)) {
                add_ref(de.expr->span, vb->symbol_idx);
                if (vb->type.kind != OomType::Kind::Int && vb->type.kind != OomType::Kind::Unknown) {
                    error(de.expr->span,
                          "Tensor dimension '" + nm + "' must be int, got " + vb->type.to_string(),
                          "E033",
                          "expected 'int' dimension",
                          "use an integer constant, `cfg.int(...)`, or symbolic batch/seq dim like 'B' or 'L'");
                }
                if (vb->const_int.has_value()) return SymDim::constant(*vb->const_int);
                if (auto oit = inherited_sym_overrides_.find(nm); oit != inherited_sym_overrides_.end()) {
                    return SymDim::symbol(oit->second);
                }
                return SymDim::symbol(nm);
            }
            if (auto ait = res_.arch_members.find(nm); ait != res_.arch_members.end()) {
                if (auto sit = arch_member_sym_idx_.find(nm); sit != arch_member_sym_idx_.end()) {
                    add_ref(de.expr->span, sit->second);
                }
                if (auto cit = arch_const_ints_.find(nm); cit != arch_const_ints_.end()) {
                    return SymDim::constant(cit->second);
                }
                if (auto oit = inherited_sym_overrides_.find(nm); oit != inherited_sym_overrides_.end()) {
                    return SymDim::symbol(oit->second);
                }
                return SymDim::symbol(nm);
            }
            if (allow_free_dim_symbols) {
                free_dim_symbols_.insert(nm);
                return SymDim::symbol(nm);
            }
        }

        bool prev_allow = allow_free_dims_;
        allow_free_dims_ = allow_free_dim_symbols;
        OomType t = check_expr(de.expr);
        allow_free_dims_ = prev_allow;
        if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Unknown && t.kind != OomType::Kind::Error) {
            error(de.span,
                  "Tensor dimension expression must evaluate to int, got " + t.to_string(),
                  "E033",
                  "non-integer dimension",
                  "use integer arithmetic or wrap with `int(...)`");
        }

        std::optional<int64_t> cval;
        std::string sym = expr_to_sym(de.expr, &cval);
        if (cval.has_value()) return SymDim::constant(*cval);
        if (sym == "_") return SymDim::unknown();
        return SymDim::symbol(sym);
    }

    std::vector<SymDim> eval_tensor_dims(const TensorTypeNode& tt, bool allow_free_dim_symbols) {
        std::vector<SymDim> dims;
        dims.reserve(tt.dims.size());
        for (const auto& d : tt.dims) {
            dims.push_back(eval_dim_expr(d, allow_free_dim_symbols));
        }
        return dims;
    }

    std::string expand_sym(const std::string& s, int depth = 0) const {
        if (depth > 6) return s;
        auto it = arch_sym_aliases_.find(s);
        if (it != arch_sym_aliases_.end() && !it->second.empty() && it->second != s) {
            return expand_sym(it->second, depth + 1);
        }
        return s;
    }

    bool sym_dims_compatible(const SymDim& a, const SymDim& b) const {
        if (a.is_unknown || b.is_unknown) return true;
        if (a.concrete.has_value() && b.concrete.has_value()) {
            return *a.concrete == *b.concrete;
        }
        if (a.concrete.has_value() && !b.concrete.has_value()) {
            auto it = arch_const_ints_.find(b.expr_str);
            if (it != arch_const_ints_.end()) return *a.concrete == it->second;
            if (free_dim_symbols_.count(b.expr_str)) return true;
            if (arch_dynamic_dims_.count(b.expr_str)) return true;
            return false;
        }
        if (b.concrete.has_value() && !a.concrete.has_value()) {
            auto it = arch_const_ints_.find(a.expr_str);
            if (it != arch_const_ints_.end()) return *b.concrete == it->second;
            if (free_dim_symbols_.count(a.expr_str)) return true;
            if (arch_dynamic_dims_.count(a.expr_str)) return true;
            return false;
        }
        if (a.expr_str == b.expr_str) return true;
        if (expand_sym(a.expr_str) == expand_sym(b.expr_str)) return true;
        auto split_mul = [](const std::string& e) -> std::pair<std::string, std::string> {
            auto p = e.find(" * ");
            if (p == std::string::npos) return {"", ""};
            return {trim_ws(e.substr(0, p)), trim_ws(e.substr(p + 3))};
        };
        auto ea = expand_sym(a.expr_str);
        auto eb = expand_sym(b.expr_str);
        auto [a1, a2] = split_mul(ea);
        auto [b1, b2] = split_mul(eb);
        if (!a1.empty() && !b1.empty() && ((a1 == b1 && a2 == b2) || (a1 == b2 && a2 == b1))) {
            return true;
        }
        if (arch_dynamic_dims_.count(a.expr_str) || arch_dynamic_dims_.count(b.expr_str)) {
            return true;
        }
        return false;
    }

    static bool has_leading_ellipsis(const OomType& t) {
        return t.kind == OomType::Kind::Tensor && !t.dims.empty() && t.dims.front().is_ellipsis;
    }

    SymDim unify_dim(const SymDim& a, const SymDim& b) const {
        if (a.is_unknown) return b;
        if (b.is_unknown) return a;
        if (a.concrete.has_value()) return a;
        if (b.concrete.has_value()) return b;
        return a;
    }

    std::vector<SymDim> unify_tensor_dims(const OomType& a, const OomType& b) const {
        const bool a_ell = has_leading_ellipsis(a);
        const bool b_ell = has_leading_ellipsis(b);
        if (!a_ell && !b_ell) {
            std::vector<SymDim> unified;
            const size_t n = std::min(a.dims.size(), b.dims.size());
            unified.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                unified.push_back(unify_dim(a.dims[i], b.dims[i]));
            }
            return unified;
        }
        if (a_ell && !b_ell) {
            std::vector<SymDim> unified = b.dims;
            const size_t tail = std::min(a.dims.size() - 1, b.dims.size());
            for (size_t k = 0; k < tail; ++k) {
                unified[b.dims.size() - tail + k] =
                    unify_dim(a.dims[a.dims.size() - tail + k], b.dims[b.dims.size() - tail + k]);
            }
            return unified;
        }
        if (!a_ell && b_ell) {
            std::vector<SymDim> unified = a.dims;
            const size_t tail = std::min(b.dims.size() - 1, a.dims.size());
            for (size_t k = 0; k < tail; ++k) {
                unified[a.dims.size() - tail + k] =
                    unify_dim(a.dims[a.dims.size() - tail + k], b.dims[b.dims.size() - tail + k]);
            }
            return unified;
        }
        // Both have leading `..`
        std::vector<SymDim> unified = (a.dims.size() >= b.dims.size()) ? a.dims : b.dims;
        const size_t tail = std::min(a.dims.size() - 1, b.dims.size() - 1);
        for (size_t k = 0; k < tail; ++k) {
            unified[unified.size() - tail + k] =
                unify_dim(a.dims[a.dims.size() - tail + k], b.dims[b.dims.size() - tail + k]);
        }
        return unified;
    }

    bool is_const_one(const SymDim& d) const {
        if (d.concrete.has_value()) return *d.concrete == 1;
        if (!d.is_unknown && !d.is_ellipsis && !d.expr_str.empty()) {
            auto it = arch_const_ints_.find(d.expr_str);
            if (it != arch_const_ints_.end()) return it->second == 1;
        }
        return false;
    }

    OomType broadcast_tensor_types(const OomType& a, const OomType& b,
                                   const SourceSpan& sp, const std::string& ctx) {
        if (a.kind == OomType::Kind::Error || b.kind == OomType::Kind::Error) {
            return OomType::scalar(OomType::Kind::Error);
        }
        if (a.kind != OomType::Kind::Tensor || b.kind != OomType::Kind::Tensor) {
            error(sp, ctx + ": expected tensor operands, got " + a.to_string() + " and " + b.to_string(),
                  "E033", "expected tensor operands", "check operand types");
            return OomType::scalar(OomType::Kind::Error);
        }
        if (a.dtype != b.dtype && a.dtype != DType::UNKNOWN && b.dtype != DType::UNKNOWN) {
            error(sp, ctx + ": dtype mismatch (" + oom_dtype_str(a.dtype) + " vs " + oom_dtype_str(b.dtype) + ")",
                  "E030", "tensor dtype mismatch", "align element dtypes");
            return a;
        }
        const bool a_ell = has_leading_ellipsis(a);
        const bool b_ell = has_leading_ellipsis(b);

        // 1D broadcast: `[.., D]` op `[D]` or `[.., D]` op `[1]` (either order)
        if (!a_ell && a.dims.size() == 1 && (b_ell || b.dims.size() >= 2)) {
            if (!b.dims.empty() && !b.dims.back().is_ellipsis &&
                !is_const_one(a.dims[0]) && !is_const_one(b.dims.back()) &&
                !sym_dims_compatible(a.dims[0], b.dims.back())) {
                error(sp, ctx + ": broadcast dim mismatch (" + a.to_string() + " vs " + b.to_string() + ")",
                      "E032", "trailing dim mismatch", "align trailing feature dimension or broadcast dim 1");
            }
            return b;
        }
        if (!b_ell && b.dims.size() == 1 && (a_ell || a.dims.size() >= 2)) {
            if (!a.dims.empty() && !a.dims.back().is_ellipsis &&
                !is_const_one(b.dims[0]) && !is_const_one(a.dims.back()) &&
                !sym_dims_compatible(b.dims[0], a.dims.back())) {
                error(sp, ctx + ": broadcast dim mismatch (" + a.to_string() + " vs " + b.to_string() + ")",
                      "E032", "trailing dim mismatch", "align trailing feature dimension or broadcast dim 1");
            }
            return a;
        }

        // Right-aligned N-D NumPy/PyTorch broadcasting when ranks differ
        if (!a_ell && !b_ell && a.dims.size() != b.dims.size()) {
            const size_t ra = a.dims.size();
            const size_t rb = b.dims.size();
            const size_t ro = std::max(ra, rb);
            std::vector<SymDim> out_dims;
            out_dims.reserve(ro);
            for (size_t i = 0; i < ro; ++i) {
                const bool has_a = (i >= ro - ra);
                const bool has_b = (i >= ro - rb);
                if (!has_a) {
                    out_dims.push_back(b.dims[i - (ro - rb)]);
                } else if (!has_b) {
                    out_dims.push_back(a.dims[i - (ro - ra)]);
                } else {
                    const auto& da = a.dims[i - (ro - ra)];
                    const auto& db = b.dims[i - (ro - rb)];
                    if (is_const_one(da)) {
                        out_dims.push_back(db);
                    } else if (is_const_one(db)) {
                        out_dims.push_back(da);
                    } else if (sym_dims_compatible(da, db)) {
                        out_dims.push_back(unify_dim(da, db));
                    } else {
                        error(sp,
                              ctx + ": broadcast dimension " + std::to_string(i) + " mismatch (" +
                                  da.to_string() + " vs " + db.to_string() + "; " +
                                  a.to_string() + " vs " + b.to_string() + ")",
                              "E032", "dim " + std::to_string(i) + " mismatch",
                              "ensure trailing dimensions match or equal 1 for N-D broadcasting");
                        out_dims.push_back(da);
                    }
                }
            }
            return OomType::tensor(a.dtype, std::move(out_dims));
        }

        std::vector<SymDim> out_dims;
        if (!a_ell && !b_ell) {
            out_dims.reserve(a.dims.size());
            for (size_t i = 0; i < a.dims.size(); ++i) {
                const auto& da = a.dims[i];
                const auto& db = b.dims[i];
                if (is_const_one(da)) {
                    out_dims.push_back(db);
                } else if (is_const_one(db)) {
                    out_dims.push_back(da);
                } else if (sym_dims_compatible(da, db)) {
                    out_dims.push_back(unify_dim(da, db));
                } else {
                    error(sp,
                          ctx + ": dimension " + std::to_string(i) + " mismatch (" +
                              da.to_string() + " vs " + db.to_string() + "; " +
                              a.to_string() + " vs " + b.to_string() + ")",
                          "E032", "dim " + std::to_string(i) + " mismatch",
                          "ensure matching dimensions or dim 1 for broadcasting");
                    out_dims.push_back(da);
                }
            }
            return OomType::tensor(a.dtype, std::move(out_dims));
        }

        // At least one side has leading `..`
        const size_t a_tail = a_ell ? (a.dims.size() - 1) : a.dims.size();
        const size_t b_tail = b_ell ? (b.dims.size() - 1) : b.dims.size();
        const size_t cmp_tail = std::min(a_tail, b_tail);
        out_dims = (!a_ell) ? a.dims : ((!b_ell) ? b.dims : ((a.dims.size() >= b.dims.size()) ? a.dims : b.dims));
        for (size_t k = 0; k < cmp_tail; ++k) {
            const auto& da = a.dims[a.dims.size() - cmp_tail + k];
            const auto& db = b.dims[b.dims.size() - cmp_tail + k];
            SymDim res_d = da;
            if (is_const_one(da)) {
                res_d = db;
            } else if (is_const_one(db)) {
                res_d = da;
            } else if (sym_dims_compatible(da, db)) {
                res_d = unify_dim(da, db);
            } else {
                error(sp,
                      ctx + ": trailing dimension mismatch (" + da.to_string() + " vs " + db.to_string() +
                          "; " + a.to_string() + " vs " + b.to_string() + ")",
                      "E032", "trailing dim mismatch",
                      "ensure trailing dimensions match or use dim 1 for broadcasting");
            }
            if (out_dims.size() >= cmp_tail) {
                out_dims[out_dims.size() - cmp_tail + k] = res_d;
            }
        }
        return OomType::tensor(a.dtype, std::move(out_dims));
    }

    OomType check_tensor_weight_broadcast(const OomType& tensor_ty, const OomType& weight_ty,
                                          const SourceSpan& sp, const std::string& ctx) {
        if (weight_ty.dims.size() != 1) {
            error(sp,
                  ctx + ": elementwise weight operand must be 1D [D] or [1], got " + weight_ty.to_string(),
                  "E031", "expected 1D weight", "use `>> linear(w)` for 2D matrix weights or declare a 1D scale/bias weight");
            return OomType::scalar(OomType::Kind::Error);
        }
        if (!tensor_ty.dims.empty() && !tensor_ty.dims.back().is_ellipsis &&
            !is_const_one(weight_ty.dims[0]) && !is_const_one(tensor_ty.dims.back()) &&
            !sym_dims_compatible(weight_ty.dims[0], tensor_ty.dims.back())) {
            error(sp,
                  ctx + ": 1D weight dim " + weight_ty.dims[0].to_string() +
                      " does not match tensor trailing dim " + tensor_ty.dims.back().to_string(),
                  "E032", "weight feature dim mismatch",
                  "declare the 1D weight with size " + tensor_ty.dims.back().to_string() + " or 1");
        }
        return tensor_ty;
    }

    bool tensors_compatible(const OomType& expected, const OomType& actual,
                            const SourceSpan& sp, const std::string& ctx, bool check_dtype = true) {
        if (expected.kind == OomType::Kind::Error || actual.kind == OomType::Kind::Error) return true;
        if (expected.kind == OomType::Kind::Unknown || actual.kind == OomType::Kind::Unknown) return true;
        if (expected.kind != OomType::Kind::Tensor || actual.kind != OomType::Kind::Tensor) {
            error(sp,
                  ctx + ": expected " + expected.to_string() + ", got " + actual.to_string(),
                  "E033",
                  "expected " + expected.to_string() + ", found " + actual.to_string(),
                  "ensure the expression produces a value of type " + expected.to_string());
            return false;
        }
        if (check_dtype && expected.dtype != actual.dtype &&
            expected.dtype != DType::UNKNOWN && actual.dtype != DType::UNKNOWN) {
            error(sp,
                  ctx + ": dtype mismatch (expected " + oom_dtype_str(expected.dtype) +
                      ", got " + oom_dtype_str(actual.dtype) + ")",
                  "E030",
                  "expected dtype '" + oom_dtype_str(expected.dtype) + "', found '" + oom_dtype_str(actual.dtype) + "'",
                  "align the tensor element dtype or update the type annotation to '" + oom_dtype_str(actual.dtype) + "'");
            return false;
        }

        const bool exp_ell = has_leading_ellipsis(expected);
        const bool act_ell = has_leading_ellipsis(actual);
        if (exp_ell || act_ell) {
            const size_t exp_tail = exp_ell ? (expected.dims.size() - 1) : expected.dims.size();
            const size_t act_tail = act_ell ? (actual.dims.size() - 1) : actual.dims.size();
            if (exp_ell && !act_ell && actual.dims.size() < exp_tail) {
                error(sp,
                      ctx + ": tensor rank mismatch (expected at least " + std::to_string(exp_tail) +
                          "D matching " + expected.to_string() + ", got " + std::to_string(actual.dims.size()) +
                          "D " + actual.to_string() + ")",
                      "E031",
                      "rank too small for " + expected.to_string(),
                      "provide a tensor with at least " + std::to_string(exp_tail) + " trailing dimensions");
                return false;
            }
            if (!exp_ell && act_ell && expected.dims.size() < act_tail) {
                error(sp,
                      ctx + ": tensor rank mismatch (expected " + std::to_string(expected.dims.size()) +
                          "D " + expected.to_string() + ", got " + actual.to_string() + ")",
                      "E031",
                      "incompatible tensor rank",
                      "align tensor ranks");
                return false;
            }
            if (exp_ell && act_ell && act_tail < exp_tail) {
                error(sp,
                      ctx + ": tensor rank mismatch (expected " + expected.to_string() +
                          ", got " + actual.to_string() + ")",
                      "E031",
                      "insufficient fixed trailing dims for " + expected.to_string(),
                      "align trailing dimensions");
                return false;
            }
            const size_t cmp_tail = std::min(exp_tail, act_tail);
            for (size_t k = 0; k < cmp_tail; ++k) {
                const size_t ei = expected.dims.size() - cmp_tail + k;
                const size_t ai = actual.dims.size() - cmp_tail + k;
                if (!sym_dims_compatible(expected.dims[ei], actual.dims[ai])) {
                    error(sp,
                          ctx + ": trailing dimension mismatch (expected " +
                              expected.dims[ei].to_string() + ", got " + actual.dims[ai].to_string() +
                              "; full types " + expected.to_string() + " vs " + actual.to_string() + ")",
                          "E032",
                          "dim is " + actual.dims[ai].to_string() + ", expected " + expected.dims[ei].to_string(),
                          "project with `>> linear(...)` to match dimension " + expected.dims[ei].to_string() +
                              " or update the weight / return shape");
                    return false;
                }
            }
            return true;
        }

        if (expected.dims.size() != actual.dims.size()) {
            error(sp,
                  ctx + ": tensor rank mismatch (expected " + std::to_string(expected.dims.size()) +
                      "D " + expected.to_string() + ", got " + std::to_string(actual.dims.size()) +
                      "D " + actual.to_string() + ")",
                  "E031",
                  "expected " + std::to_string(expected.dims.size()) + "D tensor, found " +
                      std::to_string(actual.dims.size()) + "D",
                  "check rank-changing ops (embedding adds a dim, mean_pool removes a dim) or update the annotation");
            return false;
        }
        for (size_t i = 0; i < expected.dims.size(); ++i) {
            if (!sym_dims_compatible(expected.dims[i], actual.dims[i])) {
                error(sp,
                      ctx + ": dimension " + std::to_string(i) + " mismatch (expected " +
                          expected.dims[i].to_string() + ", got " + actual.dims[i].to_string() +
                          "; full types " + expected.to_string() + " vs " + actual.to_string() + ")",
                      "E032",
                      "dim " + std::to_string(i) + " is " + actual.dims[i].to_string() +
                          ", expected " + expected.dims[i].to_string(),
                      "project with `>> linear(...)` to match dimension " + expected.dims[i].to_string() +
                          " or update the weight / return shape");
                return false;
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // 1. Check `fn arch(cfg: Config) -> Arch` (2-phase: decls -> imports -> blocks + fallbacks)
    // ------------------------------------------------------------------------
    void check_arch_fn_decls() {
        in_arch_ = true;
        push_scope();

        arch_fn_sym_idx_ = add_symbol({"arch", "", SymbolInfo::Kind::Function, OomType::scalar(OomType::Kind::Arch),
                                       "Architecture specification", mod_.arch_fn.name_span});

        OomType cfg_ty = OomType::scalar(OomType::Kind::Config);
        size_t cfg_sym = add_symbol({mod_.arch_fn.cfg_param, "arch", SymbolInfo::Kind::Param, cfg_ty,
                                     "Runtime ModelConfig", mod_.arch_fn.cfg_param_span});
        define_var(mod_.arch_fn.cfg_param, {cfg_ty, false, cfg_sym, "", std::nullopt, std::nullopt, std::nullopt});

        for (const auto& st : mod_.arch_fn.body) {
            if (st && st->kind == Stmt::Kind::Block) continue; // checked after check_imports()
            check_arch_stmt(st);
        }
        in_arch_ = false;
    }

    void check_block_decl(const BlockDecl& bd, const std::string& layer_name, const std::string& layer_prefix) {
        if (bd.name.empty()) return;

        // 1. Duplicate member/block name in same scope -> E062
        if (layer_name.empty()) {
            if (res_.arch_members.count(bd.name) > 0) {
                error(bd.name_span,
                      "Duplicate member or block name '" + bd.name + "' in 'fn arch'",
                      "E062",
                      "name already declared in 'fn arch'",
                      "choose a unique instance name, e.g. `block " + bd.name + "_2: " + bd.import_alias + ";`");
                return;
            }
        } else {
            if (layer_member_sym_idx_[layer_name].count(bd.name) > 0) {
                error(bd.name_span,
                      "Duplicate member or block name '" + bd.name + "' in layer '" + layer_name + "'",
                      "E062",
                      "name already declared in layer '" + layer_name + "'",
                      "choose a unique block instance name inside `layer " + layer_name + "`");
                return;
            }
        }

        // 2. Validate optional `("<sub_prefix>")`
        std::string sub_prefix;
        if (bd.prefix_expr) {
            OomType pt = check_expr(bd.prefix_expr);
            if (pt.kind != OomType::Kind::String && pt.kind != OomType::Kind::Error) {
                error(bd.prefix_expr->span,
                      "Block sub-prefix expression must be string, got " + pt.to_string(),
                      "E033",
                      "expected string sub-prefix",
                      "pass a quoted sub-prefix, e.g. `block " + bd.name + ": " + bd.import_alias + "(\"mlp.\");`");
            } else if (auto sv = try_const_str(bd.prefix_expr); sv.has_value()) {
                sub_prefix = *sv;
            }
        }

        // 3. Unknown `<imported_alias>` -> E062
        auto iit = imported_ops_.find(bd.import_alias);
        if (iit == imported_ops_.end()) {
            std::vector<std::string> aliases;
            for (const auto& kv : imported_ops_) aliases.push_back(kv.first);
            std::string sug = suggest_closest(bd.import_alias, aliases);
            error(bd.alias_span,
                  "Unknown imported block alias '" + bd.import_alias + "'",
                  "E062",
                  "unknown imported alias",
                  sug.empty()
                      ? ("import the block at top-level first, e.g. `import \"blocks/" + bd.import_alias + ".oom\"`")
                      : ("did you mean `block " + (bd.is_shorthand ? sug : (bd.name + ": " + sug)) + ";`?"));
            return;
        }
        const auto& info = iit->second;

        // 4. Validate mapping source keys -> E044 anchored at bad key span
        for (const auto& m : bd.mapping) {
            if (!mapping_key_matches_block(m.from, info.declared_weights_caches)) {
                std::vector<std::string> valid_keys;
                for (const auto& w : info.declared_weights_caches) {
                    valid_keys.push_back(w.default_key);
                }
                std::string sug = suggest_closest(m.from, valid_keys);
                std::string hint;
                if (!sug.empty()) {
                    hint = "did you mean \"" + sug + "\"?";
                } else if (!valid_keys.empty()) {
                    hint = "valid source keys in '" + bd.import_alias + "' are: ";
                    for (size_t k = 0; k < valid_keys.size(); ++k) {
                        if (k > 0) hint += ", ";
                        hint += "\"" + valid_keys[k] + "\"";
                    }
                } else {
                    hint = "'" + bd.import_alias + "' declares no weights or caches to map";
                }
                error(m.from_span,
                      "Unknown source weight/cache key '" + m.from + "' in mapping for block '" +
                          bd.name + "' (imported from '" + info.path + "')",
                      "E044",
                      "unknown mapping source key",
                      hint);
            }
        }

        if (info.has_weights_or_caches) {
            res_.has_weights_or_caches = true;
        }

        // 5. Compute expanded mapped weight/cache keys & rich hover markdown
        BlockInstanceInfo binfo;
        binfo.id           = layer_name.empty() ? bd.name : (layer_name + "." + bd.name);
        binfo.name         = bd.name;
        binfo.layer_name   = layer_name;
        binfo.layer_prefix = layer_prefix;
        binfo.sub_prefix   = sub_prefix;
        binfo.import_alias = bd.import_alias;
        binfo.decl         = &bd;

        std::ostringstream md;
        md << "```oom\nblock ";
        if (bd.is_shorthand) {
            md << bd.import_alias;
        } else {
            md << bd.name << ": " << bd.import_alias;
        }
        if (!sub_prefix.empty()) md << "(\"" << sub_prefix << "\")";
        md << ";  // from \"" << info.path << "\"\n";
        md << info.doc.signature << "\n```";

        if (!info.declared_weights_caches.empty()) {
            md << "\nExpanded weight/cache keys:";
            for (const auto& w : info.declared_weights_caches) {
                std::string resolved = resolve_block_key_static(
                    w.default_key, w.name, w.is_cache, bd.name, bd.mapping, sub_prefix, layer_prefix);
                binfo.expanded_keys.push_back({w.default_key, resolved});
                md << "\n- `" << w.default_key << "` -> `" << resolved << "` (`" << w.type_str << "`)";
            }
        }
        binfo.hover_md = md.str();

        OomType bt;
        bt.kind     = OomType::Kind::Block;
        bt.ref_name = binfo.id;

        const std::string container = layer_name.empty() ? "arch" : layer_name;
        SymbolInfo sym{bd.name, container, SymbolInfo::Kind::Block, bt, binfo.hover_md, bd.name_span};
        size_t sidx = add_symbol(sym);
        binfo.symbol_idx = sidx;

        // Add Go-to-Definition link on `<alias>` -> opens imported `.oom` file!
        if (!info.target_path.empty()) {
            res_.import_links.push_back({bd.alias_span, info.target_path, info.path, info.forward_name_span});
            if (!bd.is_shorthand) {
                add_hover(bd.alias_span, binfo.hover_md);
            }
        }
        // Also add hover on full `block ...;` declaration span so hovering `block` keyword shows expanded keys
        add_hover(bd.span, binfo.hover_md);

        if (layer_name.empty()) {
            res_.arch_members[bd.name]     = sym;
            arch_member_sym_idx_[bd.name]  = sidx;
            define_var(bd.name, {bt, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
            auto [it, _] = arch_blocks_.emplace(bd.name, std::move(binfo));
            alias_to_blocks_[bd.import_alias].push_back(&it->second);

            // Also publish BuiltinOpDoc for top-level block name completion after `>>`
            if (bd.name != bd.import_alias) {
                BuiltinOpDoc bdoc = info.doc;
                bdoc.name         = bd.name;
                bdoc.summary      = "Block instance '" + bd.name + ": " + bd.import_alias + "' from \"" + info.path + "\"";
                if (!info.extra_tensor_params.empty()) {
                    std::string snip = bd.name + "(";
                    for (size_t i = 0; i < info.extra_tensor_params.size(); ++i) {
                        if (i > 0) snip += ", ";
                        snip += "${" + std::to_string(i + 1) + ":" + info.extra_tensor_params[i].first + "}";
                    }
                    snip += ")";
                    bdoc.snippet = std::move(snip);
                } else {
                    bdoc.snippet = bd.name + "($0)";
                }
                res_.arch_block_docs.push_back(std::move(bdoc));
            }
        } else {
            res_.layer_members[layer_name].push_back(sym);
            layer_member_sym_idx_[layer_name][bd.name] = sidx;
            auto [it, _] = layer_blocks_[layer_name].emplace(bd.name, std::move(binfo));
            alias_to_blocks_[bd.import_alias].push_back(&it->second);
        }
    }

    void check_arch_fn_blocks_and_fallbacks() {
        in_arch_ = true;

        // Validate all top-level `block` declarations and layer-scoped `block` declarations
        for (const auto& st : mod_.arch_fn.body) {
            if (!st) continue;
            if (st->kind == Stmt::Kind::Block) {
                check_block_decl(st->block_decl, "", "");
            } else if (st->kind == Stmt::Kind::Layer) {
                const auto& ld = st->layer_decl;
                std::string lpfx = layer_prefix_templates_[ld.name];
                for (const auto& bd : ld.blocks) {
                    check_block_decl(bd, ld.name, lpfx);
                }
            }
        }

        // Validate weight fallbacks after collecting all top-level weights
        for (const auto& st : mod_.arch_fn.body) {
            if (st && st->kind == Stmt::Kind::Weight && !st->weight_decl.fallback_weight.empty()) {
                auto it = res_.arch_members.find(st->weight_decl.fallback_weight);
                if (it == res_.arch_members.end() || it->second.type.kind != OomType::Kind::Weight) {
                    std::vector<std::string> wnames;
                    for (const auto& kv : res_.arch_members) {
                        if (kv.second.type.kind == OomType::Kind::Weight) wnames.push_back(kv.first);
                    }
                    std::string sug = suggest_closest(st->weight_decl.fallback_weight, wnames);
                    error(st->weight_decl.fallback_span,
                          "Fallback weight '" + st->weight_decl.fallback_weight + "' is not declared in fn arch",
                          "E028",
                          "unknown fallback weight",
                          sug.empty()
                              ? "declare the fallback weight in 'fn arch' (e.g. `weight token_embd(...): ...;`)"
                              : ("did you mean `fallback(" + sug + ")`?"));
                } else if (auto sit = arch_member_sym_idx_.find(st->weight_decl.fallback_weight);
                           sit != arch_member_sym_idx_.end()) {
                    add_ref(st->weight_decl.fallback_span, sit->second);
                }
            }
        }

        pop_scope();
        in_arch_ = false;
    }

    void check_trainable_weight_dtype(const WeightDecl& wd) {
        if (!mod_.train_fn.present) return;
        if (dtype_is_quantized(wd.type.dtype) && !wd.is_frozen) {
            error(wd.type.span,
                  "Trainable weight '" + wd.name + "' uses quantized dtype '" + oom_dtype_str(wd.type.dtype) +
                      "', which cannot receive gradient updates when 'fn train' is defined",
                  "E051",
                  "quantized weight is not directly trainable",
                  "change dtype from '" + oom_dtype_str(wd.type.dtype) +
                      "' to 'f32' (or 'f16'/'bf16'), or mark the weight 'frozen' to exclude it from optimizer updates");
        }
    }

    void check_arch_stmt(const StmtPtr& st) {
        if (!st) return;
        switch (st->kind) {
            case Stmt::Kind::Let: {
                OomType val_ty = check_expr(st->expr);
                std::optional<int64_t> cval;
                std::string sym_str;
                if (val_ty.kind == OomType::Kind::Int) {
                    sym_str = expr_to_sym(st->expr, &cval);
                    if (cval.has_value()) {
                        arch_const_ints_[st->name] = *cval;
                    } else if (!sym_str.empty() && sym_str != "_") {
                        arch_sym_aliases_[st->name] = sym_str;
                        // If a `cfg.int("key", ...)` directly inherited a parent symbolic dim under a different name,
                        // propagate that canonical symbol name so shape checks match the caller's arch symbol.
                        std::string cfg_key;
                        if (is_cfg_method_call(st->expr, "int", cfg_key) && sym_str != st->name) {
                            inherited_sym_overrides_[st->name] = sym_str;
                        }
                    }
                    if (expr_uses_dynamic_dim(st->expr)) {
                        arch_dynamic_dims_.insert(st->name);
                    }
                }
                auto cflt = try_const_double(st->expr);
                auto cstr = try_const_str(st->expr);
                SymbolInfo sym{st->name, "arch", SymbolInfo::Kind::Variable, val_ty, "", st->name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[st->name] = sym;
                arch_member_sym_idx_[st->name] = sidx;
                define_var(st->name, {val_ty, st->is_mut, sidx, sym_str, cval, cflt, cstr});
                add_inlay(st->name_span, val_ty);

                if (val_ty.kind == OomType::Kind::Int || val_ty.kind == OomType::Kind::Float ||
                    val_ty.kind == OomType::Kind::Bool || val_ty.kind == OomType::Kind::String ||
                    val_ty.kind == OomType::Kind::IntList || val_ty.kind == OomType::Kind::FloatList ||
                    val_ty.kind == OomType::Kind::StrList) {
                    InheritedScalar sc;
                    sc.type                = val_ty;
                    sc.sym_expr            = cval.has_value() ? std::to_string(*cval) : st->name;
                    sc.const_int           = cval;
                    sc.const_double        = cflt;
                    sc.const_str           = cstr;
                    sc.is_from_parent_arch = true;
                    own_arch_scalars_[st->name] = std::move(sc);
                }
                break;
            }
            case Stmt::Kind::Weight: {
                const auto& wd = st->weight_decl;
                res_.has_weights_or_caches = true;
                OomType tn_ty = check_expr(wd.tensor_name_expr);
                if (tn_ty.kind != OomType::Kind::String && tn_ty.kind != OomType::Kind::Error) {
                    error(wd.tensor_name_expr->span,
                          "Weight tensor name must be string, got " + tn_ty.to_string(),
                          "E033",
                          "expected string tensor name",
                          "pass a quoted tensor name, e.g. `weight " + wd.name + "(\"fc1.weight\"): f32[...];`");
                }
                if (!wd.type.dims.empty() && wd.type.dims.front().is_ellipsis) {
                    error(wd.type.dims.front().span,
                          "Weight '" + wd.name + "' cannot use rank ellipsis '..'; weights must have fixed rank",
                          "E014",
                          "ellipsis not allowed in weight shape",
                          "specify explicit weight dimensions, e.g. `f32[n_embd, n_ff]`");
                }
                check_trainable_weight_dtype(wd);
                OomType wt;
                wt.kind     = OomType::Kind::Weight;
                wt.dtype    = wd.type.dtype;
                wt.dims     = eval_tensor_dims(wd.type, /*allow_free_dim_symbols=*/false);
                wt.ref_name = wd.name;

                std::string detail = wd.is_optional ? "optional weight" : "weight";
                if (wd.is_frozen) detail += ", frozen";
                if (!wd.fallback_weight.empty()) detail += ", fallback(" + wd.fallback_weight + ")";
                SymbolInfo sym{wd.name, "arch", SymbolInfo::Kind::Weight, wt, detail, wd.name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[wd.name] = sym;
                arch_member_sym_idx_[wd.name] = sidx;
                define_var(wd.name, {wt, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                break;
            }
            case Stmt::Kind::Prefix: {
                const auto& pd = st->prefix_decl;
                res_.has_weights_or_caches = true;
                OomType pt = check_expr(pd.prefix_expr);
                if (pt.kind != OomType::Kind::String && pt.kind != OomType::Kind::Error) {
                    error(pd.prefix_expr->span,
                          "Prefix expression must be string, got " + pt.to_string(),
                          "E033",
                          "expected string prefix",
                          "pass a quoted weight prefix, e.g. `prefix " + pd.name + "(\"mlp.\");`");
                }
                OomType ty = OomType::scalar(OomType::Kind::Prefix);
                ty.ref_name = pd.name;
                SymbolInfo sym{pd.name, "arch", SymbolInfo::Kind::Prefix, ty, "weight module prefix", pd.name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[pd.name] = sym;
                arch_member_sym_idx_[pd.name] = sidx;
                define_var(pd.name, {ty, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                break;
            }
            case Stmt::Kind::Cache: {
                const auto& cd = st->cache_decl;
                res_.has_weights_or_caches = true;
                OomType lt = check_expr(cd.len_expr);
                if (lt.kind != OomType::Kind::Int && lt.kind != OomType::Kind::Error) {
                    error(cd.len_expr->span,
                          "Cache length must be int, got " + lt.to_string(),
                          "E033",
                          "expected int cache length",
                          "use `0` (to auto-bind `cfg.n_ctx`) or a positive integer window length");
                }
                std::optional<int64_t> len_c;
                std::string len_s = expr_to_sym(cd.len_expr, &len_c);
                SymDim len_dim = len_c.has_value() ? SymDim::constant(*len_c)
                                                   : (len_s == "_" ? SymDim::unknown() : SymDim::symbol(len_s));
                SymDim feat_dim = eval_dim_expr(cd.dim_expr, false);

                OomType ct;
                ct.kind       = OomType::Kind::Cache;
                ct.cache_mode = cd.mode;
                ct.dtype      = cd.dtype;
                ct.dims       = {len_dim, feat_dim};
                ct.ref_name   = cd.name;

                SymbolInfo sym{cd.name, "arch", SymbolInfo::Kind::Cache, ct, "persistent cache", cd.name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[cd.name] = sym;
                arch_member_sym_idx_[cd.name] = sidx;
                define_var(cd.name, {ct, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                break;
            }
            case Stmt::Kind::Layer: {
                const auto& ld = st->layer_decl;
                OomType cnt_t = check_expr(ld.count_expr);
                if (cnt_t.kind != OomType::Kind::Int && cnt_t.kind != OomType::Kind::Error) {
                    error(ld.count_expr->span,
                          "Layer count must be int, got " + cnt_t.to_string(),
                          "E033",
                          "expected int layer count",
                          "pass an integer variable like `n_layer` inside `layer " + ld.name + "[n_layer](...)`");
                }
                OomType pfx_t = check_expr(ld.prefix_expr);
                if (pfx_t.kind != OomType::Kind::String && pfx_t.kind != OomType::Kind::Error) {
                    error(ld.prefix_expr->span,
                          "Layer prefix pattern must be string, got " + pfx_t.to_string(),
                          "E033",
                          "expected string template",
                          "pass a prefix template string such as `\"blk.{l}.\"`");
                }
                if (auto pstr = try_const_str(ld.prefix_expr); pstr.has_value()) {
                    layer_prefix_templates_[ld.name] = *pstr;
                }

                OomType lref;
                lref.kind     = OomType::Kind::LayerRef;
                lref.ref_name = ld.name;

                SymbolInfo lsym{ld.name, "arch", SymbolInfo::Kind::Layer, lref, "layer group", ld.name_span};
                size_t lsidx = add_symbol(lsym);
                res_.arch_members[ld.name] = lsym;
                arch_member_sym_idx_[ld.name] = lsidx;
                define_var(ld.name, {lref, false, lsidx, "", std::nullopt, std::nullopt, std::nullopt});

                auto& members = res_.layer_members[ld.name];
                auto& midx_map = layer_member_sym_idx_[ld.name];
                if (!ld.weights.empty() || !ld.prefixes.empty()) {
                    res_.has_weights_or_caches = true;
                }
                for (const auto& wd : ld.weights) {
                    OomType tn_ty = check_expr(wd.tensor_name_expr);
                    if (tn_ty.kind != OomType::Kind::String && tn_ty.kind != OomType::Kind::Error) {
                        error(wd.tensor_name_expr->span,
                              "Weight tensor name must be string, got " + tn_ty.to_string(),
                              "E033",
                              "expected string tensor name",
                              "use a quoted suffix like `\"attn_q.weight\"`");
                    }
                    if (!wd.type.dims.empty() && wd.type.dims.front().is_ellipsis) {
                        error(wd.type.dims.front().span,
                              "Layer weight '" + wd.name + "' cannot use rank ellipsis '..'; weights must have fixed rank",
                              "E014",
                              "ellipsis not allowed in weight shape",
                              "specify explicit weight dimensions, e.g. `f32[n_embd, q_dim]`");
                    }
                    check_trainable_weight_dtype(wd);
                    OomType wt;
                    wt.kind     = OomType::Kind::Weight;
                    wt.dtype    = wd.type.dtype;
                    wt.dims     = eval_tensor_dims(wd.type, false);
                    wt.ref_name = ld.name + "." + wd.name;
                    SymbolInfo wsym{wd.name, ld.name, SymbolInfo::Kind::Weight, wt,
                                    wd.is_optional ? "optional layer weight" : "layer weight", wd.name_span};
                    size_t wsidx = add_symbol(wsym);
                    members.push_back(wsym);
                    midx_map[wd.name] = wsidx;
                }
                for (const auto& pd : ld.prefixes) {
                    OomType pt = check_expr(pd.prefix_expr);
                    if (pt.kind != OomType::Kind::String && pt.kind != OomType::Kind::Error) {
                        error(pd.prefix_expr->span,
                              "Prefix expression must be string, got " + pt.to_string(),
                              "E033",
                              "expected string prefix",
                              "pass a quoted suffix string like `\"mlp.\"`");
                    }
                    OomType pty = OomType::scalar(OomType::Kind::Prefix);
                    pty.ref_name = ld.name + "." + pd.name;
                    SymbolInfo psym{pd.name, ld.name, SymbolInfo::Kind::Prefix, pty, "layer prefix", pd.name_span};
                    size_t psidx = add_symbol(psym);
                    members.push_back(psym);
                    midx_map[pd.name] = psidx;
                }
                break;
            }
            default:
                error(st->span,
                      "Statement not permitted inside 'fn arch'",
                      "E028",
                      "invalid statement in 'fn arch'",
                      "only `let`, `weight`, `prefix`, `cache`, and `layer` declarations are allowed in 'fn arch'");
                break;
        }
    }

    bool expr_uses_dynamic_dim(const ExprPtr& e) const {
        if (!e) return false;
        if (e->kind == Expr::Kind::Call && e->str_val == "dim") return true;
        if (e->kind == Expr::Kind::Ternary) return true;
        if (e->kind == Expr::Kind::Ident && arch_dynamic_dims_.count(e->str_val)) return true;
        return expr_uses_dynamic_dim(e->lhs) || expr_uses_dynamic_dim(e->rhs) || expr_uses_dynamic_dim(e->cond);
    }

    // ------------------------------------------------------------------------
    // 2. Check `fn forward(a: Arch, ...) -> dtype[dims...]`
    // ------------------------------------------------------------------------
    void check_forward_fn() {
        push_scope();

        bool has_arch_param = false;
        bool has_tensor_input = false;
        arch_param_name_.clear();

        for (const auto& p : mod_.forward_fn.params) {
            if (p.is_arch) {
                has_arch_param   = true;
                arch_param_name_ = p.name;
                OomType at = OomType::scalar(OomType::Kind::Arch);
                size_t sidx = add_symbol({p.name, "forward", SymbolInfo::Kind::Param, at,
                                          "Architecture instance", p.name_span});
                define_var(p.name, {at, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                if (arch_fn_sym_idx_.has_value() && p.arch_type_span.end_col > p.arch_type_span.col) {
                    add_ref(p.arch_type_span, *arch_fn_sym_idx_);
                }
            } else if (p.tensor_type.has_value()) {
                has_tensor_input = true;
                OomType tt = OomType::tensor(p.tensor_type->dtype,
                                             eval_tensor_dims(*p.tensor_type, /*allow_free_dim_symbols=*/true));
                res_.forward_tensor_params.push_back({p.name, tt});
                size_t sidx = add_symbol({p.name, "forward", SymbolInfo::Kind::Param, tt,
                                          "Model input tensor", p.name_span});
                define_var(p.name, {tt, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
            } else {
                error(p.span,
                      "Parameter '" + p.name + "' in 'fn forward' must have an explicit tensor type",
                      "E016",
                      "missing tensor type annotation",
                      "annotate with dtype and dims, e.g. `" + p.name + ": f32[B, a.in_dim]`");
            }
        }

        if (!has_arch_param) {
            error(mod_.forward_fn.name_span,
                  "'fn forward' must accept an 'Arch' parameter (e.g. 'a: Arch')",
                  "E016",
                  "missing 'Arch' parameter",
                  "add `a: Arch` as the first parameter: `fn forward(a: Arch, ...)`");
        }
        if (!has_tensor_input) {
            error(mod_.forward_fn.name_span,
                  "'fn forward' must accept at least one typed input tensor parameter",
                  "E016",
                  "missing input tensor parameter",
                  "add an input tensor parameter such as `x: f32[B, a.in_dim]` or `tokens: i32[B, L]`");
        }

        if (mod_.forward_fn.has_return_type) {
            if (!mod_.forward_fn.tuple_return_types.empty()) {
                OomType tup;
                tup.kind = OomType::Kind::Tuple;
                for (const auto& rt : mod_.forward_fn.tuple_return_types) {
                    tup.tuple_elems.push_back(OomType::tensor(
                        rt.dtype, eval_tensor_dims(rt, /*allow_free_dim_symbols=*/true)));
                }
                expected_return_type_ = std::move(tup);
            } else {
                expected_return_type_ = OomType::tensor(
                    mod_.forward_fn.return_type.dtype,
                    eval_tensor_dims(mod_.forward_fn.return_type, /*allow_free_dim_symbols=*/true));
            }
            res_.forward_return_type = expected_return_type_;
            forward_fn_sym_idx_ = add_symbol({"forward", "", SymbolInfo::Kind::Function, expected_return_type_,
                                              "Model forward computation", mod_.forward_fn.name_span});
        } else {
            expected_return_type_ = OomType::scalar(OomType::Kind::Error);
            forward_fn_sym_idx_ = add_symbol({"forward", "", SymbolInfo::Kind::Function, expected_return_type_,
                                              "Model forward computation", mod_.forward_fn.name_span});
            error(mod_.forward_fn.name_span,
                  "'fn forward' is missing an explicit output tensor type (`-> dtype[dims...]`)",
                  "E016",
                  "missing return type",
                  "specify the output tensor type after `->`, e.g. `-> f32[B, a.out_dim]`");
        }

        saw_return_ = false;
        for (const auto& st : mod_.forward_fn.body) {
            check_fwd_stmt(st, "forward");
        }

        if (!saw_return_) {
            error(mod_.forward_fn.name_span,
                  "'fn forward' must end with a 'return' statement producing " + expected_return_type_.to_string(),
                  "E029",
                  "missing 'return' statement",
                  "add `return <output_tensor>;` at the end of 'fn forward'");
        }

        pop_scope();
    }

    // ------------------------------------------------------------------------
    // 2b. Check optional `fn train(a: Arch, cfg: Config) -> TrainSpec`
    // ------------------------------------------------------------------------
    void check_train_fn() {
        in_train_ = true;
        push_scope();

        add_symbol({"train", "", SymbolInfo::Kind::Function, OomType::scalar(OomType::Kind::TrainSpec),
                    "Training pipeline specification", mod_.train_fn.name_span});

        bool seen_arch = false;
        bool seen_cfg  = false;
        std::string prev_arch_name = arch_param_name_;

        for (const auto& p : mod_.train_fn.params) {
            if (p.is_arch) {
                if (seen_arch) {
                    error(p.span,
                          "Duplicate 'Arch' parameter '" + p.name + "' in 'fn train'",
                          "E050",
                          "duplicate 'Arch' parameter",
                          "pass at most one `a: Arch` parameter to 'fn train'");
                }
                seen_arch = true;
                arch_param_name_ = p.name;
                OomType at = OomType::scalar(OomType::Kind::Arch);
                size_t sidx = add_symbol({p.name, "train", SymbolInfo::Kind::Param, at,
                                          "Architecture instance", p.name_span});
                define_var(p.name, {at, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                if (arch_fn_sym_idx_.has_value() && p.type_span.end_col > p.type_span.col) {
                    add_ref(p.type_span, *arch_fn_sym_idx_);
                }
            } else if (p.is_config) {
                if (seen_cfg) {
                    error(p.span,
                          "Duplicate 'Config' parameter '" + p.name + "' in 'fn train'",
                          "E050",
                          "duplicate 'Config' parameter",
                          "pass at most one `cfg: Config` parameter to 'fn train'");
                }
                seen_cfg = true;
                OomType ct = OomType::scalar(OomType::Kind::Config);
                size_t sidx = add_symbol({p.name, "train", SymbolInfo::Kind::Param, ct,
                                          "Runtime ModelConfig", p.name_span});
                define_var(p.name, {ct, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
            }
        }

        OomType prev_expected = expected_return_type_;
        expected_return_type_ = OomType::scalar(OomType::Kind::TrainSpec);
        saw_return_ = false;

        for (const auto& st : mod_.train_fn.body) {
            check_fwd_stmt(st, "train");
        }

        if (!saw_return_) {
            error(mod_.train_fn.name_span,
                  "'fn train' must end with a 'return' statement producing TrainSpec",
                  "E029",
                  "missing 'return' statement",
                  "return a `train_spec(data=..., optimizer=..., ...)` value from 'fn train'");
        }

        expected_return_type_ = prev_expected;
        arch_param_name_      = prev_arch_name;
        pop_scope();
        in_train_ = false;
    }

    // ------------------------------------------------------------------------
    // 2c. Check User-Defined Helper Sub-Functions (`fn custom_moe(...) -> ...`)
    // ------------------------------------------------------------------------
    void check_helper_fns() {
        for (const auto& hfn : mod_.helper_fns) {
            if (is_builtin_op_name(hfn.name)) {
                error(hfn.name_span,
                      "Helper function name '" + hfn.name + "' collides with built-in operator",
                      "E022",
                      "reserved built-in name",
                      "choose a different function name, e.g. `fn custom_" + hfn.name + "(...)`");
                continue;
            }
            if (imported_ops_.count(hfn.name) || helper_fns_.count(hfn.name)) {
                error(hfn.name_span,
                      "Duplicate helper function name '" + hfn.name + "'",
                      "E012",
                      "duplicate function definition",
                      "give each top-level helper function a unique name");
                continue;
            }

            push_scope();
            const std::string prev_arch_name = arch_param_name_;
            const OomType     prev_expected  = expected_return_type_;
            const bool        prev_return    = saw_return_;
            const auto        prev_free_dims = free_dim_symbols_;
            arch_param_name_ = "a";
            free_dim_symbols_.clear();

            HelperFnInfo info;
            info.fn = &hfn;

            for (size_t pi = 0; pi < hfn.params.size(); ++pi) {
                const auto& p = hfn.params[pi];
                OomType pty = OomType::scalar(OomType::Kind::Error);
                std::string detail;
                switch (p.kind) {
                    case HelperParam::Kind::Arch:
                        arch_param_name_ = p.name;
                        pty = OomType::scalar(OomType::Kind::Arch);
                        detail = "Architecture instance";
                        if (arch_fn_sym_idx_.has_value() && p.type_span.end_col > p.type_span.col) {
                            add_ref(p.type_span, *arch_fn_sym_idx_);
                        }
                        break;
                    case HelperParam::Kind::Layer: {
                        pty.kind = OomType::Kind::LayerRef;
                        if (!p.layer_group.empty()) {
                            pty.ref_name = p.layer_group;
                            if (mod_.arch_fn.present && res_.layer_members.find(p.layer_group) == res_.layer_members.end()) {
                                std::vector<std::string> lgroups;
                                for (const auto& kv : res_.layer_members) lgroups.push_back(kv.first);
                                std::string sug = suggest_closest(p.layer_group, lgroups);
                                error(p.layer_group_span,
                                      "Unknown layer group '" + p.layer_group + "' in 'Layer<" + p.layer_group + ">'",
                                      "E026",
                                      "unknown layer group",
                                      sug.empty()
                                          ? "declare `layer " + p.layer_group + "[n_layer](...)` in 'fn arch' or use shorthand `Layer`"
                                          : ("did you mean `Layer<" + sug + ">`?"));
                            } else if (auto sit = arch_member_sym_idx_.find(p.layer_group); sit != arch_member_sym_idx_.end()) {
                                add_ref(p.layer_group_span, sit->second);
                            }
                        } else if (res_.layer_members.size() == 1) {
                            pty.ref_name = res_.layer_members.begin()->first;
                        }
                        detail = "Layer instance";
                        break;
                    }
                    case HelperParam::Kind::Prefix:
                        pty = OomType::scalar(OomType::Kind::Prefix);
                        detail = "Weight prefix";
                        break;
                    case HelperParam::Kind::Scalar:
                        if (auto sc = parse_scalar_type_ann(p.type_name)) pty = *sc;
                        detail = "Scalar parameter";
                        break;
                    case HelperParam::Kind::Tensor:
                        if (p.tensor_type.has_value()) {
                            pty = OomType::tensor(p.tensor_type->dtype,
                                                  eval_tensor_dims(*p.tensor_type, /*allow_free_dim_symbols=*/true));
                            if (info.primary_tensor_param_idx < 0) {
                                info.primary_tensor_param_idx = static_cast<int>(pi);
                                info.primary_input_type       = pty;
                            }
                        }
                        detail = "Input tensor";
                        break;
                }
                info.param_types.push_back(pty);
                size_t sidx = add_symbol({p.name, hfn.name, SymbolInfo::Kind::Param, pty, detail, p.name_span});
                define_var(p.name, {pty, false, sidx, p.name, std::nullopt, std::nullopt, std::nullopt});
            }

            if (info.primary_tensor_param_idx < 0) {
                error(hfn.name_span,
                      "Helper function 'fn " + hfn.name + "' must accept at least one tensor parameter",
                      "E016",
                      "missing tensor parameter",
                      "add a tensor input parameter, e.g. `x: f32[.., a.n_embd]`");
            }

            if (hfn.has_return_type) {
                if (!hfn.tuple_return_types.empty()) {
                    OomType tup;
                    tup.kind = OomType::Kind::Tuple;
                    for (const auto& rt : hfn.tuple_return_types) {
                        tup.tuple_elems.push_back(OomType::tensor(
                            rt.dtype, eval_tensor_dims(rt, /*allow_free_dim_symbols=*/true)));
                    }
                    info.return_type = std::move(tup);
                } else {
                    info.return_type = OomType::tensor(
                        hfn.return_type.dtype,
                        eval_tensor_dims(hfn.return_type, /*allow_free_dim_symbols=*/true));
                }
            } else {
                info.return_type = OomType::scalar(OomType::Kind::Error);
            }

            // Build signature & completion snippet
            std::string call_arg_sig;
            std::string snip = hfn.name + "(";
            std::vector<std::string> param_names;
            int snip_idx = 1;
            for (size_t pi = 0; pi < hfn.params.size(); ++pi) {
                if (static_cast<int>(pi) == info.primary_tensor_param_idx) continue;
                const auto& p = hfn.params[pi];
                if (!call_arg_sig.empty()) call_arg_sig += ", ";
                call_arg_sig += p.name + ": " + info.param_types[pi].to_string();
                param_names.push_back(p.name);
                if (snip_idx > 1) snip += ", ";
                snip += "${" + std::to_string(snip_idx++) + ":" + p.name + "}";
            }
            snip += ")";

            info.doc.name      = hfn.name;
            info.doc.signature = info.primary_input_type.to_string() + " >> " + hfn.name + "(" +
                                 call_arg_sig + ") -> " + info.return_type.to_string();
            info.doc.summary   = "User-defined helper sub-function (inlined zero-cost into IR).";
            info.doc.snippet   = std::move(snip);
            info.doc.params    = std::move(param_names);

            info.symbol_idx = add_symbol({hfn.name, "", SymbolInfo::Kind::Function, info.return_type,
                                          info.doc.signature, hfn.name_span});

            expected_return_type_ = info.return_type;
            saw_return_           = false;
            for (const auto& st : hfn.body) {
                check_fwd_stmt(st, hfn.name);
            }
            if (!saw_return_) {
                error(hfn.name_span,
                      "Helper function 'fn " + hfn.name + "' must end with a 'return' statement producing " +
                          info.return_type.to_string(),
                      "E029",
                      "missing 'return' statement",
                      "add `return <output_tensor>;` at the end of 'fn " + hfn.name + "'");
            }

            res_.helper_fn_docs.push_back(info.doc);
            helper_fns_[hfn.name] = std::move(info);

            arch_param_name_      = prev_arch_name;
            expected_return_type_ = prev_expected;
            saw_return_           = prev_return;
            free_dim_symbols_     = prev_free_dims;
            pop_scope();
        }
    }

    // ------------------------------------------------------------------------
    // 2d. Check `@optimize(<target_fn>)` Schedule Functions (Phase 3A & 3B)
    // ------------------------------------------------------------------------
    void check_optimize_fns() {
        for (const auto& opt : mod_.optimize_fns) {
            // 1. Validate target function exists (`E058`)
            bool target_valid = false;
            std::optional<size_t> target_sym;
            const bool is_forward_target = (opt.target_fn == "forward");

            if (is_forward_target) {
                if (mod_.forward_fn.present) {
                    target_valid = true;
                    target_sym   = forward_fn_sym_idx_;
                }
            } else if (auto hit = helper_fns_.find(opt.target_fn); hit != helper_fns_.end()) {
                target_valid = true;
                target_sym   = hit->second.symbol_idx;
            } else if (auto iit = imported_ops_.find(opt.target_fn); iit != imported_ops_.end()) {
                target_valid = true;
                target_sym   = iit->second.symbol_idx;
            }

            if (!target_valid) {
                std::vector<std::string> targets;
                if (mod_.forward_fn.present) targets.push_back("forward");
                for (const auto& kv : helper_fns_) targets.push_back(kv.first);
                for (const auto& kv : imported_ops_) targets.push_back(kv.first);
                std::string sug = suggest_closest(opt.target_fn, targets);
                error(opt.target_fn_span,
                      "@optimize(" + opt.target_fn + "): unknown target function '" + opt.target_fn + "'",
                      "E058",
                      "target function not found in module",
                      sug.empty()
                          ? "target must be 'forward' (for ComputeSchedule/ServingSchedule) or a declared helper sub-function (for MoeSchedule)"
                          : ("did you mean `@optimize(" + sug + ")`?"));
            } else if (target_sym.has_value()) {
                add_ref(opt.target_fn_span, *target_sym);
            }

            add_hover(opt.attr_span,
                      "```oom\n@optimize(" + opt.target_fn + ")\n```\n" +
                          (is_forward_target
                               ? (opt.schedule_kind == ScheduleKind::Compute
                                      ? std::string("Attach a `ComputeSchedule` (single-machine KV precision, prefill slicing, projection/epilogue fusion, and flash attention controls) to `fn forward`.")
                                      : std::string("Attach a `ServingSchedule` (continuous ragged batching & paged KV / slot-state virtualization) to `fn forward`."))
                               : "Attach a `MoeSchedule` (grouped GEMM tiling & router/TopK fusion) to `" + opt.target_fn + "`."));

            // 2. Validate parameters & schedule kind match target (`E059`)
            in_optimize_ = true;
            push_scope();
            const std::string prev_arch_name = arch_param_name_;
            arch_param_name_ = "a";

            const OomType fn_sched_ty = OomType::scalar(
                (opt.schedule_kind == ScheduleKind::Compute)
                    ? OomType::Kind::ComputeSchedule
                    : ((opt.schedule_kind == ScheduleKind::Serving) ? OomType::Kind::ServingSchedule
                                                                    : OomType::Kind::MoeSchedule));
            add_symbol({opt.name, "", SymbolInfo::Kind::Function, fn_sched_ty,
                        "@optimize(" + opt.target_fn + ") schedule", opt.name_span});

            int moe_param_count     = 0;
            int serving_param_count = 0;
            int compute_param_count = 0;
            int arch_param_count    = 0;

            for (const auto& p : opt.params) {
                if (p.kind == OptimizeParam::Kind::MoeSchedule) {
                    ++moe_param_count;
                    OomType st = OomType::scalar(OomType::Kind::MoeSchedule);
                    size_t sidx = add_symbol({p.name, opt.name, SymbolInfo::Kind::Param, st,
                                              "MoE optimization schedule", p.name_span});
                    define_var(p.name, {st, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    if (is_forward_target) {
                        error(p.type_span,
                              "@optimize(forward) expects a 'ComputeSchedule' or 'ServingSchedule' parameter, got 'MoeSchedule'",
                              "E059",
                              "incompatible schedule type for @optimize(forward)",
                              "change parameter type to `ComputeSchedule` or `ServingSchedule`, e.g. `fn " + opt.name + "(s: ComputeSchedule, a: Arch)`");
                    }
                } else if (p.kind == OptimizeParam::Kind::ServingSchedule) {
                    ++serving_param_count;
                    OomType st = OomType::scalar(OomType::Kind::ServingSchedule);
                    size_t sidx = add_symbol({p.name, opt.name, SymbolInfo::Kind::Param, st,
                                              "Serving & PagedAttention optimization schedule", p.name_span});
                    define_var(p.name, {st, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    if (!is_forward_target && target_valid) {
                        error(p.type_span,
                              "@optimize(" + opt.target_fn + ") expects a 'MoeSchedule' parameter; 'ServingSchedule' is only valid for '@optimize(forward)'",
                              "E059",
                              "incompatible schedule type",
                              "change parameter type to `MoeSchedule`, or target `@optimize(forward)` for `ServingSchedule`");
                    }
                } else if (p.kind == OptimizeParam::Kind::ComputeSchedule) {
                    ++compute_param_count;
                    OomType st = OomType::scalar(OomType::Kind::ComputeSchedule);
                    size_t sidx = add_symbol({p.name, opt.name, SymbolInfo::Kind::Param, st,
                                              "Single-machine local compute optimization schedule", p.name_span});
                    define_var(p.name, {st, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    if (!is_forward_target && target_valid) {
                        error(p.type_span,
                              "@optimize(" + opt.target_fn + ") expects a 'MoeSchedule' parameter; 'ComputeSchedule' is only valid for '@optimize(forward)'",
                              "E059",
                              "incompatible schedule type",
                              "change parameter type to `MoeSchedule`, or target `@optimize(forward)` for `ComputeSchedule`");
                    }
                } else if (p.kind == OptimizeParam::Kind::Arch) {
                    ++arch_param_count;
                    arch_param_name_ = p.name;
                    OomType at = OomType::scalar(OomType::Kind::Arch);
                    size_t sidx = add_symbol({p.name, opt.name, SymbolInfo::Kind::Param, at,
                                              "Architecture instance", p.name_span});
                    define_var(p.name, {at, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    if (arch_fn_sym_idx_.has_value() && p.type_span.end_col > p.type_span.col) {
                        add_ref(p.type_span, *arch_fn_sym_idx_);
                    }
                } else {
                    error(p.type_span,
                          "Invalid parameter type '" + p.type_name + "' in '@optimize' function (expected 'MoeSchedule', 'ComputeSchedule', 'ServingSchedule', or 'Arch')",
                          "E059",
                          "unsupported schedule parameter type",
                          is_forward_target
                              ? "use `(s: ComputeSchedule, a: Arch)` or `(s: ServingSchedule, a: Arch)`"
                              : "use `(s: MoeSchedule)`");
                }
            }

            if (moe_param_count + serving_param_count + compute_param_count != 1) {
                error(opt.name_span,
                      "'@optimize' function '" + opt.name + "' must declare exactly one schedule parameter ('MoeSchedule', 'ComputeSchedule', or 'ServingSchedule')",
                      "E059",
                      "missing or duplicate schedule parameter",
                      is_forward_target
                          ? "declare `fn " + opt.name + "(s: ComputeSchedule, a: Arch) { ... }`"
                          : "declare `fn " + opt.name + "(s: MoeSchedule) { ... }`");
            }
            if (arch_param_count > 1) {
                error(opt.name_span,
                      "Duplicate 'Arch' parameter in '@optimize' function '" + opt.name + "'",
                      "E059",
                      "duplicate Arch parameter",
                      "pass at most one `a: Arch` parameter");
            }

            for (const auto& st : opt.body) {
                check_fwd_stmt(st, opt.name);
            }

            arch_param_name_ = prev_arch_name;
            pop_scope();
            in_optimize_ = false;
        }
    }

    void check_fwd_stmt(const StmtPtr& st, const std::string& container) {
        if (!st) return;
        switch (st->kind) {
            case Stmt::Kind::Let: {
                if (st->expr && st->expr->kind == Expr::Kind::Call && st->expr->str_val == "uninit") {
                    if (!st->type_ann.has_value()) {
                        error(st->expr->span,
                              "`uninit()` requires an explicit tensor type annotation, e.g. `let mut x: f32[B, _, _] = uninit();`",
                              "E035",
                              "cannot infer tensor shape for uninit()",
                              "add an explicit type annotation: `let mut " + st->name + ": f32[B, _, D] = uninit();`");
                        OomType err_t = OomType::scalar(OomType::Kind::Error);
                        size_t sidx = add_symbol({st->name, container, SymbolInfo::Kind::Variable, err_t, "", st->name_span});
                        define_var(st->name, {err_t, st->is_mut, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                        return;
                    }
                    OomType ann_ty = OomType::tensor(st->type_ann->dtype,
                                                     eval_tensor_dims(*st->type_ann, /*allow_free_dim_symbols=*/true));
                    size_t sidx = add_symbol({st->name, container, SymbolInfo::Kind::Variable, ann_ty,
                                              st->is_mut ? "mutable tensor" : "tensor", st->name_span});
                    define_var(st->name, {ann_ty, st->is_mut, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    return;
                }

                OomType val_ty = check_expr(st->expr);
                if (st->type_ann.has_value()) {
                    OomType ann_ty = OomType::tensor(st->type_ann->dtype,
                                                     eval_tensor_dims(*st->type_ann, /*allow_free_dim_symbols=*/true));
                    tensors_compatible(ann_ty, val_ty, st->span, "Type annotation for '" + st->name + "'");
                    val_ty = ann_ty;
                } else if (!st->scalar_type_ann.empty()) {
                    auto ann_opt = parse_scalar_type_ann(st->scalar_type_ann);
                    if (ann_opt.has_value()) {
                        const OomType& ann_ty = *ann_opt;
                        bool compat = (val_ty.kind == OomType::Kind::Error || val_ty.kind == OomType::Kind::Unknown ||
                                       val_ty.kind == ann_ty.kind ||
                                       (ann_ty.kind == OomType::Kind::Float && val_ty.kind == OomType::Kind::Int));
                        if (!compat) {
                            error(st->span,
                                  "Type annotation for '" + st->name + "': expected " + ann_ty.to_string() +
                                      ", got " + val_ty.to_string(),
                                  "E033",
                                  "expected " + ann_ty.to_string() + ", found " + val_ty.to_string(),
                                  "change the type annotation to '" + val_ty.to_string() + "' or fix the initializer");
                        }
                        val_ty = ann_ty;
                    }
                }
                std::optional<int64_t> cval;
                std::string sym_str;
                if (val_ty.kind == OomType::Kind::Int) {
                    sym_str = expr_to_sym(st->expr, &cval);
                    if (expr_uses_dynamic_dim(st->expr)) {
                        arch_dynamic_dims_.insert(st->name);
                    }
                }
                auto cflt = st->is_mut ? std::nullopt : try_const_double(st->expr);
                auto cstr = st->is_mut ? std::nullopt : try_const_str(st->expr);
                if (st->is_mut) cval = std::nullopt;
                size_t sidx = add_symbol({st->name, container, SymbolInfo::Kind::Variable, val_ty,
                                          st->is_mut ? "mutable" : "", st->name_span});
                define_var(st->name, {val_ty, st->is_mut, sidx, sym_str, cval, cflt, cstr});
                if (!st->type_ann.has_value() && st->scalar_type_ann.empty()) {
                    add_inlay(st->name_span, val_ty);
                }
                break;
            }
            case Stmt::Kind::TupleLet: {
                OomType val_ty = check_expr(st->expr);
                if (val_ty.kind == OomType::Kind::Error) {
                    for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                        OomType et = OomType::scalar(OomType::Kind::Error);
                        size_t sidx = add_symbol({st->tuple_names[i], container, SymbolInfo::Kind::Variable, et, "", st->tuple_spans[i]});
                        define_var(st->tuple_names[i], {et, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    }
                    return;
                }
                if (val_ty.kind != OomType::Kind::Tuple) {
                    error(st->span,
                          "Cannot destructure non-tuple value of type " + val_ty.to_string() +
                              " into " + std::to_string(st->tuple_names.size()) + " variables",
                          "E035",
                          "value is " + val_ty.to_string() + ", not a tuple",
                          "use a single binding `let x = ...;` or pipe through `split(N)` / `slice_qkv()` / `hc_pre_mix()`");
                    return;
                }
                if (val_ty.tuple_elems.size() != st->tuple_names.size()) {
                    error(st->span,
                          "Tuple destructuring arity mismatch: expected " +
                              std::to_string(val_ty.tuple_elems.size()) + " bindings, got " +
                              std::to_string(st->tuple_names.size()),
                          "E035",
                          "expected " + std::to_string(val_ty.tuple_elems.size()) + " names, found " +
                              std::to_string(st->tuple_names.size()),
                          "bind all " + std::to_string(val_ty.tuple_elems.size()) + " tuple outputs on the left-hand side");
                    return;
                }
                for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                    const OomType& et = val_ty.tuple_elems[i];
                    size_t sidx = add_symbol({st->tuple_names[i], container, SymbolInfo::Kind::Variable, et, "", st->tuple_spans[i]});
                    define_var(st->tuple_names[i], {et, false, sidx, "", std::nullopt, std::nullopt, std::nullopt});
                    add_inlay(st->tuple_spans[i], et);
                }
                break;
            }
            case Stmt::Kind::Assign: {
                VarBinding* vb = lookup_var(st->name);
                if (!vb) {
                    std::string sug = suggest_closest(st->name, collect_visible_ident_names());
                    error(st->name_span,
                          "Assignment to undeclared variable '" + st->name + "'",
                          "E026",
                          "undeclared variable",
                          sug.empty()
                              ? ("declare it first with `let mut " + st->name + " = ...;`")
                              : ("did you mean '" + sug + "'? Or declare with `let mut " + st->name + " = ...;`"));
                    (void)check_expr(st->expr);
                    return;
                }
                add_ref(st->name_span, vb->symbol_idx);
                if (!vb->is_mut) {
                    error(st->name_span,
                          "Cannot assign to immutable variable '" + st->name +
                              "'; declare with 'let mut " + st->name + "'",
                          "E027",
                          "variable '" + st->name + "' is immutable",
                          "change its declaration to `let mut " + st->name + " = ...;`");
                }
                OomType rhs_ty = check_expr(st->expr);
                if (vb->type.kind == OomType::Kind::Tensor && rhs_ty.kind == OomType::Kind::Tensor) {
                    tensors_compatible(vb->type, rhs_ty, st->span, "Assignment to '" + st->name + "'");
                } else if (vb->type.kind != OomType::Kind::Error && rhs_ty.kind != OomType::Kind::Error &&
                           vb->type.kind != rhs_ty.kind &&
                           !(vb->type.kind == OomType::Kind::Float && rhs_ty.kind == OomType::Kind::Int)) {
                    error(st->span,
                          "Type mismatch assigning " + rhs_ty.to_string() +
                              " to '" + st->name + "' of type " + vb->type.to_string(),
                          "E033",
                          "expected " + vb->type.to_string() + ", found " + rhs_ty.to_string(),
                          "assign a value of type " + vb->type.to_string());
                }
                break;
            }
            case Stmt::Kind::For: {
                OomType s_ty = check_expr(st->range_start);
                OomType e_ty = check_expr(st->range_end);
                if (s_ty.kind != OomType::Kind::Int && s_ty.kind != OomType::Kind::Error) {
                    error(st->range_start->span,
                          "For-loop range start must be int, got " + s_ty.to_string(),
                          "E033",
                          "expected int",
                          "use an integer start index, e.g. `for l in 0..a.n_layer`");
                }
                if (e_ty.kind != OomType::Kind::Int && e_ty.kind != OomType::Kind::Error) {
                    error(st->range_end->span,
                          "For-loop range end must be int, got " + e_ty.to_string(),
                          "E033",
                          "expected int",
                          "use an integer end bound such as `a.n_layer`");
                }
                push_scope();
                OomType lt = OomType::scalar(OomType::Kind::Int);
                size_t sidx = add_symbol({st->name, container, SymbolInfo::Kind::LoopVar, lt, "layer loop index", st->name_span});
                define_var(st->name, {lt, false, sidx, st->name, std::nullopt, std::nullopt, std::nullopt});
                arch_dynamic_dims_.insert(st->name);
                active_loop_vars_.push_back(st->name);
                for (const auto& sub : st->body) {
                    check_fwd_stmt(sub, container);
                }
                active_loop_vars_.pop_back();
                pop_scope();
                break;
            }
            case Stmt::Kind::If: {
                OomType c_ty = check_expr(st->expr);
                if (c_ty.kind != OomType::Kind::Bool && c_ty.kind != OomType::Kind::Error) {
                    error(st->expr->span,
                          "'if' condition must be bool, got " + c_ty.to_string(),
                          "E033",
                          "expected bool condition",
                          "use a comparison (`==`, `!=`, `<`, `>`), `exists(...)`, or `cfg.bool(...)`");
                }
                push_scope();
                for (const auto& sub : st->body) check_fwd_stmt(sub, container);
                pop_scope();
                if (!st->else_body.empty()) {
                    push_scope();
                    for (const auto& sub : st->else_body) check_fwd_stmt(sub, container);
                    pop_scope();
                }
                break;
            }
            case Stmt::Kind::Return: {
                saw_return_ = true;
                OomType ret_ty = check_expr(st->expr);
                if (in_train_) {
                    if (ret_ty.kind != OomType::Kind::TrainSpec && ret_ty.kind != OomType::Kind::Error) {
                        error(st->span,
                              "Return value of 'fn train' must be TrainSpec, got " + ret_ty.to_string(),
                              "E050",
                              "expected TrainSpec, found " + ret_ty.to_string(),
                              "return the result of `train_spec(data=..., optimizer=..., ...)`");
                    }
                } else if (expected_return_type_.kind == OomType::Kind::Tensor) {
                    tensors_compatible(expected_return_type_, ret_ty, st->span, "Return value of 'fn forward'");
                } else if (expected_return_type_.kind == OomType::Kind::Tuple) {
                    if (ret_ty.kind != OomType::Kind::Tuple && ret_ty.kind != OomType::Kind::Error) {
                        error(st->span,
                              "Expected tuple return value " + expected_return_type_.to_string() +
                                  ", got " + ret_ty.to_string(),
                              "E032", "return type mismatch",
                              "return a tuple of tensors matching the declared return signature");
                    } else if (ret_ty.kind == OomType::Kind::Tuple) {
                        if (ret_ty.tuple_elems.size() != expected_return_type_.tuple_elems.size()) {
                            error(st->span,
                                  "Tuple return arity mismatch: expected " +
                                      std::to_string(expected_return_type_.tuple_elems.size()) +
                                      " tensors, got " + std::to_string(ret_ty.tuple_elems.size()),
                                  "E032", "tuple arity mismatch",
                                  "match the number of returned tensors to the function's return tuple");
                        } else {
                            for (size_t ti = 0; ti < expected_return_type_.tuple_elems.size(); ++ti) {
                                tensors_compatible(expected_return_type_.tuple_elems[ti], ret_ty.tuple_elems[ti],
                                                   st->span, "Return tuple element " + std::to_string(ti));
                            }
                        }
                    }
                }
                break;
            }
            case Stmt::Kind::ExprStmt: {
                (void)check_expr(st->expr);
                break;
            }
            default:
                error(st->span,
                      "Declaration not allowed inside 'fn " + container + "' (move to 'fn arch')",
                      "E028",
                      "arch-only declaration",
                      "move weight, cache, prefix, and layer declarations into `fn arch(cfg: Config) -> Arch`");
                break;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Expression Type Checker
    // ------------------------------------------------------------------------
    OomType check_expr(const ExprPtr& e) {
        if (!e) return OomType::scalar(OomType::Kind::Error);

        switch (e->kind) {
            case Expr::Kind::IntLit:    return OomType::scalar(OomType::Kind::Int);
            case Expr::Kind::FloatLit:  return OomType::scalar(OomType::Kind::Float);
            case Expr::Kind::BoolLit:   return OomType::scalar(OomType::Kind::Bool);
            case Expr::Kind::StringLit: return OomType::scalar(OomType::Kind::String);
            case Expr::Kind::ListLit: {
                bool saw_str = false, saw_int = false, saw_flt = false, saw_other = false;
                for (const auto& el : e->elements) {
                    OomType et = check_expr(el);
                    if (et.kind == OomType::Kind::String) saw_str = true;
                    else if (et.kind == OomType::Kind::Int) saw_int = true;
                    else if (et.kind == OomType::Kind::Float) saw_flt = true;
                    else if (et.kind != OomType::Kind::Error) saw_other = true;
                }
                if (saw_other || (saw_str && (saw_int || saw_flt))) {
                    error(e->span,
                          "List literal elements must be uniformly strings or numbers (int/float)",
                          "E033",
                          "heterogeneous or unsupported list element type",
                          "use either a string array like `[\"loss\", \"accuracy\"]` or a numeric array like `[0.13, 0.31]`");
                    return OomType::scalar(OomType::Kind::Error);
                }
                if (saw_str) return OomType::scalar(OomType::Kind::StrList);
                if (saw_flt) return OomType::scalar(OomType::Kind::FloatList);
                return OomType::scalar(OomType::Kind::IntList);
            }
            case Expr::Kind::TupleLit: {
                OomType tup;
                tup.kind = OomType::Kind::Tuple;
                for (const auto& el : e->elements) {
                    tup.tuple_elems.push_back(check_expr(el));
                }
                return tup;
            }
            case Expr::Kind::DictLit: {
                for (const auto& [k, v] : e->dict_entries) (void)check_expr(v);
                return OomType::scalar(OomType::Kind::Dict);
            }
            case Expr::Kind::Ident: {
                if (auto* vb = lookup_var(e->str_val)) {
                    add_ref(e->span, vb->symbol_idx);
                    return vb->type;
                }
                if (allow_free_dims_) {
                    if (auto ait = res_.arch_members.find(e->str_val);
                        ait != res_.arch_members.end() && ait->second.type.kind == OomType::Kind::Int) {
                        if (auto sit = arch_member_sym_idx_.find(e->str_val); sit != arch_member_sym_idx_.end()) {
                            add_ref(e->span, sit->second);
                        }
                        return ait->second.type;
                    }
                }
                if (allow_free_dims_ || free_dim_symbols_.count(e->str_val)) {
                    free_dim_symbols_.insert(e->str_val);
                    return OomType::scalar(OomType::Kind::Int);
                }
                // Check if user forgot `a.` prefix for an arch member!
                if (!in_arch_ && res_.arch_members.count(e->str_val)) {
                    error(e->span,
                          "Undeclared identifier '" + e->str_val + "'",
                          "E026",
                          "not found in local scope",
                          "'" + e->str_val + "' is declared in 'fn arch'; access it as `" + arch_param_name_ + "." + e->str_val + "`");
                    return OomType::scalar(OomType::Kind::Error);
                }
                std::string sug = suggest_closest(e->str_val, collect_visible_ident_names());
                error(e->span,
                      "Undeclared identifier '" + e->str_val + "'",
                      "E026",
                      "not defined in this scope",
                      sug.empty()
                          ? "check spelling or declare this variable with `let " + e->str_val + " = ...;`"
                          : ("did you mean '" + sug + "'?"));
                return OomType::scalar(OomType::Kind::Error);
            }
            case Expr::Kind::Member: {
                OomType base = check_expr(e->lhs);
                if (base.kind == OomType::Kind::Error) return base;
                if (e->str_val.empty()) {
                    // Parser already reported E010 at trailing '.'
                    return OomType::scalar(OomType::Kind::Error);
                }
                if (base.kind == OomType::Kind::Arch) {
                    auto it = res_.arch_members.find(e->str_val);
                    if (it == res_.arch_members.end()) {
                        std::vector<std::string> names;
                        for (const auto& kv : res_.arch_members) names.push_back(kv.first);
                        std::string sug = suggest_closest(e->str_val, names);
                        error(e->span,
                              "Architecture has no member '" + e->str_val + "'",
                              "E026",
                              "unknown Arch member",
                              sug.empty()
                                  ? ("declare '" + e->str_val + "' as a `let`, `weight`, `cache`, `prefix`, or `layer` in 'fn arch'")
                                  : ("did you mean `a." + sug + "`?"));
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    auto sit = arch_member_sym_idx_.find(e->str_val);
                    if (sit != arch_member_sym_idx_.end()) add_ref(e->span, sit->second, /*is_member_ref=*/true);
                    return it->second.type;
                }
                if (base.kind == OomType::Kind::LayerRef) {
                    if (base.ref_name.empty()) {
                        // Shorthand `b: Layer`: search across declared layer groups
                        for (const auto& [lname, members] : res_.layer_members) {
                            for (const auto& m : members) {
                                if (m.name == e->str_val) {
                                    auto sit = layer_member_sym_idx_[lname].find(m.name);
                                    if (sit != layer_member_sym_idx_[lname].end()) {
                                        add_ref(e->span, sit->second, /*is_member_ref=*/true);
                                    }
                                    return m.type;
                                }
                            }
                        }
                    }
                    auto lit = res_.layer_members.find(base.ref_name);
                    if (lit != res_.layer_members.end()) {
                        for (const auto& m : lit->second) {
                            if (m.name == e->str_val) {
                                auto sit = layer_member_sym_idx_[base.ref_name].find(m.name);
                                if (sit != layer_member_sym_idx_[base.ref_name].end()) {
                                    add_ref(e->span, sit->second, /*is_member_ref=*/true);
                                }
                                return m.type;
                            }
                        }
                        std::vector<std::string> lnames;
                        for (const auto& m : lit->second) lnames.push_back(m.name);
                        std::string sug = suggest_closest(e->str_val, lnames);
                        error(e->span,
                              "Layer '" + base.ref_name + "' has no member '" + e->str_val + "'",
                              "E026",
                              "unknown layer member",
                              sug.empty()
                                  ? ("declare '" + e->str_val + "' inside `layer " + base.ref_name + "[...](...) { ... }`")
                                  : ("did you mean '." + sug + "'?"));
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    error(e->span,
                          "Layer '" + base.ref_name + "' has no member '" + e->str_val + "'",
                          "E026",
                          "unknown layer member",
                          "check weight/prefix names declared inside `layer " + base.ref_name + "`");
                    return OomType::scalar(OomType::Kind::Error);
                }
                error(e->span,
                      "Cannot access member '." + e->str_val + "' on type " + base.to_string(),
                      "E033",
                      "type " + base.to_string() + " has no fields",
                      "member access `.field` is only supported on `Arch` and `Layer` values (or method calls on `Config` / lists)");
                return OomType::scalar(OomType::Kind::Error);
            }
            case Expr::Kind::Index: {
                OomType base = check_expr(e->lhs);
                OomType idx  = check_expr(e->rhs);
                if (idx.kind != OomType::Kind::Int && idx.kind != OomType::Kind::Error) {
                    error(e->rhs->span,
                          "Index expression must be int, got " + idx.to_string(),
                          "E033",
                          "expected int index",
                          "use an integer index such as loop variable `l` or an integer literal");
                }
                if (base.kind == OomType::Kind::LayerRef)  return base;
                if (base.kind == OomType::Kind::IntList)   return OomType::scalar(OomType::Kind::Int);
                if (base.kind == OomType::Kind::FloatList) return OomType::scalar(OomType::Kind::Float);
                if (base.kind == OomType::Kind::StrList)   return OomType::scalar(OomType::Kind::String);
                if (base.kind == OomType::Kind::Error)     return base;
                error(e->span,
                      "Type " + base.to_string() + " is not indexable",
                      "E033",
                      "cannot index " + base.to_string(),
                      "indexing `[i]` is supported on `layer` groups (e.g. `a.blk[l]`) and list values (`int[]`, `float[]`, `string[]`)");
                return OomType::scalar(OomType::Kind::Error);
            }
            case Expr::Kind::Unary: {
                OomType sub = check_expr(e->lhs);
                if (sub.kind == OomType::Kind::Error) return sub;
                if (e->op == TokenKind::Bang) {
                    if (sub.kind != OomType::Kind::Bool) {
                        error(e->span,
                              "Logical negation '!' requires bool, got " + sub.to_string(),
                              "E033",
                              "expected bool operand",
                              "use a boolean expression or comparison with '!'");
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    return OomType::scalar(OomType::Kind::Bool);
                }
                if (e->op == TokenKind::Minus) {
                    if (sub.kind == OomType::Kind::Tensor) {
                        if (!is_float_dtype(sub.dtype)) {
                            error(e->span,
                                  "Unary '-' on tensor requires floating-point dtype, got " + sub.to_string(),
                                  "E030", "expected float tensor", "negation is supported on f32/f16/bf16 tensors");
                            return OomType::scalar(OomType::Kind::Error);
                        }
                        return sub;
                    }
                    if (!is_numeric_type(sub)) {
                        error(e->span,
                              "Unary '-' requires numeric or tensor operand, got " + sub.to_string(),
                              "E033",
                              "expected int, float, or tensor",
                              "unary '-' cannot be applied to " + sub.to_string());
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    return sub;
                }
                return sub;
            }
            case Expr::Kind::Binary: {
                OomType lt = check_expr(e->lhs);
                OomType rt = check_expr(e->rhs);
                if (lt.kind == OomType::Kind::Error || rt.kind == OomType::Kind::Error) {
                    return OomType::scalar(OomType::Kind::Error);
                }
                if (e->op == TokenKind::AmpAmp || e->op == TokenKind::BarBar) {
                    if (lt.kind != OomType::Kind::Bool || rt.kind != OomType::Kind::Bool) {
                        error(e->span,
                              std::string("Logical operator '") + token_kind_name(e->op) +
                                  "' requires bool operands, got " + lt.to_string() + " and " + rt.to_string(),
                              "E033",
                              "expected bool operands",
                              "convert both sides to boolean comparisons");
                    }
                    return OomType::scalar(OomType::Kind::Bool);
                }
                if (e->op == TokenKind::EqEq || e->op == TokenKind::BangEq ||
                    e->op == TokenKind::Lt || e->op == TokenKind::LtEq ||
                    e->op == TokenKind::Gt || e->op == TokenKind::GtEq) {
                    return OomType::scalar(OomType::Kind::Bool);
                }
                if (e->op == TokenKind::Plus && lt.kind == OomType::Kind::String && rt.kind == OomType::Kind::String) {
                    return OomType::scalar(OomType::Kind::String);
                }
                // Infix tensor arithmetic: +, -, *, / on (Tensor op Tensor), (Tensor op scalar), (Tensor op 1D Weight)
                const bool is_tensor_arith_op =
                    (e->op == TokenKind::Plus || e->op == TokenKind::Minus ||
                     e->op == TokenKind::Star || e->op == TokenKind::Slash);
                if (is_tensor_arith_op &&
                    (lt.kind == OomType::Kind::Tensor || rt.kind == OomType::Kind::Tensor)) {
                    const std::string op_ctx = std::string("Tensor operator '") + token_kind_name(e->op) + "'";
                    if (lt.kind == OomType::Kind::Tensor && rt.kind == OomType::Kind::Tensor) {
                        return broadcast_tensor_types(lt, rt, e->span, op_ctx);
                    }
                    if (lt.kind == OomType::Kind::Tensor && is_numeric_type(rt)) {
                        return lt;
                    }
                    if (is_numeric_type(lt) && rt.kind == OomType::Kind::Tensor) {
                        if (e->op == TokenKind::Slash) {
                            error(e->span,
                                  "Dividing a scalar by a tensor (`scalar / tensor`) is not supported directly",
                                  "E033", "unsupported scalar / tensor",
                                  "use `>> rsqrt()` or divide by a scalar (`tensor / scalar`)");
                            return OomType::scalar(OomType::Kind::Error);
                        }
                        return rt;
                    }
                    if (lt.kind == OomType::Kind::Tensor && rt.kind == OomType::Kind::Weight) {
                        return check_tensor_weight_broadcast(lt, rt, e->span, op_ctx);
                    }
                    if (lt.kind == OomType::Kind::Weight && rt.kind == OomType::Kind::Tensor) {
                        if (e->op == TokenKind::Slash) {
                            error(e->span,
                                  "Dividing a 1D weight by a tensor is not supported directly",
                                  "E033", "unsupported weight / tensor",
                                  "write `tensor / weight` instead");
                            return OomType::scalar(OomType::Kind::Error);
                        }
                        return check_tensor_weight_broadcast(rt, lt, e->span, op_ctx);
                    }
                }
                if (!is_numeric_type(lt) || !is_numeric_type(rt)) {
                    std::string hint = "both operands must be int or float (or Tensor with +, -, *, /)";
                    error(e->span,
                          "Arithmetic operator requires numeric or compatible tensor operands, got " +
                              lt.to_string() + " and " + rt.to_string(),
                          "E033",
                          "incompatible arithmetic operand",
                          hint);
                    return OomType::scalar(OomType::Kind::Error);
                }
                if (lt.kind == OomType::Kind::Float || rt.kind == OomType::Kind::Float) {
                    return OomType::scalar(OomType::Kind::Float);
                }
                return OomType::scalar(OomType::Kind::Int);
            }
            case Expr::Kind::Ternary: {
                OomType ct = check_expr(e->cond);
                if (ct.kind != OomType::Kind::Bool && ct.kind != OomType::Kind::Error) {
                    error(e->cond->span,
                          "Ternary condition must be bool, got " + ct.to_string(),
                          "E033",
                          "expected bool condition",
                          "write `bool_expr ? true_val : false_val`");
                }
                OomType tt = check_expr(e->lhs);
                OomType ft = check_expr(e->rhs);
                if (tt.kind == OomType::Kind::Error) return ft;
                if (ft.kind == OomType::Kind::Error) return tt;
                if (tt.kind == OomType::Kind::Tensor && ft.kind == OomType::Kind::Tensor) {
                    if (!has_leading_ellipsis(tt) && !has_leading_ellipsis(ft) && tt.dims.size() != ft.dims.size()) {
                        error(e->span,
                              "Ternary branch tensor rank mismatch: " + tt.to_string() + " vs " + ft.to_string(),
                              "E031",
                              "incompatible branch tensor ranks",
                              "ensure both branches of `? :` produce tensors with the same rank");
                        return tt;
                    }
                    return OomType::tensor(tt.dtype, unify_tensor_dims(tt, ft));
                }
                if ((tt.kind == OomType::Kind::Int && ft.kind == OomType::Kind::Float) ||
                    (tt.kind == OomType::Kind::Float && ft.kind == OomType::Kind::Int)) {
                    return OomType::scalar(OomType::Kind::Float);
                }
                return tt;
            }
            case Expr::Kind::Call: {
                return check_call(e);
            }
            case Expr::Kind::Pipe: {
                OomType lhs_ty = check_expr(e->lhs);
                if (!e->rhs || e->rhs->kind != Expr::Kind::Call) {
                    error(e->span,
                          "Right-hand side of '>>' must be an operator call",
                          "E034",
                          "expected operator call after '>>'",
                          "pipe into an operator call, e.g. `x >> linear(a.w1) >> relu()`");
                    return OomType::scalar(OomType::Kind::Error);
                }
                return check_pipe_op(lhs_ty, e->rhs);
            }
        }
        return OomType::scalar(OomType::Kind::Error);
    }

    // ------------------------------------------------------------------------
    // 3b. Built-in `fn train` Spec Constructors
    // ------------------------------------------------------------------------
    OomType check_dataset_call(const ExprPtr& call) {
        if (call->lhs) {
            for (const auto& doc : oom_train_builtin_docs()) {
                if (doc.name == "dataset") {
                    add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                    break;
                }
            }
        }
        if (!in_train_) {
            error(call->span,
                  "'dataset(...)' can only be called inside 'fn train(a: Arch, cfg: Config) -> TrainSpec'",
                  "E050",
                  "training constructor outside 'fn train'",
                  "move this `dataset(...)` call into `fn train(a: Arch, cfg: Config) -> TrainSpec`");
        }

        bool has_format = false;
        std::unordered_set<std::string> seen_keys;
        size_t pos_idx = 0;

        for (const auto& a : call->args) {
            OomType at = check_expr(a.value);
            if (a.name.empty()) {
                if (pos_idx == 0 && !has_format) {
                    has_format = true;
                    seen_keys.insert("format");
                    if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                        error(a.value->span,
                              "dataset() 'format' must be string, got " + at.to_string(),
                              "E052",
                              "expected string format name",
                              "pass a format string such as `format=\"idx\"`, `\"token_bin\"`, `\"text_tokens\"`, `\"csv\"`, `\"jsonl\"`, or a custom registered loader name");
                    } else if (auto s = try_const_str(a.value); s.has_value() && s->empty()) {
                        error(a.value->span,
                              "dataset() 'format' must be a non-empty string",
                              "E052",
                              "empty format string",
                              "specify a dataset loader format, e.g. `format=\"idx\"` or `format=\"csv\"`");
                    }
                } else {
                    error(a.value->span,
                          "dataset() extra arguments must use named `key=value` syntax",
                          "E052",
                          "unexpected positional argument",
                          "name each dataset attribute, e.g. `dataset(format=\"idx\", images=\"...\", labels=\"...\")`");
                }
                ++pos_idx;
                continue;
            }

            if (!seen_keys.insert(a.name).second) {
                error(a.name_span,
                      "Duplicate argument '" + a.name + "' in dataset()",
                      "E052",
                      "duplicate key",
                      "remove the duplicate `" + a.name + "=` argument");
                continue;
            }

            if (a.name == "format") {
                has_format = true;
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "dataset() 'format' must be string, got " + at.to_string(),
                          "E052",
                          "expected string",
                          "example: `dataset(format=\"idx\", ...)`");
                } else if (auto s = try_const_str(a.value); s.has_value() && s->empty()) {
                    error(a.value->span,
                          "dataset() 'format' must be a non-empty string",
                          "E052",
                          "empty format name",
                          "specify a dataset format name such as \"idx\", \"token_bin\", \"text_tokens\", \"csv\", \"jsonl\", or a custom plugin format");
                }
            } else {
                if (!is_dataset_attr_value_type(at)) {
                    error(a.value->span,
                          "dataset() attribute '" + a.name + "' has unsupported value type " + at.to_string(),
                          "E052",
                          "unsupported dataset attribute type",
                          "dataset attributes accept string, int, float, bool, or string/number array literals");
                }
            }
        }

        if (!has_format) {
            error(call->span,
                  "dataset() requires a 'format' string argument (e.g. format=\"idx\")",
                  "E052",
                  "missing required 'format' argument",
                  "add `format=\"idx\"` (or \"token_bin\", \"text_tokens\", \"csv\", \"jsonl\", or any custom loader format)");
        }
        return OomType::scalar(OomType::Kind::DatasetSpec);
    }

    OomType check_optimizer_call(const ExprPtr& call) {
        if (call->lhs) {
            for (const auto& doc : oom_train_builtin_docs()) {
                if (doc.name == "optimizer") {
                    add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                    break;
                }
            }
        }
        if (!in_train_) {
            error(call->span,
                  "'optimizer(...)' can only be called inside 'fn train(a: Arch, cfg: Config) -> TrainSpec'",
                  "E050",
                  "training constructor outside 'fn train'",
                  "move this `optimizer(...)` call into `fn train(a: Arch, cfg: Config) -> TrainSpec`");
        }

        static const std::vector<std::string> kValidKeys = {
            "type", "lr", "weight_decay", "beta1", "beta2", "grad_clip", "schedule", "warmup_steps"
        };
        std::unordered_set<std::string> seen_keys;
        size_t pos_idx = 0;

        for (const auto& a : call->args) {
            OomType at = check_expr(a.value);
            std::string key = a.name;
            SourceSpan kspan = a.name.empty() ? a.value->span : a.name_span;

            if (key.empty()) {
                if (pos_idx == 0) {
                    key = "type";
                } else {
                    error(a.value->span,
                          "optimizer() arguments must use named `key=value` syntax",
                          "E053",
                          "unexpected positional argument",
                          "example: `optimizer(type=\"adamw\", lr=0.001, weight_decay=0.0001)`");
                    ++pos_idx;
                    continue;
                }
                ++pos_idx;
            }

            if (!seen_keys.insert(key).second) {
                error(kspan,
                      "Duplicate argument '" + key + "' in optimizer()",
                      "E053",
                      "duplicate argument",
                      "remove the duplicate `" + key + "=` entry");
                continue;
            }

            if (key == "type") {
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "optimizer() 'type' must be string (\"adamw\" or \"sgd\"), got " + at.to_string(),
                          "E053",
                          "expected string",
                          "set `type=\"adamw\"` or `type=\"sgd\"`");
                } else if (auto s = try_const_str(a.value); s.has_value() && *s != "adamw" && *s != "sgd") {
                    std::string sug = suggest_closest(*s, {"adamw", "sgd"});
                    error(a.value->span,
                          "Unknown optimizer type '" + *s + "' (supported: \"adamw\", \"sgd\")",
                          "E053",
                          "unsupported optimizer type",
                          sug.empty() ? "use `type=\"adamw\"` or `type=\"sgd\"`"
                                      : ("did you mean `type=\"" + sug + "\"`?"));
                }
            } else if (key == "lr") {
                if (!is_numeric_type(at) && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "optimizer() 'lr' must be float, got " + at.to_string(),
                          "E053", "expected float", "specify a positive learning rate such as `lr=0.001`");
                } else if (auto v = try_const_double(a.value); v.has_value() && *v <= 0.0) {
                    error(a.value->span,
                          "optimizer() 'lr' must be > 0, got " + std::to_string(*v),
                          "E053", "non-positive learning rate", "set a positive learning rate, e.g. `lr=0.001`");
                }
            } else if (key == "weight_decay" || key == "grad_clip") {
                if (!is_numeric_type(at) && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "optimizer() '" + key + "' must be float, got " + at.to_string(),
                          "E053", "expected float", "use a non-negative float value, e.g. `" + key + "=0.0`");
                } else if (auto v = try_const_double(a.value); v.has_value() && *v < 0.0) {
                    error(a.value->span,
                          "optimizer() '" + key + "' must be >= 0, got " + std::to_string(*v),
                          "E053", "negative value not allowed", "set `" + key + "` to 0.0 or a positive number");
                }
            } else if (key == "beta1" || key == "beta2") {
                if (!is_numeric_type(at) && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "optimizer() '" + key + "' must be float in (0, 1), got " + at.to_string(),
                          "E053", "expected float", "typical values: `beta1=0.9, beta2=0.999`");
                } else if (auto v = try_const_double(a.value); v.has_value() && (*v <= 0.0 || *v >= 1.0)) {
                    error(a.value->span,
                          "optimizer() '" + key + "' must be strictly between 0 and 1, got " + std::to_string(*v),
                          "E053", "out of valid range (0, 1)", "use standard AdamW values like `beta1=0.9, beta2=0.999`");
                }
            } else if (key == "schedule") {
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "optimizer() 'schedule' must be string, got " + at.to_string(),
                          "E053", "expected string", "set `schedule=\"constant\"`, `\"cosine\"`, or `\"linear_warmup\"`");
                } else if (auto s = try_const_str(a.value);
                           s.has_value() && *s != "constant" && *s != "cosine" && *s != "linear_warmup") {
                    std::string sug = suggest_closest(*s, {"constant", "cosine", "linear_warmup"});
                    error(a.value->span,
                          "Unknown LR schedule '" + *s + "' (supported: \"constant\", \"cosine\", \"linear_warmup\")",
                          "E053", "unsupported schedule",
                          sug.empty() ? "use \"constant\", \"cosine\", or \"linear_warmup\""
                                      : ("did you mean `schedule=\"" + sug + "\"`?"));
                }
            } else if (key == "warmup_steps") {
                if (at.kind != OomType::Kind::Int && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "optimizer() 'warmup_steps' must be int, got " + at.to_string(),
                          "E053", "expected int", "pass a non-negative integer, e.g. `warmup_steps=100`");
                } else if (auto v = try_const_int(a.value); v.has_value() && *v < 0) {
                    error(a.value->span,
                          "optimizer() 'warmup_steps' must be >= 0, got " + std::to_string(*v),
                          "E053", "negative warmup_steps", "set `warmup_steps=0` or a positive integer");
                }
            } else {
                std::string sug = suggest_closest(key, kValidKeys);
                error(kspan,
                      "Unknown argument '" + key + "' in optimizer()",
                      "E053",
                      "unrecognized parameter",
                      sug.empty()
                          ? "valid optimizer() arguments: type, lr, weight_decay, beta1, beta2, grad_clip, schedule, warmup_steps"
                          : ("did you mean '" + sug + "'?"));
            }
        }
        return OomType::scalar(OomType::Kind::OptimizerSpec);
    }

    OomType check_checkpoint_call(const ExprPtr& call) {
        if (call->lhs) {
            for (const auto& doc : oom_train_builtin_docs()) {
                if (doc.name == "checkpoint") {
                    add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                    break;
                }
            }
        }
        if (!in_train_) {
            error(call->span,
                  "'checkpoint(...)' can only be called inside 'fn train(a: Arch, cfg: Config) -> TrainSpec'",
                  "E050",
                  "training constructor outside 'fn train'",
                  "move this `checkpoint(...)` call into `fn train(a: Arch, cfg: Config) -> TrainSpec`");
        }

        static const std::vector<std::string> kValidKeys = {"path", "format", "save_best", "save_every_epochs"};
        static const std::vector<std::string> kValidFormats = {"auto", "gguf", "safetensors", "llama2c", "llmoo"};
        std::unordered_set<std::string> seen_keys;
        size_t pos_idx = 0;

        for (const auto& a : call->args) {
            OomType at = check_expr(a.value);
            std::string key = a.name;
            SourceSpan kspan = a.name.empty() ? a.value->span : a.name_span;

            if (key.empty()) {
                if (pos_idx == 0) {
                    key = "path";
                } else {
                    error(a.value->span,
                          "checkpoint() arguments must use named `key=value` syntax",
                          "E054", "unexpected positional argument",
                          "example: `checkpoint(path=\"model.gguf\", format=\"gguf\", save_best=true)`");
                    ++pos_idx;
                    continue;
                }
                ++pos_idx;
            }

            if (!seen_keys.insert(key).second) {
                error(kspan, "Duplicate argument '" + key + "' in checkpoint()", "E054",
                      "duplicate argument", "remove the duplicate `" + key + "=` entry");
                continue;
            }

            if (key == "path") {
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "checkpoint() 'path' must be string, got " + at.to_string(),
                          "E054", "expected string path", "example: `path=\"mnist_mlp.gguf\"`");
                }
            } else if (key == "format") {
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "checkpoint() 'format' must be string, got " + at.to_string(),
                          "E054", "expected string format", "supported formats: \"auto\", \"gguf\", \"safetensors\", \"llama2c\", \"llmoo\"");
                } else if (auto s = try_const_str(a.value); s.has_value() &&
                           std::find(kValidFormats.begin(), kValidFormats.end(), *s) == kValidFormats.end()) {
                    std::string sug = suggest_closest(*s, kValidFormats);
                    error(a.value->span,
                          "Unknown checkpoint format '" + *s + "' (supported: \"auto\", \"gguf\", \"safetensors\", \"llama2c\", \"llmoo\")",
                          "E054", "unsupported checkpoint format",
                          sug.empty() ? "use \"auto\", \"gguf\", \"safetensors\", \"llama2c\", or \"llmoo\""
                                      : ("did you mean `format=\"" + sug + "\"`?"));
                }
            } else if (key == "save_best") {
                if (at.kind != OomType::Kind::Bool && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "checkpoint() 'save_best' must be bool, got " + at.to_string(),
                          "E054", "expected bool", "set `save_best=true` or `save_best=false`");
                }
            } else if (key == "save_every_epochs") {
                if (at.kind != OomType::Kind::Int && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "checkpoint() 'save_every_epochs' must be int, got " + at.to_string(),
                          "E054", "expected int", "use a non-negative integer, e.g. `save_every_epochs=1`");
                } else if (auto v = try_const_int(a.value); v.has_value() && *v < 0) {
                    error(a.value->span,
                          "checkpoint() 'save_every_epochs' must be >= 0, got " + std::to_string(*v),
                          "E054", "negative epoch interval", "use `0` to disable periodic saves or a positive integer");
                }
            } else {
                std::string sug = suggest_closest(key, kValidKeys);
                error(kspan,
                      "Unknown argument '" + key + "' in checkpoint()",
                      "E054", "unrecognized parameter",
                      sug.empty()
                          ? "valid checkpoint() arguments: path, format, save_best, save_every_epochs"
                          : ("did you mean '" + sug + "'?"));
            }
        }
        return OomType::scalar(OomType::Kind::CheckpointSpec);
    }

    OomType check_train_spec_call(const ExprPtr& call) {
        if (call->lhs) {
            for (const auto& doc : oom_train_builtin_docs()) {
                if (doc.name == "train_spec") {
                    add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                    break;
                }
            }
        }
        if (!in_train_) {
            error(call->span,
                  "'train_spec(...)' can only be called inside 'fn train(a: Arch, cfg: Config) -> TrainSpec'",
                  "E050",
                  "training constructor outside 'fn train'",
                  "move this `train_spec(...)` call into `fn train(a: Arch, cfg: Config) -> TrainSpec`");
        }

        static const std::vector<std::string> kValidKeys = {
            "data", "optimizer", "loss", "epochs", "batch_size", "seed",
            "log_every", "log_format", "metrics", "checkpoint"
        };
        static const std::vector<std::string> kValidLosses = {"cross_entropy", "causal_lm", "mse"};
        std::unordered_set<std::string> seen_keys;
        bool has_data = false;

        for (const auto& a : call->args) {
            OomType at = check_expr(a.value);
            if (a.name.empty()) {
                error(a.value->span,
                      "train_spec() arguments must be named `key=value` pairs",
                      "E055", "positional argument not allowed",
                      "example: `train_spec(data=data, optimizer=opt, loss=\"cross_entropy\", epochs=5, batch_size=64)`");
                continue;
            }
            const std::string& key = a.name;
            if (!seen_keys.insert(key).second) {
                error(a.name_span, "Duplicate argument '" + key + "' in train_spec()", "E055",
                      "duplicate argument", "remove the duplicate `" + key + "=` entry");
                continue;
            }

            if (key == "data") {
                has_data = true;
                if (at.kind != OomType::Kind::DatasetSpec && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'data' must be DatasetSpec, got " + at.to_string(),
                          "E055", "expected DatasetSpec", "construct it with `dataset(format=\"...\", ...)`");
                }
            } else if (key == "optimizer") {
                if (at.kind != OomType::Kind::OptimizerSpec && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'optimizer' must be OptimizerSpec, got " + at.to_string(),
                          "E055", "expected OptimizerSpec", "construct it with `optimizer(type=\"adamw\", lr=0.001)`");
                }
            } else if (key == "checkpoint") {
                if (at.kind != OomType::Kind::CheckpointSpec && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'checkpoint' must be CheckpointSpec, got " + at.to_string(),
                          "E055", "expected CheckpointSpec", "construct it with `checkpoint(path=\"model.gguf\", format=\"gguf\")`");
                }
            } else if (key == "loss") {
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'loss' must be string, got " + at.to_string(),
                          "E055", "expected string", "supported losses: \"cross_entropy\", \"causal_lm\", \"mse\"");
                } else if (auto s = try_const_str(a.value); s.has_value() &&
                           std::find(kValidLosses.begin(), kValidLosses.end(), *s) == kValidLosses.end()) {
                    std::string sug = suggest_closest(*s, kValidLosses);
                    error(a.value->span,
                          "Unknown loss type '" + *s + "' (supported: \"cross_entropy\", \"causal_lm\", \"mse\")",
                          "E055", "unsupported loss function",
                          sug.empty() ? "use \"cross_entropy\", \"causal_lm\", or \"mse\""
                                      : ("did you mean `loss=\"" + sug + "\"`?"));
                }
            } else if (key == "epochs" || key == "batch_size") {
                if (at.kind != OomType::Kind::Int && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() '" + key + "' must be int, got " + at.to_string(),
                          "E055", "expected positive int", "example: `epochs=8, batch_size=64`");
                } else if (auto v = try_const_int(a.value); v.has_value() && *v <= 0) {
                    error(a.value->span,
                          "train_spec() '" + key + "' must be > 0, got " + std::to_string(*v),
                          "E055", "must be strictly positive", "set `" + key + "` to a positive integer (e.g. `>= 1`)");
                }
            } else if (key == "seed") {
                if (at.kind != OomType::Kind::Int && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'seed' must be int, got " + at.to_string(),
                          "E055", "expected int", "example: `seed=42`");
                }
            } else if (key == "log_every") {
                if (at.kind != OomType::Kind::Int && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'log_every' must be int, got " + at.to_string(),
                          "E055", "expected int", "example: `log_every=10`");
                } else if (auto v = try_const_int(a.value); v.has_value() && *v < 0) {
                    error(a.value->span,
                          "train_spec() 'log_every' must be >= 0, got " + std::to_string(*v),
                          "E055", "negative log interval", "set `log_every=10` (or `0` to log per epoch only)");
                }
            } else if (key == "log_format") {
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'log_format' must be string, got " + at.to_string(),
                          "E055", "expected string template",
                          "example: `log_format=\"[Epoch {epoch}/{epochs}] loss={loss} acc={acc}\"`");
                }
            } else if (key == "metrics") {
                bool is_empty_list = (a.value && a.value->kind == Expr::Kind::ListLit && a.value->elements.empty());
                if (!is_empty_list && at.kind != OomType::Kind::StrList && at.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "train_spec() 'metrics' must be string[], got " + at.to_string(),
                          "E055", "expected string array", "example: `metrics=[\"loss\", \"accuracy\"]`");
                }
            } else {
                std::string sug = suggest_closest(key, kValidKeys);
                error(a.name_span,
                      "Unknown argument '" + key + "' in train_spec()",
                      "E055", "unrecognized parameter",
                      sug.empty()
                          ? "valid train_spec() arguments: data, optimizer, loss, epochs, batch_size, seed, log_every, log_format, metrics, checkpoint"
                          : ("did you mean '" + sug + "'?"));
            }
        }

        if (!has_data) {
            error(call->span,
                  "train_spec() requires a 'data=...' DatasetSpec argument",
                  "E055",
                  "missing required 'data' argument",
                  "pass `data=dataset(format=\"...\", ...)` inside `train_spec(...)`");
        }
        return OomType::scalar(OomType::Kind::TrainSpec);
    }

    OomType check_moe_schedule_method(const ExprPtr& call, const std::string& m) {
        for (const auto& doc : oom_moe_schedule_method_docs()) {
            if (doc.name == m) {
                add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                break;
            }
        }
        if (!in_optimize_) {
            error(call->span,
                  "MoeSchedule method '." + m + "(...)' can only be called inside an '@optimize(...)' function",
                  "E059", "schedule method outside @optimize",
                  "move this call into an `@optimize(<target_fn>) fn opt_moe(s: MoeSchedule) { ... }` block");
        }

        std::vector<OomType> arg_tys;
        arg_tys.reserve(call->args.size());
        for (const auto& a : call->args) arg_tys.push_back(check_expr(a.value));

        if (m == "strategy") {
            static const std::vector<std::string> kValid = {
                "dropless_grouped_gemm", "bucketed_grouped_gemm", "token_choice", "expert_choice", "reference"
            };
            if (call->args.size() != 1) {
                error(call->span, "s.strategy(...) expects exactly 1 string argument",
                      "E059", "wrong argument count", "example: `s.strategy(\"dropless_grouped_gemm\")`");
                return OomType::scalar(OomType::Kind::Unknown);
            }
            const auto& a = call->args[0];
            if (!a.name.empty() && a.name != "mode" && a.name != "name" && a.name != "strategy") {
                error(a.name_span, "Unknown argument '" + a.name + "' in s.strategy()",
                      "E059", "unknown argument", "pass a strategy string, e.g. `s.strategy(\"dropless_grouped_gemm\")`");
            } else if (arg_tys[0].kind != OomType::Kind::String && arg_tys[0].kind != OomType::Kind::Error) {
                error(a.value->span, "s.strategy() expects string, got " + arg_tys[0].to_string(),
                      "E059", "expected string", "example: `s.strategy(\"dropless_grouped_gemm\")`");
            } else if (auto sv = try_const_str(a.value);
                       sv.has_value() && std::find(kValid.begin(), kValid.end(), *sv) == kValid.end()) {
                std::string sug = suggest_closest(*sv, kValid);
                error(a.value->span,
                      "Unknown MoE schedule strategy '" + *sv + "' (supported: dropless_grouped_gemm, bucketed_grouped_gemm, token_choice, expert_choice, reference)",
                      "E059", "unsupported MoE strategy",
                      sug.empty() ? "use `s.strategy(\"dropless_grouped_gemm\")`" : ("did you mean `\"" + sug + "\"`?"));
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "tile_align") {
            if (call->args.size() != 1) {
                error(call->span, "s.tile_align(block_m=...) expects 1 int argument",
                      "E059", "wrong argument count", "example: `s.tile_align(block_m=64)`");
                return OomType::scalar(OomType::Kind::Unknown);
            }
            const auto& a = call->args[0];
            if (!a.name.empty() && a.name != "block_m") {
                error(a.name_span, "Unknown argument '" + a.name + "' in s.tile_align() (expected 'block_m')",
                      "E059", "unknown argument", "use `s.tile_align(block_m=64)`");
            } else if (arg_tys[0].kind != OomType::Kind::Int && arg_tys[0].kind != OomType::Kind::Error) {
                error(a.value->span, "s.tile_align() 'block_m' must be int, got " + arg_tys[0].to_string(),
                      "E059", "expected int", "example: `s.tile_align(block_m=64)`");
            } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv <= 0) {
                error(a.value->span, "s.tile_align() 'block_m' must be > 0, got " + std::to_string(*iv),
                      "E059", "non-positive block_m", "use a positive tile size such as `block_m=64`");
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "fuse_router_topk" || m == "fuse_gate_up_act") {
            if (call->args.size() > 1) {
                error(call->span, "s." + m + "(enabled?) expects 0 or 1 bool argument",
                      "E059", "too many arguments", "example: `s." + m + "(true)`");
                return OomType::scalar(OomType::Kind::Unknown);
            }
            if (call->args.size() == 1) {
                const auto& a = call->args[0];
                if (!a.name.empty() && a.name != "enabled" && a.name != "enable") {
                    error(a.name_span, "Unknown argument '" + a.name + "' in s." + m + "()",
                          "E059", "unknown argument", "example: `s." + m + "(true)`");
                } else if (arg_tys[0].kind != OomType::Kind::Bool && arg_tys[0].kind != OomType::Kind::Error) {
                    error(a.value->span, "s." + m + "() expects bool, got " + arg_tys[0].to_string(),
                          "E059", "expected bool", "pass `true` or `false`");
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "combine_epilogue") {
            static const std::vector<std::string> kValid = {
                "weighted_reduce", "scatter_add", "atomic_add", "fused_residual"
            };
            if (call->args.size() != 1) {
                error(call->span, "s.combine_epilogue(...) expects exactly 1 string argument",
                      "E059", "wrong argument count", "example: `s.combine_epilogue(\"weighted_reduce\")`");
                return OomType::scalar(OomType::Kind::Unknown);
            }
            const auto& a = call->args[0];
            if (!a.name.empty() && a.name != "mode" && a.name != "epilogue") {
                error(a.name_span, "Unknown argument '" + a.name + "' in s.combine_epilogue()",
                      "E059", "unknown argument", "example: `s.combine_epilogue(\"weighted_reduce\")`");
            } else if (arg_tys[0].kind != OomType::Kind::String && arg_tys[0].kind != OomType::Kind::Error) {
                error(a.value->span, "s.combine_epilogue() expects string, got " + arg_tys[0].to_string(),
                      "E059", "expected string", "example: `s.combine_epilogue(\"weighted_reduce\")`");
            } else if (auto sv = try_const_str(a.value);
                       sv.has_value() && std::find(kValid.begin(), kValid.end(), *sv) == kValid.end()) {
                std::string sug = suggest_closest(*sv, kValid);
                error(a.value->span,
                      "Unknown MoE combine_epilogue mode '" + *sv + "' (supported: weighted_reduce, scatter_add, atomic_add, fused_residual)",
                      "E059", "unsupported combine epilogue",
                      sug.empty() ? "use `s.combine_epilogue(\"weighted_reduce\")`" : ("did you mean `\"" + sug + "\"`?"));
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        static const std::vector<std::string> kMethods = {
            "strategy", "tile_align", "fuse_router_topk", "fuse_gate_up_act", "combine_epilogue"
        };
        std::string sug = suggest_closest(m, kMethods);
        error(call->span,
              "Unknown MoeSchedule method '." + m + "(...)'",
              "E059", "invalid MoeSchedule method",
              sug.empty()
                  ? "valid MoeSchedule methods are: strategy, tile_align, fuse_router_topk, fuse_gate_up_act, combine_epilogue"
                  : ("did you mean `s." + sug + "(...)`?"));
        return OomType::scalar(OomType::Kind::Error);
    }

    OomType check_compute_schedule_method(const ExprPtr& call, const std::string& m) {
        for (const auto& doc : oom_compute_schedule_method_docs()) {
            if (doc.name == m) {
                add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                break;
            }
        }
        if (!in_optimize_) {
            error(call->span,
                  "ComputeSchedule method '." + m + "(...)' can only be called inside '@optimize(forward)'",
                  "E059", "schedule method outside @optimize(forward)",
                  "move this call into `@optimize(forward) fn tune_local(s: ComputeSchedule, a: Arch) { ... }`");
        }

        std::vector<OomType> arg_tys;
        arg_tys.reserve(call->args.size());
        for (const auto& a : call->args) arg_tys.push_back(check_expr(a.value));

        if (m == "kv_precision") {
            static const std::vector<std::string> kValidDtypes = {"f16", "bf16", "f32"};
            if (call->args.size() != 1) {
                error(call->span, "s.kv_precision() expects 1 string argument (\"f16\" | \"bf16\" | \"f32\")",
                      "E059", "wrong argument count", "example: `s.kv_precision(\"f16\")`");
                return OomType::scalar(OomType::Kind::Error);
            }
            const auto& a = call->args[0];
            if (!a.name.empty() && a.name != "dtype" && a.name != "precision") {
                error(a.name_span, "Unknown argument '" + a.name + "' in s.kv_precision()",
                      "E059", "unknown argument", "example: `s.kv_precision(\"f16\")`");
            }
            if (arg_tys[0].kind != OomType::Kind::String && arg_tys[0].kind != OomType::Kind::Error) {
                error(a.value->span, "s.kv_precision() expects a string literal (\"f16\", \"bf16\", or \"f32\"), got " + arg_tys[0].to_string(),
                      "E059", "expected string", "example: `s.kv_precision(\"f16\")`");
            } else if (auto sv = try_const_str(a.value);
                       sv.has_value() && std::find(kValidDtypes.begin(), kValidDtypes.end(), *sv) == kValidDtypes.end()) {
                std::string sug = suggest_closest(*sv, kValidDtypes);
                error(a.value->span, "Unsupported KV cache precision '" + *sv + "' in s.kv_precision()",
                      "E059", "unsupported kv_precision",
                      sug.empty() ? "supported precisions: \"f16\", \"bf16\", \"f32\""
                                  : ("did you mean `s.kv_precision(\"" + sug + "\")`?"));
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "prefill_last_token_only" || m == "fuse_projections" || m == "fuse_epilogues" || m == "keep_fp32_weights") {
            if (call->args.size() > 1) {
                error(call->span, "s." + m + "() expects at most 1 boolean argument",
                      "E059", "too many arguments", "example: `s." + m + "(true)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (call->args.size() == 1) {
                const auto& a = call->args[0];
                if (!a.name.empty() && a.name != "enabled") {
                    error(a.name_span, "Unknown argument '" + a.name + "' in s." + m + "()",
                          "E059", "unknown argument", "example: `s." + m + "(true)`");
                }
                if (arg_tys[0].kind != OomType::Kind::Bool && arg_tys[0].kind != OomType::Kind::Error) {
                    error(a.value->span, "s." + m + "() expects a bool, got " + arg_tys[0].to_string(),
                          "E059", "expected bool", "example: `s." + m + "(true)`");
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "flash_attention") {
            static const std::vector<std::string> kKeys = {"enabled", "block_k"};
            int pos_idx = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                std::string key = a.name;
                if (key.empty()) {
                    if (pos_idx == 0) key = "enabled";
                    else if (pos_idx == 1) key = "block_k";
                    ++pos_idx;
                }
                if (key == "enabled") {
                    if (t.kind != OomType::Kind::Bool && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.flash_attention() 'enabled' must be bool, got " + t.to_string(),
                              "E059", "expected bool", "example: `s.flash_attention(true, block_k=64)`");
                    }
                } else if (key == "block_k") {
                    if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.flash_attention() 'block_k' must be int, got " + t.to_string(),
                              "E059", "expected int", "example: `s.flash_attention(true, block_k=64)`");
                    } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv <= 0) {
                        error(a.value->span, "s.flash_attention() 'block_k' must be > 0",
                              "E059", "non-positive block_k", "use a positive tile size such as `block_k=64`");
                    }
                } else {
                    std::string sug = suggest_closest(a.name, kKeys);
                    error(a.name.empty() ? a.value->span : a.name_span,
                          "Unknown argument '" + a.name + "' in s.flash_attention()",
                          "E059", "unknown argument",
                          sug.empty() ? "valid arguments: enabled (bool), block_k (int)"
                                      : ("did you mean '" + sug + "'?"));
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "ffn_chunk_tokens" || m == "periodic_eval_layers") {
            if (call->args.size() != 1) {
                error(call->span, "s." + m + "() expects 1 integer argument",
                      "E059", "wrong argument count", "example: `s." + m + "(4)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            const auto& a = call->args[0];
            if (arg_tys[0].kind != OomType::Kind::Int && arg_tys[0].kind != OomType::Kind::Error) {
                error(a.value->span, "s." + m + "() expects an int, got " + arg_tys[0].to_string(),
                      "E059", "expected int", "example: `s." + m + "(4)`");
            } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv < 0) {
                error(a.value->span, "s." + m + "() must be >= 0",
                      "E059", "negative schedule value", "use 0 to disable or a positive integer");
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "cache_inputs") {
            if (call->args.empty()) {
                error(call->span, "s.cache_inputs() requires at least 1 input slot name string",
                      "E059", "missing input name", "example: `s.cache_inputs(\"v_ctx\", \"a_ctx\")`");
                return OomType::scalar(OomType::Kind::Error);
            }
            for (const auto& a : call->args) {
                OomType at = check_expr(a.value);
                if (at.kind != OomType::Kind::String && at.kind != OomType::Kind::Error) {
                    error(a.value->span, "s.cache_inputs() arguments must be strings, got " + at.to_string(),
                          "E059", "expected string input name", "example: `s.cache_inputs(\"v_ctx\", \"a_ctx\")`");
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        static const std::vector<std::string> kMethods = {
            "kv_precision", "prefill_last_token_only", "fuse_projections", "fuse_epilogues", "flash_attention",
            "ffn_chunk_tokens", "periodic_eval_layers", "keep_fp32_weights", "cache_inputs"
        };
        std::string sug = suggest_closest(m, kMethods);
        error(call->span,
              "Unknown ComputeSchedule method '." + m + "(...)'",
              "E059", "invalid ComputeSchedule method",
              sug.empty()
                  ? "valid ComputeSchedule methods are: kv_precision, prefill_last_token_only, fuse_projections, fuse_epilogues, flash_attention, ffn_chunk_tokens, periodic_eval_layers, keep_fp32_weights, cache_inputs"
                  : ("did you mean `s." + sug + "(...)`?"));
        return OomType::scalar(OomType::Kind::Error);
    }

    OomType check_serving_schedule_method(const ExprPtr& call, const std::string& m) {
        if (m == "kv_precision" || m == "prefill_last_token_only" ||
            m == "fuse_projections" || m == "fuse_epilogues" || m == "flash_attention" ||
            m == "ffn_chunk_tokens" || m == "periodic_eval_layers" || m == "keep_fp32_weights" ||
            m == "cache_inputs") {
            return check_compute_schedule_method(call, m);
        }
        for (const auto& doc : oom_serving_schedule_method_docs()) {
            if (doc.name == m) {
                add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                break;
            }
        }
        if (!in_optimize_) {
            error(call->span,
                  "ServingSchedule method '." + m + "(...)' can only be called inside '@optimize(forward)'",
                  "E059", "schedule method outside @optimize(forward)",
                  "move this call into `@optimize(forward) fn opt_serving(s: ServingSchedule, a: Arch) { ... }`");
        }

        std::vector<OomType> arg_tys;
        arg_tys.reserve(call->args.size());
        for (const auto& a : call->args) arg_tys.push_back(check_expr(a.value));

        if (m == "ragged_batch") {
            static const std::vector<std::string> kKeys = {"flatten", "max_total_tokens", "explicit_pos_ids"};
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                if (a.name.empty()) {
                    error(a.value->span, "s.ragged_batch() arguments must be named `key=value`",
                          "E059", "expected named argument",
                          "example: `s.ragged_batch(flatten=true, max_total_tokens=8192, explicit_pos_ids=true)`");
                    continue;
                }
                if (a.name == "flatten" || a.name == "explicit_pos_ids") {
                    if (t.kind != OomType::Kind::Bool && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.ragged_batch() '" + a.name + "' must be bool, got " + t.to_string(),
                              "E059", "expected bool", "set `" + a.name + "=true` or `false`");
                    }
                } else if (a.name == "max_total_tokens") {
                    if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.ragged_batch() 'max_total_tokens' must be int, got " + t.to_string(),
                              "E059", "expected int", "example: `max_total_tokens=8192`");
                    } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv <= 0) {
                        error(a.value->span, "s.ragged_batch() 'max_total_tokens' must be > 0",
                              "E059", "non-positive token budget", "set a positive token count such as `max_total_tokens=8192`");
                    }
                } else {
                    std::string sug = suggest_closest(a.name, kKeys);
                    error(a.name_span, "Unknown argument '" + a.name + "' in s.ragged_batch()",
                          "E059", "unknown argument",
                          sug.empty() ? "valid arguments: flatten, max_total_tokens, explicit_pos_ids"
                                      : ("did you mean '" + sug + "'?"));
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "page_cache") {
            int cache_count = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                if (!a.name.empty()) {
                    if (a.name == "page_size") {
                        if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Error) {
                            error(a.value->span, "s.page_cache() 'page_size' must be int, got " + t.to_string(),
                                  "E059", "expected int", "example: `page_size=16`");
                        } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv <= 0) {
                            error(a.value->span, "s.page_cache() 'page_size' must be > 0",
                                  "E059", "non-positive page_size", "use a positive page size such as `page_size=16`");
                        }
                    } else {
                        error(a.name_span, "Unknown named argument '" + a.name + "' in s.page_cache()",
                              "E059", "unknown argument", "example: `s.page_cache(a.k_cache, a.v_cache, page_size=16)`");
                    }
                    continue;
                }
                ++cache_count;
                if (t.kind == OomType::Kind::Error) continue;
                if (t.kind != OomType::Kind::Cache) {
                    error(a.value->span,
                          "s.page_cache() expects an Append cache argument, got " + t.to_string(),
                          "E059", "expected Cache argument",
                          "pass Append KV caches declared in 'fn arch', e.g. `s.page_cache(a.k_cache, a.v_cache, page_size=16)`");
                    continue;
                }
                if (t.cache_mode != CacheMode::Append) {
                    std::string hint = (t.cache_mode == CacheMode::Set)
                                           ? ("Set caches store fixed per-sequence recurrent/SSM state and cannot be token-paged; use `s.slot_state_cache(a." + t.ref_name + ", max_concurrent_seqs=256)` instead")
                                           : ("Ring caches use fixed-window ring addressing; use `s.page_ring_cache(a." + t.ref_name + ", page_size=16, window=...)` instead");
                    error(a.value->span,
                          "s.page_cache() requires an 'Append' cache, but '" + t.ref_name +
                              "' has cache mode '" + cache_mode_name(t.cache_mode) + "' (" + t.to_string() + ")",
                          "E060",
                          "cannot page non-Append cache (" + std::string(cache_mode_name(t.cache_mode)) + ")",
                          hint);
                }
            }
            if (cache_count == 0) {
                error(call->span, "s.page_cache() requires at least one Append cache argument",
                      "E059", "missing cache argument", "example: `s.page_cache(a.k_cache, a.v_cache, page_size=16)`");
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "page_ring_cache") {
            int cache_count = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                if (!a.name.empty()) {
                    if (a.name == "page_size" || a.name == "window") {
                        if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Error) {
                            error(a.value->span, "s.page_ring_cache() '" + a.name + "' must be int, got " + t.to_string(),
                                  "E059", "expected int", "example: `s.page_ring_cache(a.k_swa_cache, a.v_swa_cache, page_size=16, window=a.sliding_window)`");
                        } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv <= 0) {
                            error(a.value->span, "s.page_ring_cache() '" + a.name + "' must be > 0",
                                  "E059", "non-positive value", "pass a positive integer");
                        }
                    } else {
                        error(a.name_span, "Unknown named argument '" + a.name + "' in s.page_ring_cache()",
                              "E059", "unknown argument", "valid named arguments: page_size, window");
                    }
                    continue;
                }
                ++cache_count;
                if (t.kind == OomType::Kind::Error) continue;
                if (t.kind != OomType::Kind::Cache) {
                    error(a.value->span,
                          "s.page_ring_cache() expects a Ring cache argument, got " + t.to_string(),
                          "E059", "expected Cache argument",
                          "pass Ring sliding-window caches, e.g. `s.page_ring_cache(a.k_swa_cache, a.v_swa_cache, page_size=16, window=a.sliding_window)`");
                    continue;
                }
                if (t.cache_mode != CacheMode::Ring) {
                    std::string hint = (t.cache_mode == CacheMode::Append)
                                           ? ("Append KV caches grow unboundedly; use `s.page_cache(a." + t.ref_name + ", page_size=16)` instead")
                                           : ("Set caches hold per-sequence recurrent/SSM state; use `s.slot_state_cache(a." + t.ref_name + ", max_concurrent_seqs=256)` instead");
                    error(a.value->span,
                          "s.page_ring_cache() requires a 'Ring' cache, but '" + t.ref_name +
                              "' has cache mode '" + cache_mode_name(t.cache_mode) + "' (" + t.to_string() + ")",
                          "E060",
                          "cannot ring-page non-Ring cache (" + std::string(cache_mode_name(t.cache_mode)) + ")",
                          hint);
                }
            }
            if (cache_count == 0) {
                error(call->span, "s.page_ring_cache() requires at least one Ring cache argument",
                      "E059", "missing cache argument", "example: `s.page_ring_cache(a.k_swa_cache, a.v_swa_cache, page_size=16, window=a.sliding_window)`");
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "slot_state_cache") {
            int cache_count = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                if (!a.name.empty()) {
                    if (a.name == "max_concurrent_seqs") {
                        if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Error) {
                            error(a.value->span, "s.slot_state_cache() 'max_concurrent_seqs' must be int, got " + t.to_string(),
                                  "E059", "expected int", "example: `max_concurrent_seqs=256`");
                        } else if (auto iv = try_const_int(a.value); iv.has_value() && *iv <= 0) {
                            error(a.value->span, "s.slot_state_cache() 'max_concurrent_seqs' must be > 0",
                                  "E059", "non-positive max_concurrent_seqs", "set a positive sequence slot count such as `max_concurrent_seqs=256`");
                        }
                    } else {
                        error(a.name_span, "Unknown named argument '" + a.name + "' in s.slot_state_cache()",
                              "E059", "unknown argument", "valid named argument: max_concurrent_seqs");
                    }
                    continue;
                }
                ++cache_count;
                if (t.kind == OomType::Kind::Error) continue;
                if (t.kind != OomType::Kind::Cache) {
                    error(a.value->span,
                          "s.slot_state_cache() expects a Set or Ring state cache argument, got " + t.to_string(),
                          "E059", "expected Cache argument",
                          "example: `s.slot_state_cache(a.ssm_conv, a.ssm_state, max_concurrent_seqs=256)`");
                    continue;
                }
                if (t.cache_mode != CacheMode::Set && t.cache_mode != CacheMode::Ring) {
                    error(a.value->span,
                          "s.slot_state_cache() requires a 'Set' or 'Ring' state cache, but '" + t.ref_name +
                              "' is an 'Append' cache (" + t.to_string() + ")",
                          "E060",
                          "Append cache should use page_cache()",
                          "use `s.page_cache(a." + t.ref_name + ", page_size=16)` for variable-length Append KV caches");
                }
            }
            if (cache_count == 0) {
                error(call->span, "s.slot_state_cache() requires at least one Set or Ring cache argument",
                      "E059", "missing cache argument", "example: `s.slot_state_cache(a.ssm_conv, a.ssm_state, max_concurrent_seqs=256)`");
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        if (m == "attention_kernel") {
            static const std::vector<std::string> kKeys = {"prefill", "decode", "radix_prefix_cache"};
            static const std::vector<std::string> kPrefill = {
                "ragged_flash_varlen", "flash_varlen", "paged_prefill", "reference"
            };
            static const std::vector<std::string> kDecode = {
                "paged_split_kv", "paged_attention", "flash_decode", "reference"
            };
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                if (a.name.empty()) {
                    error(a.value->span, "s.attention_kernel() arguments must be named `key=value`",
                          "E059", "expected named argument",
                          "example: `s.attention_kernel(prefill=\"ragged_flash_varlen\", decode=\"paged_split_kv\", radix_prefix_cache=true)`");
                    continue;
                }
                if (a.name == "prefill") {
                    if (t.kind != OomType::Kind::String && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.attention_kernel() 'prefill' must be string, got " + t.to_string(),
                              "E059", "expected string", "example: `prefill=\"ragged_flash_varlen\"`");
                    } else if (auto sv = try_const_str(a.value);
                               sv.has_value() && std::find(kPrefill.begin(), kPrefill.end(), *sv) == kPrefill.end()) {
                        std::string sug = suggest_closest(*sv, kPrefill);
                        error(a.value->span, "Unknown prefill kernel '" + *sv + "'",
                              "E059", "unsupported prefill kernel",
                              sug.empty() ? "supported: ragged_flash_varlen, flash_varlen, paged_prefill, reference"
                                          : ("did you mean `prefill=\"" + sug + "\"`?"));
                    }
                } else if (a.name == "decode") {
                    if (t.kind != OomType::Kind::String && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.attention_kernel() 'decode' must be string, got " + t.to_string(),
                              "E059", "expected string", "example: `decode=\"paged_split_kv\"`");
                    } else if (auto sv = try_const_str(a.value);
                               sv.has_value() && std::find(kDecode.begin(), kDecode.end(), *sv) == kDecode.end()) {
                        std::string sug = suggest_closest(*sv, kDecode);
                        error(a.value->span, "Unknown decode kernel '" + *sv + "'",
                              "E059", "unsupported decode kernel",
                              sug.empty() ? "supported: paged_split_kv, paged_attention, flash_decode, reference"
                                          : ("did you mean `decode=\"" + sug + "\"`?"));
                    }
                } else if (a.name == "radix_prefix_cache") {
                    if (t.kind != OomType::Kind::Bool && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "s.attention_kernel() 'radix_prefix_cache' must be bool, got " + t.to_string(),
                              "E059", "expected bool", "set `radix_prefix_cache=true` or `false`");
                    }
                } else {
                    std::string sug = suggest_closest(a.name, kKeys);
                    error(a.name_span, "Unknown argument '" + a.name + "' in s.attention_kernel()",
                          "E059", "unknown argument",
                          sug.empty() ? "valid arguments: prefill, decode, radix_prefix_cache"
                                      : ("did you mean '" + sug + "'?"));
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        }

        static const std::vector<std::string> kMethods = {
            "ragged_batch", "page_cache", "page_ring_cache", "slot_state_cache", "attention_kernel",
            "kv_precision", "prefill_last_token_only", "fuse_projections", "fuse_epilogues", "flash_attention"
        };
        std::string sug = suggest_closest(m, kMethods);
        error(call->span,
              "Unknown ServingSchedule method '." + m + "(...)'",
              "E059", "invalid ServingSchedule method",
              sug.empty()
                  ? "valid ServingSchedule methods are: ragged_batch, page_cache, page_ring_cache, slot_state_cache, attention_kernel, kv_precision, prefill_last_token_only, fuse_projections, fuse_epilogues, flash_attention"
                  : ("did you mean `s." + sug + "(...)`?"));
        return OomType::scalar(OomType::Kind::Error);
    }

    OomType check_call(const ExprPtr& call) {
        // Method call `obj.method(args...)`
        if (call->lhs && call->lhs->kind == Expr::Kind::Member) {
            OomType obj = check_expr(call->lhs->lhs);
            const std::string& m = call->lhs->str_val;
            if (obj.kind == OomType::Kind::MoeSchedule) {
                return check_moe_schedule_method(call, m);
            }
            if (obj.kind == OomType::Kind::ComputeSchedule) {
                return check_compute_schedule_method(call, m);
            }
            if (obj.kind == OomType::Kind::ServingSchedule) {
                return check_serving_schedule_method(call, m);
            }
            for (const auto& a : call->args) (void)check_expr(a.value);

            if (obj.kind == OomType::Kind::Config) {
                auto record_cfg_key = [&](OomType::Kind k) -> OomType {
                    OomType rt = OomType::scalar(k);
                    if (!call->args.empty()) {
                        if (auto key_s = try_const_str(call->args[0].value); key_s.has_value() && !key_s->empty()) {
                            res_.cfg_keys.emplace(*key_s, rt);
                        }
                    }
                    return rt;
                };
                if (m == "int")      return record_cfg_key(OomType::Kind::Int);
                if (m == "float")    return record_cfg_key(OomType::Kind::Float);
                if (m == "bool")     return record_cfg_key(OomType::Kind::Bool);
                if (m == "str")      return record_cfg_key(OomType::Kind::String);
                if (m == "int_list") return record_cfg_key(OomType::Kind::IntList);
                if (m == "str_list") return record_cfg_key(OomType::Kind::StrList);
                if (m == "has")      return OomType::scalar(OomType::Kind::Bool);
                std::string sug = suggest_closest(m, {"int", "float", "bool", "str", "int_list", "str_list", "has"});
                error(call->span,
                      "Unknown Config method '." + m + "(...)'",
                      "E034",
                      "invalid Config method",
                      sug.empty()
                          ? "valid Config methods are: int, float, bool, str, int_list, str_list, has"
                          : ("did you mean 'cfg." + sug + "(...)'?"));
                return OomType::scalar(OomType::Kind::Error);
            }
            if (obj.kind == OomType::Kind::IntList || obj.kind == OomType::Kind::FloatList ||
                obj.kind == OomType::Kind::StrList) {
                if (m == "contains") return OomType::scalar(OomType::Kind::Bool);
                if (m == "len")      return OomType::scalar(OomType::Kind::Int);
                std::string sug = suggest_closest(m, {"contains", "len"});
                error(call->span,
                      "Unknown list method '." + m + "(...)'",
                      "E034",
                      "invalid list method",
                      sug.empty() ? "valid list methods are: .len() and .contains(val)"
                                  : ("did you mean '." + sug + "(...)'?"));
                return OomType::scalar(OomType::Kind::Error);
            }
            if (obj.kind == OomType::Kind::Error) return obj;
            error(call->span,
                  "Type " + obj.to_string() + " has no method '." + m + "'",
                  "E034",
                  "unknown method",
                  "methods are only supported on `Config` and list types");
            return OomType::scalar(OomType::Kind::Error);
        }

        const std::string& fn = call->str_val;
        if (fn == "dataset")    return check_dataset_call(call);
        if (fn == "optimizer")  return check_optimizer_call(call);
        if (fn == "checkpoint") return check_checkpoint_call(call);
        if (fn == "train_spec") return check_train_spec_call(call);

        if (fn == "exists") {
            if (call->args.size() != 1) {
                error(call->span,
                      "'exists(...)' expects exactly 1 argument, got " + std::to_string(call->args.size()),
                      "E035", "wrong argument count", "example: `exists(b.attn_q_norm)`");
                return OomType::scalar(OomType::Kind::Bool);
            }
            OomType at = check_expr(call->args[0].value);
            if (at.kind != OomType::Kind::Weight && at.kind != OomType::Kind::Prefix &&
                at.kind != OomType::Kind::Block &&
                at.kind != OomType::Kind::Tensor && at.kind != OomType::Kind::String &&
                at.kind != OomType::Kind::Error) {
                error(call->args[0].value->span,
                      "'exists(...)' expects a weight, prefix, tensor, or string, got " + at.to_string(),
                      "E033", "unsupported argument for exists()", "pass a weight (e.g. `a.output`), prefix, or tensor slot");
            }
            return OomType::scalar(OomType::Kind::Bool);
        }
        if (fn == "dim") {
            if (call->args.size() < 2 || call->args.size() > 3) {
                error(call->span,
                      "'dim(weight, axis, fallback?)' expects 2 or 3 arguments, got " + std::to_string(call->args.size()),
                      "E035", "wrong argument count", "example: `dim(b.attn_q, 1, 0)`");
                return OomType::scalar(OomType::Kind::Int);
            }
            OomType wt = check_expr(call->args[0].value);
            if (wt.kind != OomType::Kind::Weight && wt.kind != OomType::Kind::Error) {
                error(call->args[0].value->span,
                      "'dim(...)' first argument must be a weight, got " + wt.to_string(),
                      "E033", "expected weight", "pass a declared weight such as `b.attn_q`");
            }
            OomType ax = check_expr(call->args[1].value);
            if (ax.kind != OomType::Kind::Int && ax.kind != OomType::Kind::Error) {
                error(call->args[1].value->span,
                      "'dim(...)' axis must be int, got " + ax.to_string(),
                      "E033", "expected int axis", "pass axis `0` (in_features) or `1` (out_features)");
            }
            if (call->args.size() == 3) {
                (void)check_expr(call->args[2].value);
            }
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "sqrt") {
            if (call->args.size() != 1) {
                error(call->span, "'sqrt(x)' expects 1 argument", "E035", "wrong argument count", "example: `sqrt(a.head_dim)`");
            } else {
                (void)check_expr(call->args[0].value);
            }
            return OomType::scalar(OomType::Kind::Float);
        }
        if (fn == "max" || fn == "min") {
            if (call->args.size() != 2) {
                error(call->span, "'" + fn + "(a, b)' expects 2 arguments", "E035", "wrong argument count",
                      "example: `" + fn + "(1, a.n_head)`");
                return OomType::scalar(OomType::Kind::Int);
            }
            OomType a = check_expr(call->args[0].value);
            OomType b = check_expr(call->args[1].value);
            if (a.kind == OomType::Kind::Float || b.kind == OomType::Kind::Float) {
                return OomType::scalar(OomType::Kind::Float);
            }
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "float") {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Float);
        }
        if (fn == "int") {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "grid_b" || fn == "grid_t" || fn == "grid_h" || fn == "grid_w") {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "weight_tensor") {
            if (call->args.empty()) {
                error(call->span, "'weight_tensor(weight, reshape_dim?, scale?)' requires a weight argument",
                      "E035", "missing weight argument", "example: `let reg = weight_tensor(a.registers);`");
                return OomType::scalar(OomType::Kind::Error);
            }
            OomType wt = check_expr(call->args[0].value);
            std::optional<int64_t> rdim;
            std::optional<SymDim>  rdim_sym;
            for (size_t ai = 1; ai < call->args.size(); ++ai) {
                (void)check_expr(call->args[ai].value);
                if (call->args[ai].name == "reshape_dim" || (ai == 1 && call->args[ai].name.empty())) {
                    rdim = try_const_int(call->args[ai].value);
                    if (!rdim.has_value()) {
                        std::optional<int64_t> rc;
                        std::string rs = expr_to_sym(call->args[ai].value, &rc);
                        if (rc.has_value() && *rc > 0) {
                            rdim = rc;
                        } else if (!rs.empty() && rs != "_") {
                            rdim_sym = SymDim::symbol(rs);
                        }
                    }
                }
            }
            if (wt.kind == OomType::Kind::Error) return wt;
            if (wt.kind != OomType::Kind::Weight) {
                error(call->args[0].value->span,
                      "'weight_tensor(...)' expects a declared weight, got " + wt.to_string(),
                      "E033", "expected weight", "pass a weight declared in `fn arch`");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::vector<SymDim> odims;
            if (rdim.has_value() && *rdim > 0) {
                odims = {SymDim::unknown(), SymDim::constant(*rdim)};
            } else if (rdim_sym.has_value()) {
                odims = {SymDim::unknown(), *rdim_sym};
            } else if (wt.dims.size() >= 2) {
                odims = {SymDim::unknown(), wt.dims[0]};
            } else if (wt.dims.size() == 1) {
                odims = {SymDim::constant(1), wt.dims[0]};
            } else {
                odims = {SymDim::unknown(), SymDim::unknown()};
            }
            return OomType::tensor(is_float_dtype(wt.dtype) ? wt.dtype : DType::F32, std::move(odims));
        }
        if (fn == "uninit") {
            error(call->span,
                  "`uninit()` may only be used as the initializer of a typed `let mut x: T = uninit();`",
                  "E035",
                  "uninit() cannot be used inside an expression",
                  "write `let mut x: f32[B, _, D] = uninit();`");
            return OomType::scalar(OomType::Kind::Error);
        }

        // Check arguments so nested errors (e.g. unknown weight `a.fc1_w`) are still reported clearly!
        for (const auto& a : call->args) (void)check_expr(a.value);

        if (is_pipeline_only_op_name(fn) || imported_ops_.count(fn) || helper_fns_.count(fn) ||
            arch_blocks_.count(fn)) {
            error(call->span,
                  "Pipeline operator '" + fn + "' must be called with '>>', not as a standalone function",
                  "E034",
                  "missing '>>' pipeline operator",
                  "pipe the input tensor into '" + fn + "', e.g. `x >> " + fn + "(...)`");
            return OomType::scalar(OomType::Kind::Error);
        }

        std::vector<std::string> fn_cands = {"exists", "dim", "sqrt", "max", "min", "int", "float", "uninit"};
        if (in_train_) {
            fn_cands.insert(fn_cands.end(), {"dataset", "optimizer", "checkpoint", "train_spec"});
        }
        std::string sug = suggest_closest(fn, fn_cands);
        error(call->span,
              "Unknown function '" + fn + "'",
              "E034",
              "unrecognized function name",
              sug.empty()
                  ? (in_train_
                         ? "inside 'fn train', use `dataset(...)`, `optimizer(...)`, `checkpoint(...)`, or `train_spec(...)`"
                         : "built-in functions are: exists, dim, sqrt, max, min, int, float; tensor ops use `x >> op(...)`")
                  : ("did you mean '" + sug + "(...)'?"));
        return OomType::scalar(OomType::Kind::Error);
    }

    const NamedArg* find_arg(const ExprPtr& call, size_t pos, const std::string& name) const {
        for (const auto& a : call->args) {
            if (!a.name.empty() && a.name == name) return &a;
        }
        size_t p = 0;
        for (const auto& a : call->args) {
            if (a.name.empty()) {
                if (p == pos) return &a;
                ++p;
            }
        }
        return nullptr;
    }

    const BlockInstanceInfo* find_block_by_id(const std::string& block_id) const {
        if (auto it = arch_blocks_.find(block_id); it != arch_blocks_.end()) {
            return &it->second;
        }
        auto dot = block_id.find('.');
        if (dot != std::string::npos) {
            const std::string lname = block_id.substr(0, dot);
            const std::string bname = block_id.substr(dot + 1);
            if (auto lit = layer_blocks_.find(lname); lit != layer_blocks_.end()) {
                if (auto bit = lit->second.find(bname); bit != lit->second.end()) {
                    return &bit->second;
                }
            }
        }
        return nullptr;
    }

    OomType check_imported_block_call(const OomType&              in_ty,
                                      const ExprPtr&              call,
                                      const std::vector<OomType>& arg_tys,
                                      const ImportedOpInfo&       info,
                                      const BlockInstanceInfo*    block_inst,
                                      const std::string&          display_name) {
        // 1. Classify call arguments: prefix/layer/block, extra tensor args, and call-site scalar config overrides
        std::vector<OomType> extra_tensor_args;
        std::unordered_map<std::string, OomType> named_tensor_args;
        std::unordered_map<std::string, InheritedScalar> call_scalar_overrides;
        const bool has_layer_scope = (block_inst != nullptr && !block_inst->layer_name.empty());
        bool saw_prefix = false;

        for (size_t i = 0; i < call->args.size(); ++i) {
            const auto& a   = call->args[i];
            const auto& aty = arg_tys[i];
            if (a.name == "prefix" || a.name == "layer") {
                saw_prefix = true;
                if (aty.kind != OomType::Kind::String && aty.kind != OomType::Kind::Prefix &&
                    aty.kind != OomType::Kind::LayerRef && aty.kind != OomType::Kind::Int &&
                    aty.kind != OomType::Kind::Block && aty.kind != OomType::Kind::Error) {
                    error(a.value->span,
                          "Imported block '" + display_name + "' " + a.name +
                              "= argument must be a layer, block, layer index (int), prefix, or string, got " + aty.to_string(),
                          "E033", "invalid prefix argument",
                          "pass a layer reference like `b`, a loop index `l`, or a string prefix like `\"blk.0.\"`");
                }
            } else if (a.name.empty() && aty.kind == OomType::Kind::Block) {
                saw_prefix = true;
            } else if (a.name.empty() && !saw_prefix &&
                       (aty.kind == OomType::Kind::LayerRef || aty.kind == OomType::Kind::Prefix ||
                        aty.kind == OomType::Kind::String || aty.kind == OomType::Kind::Int)) {
                saw_prefix = true;
            } else if (a.name.empty()) {
                extra_tensor_args.push_back(aty);
            } else {
                bool matched_param = false;
                std::vector<std::string> pnames = {"prefix", "layer"};
                for (const auto& [pname, pty] : info.extra_tensor_params) {
                    pnames.push_back(pname);
                    if (pname == a.name) {
                        matched_param = true;
                        named_tensor_args[pname] = aty;
                        if (aty.kind != OomType::Kind::Tensor && aty.kind != OomType::Kind::Error) {
                            error(a.value->span,
                                  "Imported block '" + display_name + "' parameter '" + pname +
                                      "' expects tensor " + pty.to_string() + ", got " + aty.to_string(),
                                  "E033", "expected tensor", "pass a tensor of type " + pty.to_string());
                        }
                        break;
                    }
                }
                if (!matched_param) {
                    for (const auto& [ckey, cty] : info.cfg_keys) {
                        pnames.push_back(ckey);
                    }
                    auto ckit = info.cfg_keys.find(a.name);
                    if (ckit != info.cfg_keys.end()) {
                        matched_param = true;
                        const OomType& exp_cty = ckit->second;
                        const bool compat =
                            (aty.kind == OomType::Kind::Error || aty.kind == OomType::Kind::Unknown ||
                             aty.kind == exp_cty.kind ||
                             (exp_cty.kind == OomType::Kind::Float && aty.kind == OomType::Kind::Int));
                        if (!compat) {
                            error(a.value->span,
                                  "Imported block '" + display_name + "' config override '" + a.name +
                                      "' expects " + exp_cty.to_string() + ", got " + aty.to_string(),
                                  "E033", "config override type mismatch",
                                  "pass a value of type " + exp_cty.to_string() + " for '" + a.name + "='");
                        } else {
                            InheritedScalar ov;
                            ov.type = exp_cty;
                            if (exp_cty.kind == OomType::Kind::Int) {
                                std::optional<int64_t> cv;
                                std::string sym = expr_to_sym(a.value, &cv);
                                ov.const_int = cv;
                                ov.sym_expr  = cv.has_value() ? std::to_string(*cv) : sym;
                            } else if (exp_cty.kind == OomType::Kind::Float) {
                                ov.const_double = try_const_double(a.value);
                            } else if (exp_cty.kind == OomType::Kind::String) {
                                ov.const_str = try_const_str(a.value);
                            }
                            call_scalar_overrides[a.name] = std::move(ov);
                        }
                    }
                }
                if (!matched_param) {
                    std::string sug = suggest_closest(a.name, pnames);
                    error(a.name_span,
                          "Unknown named argument '" + a.name + "' for imported block '" + display_name + "'",
                          "E035", "unknown argument",
                          sug.empty() ? "check the signature of imported block '" + display_name + "'"
                                      : ("did you mean '" + sug + "'?"));
                }
            }
        }

        // 2. W002: warn on accidental weight/cache sharing inside a `for` loop
        if (!active_loop_vars_.empty() && info.has_weights_or_caches && !(saw_prefix || has_layer_scope)) {
            auto has_loop_ph = [&](const std::string& s) -> bool {
                if (s.find("{l}") != std::string::npos) return true;
                for (const auto& lv : active_loop_vars_) {
                    if (s.find("{" + lv + "}") != std::string::npos) return true;
                }
                return false;
            };
            bool block_has_loop_placeholder = false;
            if (block_inst && block_inst->decl) {
                if (has_loop_ph(block_inst->sub_prefix)) block_has_loop_placeholder = true;
                for (const auto& m : block_inst->decl->mapping) {
                    if (has_loop_ph(m.to)) {
                        block_has_loop_placeholder = true;
                        break;
                    }
                }
            }
            if (!block_has_loop_placeholder) {
                const std::string& inner_var = active_loop_vars_.back();
                warn(call->span,
                     "Imported block '" + display_name + "' declares weights/caches and is called inside 'for " +
                         inner_var + " in ...' with no layer/prefix argument and no '{" + inner_var +
                         "}'/'{l}' placeholder in mapping; all loop iterations will share the same weights",
                     "W002",
                     "loop iterations share identical weights/caches",
                     "declare the block inside a `layer` (and call `>> b." + display_name +
                         "()`), pass a prefix argument (`>> " + display_name + "(" + inner_var +
                         ")`), or include `{" + inner_var + "}` in the block's `mapping { ... }`");
            }
        }

        // 3. Instantiate submodule signature with call-site scalar overrides (priority 1 > parent arch > cfg > default)
        OomType                                      eff_sub_in    = info.input_type;
        OomType                                      eff_sub_ret   = info.return_type;
        std::vector<std::pair<std::string, OomType>> eff_extra_pts = info.extra_tensor_params;
        if (!call_scalar_overrides.empty()) {
            auto merged_scalars = effective_arch_scalars();
            for (const auto& [k, v] : call_scalar_overrides) {
                merged_scalars[k] = v;
            }
            auto next_stack = import_stack_;
            next_stack.push_back(info.resolved_id);
            TypeChecker inst_tc(info.sub_mod, info.sub_base_dir, std::move(next_stack), std::move(merged_scalars));
            TypeCheckResult inst_res = inst_tc.run();
            if (!inst_res.ok) {
                std::string first_msg = "type error with call-site overrides";
                for (const auto& d : inst_res.diagnostics) {
                    if (d.severity == Diagnostic::Severity::Error) {
                        first_msg = d.message;
                        break;
                    }
                }
                error(call->span,
                      "Imported block '" + display_name + "' failed type checking with call-site overrides: " + first_msg,
                      "E023", "override type error",
                      "verify the scalar override values match '" + info.path + "'");
            } else if (!inst_res.forward_tensor_params.empty() &&
                       inst_res.forward_return_type.kind == OomType::Kind::Tensor) {
                eff_sub_in  = inst_res.forward_tensor_params[0].second;
                eff_sub_ret = inst_res.forward_return_type;
                eff_extra_pts.clear();
                for (size_t k = 1; k < inst_res.forward_tensor_params.size(); ++k) {
                    eff_extra_pts.push_back(inst_res.forward_tensor_params[k]);
                }
            }
        }

        // 4. Match caller tensor against `eff_sub_in` (supporting leading-rank ellipsis `..` and float polymorphism)
        const bool float_poly_ok = (eff_sub_in.dtype == DType::F32 && is_float_dtype(in_ty.dtype));
        if (!float_poly_ok && in_ty.dtype != eff_sub_in.dtype && eff_sub_in.dtype != DType::UNKNOWN && in_ty.dtype != DType::UNKNOWN) {
            error(call->span,
                  "Imported block '" + display_name + "' expects input dtype " +
                      oom_dtype_str(eff_sub_in.dtype) + ", got " + oom_dtype_str(in_ty.dtype),
                  "E030", "input dtype mismatch",
                  "check the first tensor parameter of '" + info.path + "'");
        }

        const bool sub_in_ell = has_leading_ellipsis(eff_sub_in);
        const bool act_in_ell = has_leading_ellipsis(in_ty);
        std::vector<SymDim> captured_leading_dims;
        std::unordered_map<std::string, SymDim> dim_subst;

        auto match_dim_pair = [&](const SymDim& exp_d, const SymDim& act_d, size_t dim_label_idx) {
            if (exp_d.is_unknown || exp_d.is_ellipsis || act_d.is_ellipsis) return;
            if (exp_d.concrete.has_value()) {
                if (!sym_dims_compatible(exp_d, act_d)) {
                    error(call->span,
                          "Imported block '" + display_name + "' input dim " + std::to_string(dim_label_idx) +
                              " mismatch: expected " + exp_d.to_string() + ", got " + act_d.to_string(),
                          "E032", "input dim mismatch",
                          "ensure dim " + std::to_string(dim_label_idx) + " matches " + exp_d.to_string());
                }
            } else if (!exp_d.expr_str.empty()) {
                const bool shared_parent_arch_dim =
                    (res_.arch_members.count(exp_d.expr_str) > 0 &&
                     (info.arch_dim_names.count(exp_d.expr_str) > 0 || !call_scalar_overrides.empty()));
                if (shared_parent_arch_dim) {
                    if (!sym_dims_compatible(exp_d, act_d)) {
                        error(call->span,
                              "Imported block '" + display_name + "' input dim " + std::to_string(dim_label_idx) +
                                  " mismatch: expected " + exp_d.to_string() + ", got " + act_d.to_string(),
                              "E032", "input dim mismatch",
                              "ensure dim " + std::to_string(dim_label_idx) + " matches " + exp_d.to_string());
                    }
                    dim_subst[exp_d.expr_str] = act_d;
                } else {
                    auto sit = dim_subst.find(exp_d.expr_str);
                    if (sit == dim_subst.end()) {
                        dim_subst[exp_d.expr_str] = act_d;
                    } else if (!sym_dims_compatible(sit->second, act_d)) {
                        error(call->span,
                              "Imported block '" + display_name + "' symbolic dim '" + exp_d.expr_str +
                                  "' mismatch: " + sit->second.to_string() + " vs " + act_d.to_string(),
                              "E032", "symbolic dim mismatch",
                              "ensure repeated symbolic dimensions agree");
                    }
                }
            }
        };

        if (sub_in_ell) {
            const size_t tail_len  = eff_sub_in.dims.size() - 1;
            const size_t act_fixed = act_in_ell ? (in_ty.dims.size() - 1) : in_ty.dims.size();
            if (act_fixed < tail_len) {
                error(call->span,
                      "Imported block '" + display_name + "' expects at least " +
                          std::to_string(tail_len) + "D input (" + eff_sub_in.to_string() +
                          "), got " + std::to_string(act_fixed) + "D (" + in_ty.to_string() + ")",
                      "E031", "input rank mismatch",
                      "match the trailing dimensions expected by '" + info.path + "'");
            } else {
                const size_t lead_len = in_ty.dims.size() - tail_len;
                captured_leading_dims.assign(in_ty.dims.begin(), in_ty.dims.begin() + static_cast<ptrdiff_t>(lead_len));
                for (size_t k = 0; k < tail_len; ++k) {
                    match_dim_pair(eff_sub_in.dims[1 + k], in_ty.dims[lead_len + k], lead_len + k);
                }
            }
        } else if (act_in_ell) {
            const size_t act_tail = in_ty.dims.size() - 1;
            if (act_tail > eff_sub_in.dims.size()) {
                error(call->span,
                      "Imported block '" + display_name + "' expects " +
                          std::to_string(eff_sub_in.dims.size()) + "D input (" + eff_sub_in.to_string() +
                          "), got " + in_ty.to_string(),
                      "E031", "input rank mismatch",
                      "match the input tensor rank expected by '" + info.path + "'");
            } else {
                for (size_t k = 0; k < act_tail; ++k) {
                    const size_t ei = eff_sub_in.dims.size() - act_tail + k;
                    match_dim_pair(eff_sub_in.dims[ei], in_ty.dims[1 + k], ei);
                }
            }
        } else {
            if (in_ty.dims.size() != eff_sub_in.dims.size()) {
                error(call->span,
                      "Imported block '" + display_name + "' expects " +
                          std::to_string(eff_sub_in.dims.size()) + "D input (" + eff_sub_in.to_string() +
                          "), got " + std::to_string(in_ty.dims.size()) + "D (" + in_ty.to_string() + ")",
                      "E031", "input rank mismatch",
                      "match the input tensor rank expected by '" + info.path + "'");
            }
            const size_t min_rank = std::min(in_ty.dims.size(), eff_sub_in.dims.size());
            for (size_t d = 0; d < min_rank; ++d) {
                match_dim_pair(eff_sub_in.dims[d], in_ty.dims[d], d);
            }
        }

        // 5. Validate extra tensor arguments (positional + named)
        if (extra_tensor_args.size() > eff_extra_pts.size()) {
            error(call->span,
                  "Too many positional tensor arguments for imported block '" + display_name +
                      "' (expected " + std::to_string(eff_extra_pts.size()) +
                      ", got " + std::to_string(extra_tensor_args.size()) + ")",
                  "E035", "too many arguments",
                  "remove extra positional arguments");
        } else {
            auto check_extra_tensor = [&](const OomType& act, const OomType& exp, const std::string& label) {
                if (act.kind != OomType::Kind::Tensor && act.kind != OomType::Kind::Error) {
                    error(call->span,
                          "Imported block '" + display_name + "' " + label +
                              " expects tensor " + exp.to_string() + ", got " + act.to_string(),
                          "E033", "expected tensor", "pass a tensor matching " + exp.to_string());
                } else if (act.kind == OomType::Kind::Tensor) {
                    const bool exp_ell = has_leading_ellipsis(exp);
                    const bool act_ell = has_leading_ellipsis(act);
                    if (!exp_ell && !act_ell && act.dims.size() != exp.dims.size()) {
                        error(call->span,
                              "Imported block '" + display_name + "' " + label +
                                  " rank mismatch: expected " + exp.to_string() + ", got " + act.to_string(),
                              "E031", "argument rank mismatch", "pass a " + std::to_string(exp.dims.size()) + "D tensor");
                    } else if (exp_ell && !act_ell && act.dims.size() < exp.dims.size() - 1) {
                        error(call->span,
                              "Imported block '" + display_name + "' " + label +
                                  " rank mismatch: expected " + exp.to_string() + ", got " + act.to_string(),
                              "E031", "argument rank mismatch",
                              "pass a tensor with at least " + std::to_string(exp.dims.size() - 1) + " dimensions");
                    }
                }
            };
            for (size_t i = 0; i < extra_tensor_args.size(); ++i) {
                check_extra_tensor(extra_tensor_args[i], eff_extra_pts[i].second,
                                   "argument " + std::to_string(i + 1));
            }
            for (const auto& [pname, pty] : eff_extra_pts) {
                auto nit = named_tensor_args.find(pname);
                if (nit != named_tensor_args.end()) {
                    check_extra_tensor(nit->second, pty, "parameter '" + pname + "'");
                }
            }
        }

        // 6. Reconstruct concrete output tensor type (expanding leading `..` with captured leading dims!)
        std::vector<SymDim> out_dims;
        const bool sub_ret_ell = has_leading_ellipsis(eff_sub_ret);
        size_t ret_start = 0;
        if (sub_ret_ell) {
            ret_start = 1;
            if (sub_in_ell) {
                out_dims.insert(out_dims.end(), captured_leading_dims.begin(), captured_leading_dims.end());
            } else {
                out_dims.push_back(SymDim::ellipsis());
            }
        }
        for (size_t k = ret_start; k < eff_sub_ret.dims.size(); ++k) {
            const auto& od = eff_sub_ret.dims[k];
            if (od.is_unknown || od.concrete.has_value() || od.is_ellipsis) {
                out_dims.push_back(od);
            } else if (auto sit = dim_subst.find(od.expr_str); sit != dim_subst.end()) {
                out_dims.push_back(sit->second);
            } else if (res_.arch_members.count(od.expr_str) || free_dim_symbols_.count(od.expr_str)) {
                out_dims.push_back(od);
            } else {
                out_dims.push_back(SymDim::unknown());
            }
        }
        const DType resolved_dt =
            (eff_sub_in.dtype == DType::F32 && eff_sub_ret.dtype == DType::F32 && is_float_dtype(in_ty.dtype))
                ? in_ty.dtype
                : eff_sub_ret.dtype;
        OomType resolved_out = OomType::tensor(resolved_dt, std::move(out_dims));
        if (call->lhs) {
            std::string hover_md = block_inst ? block_inst->hover_md
                                              : ("```oom\n" + info.doc.signature + "\n```\n" + info.doc.summary);
            if (sub_in_ell || sub_ret_ell || !call_scalar_overrides.empty()) {
                hover_md += "\n\nResolved: `" + in_ty.to_string() + " >> " + display_name + "(...) -> " +
                            resolved_out.to_string() + "`";
            }
            add_hover(call->lhs->span, hover_md);
        }
        return resolved_out;
    }

    OomType check_pipe_op(const OomType& in_ty, const ExprPtr& call) {
        // Member pipe call: `x >> b.swiglu_ffn(...)` / `x >> b.ffn(...)` / `x >> a.ffn(...)`
        if (call->lhs && call->lhs->kind == Expr::Kind::Member) {
            OomType base = check_expr(call->lhs->lhs);
            const std::string& mem = call->lhs->str_val;
            std::vector<OomType> arg_tys;
            arg_tys.reserve(call->args.size());
            for (const auto& a : call->args) arg_tys.push_back(check_expr(a.value));

            if (in_ty.kind == OomType::Kind::Error || base.kind == OomType::Kind::Error) {
                return OomType::scalar(OomType::Kind::Error);
            }
            if (in_ty.kind != OomType::Kind::Tensor) {
                error(call->span,
                      "Block '" + mem + "' requires a tensor input on LHS of '>>', got " + in_ty.to_string(),
                      "E033",
                      "LHS of '>>' is " + in_ty.to_string() + ", expected tensor",
                      "pipe a tensor variable into `." + mem + "(...)`");
                return OomType::scalar(OomType::Kind::Error);
            }

            if (base.kind == OomType::Kind::Arch) {
                auto bit = arch_blocks_.find(mem);
                if (bit == arch_blocks_.end()) {
                    if (auto mit = res_.arch_members.find(mem); mit != res_.arch_members.end()) {
                        error(call->lhs->span,
                              "Arch member '" + mem + "' has type " + mit->second.type.to_string() +
                                  " and is not a callable 'block'",
                              "E034",
                              "not a callable block",
                              "only `block` declarations in 'fn arch' can be invoked as `x >> a.<block>()`");
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    std::vector<std::string> bnames;
                    for (const auto& kv : arch_blocks_) bnames.push_back(kv.first);
                    std::string sug = suggest_closest(mem, bnames);
                    error(call->lhs->span,
                          "Architecture has no block '" + mem + "'",
                          "E026",
                          "unknown arch block",
                          sug.empty()
                              ? ("declare `block " + mem + ": <alias>;` inside 'fn arch'")
                              : ("did you mean `a." + sug + "()`?"));
                    return OomType::scalar(OomType::Kind::Error);
                }
                const auto& binfo = bit->second;
                add_ref(call->lhs->span, binfo.symbol_idx, /*is_member_ref=*/true);
                auto iit = imported_ops_.find(binfo.import_alias);
                if (iit == imported_ops_.end()) return OomType::scalar(OomType::Kind::Error);
                return check_imported_block_call(in_ty, call, arg_tys, iit->second, &binfo, "a." + mem);
            }

            if (base.kind == OomType::Kind::LayerRef) {
                const BlockInstanceInfo* binfo = nullptr;
                if (base.ref_name.empty()) {
                    for (const auto& [lname, bmap] : layer_blocks_) {
                        if (auto bit = bmap.find(mem); bit != bmap.end()) {
                            binfo = &bit->second;
                            break;
                        }
                    }
                } else if (auto lit = layer_blocks_.find(base.ref_name); lit != layer_blocks_.end()) {
                    if (auto bit = lit->second.find(mem); bit != lit->second.end()) {
                        binfo = &bit->second;
                    }
                }
                if (!binfo) {
                    if (!base.ref_name.empty() && layer_member_sym_idx_[base.ref_name].count(mem) > 0) {
                        error(call->lhs->span,
                              "Layer member '" + base.ref_name + "." + mem + "' is not a callable 'block'",
                              "E034",
                              "not a callable block",
                              "only `block` declarations inside `layer " + base.ref_name + "` can be invoked as `x >> b." + mem + "()`");
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    std::vector<std::string> bnames;
                    if (auto lit = layer_blocks_.find(base.ref_name); lit != layer_blocks_.end()) {
                        for (const auto& kv : lit->second) bnames.push_back(kv.first);
                    }
                    std::string sug = suggest_closest(mem, bnames);
                    error(call->lhs->span,
                          "Layer '" + base.ref_name + "' has no block '" + mem + "'",
                          "E026",
                          "unknown layer block",
                          sug.empty()
                              ? ("declare `block " + mem + ";` inside `layer " + base.ref_name + "[...](...) { ... }`")
                              : ("did you mean `b." + sug + "()`?"));
                    return OomType::scalar(OomType::Kind::Error);
                }
                add_ref(call->lhs->span, binfo->symbol_idx, /*is_member_ref=*/true);
                auto iit = imported_ops_.find(binfo->import_alias);
                if (iit == imported_ops_.end()) return OomType::scalar(OomType::Kind::Error);
                return check_imported_block_call(in_ty, call, arg_tys, iit->second, binfo, "b." + mem);
            }

            error(call->span,
                  "Cannot pipe into member call '." + mem + "()' on type " + base.to_string(),
                  "E034",
                  "unsupported member pipe target",
                  "member pipe calls are supported on `Arch` (`a.<block>()`) and `Layer` (`b.<block>()`) blocks");
            return OomType::scalar(OomType::Kind::Error);
        }

        const std::string& op = call->str_val;

        for (const auto& doc : oom_builtin_op_docs()) {
            if (doc.name == op && call->lhs) {
                add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                break;
            }
        }

        if (in_ty.kind == OomType::Kind::Error) {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return in_ty;
        }
        if (in_ty.kind != OomType::Kind::Tensor) {
            error(call->span,
                  "Operator '" + op + "' requires a tensor input on LHS of '>>', got " + in_ty.to_string(),
                  "E033",
                  "LHS of '>>' is " + in_ty.to_string() + ", expected tensor",
                  "pipe a tensor variable (e.g. `x` or `tokens`) into `" + op + "(...)`");
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Error);
        }

        std::vector<OomType> arg_tys;
        arg_tys.reserve(call->args.size());
        for (const auto& a : call->args) arg_tys.push_back(check_expr(a.value));

        auto arg_ty_for = [&](size_t pos, const std::string& name) -> std::optional<OomType> {
            for (size_t i = 0; i < call->args.size(); ++i) {
                if (!call->args[i].name.empty() && call->args[i].name == name) return arg_tys[i];
            }
            size_t p = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                if (call->args[i].name.empty()) {
                    if (p == pos) return arg_tys[i];
                    ++p;
                }
            }
            return std::nullopt;
        };

        auto compute_float_dt = [&](DType dt) {
            return is_float_dtype(dt) ? dt : DType::F32;
        };

        if (op == "embedding") {
            if (!is_int_dtype(in_ty.dtype)) {
                error(call->span,
                      "embedding() expects integer token tensor (i32/i64), got " + in_ty.to_string(),
                      "E030",
                      "expected i32/i64 token IDs, found " + oom_dtype_str(in_ty.dtype),
                      "declare the input tensor as `tokens: i32[B, L]` when using `embedding()`");
            }
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight) {
                if (!wt.has_value() || wt->kind != OomType::Kind::Error) {
                    error(call->span,
                          "embedding() requires a weight argument of shape [D, V]",
                          "E035",
                          "missing or invalid embedding weight",
                          "pass a 2D weight declared in 'fn arch', e.g. `tokens >> embedding(a.token_embd)`");
                }
                return OomType::scalar(OomType::Kind::Error);
            }
            if (wt->dims.size() != 2) {
                error(call->span,
                      "embedding() weight must be 2D [D, V], got " + wt->to_string(),
                      "E031",
                      "expected 2D weight [n_embd, n_vocab]",
                      "declare the embedding table as `f32[n_embd, n_vocab]` in 'fn arch'");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            out_dims.push_back(wt->dims[0]);
            return OomType::tensor(DType::F32, std::move(out_dims));
        }

        if (op == "linear") {
            if (!is_float_dtype(in_ty.dtype)) {
                error(call->span,
                      "linear() expects floating-point tensor input, got " + in_ty.to_string(),
                      "E030",
                      "expected f32/f16/bf16 tensor",
                      "convert integer token IDs to embeddings first with `>> embedding(a.token_embd)`");
            }
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight) {
                if (!wt.has_value() || wt->kind != OomType::Kind::Error) {
                    error(call->span,
                          "linear() requires a weight argument of shape [In, Out]",
                          "E035",
                          "expected 2D weight argument",
                          "pass a weight declared in 'fn arch', e.g. `x >> linear(a.w1, a.b1)`");
                }
                return OomType::scalar(OomType::Kind::Error);
            }
            if (wt->dims.size() != 2) {
                error(call->span,
                      "linear() weight must be 2D [In, Out], got " + wt->to_string(),
                      "E031",
                      "expected 2D weight [In, Out]",
                      "llmoo linear weights use [in_features, out_features] layout");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (!in_ty.dims.empty() && !in_ty.dims.back().is_ellipsis &&
                !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                error(call->span,
                      "linear() input feature dim mismatch: input has " + in_ty.dims.back().to_string() +
                          ", but weight '" + wt->ref_name + "' expects " + wt->dims[0].to_string(),
                      "E032",
                      "input last dim " + in_ty.dims.back().to_string() + " != weight dim[0] " + wt->dims[0].to_string(),
                      "ensure weight '" + wt->ref_name + "' has shape [" + in_ty.dims.back().to_string() + ", " +
                          wt->dims[1].to_string() + "] or project the input tensor first");
            }
            if (auto bt = arg_ty_for(1, "bias"); bt.has_value() && bt->kind != OomType::Kind::Error) {
                if (bt->kind != OomType::Kind::Weight || bt->dims.size() != 1) {
                    error(call->span,
                          "linear() bias must be a 1D weight [Out], got " + bt->to_string(),
                          "E031",
                          "expected 1D bias weight",
                          "declare bias as `weight b(\"...\"): f32[" + wt->dims[1].to_string() + "];`");
                } else if (!sym_dims_compatible(bt->dims[0], wt->dims[1])) {
                    error(call->span,
                          "linear() bias dim mismatch: bias has " + bt->dims[0].to_string() +
                              ", weight output is " + wt->dims[1].to_string(),
                          "E032",
                          "bias dim " + bt->dims[0].to_string() + " != weight out_features " + wt->dims[1].to_string(),
                          "change bias dimension to " + wt->dims[1].to_string());
                }
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                if (out_dims.back().is_ellipsis) out_dims.push_back(wt->dims[1]);
                else out_dims.back() = wt->dims[1];
            }
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "rmsnorm") {
            if (auto wt = arg_ty_for(0, "weight"); wt.has_value() && wt->kind != OomType::Kind::Error) {
                if (wt->kind != OomType::Kind::Weight || wt->dims.size() != 1) {
                    error(call->span,
                          "rmsnorm() weight must be a 1D weight, got " + wt->to_string(),
                          "E031",
                          "expected 1D weight [D]",
                          "declare norm weight as `f32[n_embd]` (or `f32[head_dim]` for QK-norm)");
                }
            }
            return in_ty;
        }

        if (op == "layernorm") {
            if (auto wt = arg_ty_for(0, "weight"); wt.has_value() && wt->kind != OomType::Kind::Error) {
                if (wt->kind != OomType::Kind::Weight || wt->dims.size() != 1) {
                    error(call->span,
                          "layernorm() weight must be a 1D weight, got " + wt->to_string(),
                          "E031",
                          "expected 1D scale weight",
                          "example: `x >> layernorm(a.norm_w, a.norm_b)` or weightless `x >> layernorm(eps=1e-6)`");
                } else if (!in_ty.dims.empty() && !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                    error(call->span,
                          "layernorm() dim mismatch: input " + in_ty.dims.back().to_string() +
                              " vs weight " + wt->dims[0].to_string(),
                          "E032",
                          "feature dim mismatch",
                          "match the layernorm weight dimension to " + in_ty.dims.back().to_string());
                }
            }
            if (auto bt = arg_ty_for(1, "bias"); bt.has_value() && bt->kind != OomType::Kind::Error) {
                if (bt->kind != OomType::Kind::Weight || bt->dims.size() != 1) {
                    error(call->span,
                          "layernorm() bias must be a 1D weight",
                          "E031",
                          "expected 1D bias weight",
                          "declare layernorm bias as `f32[" + in_ty.dims.back().to_string() + "]`");
                }
            }
            return in_ty;
        }

        if (op == "rope_neox" || op == "rope_2d" || op == "rope_3d") {
            return in_ty;
        }

        if (op == "cache_append" || op == "cache_ring" || op == "cache_set") {
            const bool suppress_causal_lm_kv =
                (op == "cache_append") && is_autoregressive_causal_lm_transformer();
            if (mod_.train_fn.present && !suppress_causal_lm_kv) {
                warn(call->span,
                     "Inference-only stateful cache op '" + op + "()' is used in 'fn forward' while 'fn train' is defined",
                     "W001",
                     "stateful cache op cannot be differentiated across training batches",
                     "remove '" + op + "()' for training-only models, or guard KV caching behind a config flag (e.g. `if !cfg.bool(\"training\", false)`) so batched training bypasses stateful caches");
            }
            auto ct = arg_ty_for(0, "cache");
            if (!ct.has_value() || ct->kind != OomType::Kind::Cache) {
                if (!ct.has_value() || ct->kind != OomType::Kind::Error) {
                    error(call->span,
                          op + "() requires a declared cache variable from 'fn arch'",
                          "E035",
                          "expected declared cache variable",
                          "declare a cache in 'fn arch' (e.g. `cache k_cache: Append<f16>[0, kv_dim];`) and pass `a.k_cache`");
                }
                return OomType::scalar(OomType::Kind::Error);
            }
            CacheMode expected_mode = (op == "cache_append") ? CacheMode::Append
                                    : (op == "cache_ring")   ? CacheMode::Ring
                                                             : CacheMode::Set;
            if (ct->cache_mode != expected_mode) {
                std::string right_op = (ct->cache_mode == CacheMode::Append) ? "cache_append"
                                     : (ct->cache_mode == CacheMode::Ring)   ? "cache_ring"
                                                                             : "cache_set";
                error(call->span,
                      op + "() used on cache '" + ct->ref_name + "' declared with mode " +
                          std::string(cache_mode_name(ct->cache_mode)),
                      "E036",
                      "cache mode mismatch",
                      "use `" + right_op + "(a." + ct->ref_name + ")` or change the cache mode in 'fn arch' to `" +
                          std::string(cache_mode_name(expected_mode)) + "`");
            }
            if (ct->dims.size() >= 2 && !in_ty.dims.empty() &&
                !sym_dims_compatible(ct->dims[1], in_ty.dims.back())) {
                error(call->span,
                      op + "() feature dim mismatch: input " + in_ty.dims.back().to_string() +
                          " vs cache '" + ct->ref_name + "' dim " + ct->dims[1].to_string(),
                      "E032",
                      "input dim " + in_ty.dims.back().to_string() + " != cache dim " + ct->dims[1].to_string(),
                      "update cache '" + ct->ref_name + "' feature dim in 'fn arch' to " + in_ty.dims.back().to_string());
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && op != "cache_set") {
                out_dims[out_dims.size() - 2] = SymDim::unknown(); // L_cache
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "gqa_attention" || op == "bidir_attention" || op == "cross_attention") {
            auto kt = arg_ty_for(0, "k");
            auto vt = arg_ty_for(1, "v");
            if (!kt.has_value() || kt->kind != OomType::Kind::Tensor ||
                !vt.has_value() || vt->kind != OomType::Kind::Tensor) {
                error(call->span,
                      op + "(k, v) requires tensor K and V arguments",
                      "E035",
                      "missing or non-tensor K/V arguments",
                      "example: `q >> " + op + "(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (!has_leading_ellipsis(in_ty) && !has_leading_ellipsis(*kt) && !has_leading_ellipsis(*vt) &&
                (kt->dims.size() != in_ty.dims.size() || vt->dims.size() != in_ty.dims.size())) {
                error(call->span,
                      op + "(k, v) Q/K/V tensor ranks must match (Q is " + std::to_string(in_ty.dims.size()) +
                          "D, K is " + std::to_string(kt->dims.size()) + "D, V is " + std::to_string(vt->dims.size()) + "D)",
                      "E031",
                      "Q/K/V rank mismatch",
                      "ensure Q, K, and V are all 3D tensors [B, L, D]");
            }
            return in_ty;
        }

        if (op == "cascade_gqa_attention") {
            auto pk = arg_ty_for(0, "prefix_k");
            auto pv = arg_ty_for(1, "prefix_v");
            auto sk = arg_ty_for(2, "suffix_k");
            auto sv = arg_ty_for(3, "suffix_v");
            if (!pk || pk->kind != OomType::Kind::Cache || !pv || pv->kind != OomType::Kind::Cache ||
                !sk || sk->kind != OomType::Kind::Tensor || !sv || sv->kind != OomType::Kind::Tensor) {
                error(call->span,
                      "cascade_gqa_attention(prefix_k, prefix_v, suffix_k, suffix_v) invalid arguments",
                      "E035",
                      "expected (Cache, Cache, Tensor, Tensor)",
                      "pass prefix K/V caches and suffix K/V tensors");
            }
            return in_ty;
        }

        if (op == "add" || op == "mul" || op == "sub" || op == "div" || op == "maximum" || op == "minimum") {
            auto ot = arg_ty_for(0, "other");
            if (!ot.has_value()) {
                error(call->span,
                      op + "() requires an operand argument 'other'",
                      "E035", "missing argument", "example: `x >> " + op + "(other)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (ot->kind == OomType::Kind::Error) return OomType::scalar(OomType::Kind::Error);
            if (ot->kind == OomType::Kind::Tensor) {
                return broadcast_tensor_types(in_ty, *ot, call->span, op + "()");
            }
            if (ot->kind == OomType::Kind::Weight) {
                return check_tensor_weight_broadcast(in_ty, *ot, call->span, op + "()");
            }
            if ((op == "add" || op == "sub" || op == "mul" || op == "div") && is_numeric_type(*ot)) {
                return in_ty;
            }
            error(call->span,
                  op + "() expects a tensor, 1D weight, or scalar operand, got " + ot->to_string(),
                  "E033", "invalid operand type", "pass a compatible tensor or 1D weight to `" + op + "(...)`");
            return OomType::scalar(OomType::Kind::Error);
        }

        if (op == "swiglu" || op == "geglu") {
            auto ot = arg_ty_for(0, "gate");
            if (!ot.has_value() || ot->kind != OomType::Kind::Tensor) {
                if (!ot.has_value() || ot->kind != OomType::Kind::Error) {
                    error(call->span,
                          op + "() requires a tensor argument 'gate'",
                          "E035",
                          "expected tensor argument",
                          "example: `x >> " + op + "(gate)`");
                }
                return OomType::scalar(OomType::Kind::Error);
            }
            tensors_compatible(in_ty, *ot, call->span, op + "()");
            return OomType::tensor(in_ty.dtype, unify_tensor_dims(in_ty, *ot));
        }

        if (op == "relu" || op == "gelu" || op == "silu" || op == "sigmoid" ||
            op == "tanh" || op == "exp" || op == "log" || op == "sqrt" || op == "rsqrt" ||
            op == "sqr" || op == "square" || op == "abs" || op == "neg" ||
            op == "cos" || op == "sin" || op == "softplus" ||
            op == "l2_norm") {
            return in_ty;
        }

        if (op == "clamp") {
            if (auto mn = arg_ty_for(0, "min"); mn.has_value() && !is_numeric_type(*mn) && mn->kind != OomType::Kind::Error) {
                error(call->span, "clamp() 'min' must be int or float, got " + mn->to_string(),
                      "E033", "expected numeric min", "example: `x >> clamp(-1.0, 1.0)`");
            }
            if (auto mx = arg_ty_for(1, "max"); mx.has_value() && !is_numeric_type(*mx) && mx->kind != OomType::Kind::Error) {
                error(call->span, "clamp() 'max' must be int or float, got " + mx->to_string(),
                      "E033", "expected numeric max", "example: `x >> clamp(-1.0, 1.0)`");
            }
            return in_ty;
        }

        if (op == "add_scalar") {
            auto vt = arg_ty_for(0, "val");
            if (!vt.has_value()) vt = arg_ty_for(0, "scalar");
            if (!vt.has_value() || (!is_numeric_type(*vt) && vt->kind != OomType::Kind::Error)) {
                error(call->span,
                      "add_scalar() requires a numeric scalar argument",
                      "E035", "expected int or float scalar", "example: `x >> add_scalar(1e-5)`");
            }
            return in_ty;
        }

        if (op == "reduce_mean" || op == "reduce_sum" || op == "reduce_max") {
            int64_t axis = -1;
            bool keepdim = true;
            if (const NamedArg* aa = find_arg(call, 0, "axis")) {
                if (auto av = try_const_int(aa->value)) axis = *av;
            }
            if (const NamedArg* ka = find_arg(call, 1, "keepdim")) {
                if (ka->value && ka->value->kind == Expr::Kind::BoolLit) keepdim = ka->value->bool_val;
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                const bool ell = has_leading_ellipsis(in_ty);
                const int64_t r = static_cast<int64_t>(out_dims.size());
                int64_t idx = (axis < 0) ? (r + axis) : axis;
                if (ell && axis >= 0) {
                    // With leading ellipsis, positive axis cannot resolve statically; keep trailing unknown
                    return OomType::tensor(in_ty.dtype, out_dims);
                }
                const int64_t min_idx = ell ? 1 : 0;
                if (idx < min_idx || idx >= r) {
                    error(call->span,
                          op + "() axis " + std::to_string(axis) + " out of range for " + in_ty.to_string(),
                          "E037", "axis out of range", "use axis=-1 for the last feature dimension");
                } else if (keepdim) {
                    out_dims[static_cast<size_t>(idx)] = SymDim::constant(1);
                } else {
                    out_dims.erase(out_dims.begin() + static_cast<ptrdiff_t>(idx));
                    if (out_dims.empty()) out_dims.push_back(SymDim::constant(1));
                }
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "softmax") {
            if (const NamedArg* aa = find_arg(call, 0, "axis")) {
                if (auto av = try_const_int(aa->value); av.has_value() && !has_leading_ellipsis(in_ty)) {
                    const int64_t r = static_cast<int64_t>(in_ty.dims.size());
                    const int64_t idx = (*av < 0) ? (r + *av) : *av;
                    if (idx < 0 || idx >= r) {
                        error(aa->value->span,
                              "softmax() axis " + std::to_string(*av) + " out of range for rank " + std::to_string(r),
                              "E037", "axis out of range", "use axis=-1");
                    }
                }
            }
            return in_ty;
        }

        if (op == "matmul") {
            auto bt = arg_ty_for(0, "other");
            if (!bt.has_value() || bt->kind != OomType::Kind::Tensor) {
                if (!bt.has_value() || bt->kind != OomType::Kind::Error) {
                    error(call->span,
                          "matmul() requires a tensor right-hand operand",
                          "E035", "expected tensor", "example: `q >> matmul(k, transpose_b=true)`");
                }
                return OomType::scalar(OomType::Kind::Error);
            }
            bool transpose_b = false;
            if (const NamedArg* tb = find_arg(call, 1, "transpose_b")) {
                if (tb->value && tb->value->kind == Expr::Kind::BoolLit) transpose_b = tb->value->bool_val;
            }
            const size_t a_fixed = has_leading_ellipsis(in_ty) ? (in_ty.dims.size() - 1) : in_ty.dims.size();
            const size_t b_fixed = has_leading_ellipsis(*bt) ? (bt->dims.size() - 1) : bt->dims.size();
            if (a_fixed < 2 || b_fixed < 2) {
                error(call->span,
                      "matmul() requires at least 2D tensors [.., M, K] and [.., K, N], got " +
                          in_ty.to_string() + " and " + bt->to_string(),
                      "E031", "expected >= 2D tensors", "ensure both matmul operands have rank >= 2");
                return OomType::scalar(OomType::Kind::Error);
            }
            const SymDim& m_dim  = in_ty.dims[in_ty.dims.size() - 2];
            const SymDim& k1_dim = in_ty.dims[in_ty.dims.size() - 1];
            const SymDim& k2_dim = transpose_b ? bt->dims[bt->dims.size() - 1] : bt->dims[bt->dims.size() - 2];
            const SymDim& n_dim  = transpose_b ? bt->dims[bt->dims.size() - 2] : bt->dims[bt->dims.size() - 1];
            if (!sym_dims_compatible(k1_dim, k2_dim)) {
                error(call->span,
                      "matmul() inner contraction dim mismatch: LHS K=" + k1_dim.to_string() +
                          " vs RHS K=" + k2_dim.to_string() +
                          (transpose_b ? " (transpose_b=true)" : ""),
                      "E032", "inner dim mismatch",
                      "ensure LHS last dim matches RHS contracting dim (or set transpose_b=true)");
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            out_dims[out_dims.size() - 2] = m_dim;
            out_dims[out_dims.size() - 1] = n_dim;
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "concat") {
            auto ot = arg_ty_for(0, "other");
            if (!ot.has_value() || ot->kind != OomType::Kind::Tensor) {
                if (!ot.has_value() || ot->kind != OomType::Kind::Error) {
                    error(call->span,
                          "concat() requires a tensor operand",
                          "E035", "expected tensor", "example: `a >> concat(b, axis=-1)`");
                }
                return OomType::scalar(OomType::Kind::Error);
            }
            auto t3 = arg_ty_for(1, "third");
            const bool has_third_tensor = (t3.has_value() && t3->kind == OomType::Kind::Tensor);
            int64_t axis = -1;
            const NamedArg* aa = find_arg(call, -1, "axis");
            if (!aa && !has_third_tensor) aa = find_arg(call, 1, "axis");
            if (aa) {
                if (auto av = try_const_int(aa->value)) axis = *av;
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            auto merge_concat_dim = [&](const std::vector<SymDim>& rhs_dims) {
                if (!out_dims.empty() && !rhs_dims.empty()) {
                    const int64_t r = static_cast<int64_t>(out_dims.size());
                    const int64_t idx = (axis < 0) ? (r + axis) : axis;
                    const int64_t r2 = static_cast<int64_t>(rhs_dims.size());
                    const int64_t idx2 = (axis < 0) ? (r2 + axis) : axis;
                    if (idx >= 0 && idx < r && idx2 >= 0 && idx2 < r2) {
                        const SymDim& d1 = out_dims[static_cast<size_t>(idx)];
                        const SymDim& d2 = rhs_dims[static_cast<size_t>(idx2)];
                        if (d1.concrete.has_value() && d2.concrete.has_value()) {
                            out_dims[static_cast<size_t>(idx)] = SymDim::constant(*d1.concrete + *d2.concrete);
                        } else if (!d1.is_unknown && !d2.is_unknown && !d1.is_ellipsis && !d2.is_ellipsis) {
                            out_dims[static_cast<size_t>(idx)] = SymDim::symbol(d1.to_string() + " + " + d2.to_string());
                        } else {
                            out_dims[static_cast<size_t>(idx)] = SymDim::unknown();
                        }
                    }
                }
            };
            merge_concat_dim(ot->dims);
            if (has_third_tensor) merge_concat_dim(t3->dims);
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "reshape") {
            const NamedArg* da = find_arg(call, 0, "dim");
            if (!da) da = find_arg(call, 0, "dims");
            if (!da) da = find_arg(call, 0, "shape");
            if (!da) {
                error(call->span, "reshape(dim | dims) requires target dimension or shape list",
                      "E035", "missing dim argument", "example: `x >> reshape(a.head_dim)` or `x >> reshape([0, H, hd])`");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (da->value && da->value->kind == Expr::Kind::ListLit) {
                std::vector<SymDim> out_dims;
                const bool preserve_lead = (!da->value->elements.empty() &&
                                            try_const_int(da->value->elements[0]) == std::optional<int64_t>(0));
                if (preserve_lead) {
                    out_dims.push_back(SymDim::ellipsis());
                }
                for (size_t ei = preserve_lead ? 1 : 0; ei < da->value->elements.size(); ++ei) {
                    std::optional<int64_t> dc;
                    std::string ds = expr_to_sym(da->value->elements[ei], &dc);
                    if (dc.has_value()) {
                        out_dims.push_back(*dc > 0 ? SymDim::constant(*dc) : SymDim::unknown());
                    } else if (ds == "_" || ds.rfind("grid_", 0) == 0) {
                        out_dims.push_back(SymDim::unknown());
                    } else {
                        out_dims.push_back(SymDim::symbol(ds));
                    }
                }
                return OomType::tensor(in_ty.dtype, std::move(out_dims));
            }
            std::optional<int64_t> dc;
            std::string ds = expr_to_sym(da->value, &dc);
            if (dc && *dc <= 0) {
                error(da->value->span, "reshape() dim must be > 0", "E037", "invalid dim", "use a positive feature dim");
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            if (!out_dims.empty()) {
                out_dims.back() = dc ? SymDim::constant(*dc)
                                     : (ds == "_" ? SymDim::unknown() : SymDim::symbol(ds));
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "permute") {
            const NamedArg* pa = find_arg(call, 0, "axes");
            if (!pa || !pa->value || pa->value->kind != Expr::Kind::ListLit) {
                error(call->span, "permute([axes...]) requires an integer axis list",
                      "E035", "missing axes list", "example: `x >> permute([0, 2, 1])`");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (has_leading_ellipsis(in_ty) || in_ty.dims.size() != pa->value->elements.size()) {
                return OomType::tensor(in_ty.dtype, {SymDim::ellipsis()});
            }
            std::vector<SymDim> out_dims;
            out_dims.reserve(pa->value->elements.size());
            const int64_t r = static_cast<int64_t>(in_ty.dims.size());
            for (const auto& el : pa->value->elements) {
                auto av = try_const_int(el);
                if (!av.has_value()) { out_dims.push_back(SymDim::unknown()); continue; }
                int64_t ax = (*av < 0) ? (r + *av) : *av;
                if (ax >= 0 && ax < r) out_dims.push_back(in_ty.dims[static_cast<size_t>(ax)]);
                else out_dims.push_back(SymDim::unknown());
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "pad") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "gather") {
            auto idx_ty = arg_ty_for(0, "indices");
            if (!idx_ty.has_value()) idx_ty = arg_ty_for(0, "idx");
            if (!idx_ty.has_value() || (idx_ty->kind != OomType::Kind::Tensor && idx_ty->kind != OomType::Kind::Error)) {
                error(call->span, "gather(indices, axis?) requires an index tensor",
                      "E035", "expected index Tensor", "example: `table >> gather(idx, axis=-2)`");
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "repeat") {
            const NamedArg* ta = find_arg(call, 0, "times");
            if (!ta) ta = find_arg(call, 0, "repeats");
            if (!ta) {
                error(call->span, "repeat(times, axis?) requires repeat count",
                      "E035", "missing repeat count", "example: `x >> repeat(2, axis=-1)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::optional<int64_t> tc;
            std::string ts = expr_to_sym(ta->value, &tc);
            if (tc && *tc <= 0) {
                error(ta->value->span, "repeat() times must be > 0", "E037", "invalid repeat count", "use times >= 1");
            }
            int64_t axis = -1;
            if (const NamedArg* aa = find_arg(call, 1, "axis")) {
                if (auto av = try_const_int(aa->value)) axis = *av;
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                const int64_t r = static_cast<int64_t>(out_dims.size());
                const int64_t idx = (axis < 0) ? (r + axis) : axis;
                if (idx >= 0 && idx < r && !out_dims[static_cast<size_t>(idx)].is_ellipsis) {
                    auto& d = out_dims[static_cast<size_t>(idx)];
                    if (d.concrete.has_value() && tc.has_value()) {
                        d = SymDim::constant(*d.concrete * *tc);
                    } else if (!d.is_unknown && !ts.empty() && ts != "_") {
                        d = SymDim::symbol(d.to_string() + " * " + ts);
                    } else {
                        d = SymDim::unknown();
                    }
                }
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "where_cond") {
            auto tt = arg_ty_for(0, "then_val");
            if (!tt.has_value()) tt = arg_ty_for(0, "x");
            auto et = arg_ty_for(1, "else_val");
            if (!et.has_value()) et = arg_ty_for(1, "y");
            if (!tt.has_value() || tt->kind != OomType::Kind::Tensor ||
                !et.has_value() || et->kind != OomType::Kind::Tensor) {
                error(call->span,
                      "where_cond(then_val, else_val) requires two tensor operands",
                      "E035", "expected (Tensor, Tensor)", "example: `cond >> where_cond(a, b)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            OomType ab = broadcast_tensor_types(*tt, *et, call->span, "where_cond()");
            return broadcast_tensor_types(in_ty, ab, call->span, "where_cond()");
        }

        if (op == "conv2d") {
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight ||
                (wt->dims.size() != 4 && wt->dims.size() != 3 && wt->dims.size() != 2)) {
                error(call->span,
                      "conv2d() requires weight of shape [Cin, Kh, Kw, Cout], [Cin, K2, Cout], or [Cin, Cout]",
                      "E031", "expected 2D/3D/4D conv2d weight",
                      "declare conv2d weight as `f32[c_in, kh, kw, c_out]` (or `f32[1, kh, kw, c_out]` for depthwise)");
                return OomType::scalar(OomType::Kind::Error);
            }
            int64_t stride = 1, padding = 0, kh = 0;
            bool has_groups = false;
            std::optional<int64_t> groups_val;
            if (const NamedArg* sa = find_arg(call, -1, "stride")) {
                if (auto v = try_const_int(sa->value)) stride = *v;
            }
            if (const NamedArg* pa = find_arg(call, -1, "padding")) {
                if (auto v = try_const_int(pa->value)) padding = *v;
            }
            if (const NamedArg* ga = find_arg(call, -1, "groups")) {
                has_groups = true;
                groups_val = try_const_int(ga->value);
            }
            if (const NamedArg* kha = find_arg(call, -1, "kernel_h")) {
                if (auto v = try_const_int(kha->value)) kh = *v;
            } else if (wt->dims.size() == 4 && wt->dims[1].concrete.has_value()) {
                kh = *wt->dims[1].concrete;
            }
            if (!has_groups || (groups_val.has_value() && *groups_val == 1)) {
                if (!in_ty.dims.empty() && !in_ty.dims.back().is_ellipsis &&
                    !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                    error(call->span,
                          "conv2d() input channel mismatch: " + in_ty.dims.back().to_string() +
                              " vs weight Cin " + wt->dims[0].to_string(),
                          "E032", "channel count mismatch",
                          "match weight dim[0] to input channels (or set `groups=` for depthwise/grouped conv2d)");
                }
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            const bool same_spatial = (stride == 1 && kh > 0 && 2 * padding == kh - 1);
            if (!same_spatial && out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            if (!out_dims.empty()) out_dims.back() = wt->dims.back();
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "groupnorm") {
            if (auto wt = arg_ty_for(0, "weight"); wt.has_value() && wt->kind != OomType::Kind::Error) {
                if (wt->kind != OomType::Kind::Weight || wt->dims.size() != 1) {
                    error(call->span, "groupnorm() weight must be 1D [C], got " + wt->to_string(),
                          "E031", "expected 1D weight", "declare groupnorm weight as `f32[C]`");
                }
            }
            if (auto bt = arg_ty_for(1, "bias"); bt.has_value() && bt->kind != OomType::Kind::Error) {
                if (bt->kind != OomType::Kind::Weight || bt->dims.size() != 1) {
                    error(call->span, "groupnorm() bias must be 1D [C], got " + bt->to_string(),
                          "E031", "expected 1D bias", "declare groupnorm bias as `f32[C]`");
                }
            }
            return in_ty;
        }

        if (op == "avg_pool2d" || op == "max_pool2d" || op == "upsample2d") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "scale") {
            auto ft = arg_ty_for(0, "factor");
            if (!ft.has_value()) {
                error(call->span,
                      "scale() requires a scalar or weight argument",
                      "E035", "missing scale factor", "example: `x >> scale(0.5)` or `x >> scale(a.scale_w)`");
            } else if (ft->kind != OomType::Kind::Float && ft->kind != OomType::Kind::Int &&
                       ft->kind != OomType::Kind::Weight && ft->kind != OomType::Kind::Error) {
                error(call->span,
                      "scale() argument must be float, int, or weight, got " + ft->to_string(),
                      "E033", "invalid scale factor", "pass a scalar constant or learned scalar weight");
            }
            return in_ty;
        }

        if (op == "cast") {
            auto dt = arg_ty_for(0, "dtype");
            DType target_dt = in_ty.dtype;
            if (!dt.has_value()) {
                error(call->span,
                      "cast() requires a dtype string argument (\"f32\", \"f16\", or \"bf16\")",
                      "E035", "missing dtype argument", "example: `x >> cast(\"bf16\")`");
            } else if (dt->kind != OomType::Kind::String && dt->kind != OomType::Kind::Error) {
                error(call->span,
                      "cast() argument must be a string dtype (\"f32\", \"f16\", \"bf16\"), got " + dt->to_string(),
                      "E033", "expected string dtype", "example: `x >> cast(\"bf16\")`");
            } else if (const NamedArg* da = find_arg(call, 0, "dtype")) {
                if (auto sv = try_const_str(da->value); sv.has_value()) {
                    if (*sv == "f32" || *sv == "fp32" || *sv == "float32")      target_dt = DType::F32;
                    else if (*sv == "f16" || *sv == "fp16" || *sv == "float16") target_dt = DType::F16;
                    else if (*sv == "bf16" || *sv == "bfloat16")                target_dt = DType::BF16;
                    else {
                        error(da->value->span,
                              "cast() unsupported dtype '" + *sv + "' (supported: f32, f16, bf16)",
                              "E035", "unsupported dtype", "use `cast(\"f32\")`, `cast(\"f16\")`, or `cast(\"bf16\")`");
                    }
                }
            }
            return OomType::tensor(target_dt, in_ty.dims);
        }

        if (op == "slice_rows") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "conv3d") {
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight ||
                (wt->dims.size() != 5 && wt->dims.size() != 2)) {
                error(call->span,
                      "conv3d() requires a 5D weight [Cin, kW, kH, kT, Cout]",
                      "E031", "expected 5D conv3d weight",
                      "declare conv3d weight as `f32[c_in, kw, kh, kt, c_out]`");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            if (!out_dims.empty()) out_dims.back() = wt->dims.back();
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "conv_transpose1d") {
            auto wt = arg_ty_for(0, "weight");
            const bool is_dyn_tensor = wt.has_value() && wt->kind == OomType::Kind::Tensor;
            const bool is_1d_shared  = wt.has_value() && wt->kind == OomType::Kind::Weight && wt->dims.size() == 1;
            if (!wt.has_value() || (!is_dyn_tensor && !is_1d_shared &&
                (wt->kind != OomType::Kind::Weight || (wt->dims.size() != 3 && wt->dims.size() != 2)))) {
                error(call->span,
                      "conv_transpose1d() requires a 3D/2D/1D weight or dynamic filter tensor",
                      "E031", "expected conv_transpose1d weight or tensor",
                      "declare conv_transpose1d weight as `f32[c_in, k, c_out]` or `f32[k]`");
                return OomType::scalar(OomType::Kind::Error);
            }
            const bool has_groups = (find_arg(call, -1, "groups") != nullptr);
            const bool is_shared_dw =
                is_1d_shared ||
                (has_groups && wt->kind == OomType::Kind::Weight && !wt->dims.empty() &&
                 wt->dims.back().concrete.value_or(-1) == 1);
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            if (!out_dims.empty() && !is_shared_dw && !is_dyn_tensor) out_dims.back() = wt->dims.back();
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "slice") {
            const NamedArg* off_a  = find_arg(call, 0, "offset");
            const NamedArg* len_a  = find_arg(call, 1, "len");
            const NamedArg* axis_a = find_arg(call, 2, "axis");
            if (!off_a || !len_a) {
                error(call->span,
                      "slice(offset, len, axis?) requires offset and len integer arguments",
                      "E035", "missing offset or len", "example: `x >> slice(0, a.head_dim)`");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::optional<int64_t> off_c, len_c, axis_c;
            (void)expr_to_sym(off_a->value, &off_c);
            std::string len_s = expr_to_sym(len_a->value, &len_c);
            if (axis_a) (void)expr_to_sym(axis_a->value, &axis_c);
            const int64_t ax = axis_c.value_or(-1);
            if (ax == -1 && off_c && *off_c < 0) {
                error(off_a->value->span, "slice() offset must be >= 0", "E037", "negative offset", "use an offset >= 0");
            }
            if (ax == -1 && !axis_a && len_c && *len_c <= 0) {
                error(len_a->value->span, "slice() len must be > 0", "E037", "non-positive length", "use a positive slice length");
            }

            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                if (ax == -1) {
                    out_dims.back() = (len_c && *len_c > 0)
                                          ? SymDim::constant(*len_c)
                                          : (len_s == "_" || (len_c && *len_c <= 0) ? SymDim::unknown() : SymDim::symbol(len_s));
                } else {
                    const int64_t r = static_cast<int64_t>(out_dims.size());
                    const int64_t idx = (ax < 0) ? (r + ax) : ax;
                    if (idx >= 0 && idx < r && !out_dims[static_cast<size_t>(idx)].is_ellipsis) {
                        out_dims[static_cast<size_t>(idx)] =
                            (len_c && *len_c > 0) ? SymDim::constant(*len_c) : SymDim::unknown();
                    }
                }
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "split" || op == "slice_qkv") {
            int64_t n_parts = 3;
            if (op == "split") {
                const NamedArg* na = find_arg(call, 0, "n");
                std::optional<int64_t> nc;
                if (na) (void)expr_to_sym(na->value, &nc);
                if (!nc.has_value() || *nc < 2) {
                    error(call->span,
                          "split(n) requires a compile-time constant integer n >= 2",
                          "E037", "invalid split count", "example: `let (q, k, v) = qkv >> split(3);`");
                    return OomType::scalar(OomType::Kind::Error);
                }
                n_parts = *nc;
            }
            std::vector<SymDim> part_dims = in_ty.dims;
            if (!part_dims.empty() && !part_dims.back().is_unknown) {
                if (part_dims.back().concrete.has_value()) {
                    int64_t d = *part_dims.back().concrete;
                    if (d % n_parts != 0) {
                        error(call->span,
                              op + "(): last dim " + std::to_string(d) +
                                  " is not divisible by " + std::to_string(n_parts),
                              "E037",
                              "dim not divisible by " + std::to_string(n_parts),
                              "use `slice(offset, len)` for uneven splits or adjust the projection output dim");
                    } else {
                        part_dims.back() = SymDim::constant(d / n_parts);
                    }
                } else {
                    std::string ds = expand_sym(part_dims.back().expr_str);
                    std::string pfx1 = std::to_string(n_parts) + " * ";
                    std::string sfx1 = " * " + std::to_string(n_parts);
                    if (ds.rfind(pfx1, 0) == 0) {
                        part_dims.back() = SymDim::symbol(ds.substr(pfx1.size()));
                    } else if (ds.size() > sfx1.size() && ds.compare(ds.size() - sfx1.size(), sfx1.size(), sfx1) == 0) {
                        part_dims.back() = SymDim::symbol(ds.substr(0, ds.size() - sfx1.size()));
                    } else {
                        part_dims.back() = SymDim::symbol(part_dims.back().expr_str + " / " + std::to_string(n_parts));
                    }
                }
            }
            OomType tup;
            tup.kind = OomType::Kind::Tuple;
            for (int64_t i = 0; i < n_parts; ++i) {
                tup.tuple_elems.push_back(OomType::tensor(in_ty.dtype, part_dims));
            }
            return tup;
        }

        if (op == "conv1d") {
            auto wt = arg_ty_for(0, "weight");
            const bool is_dyn_tensor = wt.has_value() && wt->kind == OomType::Kind::Tensor;
            const bool is_1d_shared  = wt.has_value() && wt->kind == OomType::Kind::Weight && wt->dims.size() == 1;
            if (!wt.has_value() || (!is_dyn_tensor && !is_1d_shared &&
                (wt->kind != OomType::Kind::Weight || (wt->dims.size() != 3 && wt->dims.size() != 2)))) {
                error(call->span,
                      "conv1d() requires weight of shape [Cin, K, Cout], [Cin, Cout], [K] (shared depthwise), or dynamic filter tensor",
                      "E031", "expected conv1d weight or tensor", "declare conv1d weight as `f32[c_in, kernel_size, c_out]`");
                return OomType::scalar(OomType::Kind::Error);
            }
            const bool has_groups = (find_arg(call, -1, "groups") != nullptr);
            if (!is_dyn_tensor && !is_1d_shared && !has_groups && !in_ty.dims.empty() &&
                !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                error(call->span,
                      "conv1d() input channel mismatch: " + in_ty.dims.back().to_string() +
                          " vs weight Cin " + wt->dims[0].to_string(),
                      "E032", "channel count mismatch",
                      "ensure conv1d weight dim[0] matches input channel dim " + in_ty.dims.back().to_string());
            }
            const bool is_shared_dw =
                is_1d_shared ||
                (has_groups && wt->kind == OomType::Kind::Weight && !wt->dims.empty() &&
                 wt->dims.back().concrete.value_or(-1) == 1);
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && !out_dims[out_dims.size() - 2].is_ellipsis) {
                out_dims[out_dims.size() - 2] = SymDim::unknown();
            }
            if (!out_dims.empty() && !is_shared_dw && !is_dyn_tensor) out_dims.back() = wt->dims.back();
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "mean_pool") {
            if (!has_leading_ellipsis(in_ty) && in_ty.dims.size() < 2) {
                error(call->span,
                      "mean_pool() requires at least a 2D tensor [.., L, D], got " + in_ty.to_string(),
                      "E031", "rank must be >= 2", "apply `mean_pool()` to a sequence tensor [B, L, D]");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (has_leading_ellipsis(in_ty)) {
                if (out_dims.size() >= 3) out_dims.erase(out_dims.end() - 2);
            } else {
                out_dims.erase(out_dims.end() - 2);
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "transpose") {
            const NamedArg* a0 = find_arg(call, 0, "dim0");
            const NamedArg* a1 = find_arg(call, 1, "dim1");
            const NamedArg* ag = find_arg(call, 2, "groups");
            std::optional<int64_t> d0, d1, g;
            if (a0) (void)expr_to_sym(a0->value, &d0);
            if (a1) (void)expr_to_sym(a1->value, &d1);
            if (ag) (void)expr_to_sym(ag->value, &g);
            std::vector<SymDim> out_dims = in_ty.dims;
            if (g && *g > 1) {
                if (!out_dims.empty() && out_dims.back().concrete.has_value() &&
                    *out_dims.back().concrete > 0 && (*out_dims.back().concrete % *g) != 0) {
                    error(call->span,
                          "transpose(groups=" + std::to_string(*g) + ") requires trailing dim " +
                              std::to_string(*out_dims.back().concrete) + " to be divisible by groups",
                          "E037", "invalid transpose groups");
                }
            } else if (d0 && d1) {
                int64_t r = static_cast<int64_t>(out_dims.size());
                int64_t i0 = (*d0 < 0) ? r + *d0 : *d0;
                int64_t i1 = (*d1 < 0) ? r + *d1 : *d1;
                if (i0 < 0 || i0 >= r || i1 < 0 || i1 >= r) {
                    error(call->span,
                          "transpose() axis out of range for rank " + std::to_string(r),
                          "E037", "axis out of bounds",
                          "valid axes for rank " + std::to_string(r) + " are [-" + std::to_string(r) + ", " +
                              std::to_string(r - 1) + "]");
                } else {
                    std::swap(out_dims[static_cast<size_t>(i0)], out_dims[static_cast<size_t>(i1)]);
                }
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "hc_expand") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) out_dims.back() = SymDim::unknown();
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }
        if (op == "hc_pre_mix") {
            std::vector<SymDim> mixed_dims = in_ty.dims;
            std::vector<SymDim> inj_dims   = in_ty.dims;
            if (!mixed_dims.empty()) {
                mixed_dims.back() = res_.arch_members.count("n_embd") ? SymDim::symbol("n_embd") : SymDim::unknown();
                inj_dims.back()   = res_.arch_members.count("hc_count") ? SymDim::symbol("hc_count") : SymDim::unknown();
            }
            OomType tup;
            tup.kind = OomType::Kind::Tuple;
            tup.tuple_elems = {
                OomType::tensor(in_ty.dtype, std::move(mixed_dims)),
                OomType::tensor(in_ty.dtype, std::move(inj_dims)),
            };
            return tup;
        }
        if (op == "hc_final_mix") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                out_dims.back() = res_.arch_members.count("n_embd") ? SymDim::symbol("n_embd") : SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }
        if (op == "hc_inject") {
            auto tgt = arg_ty_for(0, "target");
            auto iw  = arg_ty_for(1, "inject_w");
            if (!tgt || tgt->kind != OomType::Kind::Tensor || !iw || iw->kind != OomType::Kind::Tensor) {
                error(call->span,
                      "hc_inject(target, inject_w) expects tensor target and inject_w",
                      "E035", "expected (Tensor, Tensor)", "example: `branch >> hc_inject(hyper, inj_w);`");
                return OomType::scalar(OomType::Kind::Error);
            }
            return *tgt;
        }
        if (op == "ple_layer" || op == "gated_deltanet" || op == "qsa_attention" || op == "sparse_moe") {
            return in_ty;
        }

        if (op == "topk") {
            if (!is_float_dtype(in_ty.dtype)) {
                error(call->span,
                      "topk() expects floating-point score tensor input, got " + in_ty.to_string(),
                      "E030", "expected float tensor", "pipe router logits/scores into `>> topk(k=..., normalize=true, scale=1.0)`");
            }
            const NamedArg* ka = find_arg(call, 0, "k");
            if (!ka) {
                error(call->span, "topk() requires integer argument 'k' (number of selected experts)",
                      "E035", "missing 'k' argument", "example: `let (probs, idx) = scores >> topk(k=2, normalize=true, scale=1.0);`");
                return OomType::scalar(OomType::Kind::Error);
            }
            auto k_ty = arg_ty_for(0, "k");
            if (k_ty.has_value() && k_ty->kind != OomType::Kind::Int && k_ty->kind != OomType::Kind::Error) {
                error(ka->value->span, "topk() 'k' must be int, got " + k_ty->to_string(),
                      "E033", "expected int", "pass an integer count like `k=2` or `k=a.n_experts_used`");
            }
            std::optional<int64_t> kc;
            std::string ks = expr_to_sym(ka->value, &kc);
            if (kc.has_value() && *kc <= 0) {
                error(ka->value->span, "topk() 'k' must be > 0, got " + std::to_string(*kc),
                      "E037", "non-positive k", "set `k` to a positive integer >= 1");
            }
            if (auto nt = arg_ty_for(1, "normalize"); nt.has_value() && nt->kind != OomType::Kind::Bool && nt->kind != OomType::Kind::Error) {
                error(call->span, "topk() 'normalize' must be bool, got " + nt->to_string(),
                      "E033", "expected bool", "example: `normalize=true`");
            }
            if (auto nt2 = arg_ty_for(99, "norm_topk"); nt2.has_value() && nt2->kind != OomType::Kind::Bool && nt2->kind != OomType::Kind::Error) {
                error(call->span, "topk() 'norm_topk' must be bool, got " + nt2->to_string(),
                      "E033", "expected bool", "example: `normalize=true`");
            }
            if (auto st = arg_ty_for(2, "scale"); st.has_value() && !is_numeric_type(*st) && st->kind != OomType::Kind::Error) {
                error(call->span, "topk() 'scale' must be float/int, got " + st->to_string(),
                      "E033", "expected numeric scale", "example: `scale=1.0`");
            }
            if (auto st2 = arg_ty_for(99, "routed_scale"); st2.has_value() && !is_numeric_type(*st2) && st2->kind != OomType::Kind::Error) {
                error(call->span, "topk() 'routed_scale' must be float/int, got " + st2->to_string(),
                      "E033", "expected numeric scale", "example: `scale=1.0`");
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            SymDim k_dim = kc.has_value() ? SymDim::constant(*kc)
                                          : (ks == "_" ? SymDim::unknown() : SymDim::symbol(ks));
            if (out_dims.empty() || out_dims.back().is_ellipsis) {
                out_dims.push_back(k_dim);
            } else {
                out_dims.back() = k_dim;
            }
            OomType tup;
            tup.kind = OomType::Kind::Tuple;
            tup.tuple_elems = {
                OomType::tensor(DType::F32, out_dims),
                OomType::tensor(DType::I32, out_dims),
            };
            return tup;
        }

        if (op == "dispatch_experts") {
            if (!is_float_dtype(in_ty.dtype)) {
                error(call->span,
                      "dispatch_experts() expects floating-point hidden tensor input, got " + in_ty.to_string(),
                      "E030", "expected float tensor", "pipe hidden states [.., D] into `>> dispatch_experts(...)`");
            }
            // Collect positional args & validate named args
            std::vector<size_t> pos_indices;
            std::optional<OomType> named_idx, named_probs, named_prefix, named_gate, named_up, named_down;
            static const std::vector<std::string> kValidActs = {"swiglu", "geglu", "gelu", "relu"};

            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a = call->args[i];
                const auto& t = arg_tys[i];
                if (a.name.empty()) {
                    pos_indices.push_back(i);
                } else if (a.name == "idx" || a.name == "indices") {
                    named_idx = t;
                } else if (a.name == "probs" || a.name == "weights") {
                    named_probs = t;
                } else if (a.name == "prefix") {
                    named_prefix = t;
                } else if (a.name == "gate_w" || a.name == "gate") {
                    named_gate = t;
                } else if (a.name == "up_w" || a.name == "up") {
                    named_up = t;
                } else if (a.name == "down_w" || a.name == "down") {
                    named_down = t;
                } else if (a.name == "act") {
                    if (t.kind != OomType::Kind::String && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "dispatch_experts() 'act' must be string, got " + t.to_string(),
                              "E033", "expected string", "supported activations: \"swiglu\", \"geglu\", \"gelu\", \"relu\"");
                    } else if (auto sv = try_const_str(a.value);
                               sv.has_value() && std::find(kValidActs.begin(), kValidActs.end(), *sv) == kValidActs.end()) {
                        error(a.value->span, "Unknown expert activation '" + *sv + "' (supported: swiglu, geglu, gelu, relu)",
                              "E035", "unsupported activation", "use `act=\"swiglu\"`, `\"geglu\"`, `\"gelu\"`, or `\"relu\"`");
                    }
                } else if (a.name == "n_experts" || a.name == "block_m") {
                    if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "dispatch_experts() '" + a.name + "' must be int, got " + t.to_string(),
                              "E033", "expected int", "pass an integer value");
                    }
                } else if (a.name == "capacity_drop") {
                    if (t.kind != OomType::Kind::Bool && t.kind != OomType::Kind::Error) {
                        error(a.value->span, "dispatch_experts() 'capacity_drop' must be bool, got " + t.to_string(),
                              "E033", "expected bool", "set `capacity_drop=false` or `true`");
                    }
                } else {
                    error(a.name_span, "Unknown named argument '" + a.name + "' in dispatch_experts()",
                          "E035", "unknown argument",
                          "example: `x >> dispatch_experts(idx, probs, b.mlp, act=\"swiglu\")`");
                }
            }

            // Resolve idx & probs tensors
            size_t p_cursor = 0;
            std::optional<OomType> first_t, second_t;
            if (!named_idx.has_value() && !named_probs.has_value() && pos_indices.size() >= 2) {
                first_t  = arg_tys[pos_indices[0]];
                second_t = arg_tys[pos_indices[1]];
                p_cursor = 2;
                if (first_t->kind == OomType::Kind::Tensor && second_t->kind == OomType::Kind::Tensor) {
                    if (is_int_dtype(first_t->dtype) && is_float_dtype(second_t->dtype)) {
                        named_idx   = first_t;
                        named_probs = second_t;
                    } else if (is_float_dtype(first_t->dtype) && is_int_dtype(second_t->dtype)) {
                        named_probs = first_t;
                        named_idx   = second_t;
                    } else {
                        error(call->span,
                              "dispatch_experts() expects an integer indices tensor (i32) and a float probs tensor (f32), got " +
                                  first_t->to_string() + " and " + second_t->to_string(),
                              "E030", "invalid idx/probs dtypes",
                              "pass the tuple outputs from `let (probs, idx) = scores >> topk(k=...);` as `dispatch_experts(idx, probs, ...)`");
                        named_idx   = first_t;
                        named_probs = second_t;
                    }
                } else {
                    named_idx   = first_t;
                    named_probs = second_t;
                }
            } else {
                if (!named_idx.has_value() && p_cursor < pos_indices.size()) {
                    named_idx = arg_tys[pos_indices[p_cursor++]];
                }
                if (!named_probs.has_value() && p_cursor < pos_indices.size()) {
                    named_probs = arg_tys[pos_indices[p_cursor++]];
                }
            }

            if (!named_idx.has_value() || !named_probs.has_value()) {
                error(call->span,
                      "dispatch_experts() requires indices and probs tensors from topk(), plus expert weights or a prefix",
                      "E035", "missing required arguments",
                      "example: `x >> dispatch_experts(idx, probs, b.mlp, act=\"swiglu\")`");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (named_idx->kind != OomType::Kind::Tensor && named_idx->kind != OomType::Kind::Error) {
                error(call->span, "dispatch_experts() 'idx' must be a tensor, got " + named_idx->to_string(),
                      "E033", "expected i32 tensor", "pass the indices tensor returned by `topk(...)`");
            }
            if (named_probs->kind != OomType::Kind::Tensor && named_probs->kind != OomType::Kind::Error) {
                error(call->span, "dispatch_experts() 'probs' must be a tensor, got " + named_probs->to_string(),
                      "E033", "expected f32 tensor", "pass the probabilities tensor returned by `topk(...)`");
            }

            // Remaining positional args: either 1 prefix/string OR 3 weights (gate_w, up_w, down_w)
            const size_t rem_pos = pos_indices.size() - p_cursor;
            if (!named_prefix.has_value() && !named_gate.has_value()) {
                if (rem_pos == 1) {
                    const OomType& pt = arg_tys[pos_indices[p_cursor]];
                    if (pt.kind != OomType::Kind::Prefix && pt.kind != OomType::Kind::String &&
                        pt.kind != OomType::Kind::Error) {
                        error(call->args[pos_indices[p_cursor]].value->span,
                              "dispatch_experts() expects a weight prefix (e.g. b.mlp) or 3 expert weights (gate_w, up_w, down_w), got " + pt.to_string(),
                              "E033", "expected prefix or 3 weights",
                              "pass either `b.mlp` (prefix) or `b.experts_gate, b.experts_up, b.experts_down`");
                    }
                } else if (rem_pos == 3) {
                    named_gate = arg_tys[pos_indices[p_cursor]];
                    named_up   = arg_tys[pos_indices[p_cursor + 1]];
                    named_down = arg_tys[pos_indices[p_cursor + 2]];
                } else {
                    error(call->span,
                          "dispatch_experts() expects either 1 expert prefix (e.g. b.mlp) or 3 expert weights (gate_w, up_w, down_w)",
                          "E035", "wrong expert weight count",
                          "example: `dispatch_experts(idx, probs, b.mlp, act=\"swiglu\")` or `dispatch_experts(idx, probs, b.gate_w, b.up_w, b.down_w, act=\"swiglu\")`");
                    return OomType::scalar(OomType::Kind::Error);
                }
            }

            if (named_gate.has_value()) {
                if (!named_up.has_value() || !named_down.has_value()) {
                    error(call->span, "dispatch_experts() with explicit weights requires all three: gate_w, up_w, down_w",
                          "E035", "missing up_w or down_w", "pass `(gate_w, up_w, down_w)`");
                } else {
                    for (const auto& [wlbl, wopt] : std::vector<std::pair<const char*, std::optional<OomType>>>{
                             {"gate_w", named_gate}, {"up_w", named_up}, {"down_w", named_down}}) {
                        if (wopt->kind != OomType::Kind::Weight && wopt->kind != OomType::Kind::Error) {
                            error(call->span, std::string("dispatch_experts() '") + wlbl + "' must be a weight, got " + wopt->to_string(),
                                  "E033", "expected weight", "declare packed 3D expert weights `[n_experts, D, FF]` in 'fn arch'");
                        }
                    }
                    if (named_gate->kind == OomType::Kind::Weight && named_gate->dims.size() == 3 &&
                        !in_ty.dims.empty() && !in_ty.dims.back().is_ellipsis &&
                        !sym_dims_compatible(in_ty.dims.back(), named_gate->dims[1])) {
                        error(call->span,
                              "dispatch_experts() input dim mismatch: input has " + in_ty.dims.back().to_string() +
                                  ", gate_w expects " + named_gate->dims[1].to_string(),
                              "E032", "feature dim mismatch",
                              "align expert weight shape `[n_experts, n_embd, n_ff]` with input feature dim");
                    }
                    if (named_down->kind == OomType::Kind::Weight && named_down->dims.size() == 3) {
                        std::vector<SymDim> out_dims = in_ty.dims;
                        if (!out_dims.empty()) {
                            if (out_dims.back().is_ellipsis) out_dims.push_back(named_down->dims[2]);
                            else out_dims.back() = named_down->dims[2];
                        }
                        return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
                    }
                }
            }
            return in_ty;
        }

        // User-defined helper sub-function call: `x >> custom_moe(a, b)` or `x >> custom_moe(b)`
        if (auto hit = helper_fns_.find(op); hit != helper_fns_.end()) {
            const auto& hinfo = hit->second;
            const auto& hfn   = *hinfo.fn;
            if (call->lhs) {
                add_ref(call->lhs->span, hinfo.symbol_idx);
            }

            // Build non-primary parameter list (Arch can be omitted at call site when passed implicitly!)
            std::vector<size_t> expected_non_primary;
            std::vector<size_t> expected_without_arch;
            for (size_t pi = 0; pi < hfn.params.size(); ++pi) {
                if (static_cast<int>(pi) == hinfo.primary_tensor_param_idx) continue;
                expected_non_primary.push_back(pi);
                if (hfn.params[pi].kind != HelperParam::Kind::Arch) {
                    expected_without_arch.push_back(pi);
                }
            }

            // Determine whether caller passed Arch explicitly or omitted it (e.g. `x >> custom_moe(b)`)
            bool caller_omitted_arch = false;
            if (expected_without_arch.size() < expected_non_primary.size()) {
                bool first_pos_is_arch = false;
                for (size_t i = 0; i < call->args.size(); ++i) {
                    if (call->args[i].name.empty()) {
                        first_pos_is_arch = (arg_tys[i].kind == OomType::Kind::Arch);
                        break;
                    }
                }
                bool any_named_arch = false;
                for (size_t i = 0; i < call->args.size(); ++i) {
                    if (!call->args[i].name.empty() && arg_tys[i].kind == OomType::Kind::Arch) {
                        any_named_arch = true;
                        break;
                    }
                }
                if (!first_pos_is_arch && !any_named_arch) {
                    caller_omitted_arch = true;
                }
            }
            const auto& pos_target_params = caller_omitted_arch ? expected_without_arch : expected_non_primary;

            // Validate arguments
            size_t pos_i = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a   = call->args[i];
                const auto& aty = arg_tys[i];
                int target_pi = -1;
                if (!a.name.empty()) {
                    for (size_t pi = 0; pi < hfn.params.size(); ++pi) {
                        if (hfn.params[pi].name == a.name && static_cast<int>(pi) != hinfo.primary_tensor_param_idx) {
                            target_pi = static_cast<int>(pi);
                            break;
                        }
                    }
                    if (target_pi < 0) {
                        error(a.name_span, "Unknown parameter '" + a.name + "' for helper function '" + op + "'",
                              "E035", "unknown argument", "check parameter names of `fn " + op + "(...)`");
                        continue;
                    }
                } else {
                    if (pos_i >= pos_target_params.size()) {
                        error(a.value->span,
                              "Too many arguments for helper function '" + op + "' (expected at most " +
                                  std::to_string(pos_target_params.size()) + ")",
                              "E035", "too many arguments", "signature: " + hinfo.doc.signature);
                        continue;
                    }
                    target_pi = static_cast<int>(pos_target_params[pos_i++]);
                }

                const auto& hp  = hfn.params[static_cast<size_t>(target_pi)];
                const auto& hpt = hinfo.param_types[static_cast<size_t>(target_pi)];
                if (aty.kind == OomType::Kind::Error) continue;
                if (hp.kind == HelperParam::Kind::Arch) {
                    if (aty.kind != OomType::Kind::Arch) {
                        error(a.value->span, "Helper '" + op + "' parameter '" + hp.name + "' expects Arch, got " + aty.to_string(),
                              "E033", "expected Arch", "pass `a` (or omit it to bind enclosing Arch implicitly)");
                    }
                } else if (hp.kind == HelperParam::Kind::Layer) {
                    if (aty.kind != OomType::Kind::LayerRef) {
                        error(a.value->span, "Helper '" + op + "' parameter '" + hp.name + "' expects Layer, got " + aty.to_string(),
                              "E033", "expected Layer", "pass a layer instance such as `b = a.blk[l]`");
                    } else if (!hp.layer_group.empty() && !aty.ref_name.empty() && hp.layer_group != aty.ref_name) {
                        error(a.value->span,
                              "Helper '" + op + "' parameter '" + hp.name + "' expects Layer<" + hp.layer_group +
                                  ">, got Layer<" + aty.ref_name + ">",
                              "E033", "layer group mismatch",
                              "pass a layer from `a." + hp.layer_group + "[l]` or relax parameter to `Layer`");
                    }
                } else if (hp.kind == HelperParam::Kind::Prefix) {
                    if (aty.kind != OomType::Kind::Prefix && aty.kind != OomType::Kind::String) {
                        error(a.value->span, "Helper '" + op + "' parameter '" + hp.name + "' expects prefix, got " + aty.to_string(),
                              "E033", "expected prefix", "pass a declared prefix like `b.mlp`");
                    }
                } else if (hp.kind == HelperParam::Kind::Tensor) {
                    tensors_compatible(hpt, aty, a.value->span, "Helper '" + op + "' parameter '" + hp.name + "'");
                } else if (hp.kind == HelperParam::Kind::Scalar) {
                    if (aty.kind != hpt.kind && !(hpt.kind == OomType::Kind::Float && aty.kind == OomType::Kind::Int)) {
                        error(a.value->span, "Helper '" + op + "' parameter '" + hp.name + "' expects " + hpt.to_string() + ", got " + aty.to_string(),
                              "E033", "scalar argument mismatch", "pass a value of type " + hpt.to_string());
                    }
                }
            }

            // Match primary piped tensor against `hinfo.primary_input_type` (supporting leading `..`!)
            const OomType& sub_in  = hinfo.primary_input_type;
            const OomType& sub_ret = hinfo.return_type;
            if (sub_in.kind != OomType::Kind::Tensor || sub_ret.kind != OomType::Kind::Tensor) {
                return sub_ret;
            }
            if (in_ty.dtype != sub_in.dtype && sub_in.dtype != DType::UNKNOWN && in_ty.dtype != DType::UNKNOWN) {
                error(call->span,
                      "Helper '" + op + "' expects input dtype " + oom_dtype_str(sub_in.dtype) +
                          ", got " + oom_dtype_str(in_ty.dtype),
                      "E030", "input dtype mismatch", "check parameter type of `fn " + op + "`");
            }

            const bool sub_in_ell  = has_leading_ellipsis(sub_in);
            const bool act_in_ell  = has_leading_ellipsis(in_ty);
            const bool sub_ret_ell = has_leading_ellipsis(sub_ret);
            std::vector<SymDim> captured_leading;
            std::unordered_map<std::string, SymDim> dim_subst;

            auto match_hdim = [&](const SymDim& exp_d, const SymDim& act_d, size_t idx_lbl) {
                if (exp_d.is_unknown || exp_d.is_ellipsis || act_d.is_ellipsis) return;
                if (exp_d.concrete.has_value() || res_.arch_members.count(exp_d.expr_str) > 0) {
                    if (!sym_dims_compatible(exp_d, act_d)) {
                        error(call->span,
                              "Helper '" + op + "' input dim " + std::to_string(idx_lbl) +
                                  " mismatch: expected " + exp_d.to_string() + ", got " + act_d.to_string(),
                              "E032", "input dim mismatch", "match dimension " + exp_d.to_string());
                    }
                } else if (!exp_d.expr_str.empty()) {
                    auto sit = dim_subst.find(exp_d.expr_str);
                    if (sit == dim_subst.end()) dim_subst[exp_d.expr_str] = act_d;
                    else if (!sym_dims_compatible(sit->second, act_d)) {
                        error(call->span,
                              "Helper '" + op + "' symbolic dim '" + exp_d.expr_str + "' mismatch: " +
                                  sit->second.to_string() + " vs " + act_d.to_string(),
                              "E032", "symbolic dim mismatch", "ensure repeated dims agree");
                    }
                }
            };

            if (sub_in_ell) {
                const size_t tail_len  = sub_in.dims.size() - 1;
                const size_t act_fixed = act_in_ell ? (in_ty.dims.size() - 1) : in_ty.dims.size();
                if (act_fixed < tail_len) {
                    error(call->span,
                          "Helper '" + op + "' expects at least " + std::to_string(tail_len) + "D input (" +
                              sub_in.to_string() + "), got " + in_ty.to_string(),
                          "E031", "input rank mismatch", "provide a tensor matching " + sub_in.to_string());
                } else {
                    const size_t lead_len = in_ty.dims.size() - tail_len;
                    captured_leading.assign(in_ty.dims.begin(), in_ty.dims.begin() + static_cast<ptrdiff_t>(lead_len));
                    for (size_t k = 0; k < tail_len; ++k) {
                        match_hdim(sub_in.dims[1 + k], in_ty.dims[lead_len + k], lead_len + k);
                    }
                }
            } else if (!act_in_ell) {
                if (in_ty.dims.size() != sub_in.dims.size()) {
                    error(call->span,
                          "Helper '" + op + "' expects " + std::to_string(sub_in.dims.size()) + "D input (" +
                              sub_in.to_string() + "), got " + in_ty.to_string(),
                          "E031", "input rank mismatch", "provide a tensor matching " + sub_in.to_string());
                }
                const size_t n = std::min(in_ty.dims.size(), sub_in.dims.size());
                for (size_t k = 0; k < n; ++k) match_hdim(sub_in.dims[k], in_ty.dims[k], k);
            }

            std::vector<SymDim> out_dims;
            size_t ret_start = 0;
            if (sub_ret_ell) {
                ret_start = 1;
                if (sub_in_ell) out_dims.insert(out_dims.end(), captured_leading.begin(), captured_leading.end());
                else out_dims.push_back(SymDim::ellipsis());
            }
            for (size_t k = ret_start; k < sub_ret.dims.size(); ++k) {
                const auto& od = sub_ret.dims[k];
                if (od.is_unknown || od.concrete.has_value() || od.is_ellipsis) {
                    out_dims.push_back(od);
                } else if (auto sit = dim_subst.find(od.expr_str); sit != dim_subst.end()) {
                    out_dims.push_back(sit->second);
                } else {
                    out_dims.push_back(od);
                }
            }
            OomType resolved_out = OomType::tensor(sub_ret.dtype, std::move(out_dims));
            if (call->lhs) {
                add_hover(call->lhs->span,
                          "```oom\n" + hinfo.doc.signature + "\n```\n" + hinfo.doc.summary +
                              "\n\nResolved: `" + in_ty.to_string() + " >> " + op + "(...) -> " +
                              resolved_out.to_string() + "`");
            }
            return resolved_out;
        }

        // Top-level arch block bare call OR imported operator call (with stateful E062 enforcement)
        if (arch_blocks_.count(op) || imported_ops_.count(op)) {
            // Inspect arguments for an explicit Block (`b.ffn` / `a.ffn`), LayerRef (`b`), or int/prefix arg
            const BlockInstanceInfo* explicit_block_arg = nullptr;
            std::string layer_arg_name;
            bool has_layer_arg  = false;
            bool has_prefix_arg = false;

            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a   = call->args[i];
                const auto& aty = arg_tys[i];
                if (aty.kind == OomType::Kind::Block && !explicit_block_arg) {
                    explicit_block_arg = find_block_by_id(aty.ref_name);
                } else if (aty.kind == OomType::Kind::LayerRef && !has_layer_arg) {
                    has_layer_arg  = true;
                    layer_arg_name = aty.ref_name;
                } else if (a.name == "prefix" || a.name == "layer" ||
                           (a.name.empty() && (aty.kind == OomType::Kind::Int ||
                                               aty.kind == OomType::Kind::String ||
                                               aty.kind == OomType::Kind::Prefix))) {
                    has_prefix_arg = true;
                }
            }

            const BlockInstanceInfo* resolved_block = nullptr;
            const ImportedOpInfo*    resolved_imp   = nullptr;

            if (explicit_block_arg) {
                // `x >> swiglu_ffn(b.ffn, ...)`
                if (op != explicit_block_arg->import_alias && op != explicit_block_arg->name) {
                    error(call->span,
                          "Block argument '" + explicit_block_arg->id + "' has type '" +
                              explicit_block_arg->import_alias + "', which does not match operator '" + op + "'",
                          "E033",
                          "mismatched block argument",
                          "call `x >> " + explicit_block_arg->import_alias + "(" +
                              (explicit_block_arg->layer_name.empty() ? "a." : "b.") +
                              explicit_block_arg->name + ")` or `x >> " +
                              (explicit_block_arg->layer_name.empty() ? "a." : "b.") +
                              explicit_block_arg->name + "()`");
                    return OomType::scalar(OomType::Kind::Error);
                }
                resolved_block = explicit_block_arg;
                if (auto iit = imported_ops_.find(resolved_block->import_alias); iit != imported_ops_.end()) {
                    resolved_imp = &iit->second;
                }
            } else if (has_layer_arg) {
                // `x >> swiglu_ffn(b, ...)`
                std::vector<const BlockInstanceInfo*> matches;
                auto scan_layer = [&](const std::string& lname) {
                    auto lit = layer_blocks_.find(lname);
                    if (lit == layer_blocks_.end()) return;
                    for (const auto& [bname, binfo] : lit->second) {
                        if (binfo.import_alias == op || bname == op) {
                            matches.push_back(&binfo);
                        }
                    }
                };
                if (!layer_arg_name.empty()) {
                    scan_layer(layer_arg_name);
                } else {
                    for (const auto& [lname, _] : layer_blocks_) scan_layer(lname);
                }

                if (matches.size() == 1) {
                    resolved_block = matches[0];
                    if (auto iit = imported_ops_.find(resolved_block->import_alias); iit != imported_ops_.end()) {
                        resolved_imp = &iit->second;
                    }
                } else if (matches.size() > 1) {
                    error(call->span,
                          "Ambiguous call to '" + op + "' on layer '" + layer_arg_name +
                              "': multiple 'block' declarations use alias '" + op + "'",
                          "E062",
                          "ambiguous layer block call",
                          "call the specific block directly via `x >> b." + matches[0]->name + "()`");
                    return OomType::scalar(OomType::Kind::Error);
                } else if (auto ait = arch_blocks_.find(op); ait != arch_blocks_.end()) {
                    resolved_block = &ait->second;
                    if (auto iit = imported_ops_.find(resolved_block->import_alias); iit != imported_ops_.end()) {
                        resolved_imp = &iit->second;
                    }
                } else if (auto iit = imported_ops_.find(op); iit != imported_ops_.end()) {
                    resolved_imp = &iit->second;
                }
            } else if (auto ait = arch_blocks_.find(op); ait != arch_blocks_.end()) {
                // Top-level `block <op>: ...;` called directly as `x >> <op>(...)`
                resolved_block = &ait->second;
                if (auto iit = imported_ops_.find(resolved_block->import_alias); iit != imported_ops_.end()) {
                    resolved_imp = &iit->second;
                }
            } else if (auto iit = imported_ops_.find(op); iit != imported_ops_.end()) {
                resolved_imp = &iit->second;
                auto bit = alias_to_blocks_.find(op);
                if (bit != alias_to_blocks_.end() && !bit->second.empty()) {
                    const auto& cands = bit->second;
                    if (cands.size() == 1) {
                        const BlockInstanceInfo* only = cands[0];
                        if (only->layer_name.empty()) {
                            resolved_block = only;
                        } else if (has_prefix_arg) {
                            // Unambiguous layer-scoped block invoked as `x >> swiglu_ffn(l, ...)`
                            resolved_block = only;
                        } else {
                            error(call->span,
                                  "Block '" + only->name + "' is declared inside layer '" + only->layer_name +
                                      "' and requires a layer/index argument or member call",
                                  "E062",
                                  "layer-scoped block called without layer reference",
                                  "call `x >> b." + only->name + "()` (with `let b = a." + only->layer_name +
                                      "[l];`), `x >> " + op + "(b)`, or `x >> " + op + "(l)`");
                            return OomType::scalar(OomType::Kind::Error);
                        }
                    } else {
                        // Multiple blocks instantiate the same alias -> check if exactly one top-level matches
                        std::vector<const BlockInstanceInfo*> top_only;
                        for (const auto* c : cands) {
                            if (c->layer_name.empty()) top_only.push_back(c);
                        }
                        if (top_only.size() == 1 && !has_prefix_arg) {
                            resolved_block = top_only[0];
                        } else {
                            error(call->span,
                                  "Ambiguous call to imported block '" + op +
                                      "': multiple 'block' instances exist in 'fn arch'",
                                  "E062",
                                  "ambiguous block call",
                                  std::string("call a specific instance directly, e.g. `x >> ") +
                                      (cands[0]->layer_name.empty() ? "a." : "b.") + cands[0]->name + "()`");
                            return OomType::scalar(OomType::Kind::Error);
                        }
                    }
                }
            }

            if (!resolved_imp) {
                return OomType::scalar(OomType::Kind::Error);
            }

            // Stateful import enforcement (E062):
            // If an imported `.oom` declares any `weight` or `cache` in its `fn arch`, calling it when NO
            // `block` instantiates it in the caller's `fn arch` MUST emit E062!
            if (!resolved_block && resolved_imp->has_weights_or_caches) {
                error(call->span,
                      "Imported block '" + op +
                          "' declares weights/caches and must be instantiated in 'fn arch' via 'block <name>: " +
                          op + ";'",
                      "E062",
                      "stateful imported block not instantiated in 'fn arch'",
                      "declare `block " + op + ";` (or `block <inst>: " + op +
                          " mapping { ... };`) inside `fn arch` or `layer`, then call `x >> a." + op +
                          "()` / `x >> b." + op + "()`");
                return OomType::scalar(OomType::Kind::Error);
            }

            if (call->lhs) {
                if (resolved_block) {
                    add_ref(call->lhs->span, resolved_block->symbol_idx, /*is_member_ref=*/false);
                } else {
                    // Stateless imported operator: link directly to imported `.oom` `fn forward`
                    add_ref(call->lhs->span, resolved_imp->symbol_idx);
                    if (!resolved_imp->target_path.empty()) {
                        res_.import_links.push_back({call->lhs->span, resolved_imp->target_path,
                                                     resolved_imp->path, resolved_imp->forward_name_span});
                    }
                }
            }

            return check_imported_block_call(in_ty, call, arg_tys, *resolved_imp, resolved_block, op);
        }

        std::vector<std::string> op_cands;
        for (const auto& d : oom_builtin_op_docs()) {
            if (is_pipeline_only_op_name(d.name)) op_cands.push_back(d.name);
        }
        for (const auto& kv : imported_ops_) op_cands.push_back(kv.first);
        for (const auto& kv : arch_blocks_) op_cands.push_back(kv.first);
        for (const auto& kv : helper_fns_) op_cands.push_back(kv.first);
        std::string sug = suggest_closest(op, op_cands);
        error(call->span,
              "Unknown pipeline operator '" + op + "'",
              "E034",
              "unrecognized operator",
              sug.empty()
                  ? "check built-in operator names (e.g. linear, rmsnorm, relu, swiglu, gqa_attention) or add an `import` statement"
                  : ("did you mean `>> " + sug + "(...)`?"));
        return OomType::scalar(OomType::Kind::Error);
    }

    void build_arch_highlights() {
        res_.arch_highlights.clear();
        if (!mod_.arch_fn.present) return;

        std::vector<ArchHighlightSymbol>                         nodes;
        std::unordered_map<std::string, size_t>                  id_to_node;
        std::unordered_map<size_t, size_t>                       sym_idx_to_node;
        std::unordered_set<std::string>                          param_ids;
        std::vector<std::string>                                 weight_like_ids;
        std::unordered_map<std::string, std::unordered_set<std::string>> param_direct_deps;
        std::unordered_map<std::string, std::unordered_set<std::string>> weight_direct_params;
        std::unordered_map<std::string, std::unordered_set<std::string>> fallbacks;

        auto register_node = [&](const std::string&    id,
                                 const std::string&    name,
                                 const std::string&    kind,
                                 const SourceSpan&     def_span,
                                 std::optional<size_t> sym_idx) -> size_t {
            auto it = id_to_node.find(id);
            if (it != id_to_node.end()) {
                if (sym_idx.has_value()) sym_idx_to_node[*sym_idx] = it->second;
                return it->second;
            }
            const size_t idx = nodes.size();
            ArchHighlightSymbol sym;
            sym.id   = id;
            sym.name = name;
            sym.kind = kind;
            if (is_valid_hl_span(def_span)) {
                sym.ranges.push_back(def_span);
                sym.trigger_ranges.push_back(def_span);
            }
            nodes.push_back(std::move(sym));
            id_to_node[id] = idx;
            if (sym_idx.has_value()) sym_idx_to_node[*sym_idx] = idx;
            return idx;
        };

        auto find_arch_sym = [&](const std::string& name) -> std::optional<size_t> {
            auto it = arch_member_sym_idx_.find(name);
            return (it != arch_member_sym_idx_.end()) ? std::optional<size_t>(it->second) : std::nullopt;
        };

        auto find_layer_sym = [&](const std::string& layer_name, const std::string& member_name) -> std::optional<size_t> {
            auto lit = layer_member_sym_idx_.find(layer_name);
            if (lit == layer_member_sym_idx_.end()) return std::nullopt;
            auto mit = lit->second.find(member_name);
            return (mit != lit->second.end()) ? std::optional<size_t>(mit->second) : std::nullopt;
        };

        // Pass 1: Register every distinct arch param, weight, cache, prefix, layer, and layer member in declaration order
        for (const auto& st : mod_.arch_fn.body) {
            if (!st) continue;
            switch (st->kind) {
                case Stmt::Kind::Let: {
                    if (st->name.empty()) break;
                    register_node(st->name, st->name, "param", st->name_span, find_arch_sym(st->name));
                    param_ids.insert(st->name);
                    break;
                }
                case Stmt::Kind::Weight: {
                    const auto& wd = st->weight_decl;
                    if (wd.name.empty()) break;
                    const size_t idx = register_node(wd.name, wd.name, "weight", wd.name_span, find_arch_sym(wd.name));
                    if (wd.tensor_name_expr && is_valid_hl_span(wd.tensor_name_expr->span)) {
                        nodes[idx].trigger_ranges.push_back(wd.tensor_name_expr->span);
                    }
                    weight_like_ids.push_back(wd.name);
                    break;
                }
                case Stmt::Kind::Prefix: {
                    const auto& pd = st->prefix_decl;
                    if (pd.name.empty()) break;
                    const size_t idx = register_node(pd.name, pd.name, "prefix", pd.name_span, find_arch_sym(pd.name));
                    if (pd.prefix_expr && is_valid_hl_span(pd.prefix_expr->span)) {
                        nodes[idx].trigger_ranges.push_back(pd.prefix_expr->span);
                    }
                    weight_like_ids.push_back(pd.name);
                    break;
                }
                case Stmt::Kind::Cache: {
                    const auto& cd = st->cache_decl;
                    if (cd.name.empty()) break;
                    register_node(cd.name, cd.name, "cache", cd.name_span, find_arch_sym(cd.name));
                    weight_like_ids.push_back(cd.name);
                    break;
                }
                case Stmt::Kind::Block: {
                    const auto& bd = st->block_decl;
                    if (bd.name.empty()) break;
                    const size_t bidx = register_node(bd.name, bd.name, "block", bd.name_span, find_arch_sym(bd.name));
                    if (!bd.is_shorthand && is_valid_hl_span(bd.alias_span)) {
                        nodes[bidx].trigger_ranges.push_back(bd.alias_span);
                    }
                    if (bd.prefix_expr && is_valid_hl_span(bd.prefix_expr->span)) {
                        nodes[bidx].trigger_ranges.push_back(bd.prefix_expr->span);
                    }
                    weight_like_ids.push_back(bd.name);
                    break;
                }
                case Stmt::Kind::Layer: {
                    const auto& ld = st->layer_decl;
                    if (ld.name.empty()) break;
                    const size_t lidx = register_node(ld.name, ld.name, "layer", ld.name_span, find_arch_sym(ld.name));
                    if (ld.prefix_expr && is_valid_hl_span(ld.prefix_expr->span)) {
                        nodes[lidx].trigger_ranges.push_back(ld.prefix_expr->span);
                    }
                    weight_like_ids.push_back(ld.name);
                    for (const auto& wd : ld.weights) {
                        if (wd.name.empty()) continue;
                        const std::string wid = ld.name + "." + wd.name;
                        const size_t widx = register_node(wid, wd.name, "weight", wd.name_span, find_layer_sym(ld.name, wd.name));
                        if (wd.tensor_name_expr && is_valid_hl_span(wd.tensor_name_expr->span)) {
                            nodes[widx].trigger_ranges.push_back(wd.tensor_name_expr->span);
                        }
                        weight_like_ids.push_back(wid);
                    }
                    for (const auto& pd : ld.prefixes) {
                        if (pd.name.empty()) continue;
                        const std::string pid = ld.name + "." + pd.name;
                        const size_t pidx = register_node(pid, pd.name, "prefix", pd.name_span, find_layer_sym(ld.name, pd.name));
                        if (pd.prefix_expr && is_valid_hl_span(pd.prefix_expr->span)) {
                            nodes[pidx].trigger_ranges.push_back(pd.prefix_expr->span);
                        }
                        weight_like_ids.push_back(pid);
                    }
                    for (const auto& bd : ld.blocks) {
                        if (bd.name.empty()) continue;
                        const std::string bid = ld.name + "." + bd.name;
                        const size_t bidx = register_node(bid, bd.name, "block", bd.name_span, find_layer_sym(ld.name, bd.name));
                        if (!bd.is_shorthand && is_valid_hl_span(bd.alias_span)) {
                            nodes[bidx].trigger_ranges.push_back(bd.alias_span);
                        }
                        if (bd.prefix_expr && is_valid_hl_span(bd.prefix_expr->span)) {
                            nodes[bidx].trigger_ranges.push_back(bd.prefix_expr->span);
                        }
                        weight_like_ids.push_back(bid);
                    }
                    break;
                }
                default:
                    break;
            }
        }

        if (nodes.empty()) return;

        // Pass 2: Extract param->param, weight/cache/layer->param, and weight->fallback dependency edges
        auto collect_params_from_expr = [&](const ExprPtr& e, std::unordered_set<std::string>& dst, const std::string& exclude = "") {
            std::vector<std::string> idents;
            collect_expr_idents(e, idents);
            for (const auto& id : idents) {
                if (id != exclude && param_ids.count(id)) {
                    dst.insert(id);
                }
            }
        };

        auto collect_params_from_tensor_type = [&](const TensorTypeNode& tt, std::unordered_set<std::string>& dst) {
            for (const auto& d : tt.dims) {
                collect_params_from_expr(d.expr, dst);
                collect_params_from_expr(d.default_expr, dst);
            }
        };

        for (const auto& st : mod_.arch_fn.body) {
            if (!st) continue;
            switch (st->kind) {
                case Stmt::Kind::Let: {
                    if (!st->name.empty()) {
                        collect_params_from_expr(st->expr, param_direct_deps[st->name], st->name);
                    }
                    break;
                }
                case Stmt::Kind::Weight: {
                    const auto& wd = st->weight_decl;
                    if (!wd.name.empty()) {
                        collect_params_from_tensor_type(wd.type, weight_direct_params[wd.name]);
                        if (!wd.fallback_weight.empty() && id_to_node.count(wd.fallback_weight)) {
                            fallbacks[wd.name].insert(wd.fallback_weight);
                        }
                    }
                    break;
                }
                case Stmt::Kind::Prefix: {
                    const auto& pd = st->prefix_decl;
                    if (!pd.name.empty()) {
                        collect_params_from_expr(pd.prefix_expr, weight_direct_params[pd.name]);
                    }
                    break;
                }
                case Stmt::Kind::Cache: {
                    const auto& cd = st->cache_decl;
                    if (!cd.name.empty()) {
                        collect_params_from_expr(cd.len_expr, weight_direct_params[cd.name]);
                        collect_params_from_expr(cd.dim_expr.expr, weight_direct_params[cd.name]);
                        collect_params_from_expr(cd.dim_expr.default_expr, weight_direct_params[cd.name]);
                    }
                    break;
                }
                case Stmt::Kind::Block: {
                    const auto& bd = st->block_decl;
                    if (!bd.name.empty()) {
                        collect_params_from_expr(bd.prefix_expr, weight_direct_params[bd.name]);
                        if (auto iit = imported_ops_.find(bd.import_alias); iit != imported_ops_.end()) {
                            for (const auto& dname : iit->second.arch_weight_dim_params) {
                                if (param_ids.count(dname)) {
                                    weight_direct_params[bd.name].insert(dname);
                                }
                            }
                        }
                    }
                    break;
                }
                case Stmt::Kind::Layer: {
                    const auto& ld = st->layer_decl;
                    if (!ld.name.empty()) {
                        collect_params_from_expr(ld.count_expr, weight_direct_params[ld.name]);
                        collect_params_from_expr(ld.prefix_expr, weight_direct_params[ld.name]);
                        for (const auto& wd : ld.weights) {
                            if (wd.name.empty()) continue;
                            const std::string wid = ld.name + "." + wd.name;
                            collect_params_from_tensor_type(wd.type, weight_direct_params[wid]);
                            if (!wd.fallback_weight.empty()) {
                                const std::string scoped_fb = ld.name + "." + wd.fallback_weight;
                                if (id_to_node.count(scoped_fb)) {
                                    fallbacks[wid].insert(scoped_fb);
                                } else if (id_to_node.count(wd.fallback_weight)) {
                                    fallbacks[wid].insert(wd.fallback_weight);
                                }
                            }
                        }
                        for (const auto& pd : ld.prefixes) {
                            if (pd.name.empty()) continue;
                            const std::string pid = ld.name + "." + pd.name;
                            collect_params_from_expr(pd.prefix_expr, weight_direct_params[pid]);
                        }
                        for (const auto& bd : ld.blocks) {
                            if (bd.name.empty()) continue;
                            const std::string bid = ld.name + "." + bd.name;
                            collect_params_from_expr(ld.count_expr, weight_direct_params[bid]);
                            collect_params_from_expr(ld.prefix_expr, weight_direct_params[bid]);
                            collect_params_from_expr(bd.prefix_expr, weight_direct_params[bid]);
                            if (auto iit = imported_ops_.find(bd.import_alias); iit != imported_ops_.end()) {
                                for (const auto& dname : iit->second.arch_weight_dim_params) {
                                    if (param_ids.count(dname)) {
                                        weight_direct_params[bid].insert(dname);
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                default:
                    break;
            }
        }

        // Pass 3: Gather all reference spans across the entire file (trimming Member refs `a.foo` -> `foo`)
        for (const auto& ref : res_.references) {
            auto it = sym_idx_to_node.find(ref.symbol_idx);
            if (it == sym_idx_to_node.end()) continue;
            auto& node = nodes[it->second];
            SourceSpan sp = ref.is_member_ref ? trim_member_ident_span(ref.span, node.name) : ref.span;
            if (is_valid_hl_span(sp)) {
                node.ranges.push_back(sp);
                node.trigger_ranges.push_back(sp);
            }
        }

        // Pass 4: Transitive param ancestors/descendants & full weight_params closure
        std::unordered_map<std::string, std::unordered_set<std::string>> param_rev_deps;
        for (const auto& [p, deps] : param_direct_deps) {
            for (const auto& d : deps) {
                param_rev_deps[d].insert(p);
            }
        }

        auto transitive_closure = [](const std::string& start,
                                     const std::unordered_map<std::string, std::unordered_set<std::string>>& adj) {
            std::unordered_set<std::string> visited;
            std::queue<std::string> q;
            q.push(start);
            while (!q.empty()) {
                std::string cur = std::move(q.front());
                q.pop();
                auto ait = adj.find(cur);
                if (ait == adj.end()) continue;
                for (const auto& nxt : ait->second) {
                    if (nxt != start && visited.insert(nxt).second) {
                        q.push(nxt);
                    }
                }
            }
            return visited;
        };

        std::unordered_map<std::string, std::unordered_set<std::string>> ancestors;
        std::unordered_map<std::string, std::unordered_set<std::string>> descendants;
        for (const auto& p : param_ids) {
            ancestors[p]   = transitive_closure(p, param_direct_deps);
            descendants[p] = transitive_closure(p, param_rev_deps);
        }

        std::unordered_map<std::string, std::unordered_set<std::string>> weight_params;
        for (const auto& w : weight_like_ids) {
            auto& wp = weight_params[w];
            auto dit = weight_direct_params.find(w);
            if (dit != weight_direct_params.end()) {
                for (const auto& p : dit->second) {
                    wp.insert(p);
                    auto ait = ancestors.find(p);
                    if (ait != ancestors.end()) {
                        wp.insert(ait->second.begin(), ait->second.end());
                    }
                }
            }
        }

        // Pass 5: Assign deterministic Golden-Angle colors, compute exact relatedIds, sort/dedup spans
        const double seed = compute_arch_hue_seed(mod_);
        constexpr double kGoldenAngle = 137.507764;

        for (size_t i = 0; i < nodes.size(); ++i) {
            auto& node = nodes[i];
            const double hue = std::fmod(seed + static_cast<double>(i) * kGoldenAngle, 360.0);
            node.dark_bg       = hsl_to_hex(hue, 0.50, 0.19);
            node.bright_bg     = hsl_to_hex(hue, 0.78, 0.37);
            node.bright_border = hsl_to_hex(hue, 0.90, 0.62);
            node.bright_fg     = "#ffffff";

            std::unordered_set<std::string> rel;
            rel.insert(node.id);
            if (node.kind == "param") {
                std::unordered_set<std::string> p_star;
                p_star.insert(node.id);
                if (auto ait = ancestors.find(node.id); ait != ancestors.end()) {
                    p_star.insert(ait->second.begin(), ait->second.end());
                }
                if (auto dit = descendants.find(node.id); dit != descendants.end()) {
                    p_star.insert(dit->second.begin(), dit->second.end());
                }
                rel.insert(p_star.begin(), p_star.end());
                for (const auto& w : weight_like_ids) {
                    const auto& wp = weight_params[w];
                    bool intersects = false;
                    for (const auto& p : p_star) {
                        if (wp.count(p)) {
                            intersects = true;
                            break;
                        }
                    }
                    if (intersects) {
                        rel.insert(w);
                        rel.insert(wp.begin(), wp.end());
                    }
                }
            } else {
                if (auto wpit = weight_params.find(node.id); wpit != weight_params.end()) {
                    rel.insert(wpit->second.begin(), wpit->second.end());
                }
                if (auto fbit = fallbacks.find(node.id); fbit != fallbacks.end()) {
                    rel.insert(fbit->second.begin(), fbit->second.end());
                }
            }

            node.related_ids.clear();
            node.related_ids.push_back(node.id);
            for (const auto& other : nodes) {
                if (other.id != node.id && rel.count(other.id)) {
                    node.related_ids.push_back(other.id);
                }
            }

            sort_and_dedup_spans(node.ranges);
            sort_and_dedup_spans(node.trigger_ranges);
        }

        res_.arch_highlights = std::move(nodes);
    }

    // ========================================================================
    // Executable Pipeline .oom Typechecking (import + importcpp + weights + module + fn main)
    // ========================================================================
    void check_executable_module() {
        if (!mod_.main_fn.present) {
            error({0, 0, 0, 0},
                  "Missing required 'fn main(...)' definition in executable .oom",
                  "E025",
                  "no 'fn main' found in executable pipeline",
                  "define `fn main(req: Request, state: State) -> Response { ... }`");
        }

        // 1. Validate sub-.oom imports (must be valid normal .oom modules)
        check_imports();
        for (const auto& imp : mod_.imports) {
            auto it = imported_ops_.find(imp.alias);
            if (it != imported_ops_.end() && it->second.sub_mod.is_executable()) {
                error(imp.path_span,
                      "Cannot import executable .oom '" + imp.path + "' as a neural sub-module",
                      "E023",
                      "imported file is an executable pipeline, not a normal computation-graph .oom",
                      "import normal .oom model modules (with `fn arch` + `fn forward`)");
            }
        }

        // 2. Validate `importcpp` declarations
        std::unordered_map<std::string, size_t> cpp_codec_syms;
        for (const auto& ci : mod_.cpp_imports) {
            if (ci.spec.empty()) {
                error(ci.spec_span, "Empty C++ codec spec in 'importcpp'", "E013",
                      "empty codec specifier", "specify a codec ID (e.g. \"tokenizer\", \"video_muxer\") or plugin path");
                continue;
            }
            if (ci.alias.empty() || !is_valid_oom_ident(ci.alias)) continue;
            if (imported_ops_.count(ci.alias) || cpp_codec_syms.count(ci.alias)) {
                error(ci.alias_span,
                      "Duplicate alias '" + ci.alias + "' in 'importcpp'",
                      "E022",
                      "alias already declared above",
                      "use a distinct alias with `as <unique_alias>`");
                continue;
            }
            OomType cty = OomType::scalar(OomType::Kind::CppCodecHandle);
            cty.ref_name = ci.spec;
            SymbolInfo sym;
            sym.name      = ci.alias;
            sym.container = "pipeline";
            sym.kind      = SymbolInfo::Kind::CppCodec;
            sym.type      = cty;
            sym.detail    = "importcpp \"" + ci.spec + "\"";
            sym.def_span  = ci.alias_span;
            const size_t sidx = res_.symbols.size();
            res_.symbols.push_back(std::move(sym));
            cpp_codec_syms[ci.alias] = sidx;

            BuiltinOpDoc doc;
            doc.name      = ci.alias;
            doc.signature = "in >> " + ci.alias + "(...) -> Tensor|bytes|string";
            doc.summary   = "C++ codec operator imported via `importcpp \"" + ci.spec + "\"`";
            doc.snippet   = ci.alias + "(${1})";
            res_.cpp_codec_docs.push_back(std::move(doc));

            res_.hovers.push_back({ci.span,
                "```oom\nimportcpp \"" + escape_hover_str(ci.spec) + "\" as " + ci.alias + ";\n```\n"
                "**C++ Codec Operator** (`llmoo_codec_plugin_v1`)\n\n"
                "Callable in `fn main` as `x >> " + ci.alias + "(...)` or `" + ci.alias + "(...)`."});
        }

        // 3. Validate `weights` bindings
        std::unordered_map<std::string, size_t> weights_syms;
        for (const auto& wd : mod_.weights_decls) {
            if (wd.name.empty()) continue;
            if (weights_syms.count(wd.name) || cpp_codec_syms.count(wd.name)) {
                error(wd.name_span,
                      "Duplicate weights handle '" + wd.name + "'",
                      "E022",
                      "identifier already declared above",
                      "choose a unique name for this `weights` declaration");
                continue;
            }
            for (const auto& arg : wd.args) {
                if (arg.name == "residency" && arg.value && arg.value->kind == Expr::Kind::StringLit) {
                    const std::string& rv = arg.value->str_val;
                    if (rv != "resident" && rv != "on_demand") {
                        error(arg.value->span,
                              "Invalid residency mode '" + rv + "' (expected \"resident\" or \"on_demand\")",
                              "E033",
                              "unknown residency policy",
                              "use `residency=\"resident\"` or `residency=\"on_demand\"`");
                    }
                }
            }
            OomType wty = OomType::scalar(OomType::Kind::WeightsHandle);
            wty.ref_name = wd.name;
            SymbolInfo sym;
            sym.name      = wd.name;
            sym.container = "pipeline";
            sym.kind      = SymbolInfo::Kind::Weights;
            sym.type      = wty;
            sym.detail    = "weights " + wd.name;
            sym.def_span  = wd.name_span;
            const size_t sidx = res_.symbols.size();
            res_.symbols.push_back(std::move(sym));
            weights_syms[wd.name] = sidx;
            res_.hovers.push_back({wd.name_span,
                "```oom\nweights " + wd.name + "(...)\n```\n"
                "**Multi-file Checkpoint Handle**\n\n"
                "Methods: `.exists()`, `.path()`, `.tensor(\"key\")`, `.meta_float(\"k\", def)`, `.meta_int(\"k\", def)`."});
        }

        // 4. Validate `module` instantiations
        std::unordered_map<std::string, size_t> module_syms;
        std::unordered_map<std::string, std::string> module_to_import;
        for (const auto& md : mod_.module_decls) {
            if (md.name.empty()) continue;
            if (module_syms.count(md.name) || weights_syms.count(md.name) || cpp_codec_syms.count(md.name)) {
                error(md.name_span,
                      "Duplicate module identifier '" + md.name + "'",
                      "E022",
                      "identifier already declared above",
                      "choose a unique name for this `module` declaration");
                continue;
            }
            auto iit = imported_ops_.find(md.import_alias);
            if (iit == imported_ops_.end()) {
                error(md.alias_span,
                      "Unknown imported .oom alias '" + md.import_alias + "' in 'module " + md.name + "'",
                      "E026",
                      "alias not imported",
                      "add `import \"<path.oom>\" as " + md.import_alias + ";` at the top of this file");
                continue;
            }
            res_.import_links.push_back({md.alias_span, iit->second.target_path, iit->second.path, iit->second.forward_name_span});

            bool has_weights_arg = false;
            for (const auto& arg : md.args) {
                if (arg.name == "weights" && arg.value) {
                    has_weights_arg = true;
                    if (arg.value->kind == Expr::Kind::Ident) {
                        auto wit = weights_syms.find(arg.value->str_val);
                        if (wit == weights_syms.end()) {
                            error(arg.value->span,
                                  "Undeclared weights handle '" + arg.value->str_val + "' in 'module " + md.name + "'",
                                  "E026",
                                  "unknown weights handle",
                                  "declare `weights " + arg.value->str_val + "(\"...\");` above this `module`");
                        } else {
                            res_.references.push_back({arg.value->span, wit->second, false});
                        }
                    }
                }
            }
            if (iit->second.has_weights_or_caches && !has_weights_arg) {
                error(md.span,
                      "Stateful sub-module '" + md.import_alias + "' requires `weights=<handle>` binding in 'module " + md.name + "'",
                      "E035",
                      "missing weights binding",
                      "pass `weights=<ckpt_handle>` when instantiating `" + md.import_alias + "`");
            }

            OomType mty = OomType::scalar(OomType::Kind::ModuleHandle);
            mty.ref_name = md.import_alias;
            SymbolInfo sym;
            sym.name      = md.name;
            sym.container = "pipeline";
            sym.kind      = SymbolInfo::Kind::Module;
            sym.type      = mty;
            sym.detail    = "module " + md.name + " = " + md.import_alias;
            sym.def_span  = md.name_span;
            const size_t sidx = res_.symbols.size();
            res_.symbols.push_back(std::move(sym));
            module_syms[md.name]      = sidx;
            module_to_import[md.name] = md.import_alias;

            BuiltinOpDoc doc;
            doc.name      = md.name;
            doc.signature = iit->second.doc.signature;
            doc.summary   = "Instantiated sub-.oom module (`" + md.import_alias + "` from \"" + iit->second.path + "\")";
            doc.snippet   = md.name + "(${1})";
            res_.pipeline_module_docs.push_back(std::move(doc));

            res_.hovers.push_back({md.name_span,
                "```oom\nmodule " + md.name + " = " + md.import_alias + "(...)\n```\n"
                "**Sub-.oom Module Instance**\n\n`" + iit->second.doc.signature + "`"});
        }

        // 5. Typecheck helper functions and `fn main` in executable pipeline scope
        std::unordered_map<std::string, const HelperFn*> exec_helpers;
        for (const auto& hf : mod_.helper_fns) {
            exec_helpers[hf.name] = &hf;
        }

        auto parse_exec_type = [&](const std::string& tname, const std::optional<TensorTypeNode>& tt) -> OomType {
            if (tt.has_value()) {
                return OomType::tensor(tt->dtype, {SymDim::ellipsis()});
            }
            if (tname == "Request")  return OomType::scalar(OomType::Kind::Request);
            if (tname == "State")    return OomType::scalar(OomType::Kind::State);
            if (tname == "Response") return OomType::scalar(OomType::Kind::Response);
            if (tname == "Config")   return OomType::scalar(OomType::Kind::Config);
            if (tname == "int")      return OomType::scalar(OomType::Kind::Int);
            if (tname == "float")    return OomType::scalar(OomType::Kind::Float);
            if (tname == "bool")     return OomType::scalar(OomType::Kind::Bool);
            if (tname == "string")   return OomType::scalar(OomType::Kind::String);
            if (tname == "bytes")    return OomType::scalar(OomType::Kind::Bytes);
            if (tname == "dict")     return OomType::scalar(OomType::Kind::Dict);
            if (tname == "tensor")   return OomType::tensor(DType::F32, {SymDim::ellipsis()});
            return OomType::scalar(OomType::Kind::Unknown);
        };

        auto check_exec_expr = [&](auto&& self, const ExprPtr& e) -> OomType {
            if (!e) return OomType::scalar(OomType::Kind::Unknown);
            switch (e->kind) {
                case Expr::Kind::IntLit:    return OomType::scalar(OomType::Kind::Int);
                case Expr::Kind::FloatLit:  return OomType::scalar(OomType::Kind::Float);
                case Expr::Kind::BoolLit:   return OomType::scalar(OomType::Kind::Bool);
                case Expr::Kind::StringLit: return OomType::scalar(OomType::Kind::String);
                case Expr::Kind::DictLit: {
                    for (const auto& [k, v] : e->dict_entries) (void)self(self, v);
                    return OomType::scalar(OomType::Kind::Dict);
                }
                case Expr::Kind::ListLit: {
                    OomType elem = OomType::scalar(OomType::Kind::Unknown);
                    for (const auto& el : e->elements) elem = self(self, el);
                    if (elem.kind == OomType::Kind::Int)    return OomType::scalar(OomType::Kind::IntList);
                    if (elem.kind == OomType::Kind::Float)  return OomType::scalar(OomType::Kind::FloatList);
                    if (elem.kind == OomType::Kind::String) return OomType::scalar(OomType::Kind::StrList);
                    return OomType::scalar(OomType::Kind::Unknown);
                }
                case Expr::Kind::TupleLit: {
                    OomType t;
                    t.kind = OomType::Kind::Tuple;
                    for (const auto& el : e->elements) t.tuple_elems.push_back(self(self, el));
                    return t;
                }
                case Expr::Kind::Ident: {
                    if (auto* b = lookup_var(e->str_val)) {
                        add_ref(e->span, b->symbol_idx, false);
                        return b->type;
                    }
                    if (auto wit = weights_syms.find(e->str_val); wit != weights_syms.end()) {
                        add_ref(e->span, wit->second, false);
                        return res_.symbols[wit->second].type;
                    }
                    if (auto mit = module_syms.find(e->str_val); mit != module_syms.end()) {
                        add_ref(e->span, mit->second, false);
                        return res_.symbols[mit->second].type;
                    }
                    if (auto cit = cpp_codec_syms.find(e->str_val); cit != cpp_codec_syms.end()) {
                        add_ref(e->span, cit->second, false);
                        return res_.symbols[cit->second].type;
                    }
                    if (imported_ops_.count(e->str_val) || exec_helpers.count(e->str_val)) {
                        return OomType::scalar(OomType::Kind::Unknown);
                    }
                    error(e->span, "Undeclared identifier '" + e->str_val + "'", "E026",
                          "unknown identifier", "declare this variable or import/module before using it");
                    return OomType::scalar(OomType::Kind::Error);
                }
                case Expr::Kind::Member: {
                    OomType base = self(self, e->lhs);
                    (void)base;
                    return OomType::scalar(OomType::Kind::Unknown);
                }
                case Expr::Kind::Index: {
                    (void)self(self, e->lhs);
                    (void)self(self, e->rhs);
                    return OomType::scalar(OomType::Kind::Unknown);
                }
                case Expr::Kind::Unary: {
                    return self(self, e->lhs);
                }
                case Expr::Kind::Binary: {
                    OomType lt = self(self, e->lhs);
                    OomType rt = self(self, e->rhs);
                    if (e->op == TokenKind::EqEq || e->op == TokenKind::BangEq ||
                        e->op == TokenKind::Lt || e->op == TokenKind::LtEq ||
                        e->op == TokenKind::Gt || e->op == TokenKind::GtEq ||
                        e->op == TokenKind::AmpAmp || e->op == TokenKind::BarBar) {
                        return OomType::scalar(OomType::Kind::Bool);
                    }
                    if (lt.kind == OomType::Kind::Tensor || rt.kind == OomType::Kind::Tensor) {
                        return (lt.kind == OomType::Kind::Tensor) ? lt : rt;
                    }
                    if (lt.kind == OomType::Kind::Float || rt.kind == OomType::Kind::Float) {
                        return OomType::scalar(OomType::Kind::Float);
                    }
                    return lt;
                }
                case Expr::Kind::Ternary: {
                    (void)self(self, e->cond);
                    OomType tt = self(self, e->lhs);
                    OomType ft = self(self, e->rhs);
                    return (tt.kind != OomType::Kind::Unknown) ? tt : ft;
                }
                case Expr::Kind::Call: {
                    for (const auto& a : e->args) (void)self(self, a.value);
                    const std::string& callee = e->str_val;
                    if (!callee.empty()) {
                        if (auto mit = module_syms.find(callee); mit != module_syms.end()) {
                            res_.references.push_back({e->lhs ? e->lhs->span : e->span, mit->second, false});
                            auto iit = imported_ops_.find(module_to_import[callee]);
                            return (iit != imported_ops_.end()) ? iit->second.return_type
                                                                : OomType::tensor(DType::F32, {SymDim::ellipsis()});
                        }
                        if (auto cit = cpp_codec_syms.find(callee); cit != cpp_codec_syms.end()) {
                            res_.references.push_back({e->lhs ? e->lhs->span : e->span, cit->second, false});
                            return OomType::scalar(OomType::Kind::Unknown);
                        }
                        if (callee == "response") return OomType::scalar(OomType::Kind::Response);
                        if (callee == "zeros" || callee == "ones" || callee == "full" ||
                            callee == "randn" || callee == "arange" || callee == "tensor") {
                            return OomType::tensor(DType::F32, {SymDim::ellipsis()});
                        }
                        if (callee == "unload" || callee == "cache_has") return OomType::scalar(OomType::Kind::Bool);
                        if (callee == "cache_get" || callee == "cache_put") return OomType::scalar(OomType::Kind::Unknown);
                        if (callee == "int" || callee == "len" || callee == "round" || callee == "floor" || callee == "ceil") return OomType::scalar(OomType::Kind::Int);
                        if (callee == "float" || callee == "sqrt" || callee == "rsqrt" || callee == "sin" || callee == "cos" ||
                            callee == "exp" || callee == "expm1" || callee == "log" || callee == "pow" || callee == "abs" ||
                            callee == "min" || callee == "max" || callee == "clamp" || callee == "tanh" ||
                            callee == "sigmoid" || callee == "silu" || callee == "round_bf16" ||
                            callee == "reduce_mean" || callee == "reduce_sum" || callee == "std") {
                            return OomType::scalar(OomType::Kind::Float);
                        }
                        if (auto hit = exec_helpers.find(callee); hit != exec_helpers.end()) {
                            return parse_exec_type(hit->second->return_type.dtype_text,
                                                   hit->second->return_type.dims.empty()
                                                       ? std::nullopt
                                                       : std::optional<TensorTypeNode>(hit->second->return_type));
                        }
                        if (auto iit = imported_ops_.find(callee); iit != imported_ops_.end()) {
                            return iit->second.return_type;
                        }
                    } else if (e->lhs && e->lhs->kind == Expr::Kind::Member) {
                        (void)self(self, e->lhs->lhs);
                        const std::string& m = e->lhs->str_val;
                        if (m == "int" || m == "meta_int" || m == "shape" || m == "numel" || m == "len") return OomType::scalar(OomType::Kind::Int);
                        if (m == "float" || m == "meta_float") return OomType::scalar(OomType::Kind::Float);
                        if (m == "bool" || m == "has" || m == "exists" || m == "contains") return OomType::scalar(OomType::Kind::Bool);
                        if (m == "str" || m == "path" || m == "trim") return OomType::scalar(OomType::Kind::String);
                        if (m == "tensor") return OomType::tensor(DType::F32, {SymDim::ellipsis()});
                        if (m == "bytes")  return OomType::scalar(OomType::Kind::Bytes);
                        return OomType::scalar(OomType::Kind::Unknown);
                    }
                    return OomType::scalar(OomType::Kind::Unknown);
                }
                case Expr::Kind::Pipe: {
                    OomType lt = self(self, e->lhs);
                    if (e->rhs && e->rhs->kind == Expr::Kind::Call) {
                        for (const auto& a : e->rhs->args) (void)self(self, a.value);
                        const std::string& op = e->rhs->str_val;
                        if (auto mit = module_syms.find(op); mit != module_syms.end()) {
                            res_.references.push_back({e->rhs->lhs ? e->rhs->lhs->span : e->rhs->span, mit->second, false});
                            auto iit = imported_ops_.find(module_to_import[op]);
                            return (iit != imported_ops_.end()) ? iit->second.return_type
                                                                : OomType::tensor(DType::F32, {SymDim::ellipsis()});
                        }
                        if (auto cit = cpp_codec_syms.find(op); cit != cpp_codec_syms.end()) {
                            res_.references.push_back({e->rhs->lhs ? e->rhs->lhs->span : e->rhs->span, cit->second, false});
                            return OomType::scalar(OomType::Kind::Unknown);
                        }
                        if (auto iit = imported_ops_.find(op); iit != imported_ops_.end()) {
                            res_.import_links.push_back({e->rhs->lhs ? e->rhs->lhs->span : e->rhs->span,
                                                         iit->second.target_path, iit->second.path,
                                                         iit->second.forward_name_span});
                            return iit->second.return_type;
                        }
                        if (auto hit = exec_helpers.find(op); hit != exec_helpers.end()) {
                            return parse_exec_type(hit->second->return_type.dtype_text,
                                                   hit->second->return_type.dims.empty()
                                                       ? std::nullopt
                                                       : std::optional<TensorTypeNode>(hit->second->return_type));
                        }
                        return lt.kind == OomType::Kind::Tensor ? lt : OomType::tensor(DType::F32, {SymDim::ellipsis()});
                    }
                    return self(self, e->rhs);
                }
            }
            return OomType::scalar(OomType::Kind::Unknown);
        };

        auto check_exec_stmts = [&](auto&& self_stmts, const std::vector<StmtPtr>& stmts, const std::string& container) -> void {
            for (const auto& st : stmts) {
                if (!st) continue;
                switch (st->kind) {
                    case Stmt::Kind::Let: {
                        OomType ty = check_exec_expr(check_exec_expr, st->expr);
                        if (st->type_ann.has_value()) {
                            ty = OomType::tensor(st->type_ann->dtype, {SymDim::ellipsis()});
                        } else if (!st->scalar_type_ann.empty()) {
                            ty = parse_exec_type(st->scalar_type_ann, std::nullopt);
                        }
                        const size_t sidx = add_symbol(SymbolInfo{st->name, container, SymbolInfo::Kind::Variable, ty, "", st->name_span});
                        define_var(st->name, VarBinding{ty, st->is_mut, sidx});
                        break;
                    }
                    case Stmt::Kind::TupleLet: {
                        OomType ty = check_exec_expr(check_exec_expr, st->expr);
                        for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                            OomType et = (ty.kind == OomType::Kind::Tuple && i < ty.tuple_elems.size())
                                             ? ty.tuple_elems[i]
                                             : OomType::tensor(DType::F32, {SymDim::ellipsis()});
                            const size_t sidx = add_symbol(SymbolInfo{st->tuple_names[i], container, SymbolInfo::Kind::Variable,
                                                                      et, "", st->tuple_spans[i]});
                            define_var(st->tuple_names[i], VarBinding{et, false, sidx});
                        }
                        break;
                    }
                    case Stmt::Kind::Assign: {
                        OomType val_ty = check_exec_expr(check_exec_expr, st->expr);
                        (void)val_ty;
                        auto* b = lookup_var(st->name);
                        if (!b) {
                            error(st->name_span, "Assignment to undeclared variable '" + st->name + "'", "E026",
                                  "undeclared variable", "declare `let mut " + st->name + " = ...;` first");
                        } else {
                            add_ref(st->name_span, b->symbol_idx, false);
                            if (!b->is_mut) {
                                error(st->name_span, "Cannot reassign immutable variable '" + st->name + "'", "E027",
                                      "immutable binding", "declare `let mut " + st->name + " = ...;`");
                            }
                        }
                        break;
                    }
                    case Stmt::Kind::For: {
                        (void)check_exec_expr(check_exec_expr, st->range_start);
                        (void)check_exec_expr(check_exec_expr, st->range_end);
                        push_scope();
                        const size_t lidx = add_symbol(SymbolInfo{st->name, container, SymbolInfo::Kind::LoopVar,
                                                                  OomType::scalar(OomType::Kind::Int), "loop index", st->name_span});
                        define_var(st->name, VarBinding{OomType::scalar(OomType::Kind::Int), false, lidx});
                        self_stmts(self_stmts, st->body, container);
                        pop_scope();
                        break;
                    }
                    case Stmt::Kind::While: {
                        (void)check_exec_expr(check_exec_expr, st->expr);
                        push_scope();
                        self_stmts(self_stmts, st->body, container);
                        pop_scope();
                        break;
                    }
                    case Stmt::Kind::If: {
                        (void)check_exec_expr(check_exec_expr, st->expr);
                        push_scope();
                        self_stmts(self_stmts, st->body, container);
                        pop_scope();
                        if (!st->else_body.empty()) {
                            push_scope();
                            self_stmts(self_stmts, st->else_body, container);
                            pop_scope();
                        }
                        break;
                    }
                    case Stmt::Kind::Return: {
                        (void)check_exec_expr(check_exec_expr, st->expr);
                        break;
                    }
                    case Stmt::Kind::ExprStmt: {
                        (void)check_exec_expr(check_exec_expr, st->expr);
                        break;
                    }
                    case Stmt::Kind::Weight:
                    case Stmt::Kind::Prefix:
                    case Stmt::Kind::Cache:
                    case Stmt::Kind::Layer:
                    case Stmt::Kind::Block: {
                        error(st->span,
                              "Neural graph declaration is forbidden inside executable .oom; move into an imported sub-.oom",
                              "E064",
                              "graph declaration forbidden in executable .oom",
                              "declare weights/caches/layers inside a normal .oom file");
                        break;
                    }
                }
            }
        };

        for (const auto& hf : mod_.helper_fns) {
            push_scope();
            for (const auto& p : hf.params) {
                OomType pt = parse_exec_type(p.type_name, p.tensor_type);
                const size_t pidx = add_symbol(SymbolInfo{p.name, hf.name, SymbolInfo::Kind::Param, pt, "", p.name_span});
                define_var(p.name, VarBinding{pt, false, pidx});
            }
            check_exec_stmts(check_exec_stmts, hf.body, hf.name);
            pop_scope();
        }

        if (mod_.main_fn.present) {
            add_symbol(SymbolInfo{"main", "pipeline", SymbolInfo::Kind::Function,
                                  parse_exec_type(mod_.main_fn.return_type_name, mod_.main_fn.return_tensor_type),
                                  "executable pipeline entrypoint", mod_.main_fn.name_span});
            push_scope();
            for (const auto& p : mod_.main_fn.params) {
                if (p.default_expr) (void)check_exec_expr(check_exec_expr, p.default_expr);
                OomType pt = parse_exec_type(p.type_name, p.tensor_type);
                const size_t pidx = add_symbol(SymbolInfo{p.name, "main", SymbolInfo::Kind::Param, pt, "", p.name_span});
                define_var(p.name, VarBinding{pt, false, pidx});
            }
            check_exec_stmts(check_exec_stmts, mod_.main_fn.body, "main");
            pop_scope();
        }
    }

    const OomModule&                                                         mod_;
    std::string                                                              base_dir_;
    std::vector<std::string>                                                 import_stack_;
    std::unordered_map<std::string, InheritedScalar>                         inherited_scalars_;
    std::unordered_map<std::string, InheritedScalar>                         own_arch_scalars_;
    std::unordered_map<std::string, std::string>                             inherited_sym_overrides_;
    std::unordered_map<std::string, ImportedOpInfo>                          imported_ops_;
    std::unordered_map<std::string, BlockInstanceInfo>                       arch_blocks_;
    std::unordered_map<std::string, std::unordered_map<std::string, BlockInstanceInfo>> layer_blocks_;
    std::unordered_map<std::string, std::vector<const BlockInstanceInfo*>>   alias_to_blocks_;
    std::unordered_map<std::string, std::string>                             layer_prefix_templates_;
    std::unordered_map<std::string, HelperFnInfo>                            helper_fns_;
    TypeCheckResult                                                          res_;
    std::vector<std::unordered_map<std::string, VarBinding>>                 scopes_;
    std::unordered_map<std::string, size_t>                                  arch_member_sym_idx_;
    std::unordered_map<std::string, std::unordered_map<std::string, size_t>> layer_member_sym_idx_;
    std::unordered_map<std::string, int64_t>                                 arch_const_ints_;
    std::unordered_map<std::string, std::string>                             arch_sym_aliases_;
    std::unordered_set<std::string>                                          arch_dynamic_dims_;
    std::unordered_set<std::string>                                          free_dim_symbols_;
    std::vector<std::string>                                                 active_loop_vars_;
    std::optional<size_t>                                                    arch_fn_sym_idx_;
    std::optional<size_t>                                                    forward_fn_sym_idx_;
    std::string                                                              arch_param_name_ = "a";
    OomType                                                                  expected_return_type_;
    bool                                                                     in_arch_         = false;
    bool                                                                     in_train_        = false;
    bool                                                                     in_optimize_     = false;
    bool                                                                     allow_free_dims_ = false;
    bool                                                                     saw_return_      = false;
};

} // namespace

TypeCheckResult typecheck_oom(const OomModule& mod, const std::string& base_dir) {
    TypeChecker tc(mod, base_dir);
    return tc.run();
}

} // namespace llmoo::oom
