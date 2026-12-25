// FILE_PATH: tests/standalone_st_quant_verify.cu
// Standalone CUDA Verification & Head-to-Head GGUF Parity Benchmark for Zero-Inflation Safetensors Quant Kernels.
// Build example:
//   nvcc -O3 -std=c++17 -arch=sm_61 -Iinclude -Isrc/backend/cuda \
//        tests/standalone_st_quant_verify.cu -lcublas -o /tmp/st_quant_cuda_test
#define LLMOO_ST_QUANT_NO_MODEL_IO 1

#include "llmoo/backend/safetensors_quant_pack.hpp"
#include "cuda_kernels.cuh"
#include "cuda_safetensors_quant.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using namespace llmoo::st_quant;
using namespace llmoo::cuda_st_quant;

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA FAIL %s at %s:%d\n",                            \
                         cudaGetErrorString(_e), __FILE__, __LINE__);                  \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CUBLAS(expr)                                                             \
    do {                                                                               \
        cublasStatus_t _s = (expr);                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "cuBLAS FAIL %d at %s:%d\n", int(_s), __FILE__, __LINE__); \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// Exhaustive GPU FP8 bit-exactness test kernel
__global__ void test_fp8_lut_kernel(const uint8_t* __restrict__ in_bytes,
                                    float* __restrict__ out_e4m3,
                                    float* __restrict__ out_e5m2) {
    const int i = threadIdx.x; // 0..63 -> 4 bytes each = 256 values
    const uint32_t q = reinterpret_cast<const uint32_t*>(in_bytes)[i];
    const float2 a0 = st_fp8x2_lo_to_f2_unscaled<false>(q);
    const float2 a1 = st_fp8x2_hi_to_f2_unscaled<false>(q);
    out_e4m3[i * 4 + 0] = a0.x * 256.0f;
    out_e4m3[i * 4 + 1] = a0.y * 256.0f;
    out_e4m3[i * 4 + 2] = a1.x * 256.0f;
    out_e4m3[i * 4 + 3] = a1.y * 256.0f;

    const float2 b0 = st_fp8x2_lo_to_f2_unscaled<true>(q);
    const float2 b1 = st_fp8x2_hi_to_f2_unscaled<true>(q);
    out_e5m2[i * 4 + 0] = b0.x;
    out_e5m2[i * 4 + 1] = b0.y;
    out_e5m2[i * 4 + 2] = b1.x;
    out_e5m2[i * 4 + 3] = b1.y;
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Write a minimal valid .safetensors file from raw tensor blobs
struct RawStWriteEntry {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

bool write_safetensors_file(const std::string& path,
                            const std::vector<RawStWriteEntry>& entries,
                            const std::string& meta_quant_json = "") {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!meta_quant_json.empty()) {
        hdr << "\"__metadata__\":{\"quantization\":" << llmoo::json_quote(meta_quant_json) << "}";
        first = false;
    }
    uint64_t off = 0;
    for (const auto& e : entries) {
        if (!first) hdr << ",";
        first = false;
        hdr << llmoo::json_quote(e.name) << ":{\"dtype\":" << llmoo::json_quote(e.dtype) << ",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i) hdr << ",";
            hdr << e.shape[i];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + e.bytes.size()) << "]}";
        off += e.bytes.size();
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() % 8u) != 0u) hs.push_back(' ');

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    uint64_t hlen = hs.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
    return ofs.good();
}

// Synthetic generators for MLX-Affine, GPTQ, AWQ, FP8
struct SynthAffine {
    std::vector<uint8_t> packed;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> biases_or_qzeros;
    std::vector<float>   ref_w; // [out_dim, in_dim] ground-truth FP32 weights
    StQuantHostPayload   host;
};

SynthAffine make_mlx_affine(int out_dim, int in_dim, int bits, int gs, StScaleDType sdt, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> qdist(0, (1u << bits) - 1u);
    std::uniform_real_distribution<float>   sdist(bits == 4 ? 0.005f : 0.0005f, bits == 4 ? 0.035f : 0.0025f);
    std::uniform_real_distribution<float>   bdist(-0.02f, 0.02f);

    const int pf = 32 / bits;
    const int n_groups = in_dim / gs;
    const size_t sc_eb = (sdt == StScaleDType::F32) ? 4u : 2u;

    SynthAffine s;
    s.packed.assign(static_cast<size_t>(out_dim) * (in_dim / pf) * 4u, 0u);
    s.scales.resize(static_cast<size_t>(out_dim) * n_groups * sc_eb);
    s.biases_or_qzeros.resize(static_cast<size_t>(out_dim) * n_groups * sc_eb);
    s.ref_w.resize(static_cast<size_t>(out_dim) * in_dim);

    auto write_sc = [&](uint8_t* ptr, size_t idx, float v) -> float {
        if (sdt == StScaleDType::F16) {
            uint16_t h = detail::f32_to_fp16_bits(v);
            std::memcpy(ptr + idx * 2u, &h, 2u);
            return detail::fp16_bits_to_f32(h);
        } else if (sdt == StScaleDType::BF16) {
            uint16_t h = detail::f32_to_bf16_bits(v);
            std::memcpy(ptr + idx * 2u, &h, 2u);
            return detail::bf16_bits_to_f32(h);
        }
        std::memcpy(ptr + idx * 4u, &v, 4u);
        return v;
    };

    const float half_mid = (bits == 4) ? 8.0f : 128.0f;
    auto* u32p = reinterpret_cast<uint32_t*>(s.packed.data());
    for (int r = 0; r < out_dim; ++r) {
        for (int g = 0; g < n_groups; ++g) {
            const size_t idx = static_cast<size_t>(r) * n_groups + g;
            const float sc = write_sc(s.scales.data(), idx, sdist(rng));
            const float bi = write_sc(s.biases_or_qzeros.data(), idx, -half_mid * sc + bdist(rng));
            for (int k = g * gs; k < (g + 1) * gs; ++k) {
                const uint32_t qv = qdist(rng);
                u32p[static_cast<size_t>(r) * (in_dim / pf) + (k / pf)] |= (qv << ((k % pf) * bits));
                s.ref_w[static_cast<size_t>(r) * in_dim + k] = sc * static_cast<float>(qv) + bi;
            }
        }
    }
    std::string err;
    if (!repack_mlx_affine_buffers_to_st_quant(
            "mlx_w", s.packed.data(), s.packed.size(),
            s.scales.data(), s.scales.size(),
            s.biases_or_qzeros.data(), s.biases_or_qzeros.size(),
            sdt, bits, gs, out_dim, in_dim, s.host, &err)) {
        std::fprintf(stderr, "repack_mlx_affine failed: %s\n", err.c_str());
        std::exit(1);
    }
    return s;
}

SynthAffine make_gptq_awq(int out_dim, int in_dim, int bits, int gs, bool is_awq, bool gptq_plus_one, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> qdist(0, (1u << bits) - 1u);
    std::uniform_int_distribution<uint32_t> zdist(bits == 4 ? 5u : 120u, bits == 4 ? 9u : 134u);
    std::uniform_real_distribution<float>   sdist(bits == 4 ? 0.005f : 0.0005f, bits == 4 ? 0.03f : 0.0025f);

    const int pf = 32 / bits;
    const int n_groups = in_dim / gs;
    static constexpr int kAwqUnpack4[8] = {0, 4, 1, 5, 2, 6, 3, 7};

    SynthAffine s;
    const size_t qw_u32 = is_awq
        ? (static_cast<size_t>(in_dim) * static_cast<size_t>(out_dim / pf))
        : (static_cast<size_t>(in_dim / pf) * static_cast<size_t>(out_dim));
    s.packed.assign(qw_u32 * 4u, 0u);
    s.scales.resize(static_cast<size_t>(n_groups) * out_dim * 2u);
    s.biases_or_qzeros.assign(static_cast<size_t>(n_groups) * (out_dim / pf) * 4u, 0u);
    s.ref_w.resize(static_cast<size_t>(out_dim) * in_dim);

    auto* qw_p = reinterpret_cast<uint32_t*>(s.packed.data());
    auto* qz_p = reinterpret_cast<uint32_t*>(s.biases_or_qzeros.data());
    auto* sc_p = reinterpret_cast<uint16_t*>(s.scales.data());

    for (int g = 0; g < n_groups; ++g) {
        for (int o = 0; o < out_dim; ++o) {
            const uint16_t sc_h = detail::f32_to_fp16_bits(sdist(rng));
            sc_p[static_cast<size_t>(g) * out_dim + o] = sc_h;
            const float sc = detail::fp16_bits_to_f32(sc_h);

            const uint32_t raw_z = zdist(rng);
            const uint32_t zv    = raw_z + (gptq_plus_one ? 1u : 0u);
            const int sub = o % pf;
            const int zsh = (is_awq && bits == 4) ? (kAwqUnpack4[sub] * 4) : (sub * bits);
            qz_p[static_cast<size_t>(g) * (out_dim / pf) + (o / pf)] |= (raw_z << zsh);

            for (int k = g * gs; k < (g + 1) * gs; ++k) {
                const uint32_t qv = qdist(rng);
                if (is_awq) {
                    const int wsh = (bits == 4) ? (kAwqUnpack4[sub] * 4) : (sub * 8);
                    qw_p[static_cast<size_t>(k) * (out_dim / pf) + (o / pf)] |= (qv << wsh);
                } else {
                    const int wsh = (k % pf) * bits;
                    qw_p[static_cast<size_t>(k / pf) * out_dim + o] |= (qv << wsh);
                }
                s.ref_w[static_cast<size_t>(o) * in_dim + k] = sc * (static_cast<float>(qv) - static_cast<float>(zv));
            }
        }
    }

    std::string err;
    if (!repack_gptq_awq_buffers_to_st_quant(
            is_awq ? "awq_w" : "gptq_w",
            s.packed.data(), s.packed.size(),
            s.scales.data(), s.scales.size(),
            s.biases_or_qzeros.data(), s.biases_or_qzeros.size(),
            StScaleDType::F16, bits, gs, out_dim, in_dim,
            is_awq, gptq_plus_one, s.host, &err)) {
        std::fprintf(stderr, "repack_gptq_awq failed: %s\n", err.c_str());
        std::exit(1);
    }
    return s;
}

struct SynthFp8 {
    std::vector<uint8_t> raw_fp8;
    std::vector<uint8_t> raw_scale_f32;
    std::vector<float>   ref_w;
    StQuantHostPayload   host;
};

SynthFp8 make_fp8(int out_dim, int in_dim, bool is_e5m2, int sr, int sc, int br, int bc, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.2f);

    SynthFp8 s;
    const size_t nel = static_cast<size_t>(out_dim) * in_dim;
    s.raw_fp8.resize(nel);
    s.raw_scale_f32.resize(static_cast<size_t>(sr) * sc * 4u);
    s.ref_w.resize(nel);

    std::vector<float> sc_vals(static_cast<size_t>(sr) * sc);
    for (size_t i = 0; i < sc_vals.size(); ++i) {
        const float sv = sdist(rng);
        std::memcpy(s.raw_scale_f32.data() + i * 4u, &sv, 4u);
        sc_vals[i] = detail::fp16_bits_to_f32(detail::f32_to_fp16_bits(sv));
    }
    for (int r = 0; r < out_dim; ++r) {
        const int r_i = (sr <= 1) ? 0 : std::min(sr - 1, r / br);
        for (int c = 0; c < in_dim; ++c) {
            const int c_i = (sc <= 1) ? 0 : std::min(sc - 1, c / bc);
            const size_t idx = static_cast<size_t>(r) * in_dim + c;
            const float v = nd(rng) * 16.0f;
            const uint8_t b = is_e5m2 ? detail::f32_to_fp8_e5m2(v) : detail::f32_to_fp8_e4m3(v);
            s.raw_fp8[idx] = b;
            const float dv = is_e5m2 ? detail::fp8_e5m2_to_f32(b) : detail::fp8_e4m3_to_f32(b);
            s.ref_w[idx] = dv * sc_vals[static_cast<size_t>(r_i) * sc + c_i];
        }
    }
    std::string err;
    if (!pack_fp8_buffers_to_st_quant(
            is_e5m2 ? "fp8_e5m2" : "fp8_e4m3",
            s.raw_fp8.data(), s.raw_fp8.size(), is_e5m2, out_dim, in_dim,
            s.raw_scale_f32.data(), s.raw_scale_f32.size(), StScaleDType::F32,
            sr, sc, br, bc, s.host, &err)) {
        std::fprintf(stderr, "pack_fp8 failed: %s\n", err.c_str());
        std::exit(1);
    }
    return s;
}

// Quantize float[M, K] -> Q8_1 on CPU (exact same math as quantize_f32_to_q8_1_kernel)
struct HostQ8_1 {
    std::vector<int8_t> qs;
    std::vector<float>  d;
    std::vector<float>  s;
    std::vector<float>  deq_x; // x_qs * x_d for exact Q8_1 kernel reference
};

HostQ8_1 quantize_q8_1_cpu(const std::vector<float>& x, int M, int K) {
    const int nb = K >> 5;
    HostQ8_1 q;
    q.qs.resize(static_cast<size_t>(M) * K);
    q.d.resize(static_cast<size_t>(M) * nb);
    q.s.resize(static_cast<size_t>(M) * nb);
    q.deq_x.resize(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            const size_t base = static_cast<size_t>(m) * K + (static_cast<size_t>(b) << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[base + j]));
            const float d  = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            float bsum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                int qi = static_cast<int>(std::nearbyint(x[base + j] * id));
                qi = std::max(-127, std::min(127, qi));
                q.qs[base + j] = static_cast<int8_t>(qi);
                q.deq_x[base + j] = static_cast<float>(qi) * d;
                bsum += static_cast<float>(qi) * d;
            }
            q.d[static_cast<size_t>(m) * nb + b] = d;
            q.s[static_cast<size_t>(m) * nb + b] = bsum;
        }
    }
    return q;
}

// Compute FP64 reference Y[M, N] = X[M, K] @ W[N, K]^T (+ bias + residual)
std::vector<float> matmul_ref_f64(const std::vector<float>& x,
                                  const std::vector<float>& w,
                                  const std::vector<float>* bias,
                                  const std::vector<float>* res,
                                  int M, int N, int K) {
    std::vector<float> y(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const size_t xo = static_cast<size_t>(m) * K;
            const size_t wo = static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x[xo + k]) * static_cast<double>(w[wo + k]);
            }
            if (bias) acc += static_cast<double>((*bias)[n]);
            if (res)  acc += static_cast<double>((*res)[static_cast<size_t>(m) * N + n]);
            y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
    return y;
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

struct DevStWeightBuf {
    void*             d_w  = nullptr;
    void*             d_sb = nullptr;
    CudaStQuantWeight view;

    void upload(const StQuantHostPayload& p) {
        free_all();
        CHECK_CUDA(cudaMalloc(&d_w, std::max<size_t>(16u, p.w_data.size())));
        CHECK_CUDA(cudaMalloc(&d_sb, std::max<size_t>(16u, p.sb_f16.size() * 2u)));
        CHECK_CUDA(cudaMemcpy(d_w, p.w_data.data(), p.w_data.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sb, p.sb_f16.data(), p.sb_f16.size() * 2u, cudaMemcpyHostToDevice));
        view = CudaStQuantWeight::from_desc(p.desc, d_w, d_sb);
    }
    void free_all() {
        if (d_w)  { cudaFree(d_w);  d_w  = nullptr; }
        if (d_sb) { cudaFree(d_sb); d_sb = nullptr; }
    }
    ~DevStWeightBuf() { free_all(); }
};

// ============================================================================
// Part 1: Streaming pread Single & Sharded Safetensors Reader Verification
// ============================================================================
bool run_streaming_reader_tests() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/st_quant_cuda_reader_" + std::to_string(
#if !defined(_WIN32)
        static_cast<int>(::getpid())
#else
        42
#endif
    );
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const int out_d = 128, in_d = 256;
    auto mlx4 = make_mlx_affine(out_d, in_d, 4, 64, StScaleDType::BF16, 101);
    auto mlx8 = make_mlx_affine(out_d, in_d, 8, 128, StScaleDType::F16, 102);
    auto gptq = make_gptq_awq(out_d, in_d, 4, 128, false, true, 103);
    auto awq  = make_gptq_awq(out_d, in_d, 4, 128, true, false, 104);
    auto fp8e = make_fp8(out_d, in_d, false, 1, 2, 128, 128, 105);
    auto fp8m = make_fp8(out_d, in_d, true, out_d, 1, 1, in_d, 106);

    // Shard 0: MLX-4 + GPTQ-4 + FP8-E4M3
    std::vector<RawStWriteEntry> s0 = {
        {"model.layers.0.self_attn.q_proj.weight", "U32", {out_d, in_d / 8}, mlx4.packed},
        {"model.layers.0.self_attn.q_proj.scales", "BF16", {out_d, in_d / 64}, mlx4.scales},
        {"model.layers.0.self_attn.q_proj.biases", "BF16", {out_d, in_d / 64}, mlx4.biases_or_qzeros},
        {"model.layers.0.self_attn.k_proj.qweight", "I32", {in_d / 8, out_d}, gptq.packed},
        {"model.layers.0.self_attn.k_proj.scales", "F16", {in_d / 128, out_d}, gptq.scales},
        {"model.layers.0.self_attn.k_proj.qzeros", "I32", {in_d / 128, out_d / 8}, gptq.biases_or_qzeros},
        {"model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {out_d, in_d}, fp8e.raw_fp8},
        {"model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", {1, 2}, fp8e.raw_scale_f32},
    };
    // Shard 1: MLX-8 + AWQ-4 + FP8-E5M2 + dense norm
    std::vector<uint8_t> norm_b(in_d * 4u, 0u);
    for (int i = 0; i < in_d; ++i) { float v = 1.0f; std::memcpy(norm_b.data() + i * 4u, &v, 4u); }
    std::vector<RawStWriteEntry> s1 = {
        {"model.layers.0.self_attn.v_proj.weight", "U32", {out_d, in_d / 4}, mlx8.packed},
        {"model.layers.0.self_attn.v_proj.scales", "F16", {out_d, in_d / 128}, mlx8.scales},
        {"model.layers.0.self_attn.v_proj.biases", "F16", {out_d, in_d / 128}, mlx8.biases_or_qzeros},
        {"model.layers.0.self_attn.o_proj.qweight", "I32", {in_d, out_d / 8}, awq.packed},
        {"model.layers.0.self_attn.o_proj.scales", "F16", {in_d / 128, out_d}, awq.scales},
        {"model.layers.0.self_attn.o_proj.qzeros", "I32", {in_d / 128, out_d / 8}, awq.biases_or_qzeros},
        {"model.layers.0.mlp.up_proj.weight", "F8_E5M2", {out_d, in_d}, fp8m.raw_fp8},
        {"model.layers.0.mlp.up_proj.weight_scale_inv", "F32", {out_d, 1}, fp8m.raw_scale_f32},
        {"model.layers.0.input_layernorm.weight", "F32", {in_d}, norm_b},
    };

    bool ok = write_safetensors_file(dir + "/model-00001-of-00002.safetensors", s0) &&
              write_safetensors_file(dir + "/model-00002-of-00002.safetensors", s1);
    {
        std::ofstream idxf(dir + "/model.safetensors.index.json");
        idxf << "{\"metadata\":{},\"weight_map\":{";
        bool first = true;
        for (const auto& e : s0) {
            if (!first) idxf << ",";
            first = false;
            idxf << llmoo::json_quote(e.name) << ":\"model-00001-of-00002.safetensors\"";
        }
        for (const auto& e : s1) {
            idxf << "," << llmoo::json_quote(e.name) << ":\"model-00002-of-00002.safetensors\"";
        }
        idxf << "}}";
    }
    if (!ok) {
        std::fprintf(stderr, "Failed to write synthetic sharded safetensors\n");
        fs::remove_all(dir, ec);
        return false;
    }

    StQuantReadStats stats;
    std::string err;
    std::unordered_map<std::string, StQuantHostPayload> loaded;
    ok = stream_safetensors_quant_tensors(
        dir,
        [&](StQuantHostPayload&& p) {
            loaded[p.name] = std::move(p);
            return true;
        },
        &stats, &err, /*normalize_hf_names=*/true);

    // Also test single-file streaming directly on shard 0
    StQuantReadStats single_stats;
    size_t single_cnt = 0;
    ok = ok && stream_safetensors_quant_tensors(
        dir + "/model-00001-of-00002.safetensors",
        [&](StQuantHostPayload&&) { ++single_cnt; return true; },
        &single_stats, &err, true);

    fs::remove_all(dir, ec);

    if (!ok) {
        std::fprintf(stderr, "stream_safetensors_quant_tensors failed: %s\n", err.c_str());
        return false;
    }

    auto verify_deq = [&](const std::string& name, const std::vector<float>& ref, StQuantFormat exp_fmt) -> bool {
        auto it = loaded.find(name);
        if (it == loaded.end() || it->second.desc.format != exp_fmt) {
            std::fprintf(stderr, "Missing or wrong format for %s\n", name.c_str());
            return false;
        }
        std::vector<float> deq;
        if (!dequant_st_quant_to_f32(it->second, deq)) return false;
        const float e = max_abs_err(deq, ref);
        if (e > 5e-4f) {
            std::fprintf(stderr, "Dequant mismatch for %s: max_abs_err=%g\n", name.c_str(), e);
            return false;
        }
        return true;
    };

    bool pass = (stats.n_shards == 2) && (single_cnt == 3) &&
                (stats.n_affine_q4 == 3) && (stats.n_affine_q8 == 1) &&
                (stats.n_fp8_e4m3 == 1) && (stats.n_fp8_e5m2 == 1) && (stats.n_dense == 1) &&
                verify_deq("blk.0.attn_q.weight", mlx4.ref_w, StQuantFormat::AffineQ4) &&
                verify_deq("blk.0.attn_k.weight", gptq.ref_w, StQuantFormat::AffineQ4) &&
                verify_deq("blk.0.attn_v.weight", mlx8.ref_w, StQuantFormat::AffineQ8) &&
                verify_deq("blk.0.attn_output.weight", awq.ref_w, StQuantFormat::AffineQ4) &&
                verify_deq("blk.0.ffn_gate.weight", fp8e.ref_w, StQuantFormat::Fp8E4M3) &&
                verify_deq("blk.0.ffn_up.weight", fp8m.ref_w, StQuantFormat::Fp8E5M2);

    std::printf("[STREAMING READER] %s | shards=%zu q4=%zu q8=%zu fp8=%zu+%zu dense=%zu | "
                "file=%zuB gpu=%zuB inflation=%.3fx peak_tmp=%.2fKB\n",
                pass ? "PASS" : "FAIL",
                stats.n_shards, stats.n_affine_q4, stats.n_affine_q8,
                stats.n_fp8_e4m3, stats.n_fp8_e5m2, stats.n_dense,
                stats.total_file_bytes, stats.total_gpu_bytes,
                stats.vram_inflation_ratio(),
                static_cast<double>(stats.peak_temp_bytes) / 1024.0);
    return pass;
}

// ============================================================================
// Part 2: Exhaustive GPU FP8 Bit-Exactness Verification
// ============================================================================
bool run_fp8_lut_test() {
    uint8_t h_in[256];
    for (int i = 0; i < 256; ++i) h_in[i] = static_cast<uint8_t>(i);
    uint8_t* d_in = nullptr;
    float *d_e4 = nullptr, *d_e5 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, 256));
    CHECK_CUDA(cudaMalloc(&d_e4, 256 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_e5, 256 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in, 256, cudaMemcpyHostToDevice));
    test_fp8_lut_kernel<<<1, 64>>>(d_in, d_e4, d_e5);
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_e4[256], h_e5[256];
    CHECK_CUDA(cudaMemcpy(h_e4, d_e4, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_e5, d_e5, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_in); cudaFree(d_e4); cudaFree(d_e5);

    float max_e4 = 0.0f, max_e5 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const uint8_t b = static_cast<uint8_t>(i);
        if (b != 0x7Fu && b != 0xFFu) {
            max_e4 = std::max(max_e4, std::fabs(h_e4[i] - detail::fp8_e4m3_to_f32(b)));
        }
        const float r5 = detail::fp8_e5m2_to_f32(b);
        if (std::isfinite(r5)) {
            max_e5 = std::max(max_e5, std::fabs(h_e5[i] - r5));
        }
    }
    const bool pass = (max_e4 == 0.0f && max_e5 == 0.0f);
    std::printf("[FP8 BIT-EXACT LUT] %s | E4M3FN(254 finite) max_err=%g | E5M2(248 finite) max_err=%g\n",
                pass ? "PASS" : "FAIL", max_e4, max_e5);
    return pass;
}

// ============================================================================
// Part 3: Full GPU Numerical Parity Suite (Decode, Split-K, FusedQKV,
//         FusedGateUp, FusedLMHead+Argmax, Dequant+cuBLAS, MMQ Prefill)
// ============================================================================
bool run_numerical_parity_suite(const CudaStHwInfo& hw, cublasHandle_t cublas) {
    bool all_ok = true;
    std::mt19937 rng(2026);
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    std::uniform_real_distribution<float> bdist(-0.2f, 0.2f);

    struct CaseSpec {
        std::string label;
        StQuantHostPayload payload;
        std::vector<float> ref_w;
    };

    const int N = 512, K = 1024;
    std::vector<CaseSpec> cases;
    {
        auto c = make_mlx_affine(N, K, 4, 32, StScaleDType::F16, 1);
        cases.push_back({"AffineQ4_MLX_gs32", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_mlx_affine(N, K, 4, 64, StScaleDType::BF16, 2);
        cases.push_back({"AffineQ4_MLX_gs64", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_mlx_affine(N, K, 4, 128, StScaleDType::F16, 3);
        cases.push_back({"AffineQ4_MLX_gs128", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_gptq_awq(N, K, 4, 128, false, true, 4);
        cases.push_back({"AffineQ4_GPTQ_gs128", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_gptq_awq(N, K, 4, 128, true, false, 5);
        cases.push_back({"AffineQ4_AWQ_gs128", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_mlx_affine(N, K, 8, 64, StScaleDType::F16, 6);
        cases.push_back({"AffineQ8_MLX_gs64", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_gptq_awq(N, K, 8, 128, false, false, 7);
        cases.push_back({"AffineQ8_GPTQ_gs128", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_fp8(N, K, false, 1, 1, N, K, 8);
        cases.push_back({"FP8_E4M3_PerTensor", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_fp8(N, K, false, N, 1, 1, K, 9);
        cases.push_back({"FP8_E4M3_PerRow", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_fp8(N, K, false, N / 128, K / 128, 128, 128, 10);
        cases.push_back({"FP8_E4M3_Blk128x128", std::move(c.host), std::move(c.ref_w)});
    }
    {
        auto c = make_fp8(N, K, true, N / 128, K / 128, 128, 128, 11);
        cases.push_back({"FP8_E5M2_Blk128x128", std::move(c.host), std::move(c.ref_w)});
    }

    const int M_pre = 128;
    std::vector<float> h_x(static_cast<size_t>(M_pre) * K);
    std::vector<float> h_bias(N), h_res(static_cast<size_t>(M_pre) * N);
    for (float& v : h_x)    v = xdist(rng);
    for (float& v : h_bias) v = bdist(rng);
    for (float& v : h_res)  v = bdist(rng);

    auto qx = quantize_q8_1_cpu(h_x, M_pre, K);
    const int nb = K >> 5;

    int8_t* d_xqs = nullptr;
    float *d_xd = nullptr, *d_xs = nullptr, *d_xf32 = nullptr;
    float *d_bias = nullptr, *d_res = nullptr, *d_y = nullptr, *d_sk = nullptr;
    half  *d_xf16 = nullptr, *d_wf16 = nullptr;
    float *d_am_v = nullptr, *d_out_v = nullptr;
    int32_t *d_am_i = nullptr, *d_out_tok = nullptr;

    CHECK_CUDA(cudaMalloc(&d_xqs, static_cast<size_t>(M_pre) * K));
    CHECK_CUDA(cudaMalloc(&d_xd, static_cast<size_t>(M_pre) * nb * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xs, static_cast<size_t>(M_pre) * nb * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xf32, static_cast<size_t>(M_pre) * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xf16, static_cast<size_t>(M_pre) * K * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_wf16, static_cast<size_t>(N) * K * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_bias, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_res, static_cast<size_t>(M_pre) * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(M_pre) * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sk, 16u * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_am_v, 1024 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_am_i, 1024 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_tok, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_v, sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_xqs, qx.qs.data(), qx.qs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xd, qx.d.data(), qx.d.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs, qx.s.data(), qx.s.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xf32, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
    f32_to_f16_kernel<<<(h_x.size() + 255) / 256, 256>>>(d_xf32, d_xf16, h_x.size());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::printf("\n=== CUDA NUMERICAL PARITY TABLE (vs FP64 CPU Reference, max_abs_err < 1e-3) ===\n");
    std::printf("%-22s | %9s | %9s | %9s | %9s | %9s | %10s | %9s | %s\n",
                "Format", "GEMV", "SplitK", "FusedQKV", "GateUp", "LMHead", "Deq+BLAS", "MMQ(M=16/128)", "Status");
    std::printf("-----------------------+-----------+-----------+-----------+-----------+-----------+------------+---------------+-------\n");

    for (const auto& cs : cases) {
        DevStWeightBuf dw;
        dw.upload(cs.payload);
        const bool is_aff = st_quant_is_affine(cs.payload.desc.format);

        // Reference weights dequantized from packed payload (exact FP16-rounded scales/biases)
        std::vector<float> deq_w;
        dequant_st_quant_to_f32(cs.payload, deq_w);
        const std::vector<float>& ref_x_l1 = is_aff ? qx.deq_x : h_x;

        // 1. GEMV (+ bias + residual)
        auto ref_gemv = matmul_ref_f64(ref_x_l1, deq_w, &h_bias, &h_res, 1, N, K);
        launch_st_quant_gemv(dw.view, d_bias, d_res, d_xqs, d_xd, d_xs, d_xf32, d_y, hw);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> got_gemv(N);
        CHECK_CUDA(cudaMemcpy(got_gemv.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const float err_gemv = max_abs_err(got_gemv, ref_gemv);

        // 2. Forced Split-K GEMV (split_k = 4)
        {
            const int sk = 4;
            const dim3 grid((N + 3) / 4, sk);
            if (dw.view.format == StQuantFormat::AffineQ4) {
                gemv_st_affine_q4_splitk_part_kernel<<<grid, 128>>>(
                    dw.view.w_u8, dw.view.w_sb, d_xqs, d_xd, d_xs, d_sk, N, K, dw.view.group_size, sk);
            } else if (dw.view.format == StQuantFormat::AffineQ8) {
                gemv_st_affine_q8_splitk_part_kernel<<<grid, 128>>>(
                    dw.view.w_i8, dw.view.w_sb, d_xqs, d_xd, d_xs, d_sk, N, K, dw.view.group_size, sk);
            } else if (dw.view.format == StQuantFormat::Fp8E4M3) {
                gemv_st_fp8_splitk_part_kernel<false><<<grid, 128>>>(
                    dw.view.w_u8, dw.view.w_sc, d_xf32, d_sk, N, K,
                    dw.view.scale_rows, dw.view.scale_cols, dw.view.blk_r, dw.view.blk_c, sk);
            } else {
                gemv_st_fp8_splitk_part_kernel<true><<<grid, 128>>>(
                    dw.view.w_u8, dw.view.w_sc, d_xf32, d_sk, N, K,
                    dw.view.scale_rows, dw.view.scale_cols, dw.view.blk_r, dw.view.blk_c, sk);
            }
            gemv_st_splitk_reduce_kernel<<<(N + 255) / 256, 256>>>(d_sk, d_bias, d_res, d_y, N, sk);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        std::vector<float> got_sk(N);
        CHECK_CUDA(cudaMemcpy(got_sk.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const float err_sk = max_abs_err(got_sk, ref_gemv);

        // 3. Fused QKV (slice N -> 256/128/128 using same weight buffers with smaller out_dim views)
        CudaStQuantWeight wq = dw.view, wk = dw.view, wv = dw.view;
        wq.out_dim = 256; wk.out_dim = 128; wv.out_dim = 128;
        float *d_yq = d_y, *d_yk = d_y + 256, *d_yv = d_y + 384;
        launch_st_quant_fused_qkv(wq, d_bias, wk, d_bias, wv, d_bias,
                                  d_xqs, d_xd, d_xs, d_xf32, d_yq, d_yk, d_yv);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> got_qkv(512);
        CHECK_CUDA(cudaMemcpy(got_qkv.data(), d_y, 512 * sizeof(float), cudaMemcpyDeviceToHost));
        auto ref_nores = matmul_ref_f64(ref_x_l1, deq_w, &h_bias, nullptr, 1, N, K);
        float err_qkv = 0.0f;
        for (int i = 0; i < 256; ++i) err_qkv = std::max(err_qkv, std::fabs(got_qkv[i] - ref_nores[i]));
        for (int i = 0; i < 128; ++i) err_qkv = std::max(err_qkv, std::fabs(got_qkv[256 + i] - ref_nores[i]));
        for (int i = 0; i < 128; ++i) err_qkv = std::max(err_qkv, std::fabs(got_qkv[384 + i] - ref_nores[i]));

        // 4. Fused Gate+Up (test both SwiGLU and GeGLU)
        float err_glu = 0.0f;
        for (bool is_geglu : {false, true}) {
            launch_st_quant_fused_gate_up(dw.view, d_bias, dw.view, d_bias, is_geglu,
                                          d_xqs, d_xd, d_xs, d_xf32, d_y);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> got_glu(N);
            CHECK_CUDA(cudaMemcpy(got_glu.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < N; ++i) {
                const float g = ref_nores[i];
                const float act = is_geglu
                    ? (0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + std::exp(-g)));
                err_glu = std::max(err_glu, std::fabs(got_glu[i] - act * g));
            }
        }

        // 5. Fused LMHead + Scale + Softcap + Argmax
        const float lm_scale = 0.75f, lm_cap = 30.0f;
        launch_st_quant_lmhead_argmax(dw.view, d_bias, d_xqs, d_xd, d_xs, d_xf32,
                                      nullptr, lm_scale, lm_cap, d_am_v, d_am_i, 1024,
                                      d_out_tok, d_out_v, hw);
        CHECK_CUDA(cudaDeviceSynchronize());
        int32_t got_tok = -1; float got_val = 0.0f;
        CHECK_CUDA(cudaMemcpy(&got_tok, d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&got_val, d_out_v, sizeof(float), cudaMemcpyDeviceToHost));
        int32_t ref_tok = 0; float ref_val = -FLT_MAX;
        for (int i = 0; i < N; ++i) {
            const float v = lm_cap * std::tanh((ref_nores[i] * lm_scale) / lm_cap);
            if (v > ref_val) { ref_val = v; ref_tok = i; }
        }
        const float err_lm = (got_tok == ref_tok) ? std::fabs(got_val - ref_val) : 999.0f;

        // 6. Dequant-to-F16 + cublasGemmEx Prefill (M = 64)
        const int M_blas = 64;
        launch_st_quant_dequant_rows_to_f16(dw.view, d_wf16, 0, N);
        const float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M_blas, K, &alpha,
            d_wf16, CUDA_R_16F, K,
            d_xf16, CUDA_R_16F, K,
            &beta, d_y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> got_blas(static_cast<size_t>(M_blas) * N);
        CHECK_CUDA(cudaMemcpy(got_blas.data(), d_y, got_blas.size() * sizeof(float), cudaMemcpyDeviceToHost));
        // Compute reference with FP16-rounded x & w (exact cublasGemmEx FP16 input precision)
        std::vector<float> x_f16_ref(static_cast<size_t>(M_blas) * K), w_f16_ref(deq_w.size());
        for (size_t i = 0; i < x_f16_ref.size(); ++i) x_f16_ref[i] = detail::fp16_bits_to_f32(detail::f32_to_fp16_bits(h_x[i]));
        for (size_t i = 0; i < w_f16_ref.size(); ++i) w_f16_ref[i] = detail::fp16_bits_to_f32(detail::f32_to_fp16_bits(deq_w[i]));
        auto ref_blas = matmul_ref_f64(x_f16_ref, w_f16_ref, nullptr, nullptr, M_blas, N, K);
        const float err_blas = max_abs_err(got_blas, ref_blas);

        // 7. Zero-Dequant MMQ Prefill (M = 16 skinny & M = 128 large tile) for AffineQ4 / AffineQ8
        float err_mmq = 0.0f;
        if (is_aff) {
            for (int m_test : {16, 128}) {
                launch_st_quant_mmq_prefill(dw.view, d_bias, d_res, d_xqs, d_xd, d_xs, d_y, m_test, hw);
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<float> got_m(static_cast<size_t>(m_test) * N);
                CHECK_CUDA(cudaMemcpy(got_m.data(), d_y, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost));
                auto ref_m = matmul_ref_f64(qx.deq_x, deq_w, &h_bias, &h_res, m_test, N, K);
                err_mmq = std::max(err_mmq, max_abs_err(got_m, ref_m));
            }
        }

        const bool ok = (err_gemv < 1e-3f && err_sk < 1e-3f && err_qkv < 1e-3f &&
                         err_glu < 1e-3f && err_lm < 1e-3f && err_blas < 1e-3f &&
                         (!is_aff || err_mmq < 1e-3f));
        if (!ok) all_ok = false;

        std::printf("%-22s | %9.2e | %9.2e | %9.2e | %9.2e | %9.2e | %10.2e | %13.2e | %s\n",
                    cs.label.c_str(), err_gemv, err_sk, err_qkv, err_glu, err_lm,
                    err_blas, is_aff ? err_mmq : 0.0f, ok ? "PASS" : "FAIL");
    }

    cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_xs); cudaFree(d_xf32);
    cudaFree(d_xf16); cudaFree(d_wf16); cudaFree(d_bias); cudaFree(d_res);
    cudaFree(d_y); cudaFree(d_sk); cudaFree(d_am_v); cudaFree(d_am_i);
    cudaFree(d_out_tok); cudaFree(d_out_v);
    return all_ok;
}

// ============================================================================
// Part 4: Head-to-Head VRAM & Kernel Throughput Benchmark vs GGUF Q4_0 / Q4_K / Q8_0
// ============================================================================
template <typename Fn>
double bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return static_cast<double>(ms) / static_cast<double>(iters);
}

void run_gguf_parity_benchmark(const CudaStHwInfo& hw, cublasHandle_t cublas) {
    struct Shape { const char* name; int out_dim; int in_dim; };
    const Shape shapes[] = {
        {"[4096, 4096]",   4096,   4096},
        {"[11008, 4096]",  11008,  4096},
        {"[5120, 27648]",  5120,   27648},
        {"[151936, 5120]", 151936, 5120},
    };

    std::printf("\n=== HEAD-TO-HEAD VRAM & DECODE (L=1) BANDWIDTH BENCHMARK (CUDA sm_%d%d, %d SMs) ===\n",
                hw.cc_major, hw.cc_minor, hw.sm_count);
    std::printf("%-15s | %-18s | %8s | %6s | %9s | %9s | %s\n",
                "Shape", "Format", "VRAM(MB)", "bpw", "Lat(us)", "Eff(GB/s)", "vs GGUF");
    std::printf("----------------+--------------------+----------+--------+-----------+-----------+----------\n");

    const int M_pre = 128;

    for (const auto& sh : shapes) {
        const int N = sh.out_dim, K = sh.in_dim;
        const size_t nel = static_cast<size_t>(N) * static_cast<size_t>(K);
        size_t free_b = 0, total_b = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));

        // Common L=1 activations
        int8_t* d_xqs = nullptr;
        float *d_xd = nullptr, *d_xs = nullptr, *d_xf32 = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_xqs, static_cast<size_t>(K)));
        CHECK_CUDA(cudaMalloc(&d_xd, static_cast<size_t>(K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xs, static_cast<size_t>(K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf32, static_cast<size_t>(K) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(N) * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xqs, 1, static_cast<size_t>(K)));
        CHECK_CUDA(cudaMemset(d_xd, 0, static_cast<size_t>(K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xs, 0, static_cast<size_t>(K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xf32, 0, static_cast<size_t>(K) * sizeof(float)));

        const int iters = (nel > 200000000ULL) ? 15 : 40;
        const int warps = 4;
        const int grid_nr1 = (N + warps - 1) / warps;

        // 1. GGUF Q4_0 baseline (18B / 32w = 4.50 bpw)
        double q4_0_gbps = 0.0, q4_k_gbps = 0.0, q8_0_gbps = 0.0;
        {
            const size_t bytes = (nel / 32u) * 18u;
            if (bytes + (64ULL << 20) < free_b) {
                uint8_t* d_raw = nullptr;
                CHECK_CUDA(cudaMalloc(&d_raw, bytes));
                CHECK_CUDA(cudaMemset(d_raw, 0x33, bytes));
                const double ms = bench_ms([&]() {
                    llmoo::cuda_kernels::gemv_q4_0_q8_1_kernel<<<grid_nr1, warps * 32>>>(
                        d_raw, nullptr, nullptr, d_xqs, d_xd, d_xs, d_y, N, K);
                }, 5, iters);
                q4_0_gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | baseline\n",
                            sh.name, "GGUF Q4_0", bytes / 1048576.0, 4.50, ms * 1e3, q4_0_gbps);
                cudaFree(d_raw);
            }
        }
        // 2. GGUF Q4_K baseline (144B / 256w = 4.50 bpw)
        if ((K & 255) == 0) {
            const size_t bytes = (nel / 256u) * 144u;
            if (bytes + (64ULL << 20) < free_b) {
                uint8_t* d_raw = nullptr;
                CHECK_CUDA(cudaMalloc(&d_raw, bytes));
                CHECK_CUDA(cudaMemset(d_raw, 0x33, bytes));
                const double ms = bench_ms([&]() {
                    llmoo::cuda_kernels::gemv_q4_k_q8_1_kernel<<<grid_nr1, warps * 32>>>(
                        d_raw, nullptr, nullptr, d_xqs, d_xd, d_xs, d_y, N, K);
                }, 5, iters);
                q4_k_gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | baseline\n",
                            sh.name, "GGUF Q4_K", bytes / 1048576.0, 4.50, ms * 1e3, q4_k_gbps);
                cudaFree(d_raw);
            }
        }
        // 3. ST_AFFINE_Q4 (gs=128 -> 0.53125 B/w = 4.25 bpw, 5.6% smaller than Q4_0/Q4_K!)
        {
            const size_t wb = nel / 2u;
            const size_t sb = (nel / 128u) * 4u;
            const size_t bytes = wb + sb;
            if (bytes + (64ULL << 20) < free_b) {
                uint8_t* d_w = nullptr; half2* d_sb = nullptr;
                CHECK_CUDA(cudaMalloc(&d_w, wb));
                CHECK_CUDA(cudaMalloc(&d_sb, sb));
                CHECK_CUDA(cudaMemset(d_w, 0x55, wb));
                CHECK_CUDA(cudaMemset(d_sb, 0x3C, sb));
                CudaStQuantWeight w;
                w.format = StQuantFormat::AffineQ4; w.w_u8 = d_w; w.w_sb = d_sb;
                w.out_dim = N; w.in_dim = K; w.group_size = 128;
                const double ms = bench_ms([&]() {
                    launch_st_quant_gemv(w, nullptr, nullptr, d_xqs, d_xd, d_xs, d_xf32, d_y, hw);
                }, 5, iters);
                const double gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                const double ref_bw = std::max(q4_0_gbps, q4_k_gbps);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | %6.1f%% Q4\n",
                            sh.name, "ST_AFFINE_Q4(128)", bytes / 1048576.0, 4.25, ms * 1e3, gbps,
                            ref_bw > 0 ? (100.0 * gbps / ref_bw) : 0.0);
                cudaFree(d_w); cudaFree(d_sb);
            }
        }
        // 4. GGUF Q8_0 baseline (34B / 32w = 8.50 bpw)
        {
            const size_t wb = nel;
            const size_t sb = (nel / 32u) * 2u;
            const size_t bytes = wb + sb;
            if (bytes + (64ULL << 20) < free_b) {
                int8_t* d_w = nullptr; half* d_sd = nullptr;
                CHECK_CUDA(cudaMalloc(&d_w, wb));
                CHECK_CUDA(cudaMalloc(&d_sd, sb));
                CHECK_CUDA(cudaMemset(d_w, 1, wb));
                CHECK_CUDA(cudaMemset(d_sd, 0x3C, sb));
                const double ms = bench_ms([&]() {
                    llmoo::cuda_kernels::gemv_q8_0_q8_1_nr2_kernel<<<((N + 1) / 2 + warps - 1) / warps, warps * 32>>>(
                        d_w, d_sd, nullptr, nullptr, d_xqs, d_xd, d_y, N, K);
                }, 5, iters);
                q8_0_gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | baseline\n",
                            sh.name, "GGUF Q8_0", bytes / 1048576.0, 8.50, ms * 1e3, q8_0_gbps);
                cudaFree(d_w); cudaFree(d_sd);
            } else {
                std::printf("%-15s | %-18s | %8.2f | %6.2f |   (skip: free VRAM %.0f MB)\n",
                            sh.name, "GGUF Q8_0", bytes / 1048576.0, 8.50, free_b / 1048576.0);
            }
        }
        // 5. ST_AFFINE_Q8 (gs=128 -> 1.03125 B/w = 8.25 bpw, 3% smaller than GGUF Q8_0!)
        {
            const size_t wb = nel;
            const size_t sb = (nel / 128u) * 4u;
            const size_t bytes = wb + sb;
            if (bytes + (64ULL << 20) < free_b) {
                int8_t* d_w = nullptr; half2* d_sb = nullptr;
                CHECK_CUDA(cudaMalloc(&d_w, wb));
                CHECK_CUDA(cudaMalloc(&d_sb, sb));
                CHECK_CUDA(cudaMemset(d_w, 1, wb));
                CHECK_CUDA(cudaMemset(d_sb, 0x3C, sb));
                CudaStQuantWeight w;
                w.format = StQuantFormat::AffineQ8; w.w_i8 = d_w; w.w_sb = d_sb;
                w.out_dim = N; w.in_dim = K; w.group_size = 128;
                const double ms = bench_ms([&]() {
                    launch_st_quant_gemv(w, nullptr, nullptr, d_xqs, d_xd, d_xs, d_xf32, d_y, hw);
                }, 5, iters);
                const double gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | %6.1f%% Q8\n",
                            sh.name, "ST_AFFINE_Q8(128)", bytes / 1048576.0, 8.25, ms * 1e3, gbps,
                            q8_0_gbps > 0 ? (100.0 * gbps / q8_0_gbps) : 0.0);
                cudaFree(d_w); cudaFree(d_sb);
            }
        }
        // 6. ST_FP8_E4M3 ([128,128] block scale -> 1.0001 B/w = 8.00 bpw, 2x smaller than FP16!)
        {
            const int sr = (N + 127) / 128, sc = (K + 127) / 128;
            const size_t wb = nel;
            const size_t sb = static_cast<size_t>(sr) * sc * 2u;
            const size_t bytes = wb + sb;
            if (bytes + (64ULL << 20) < free_b) {
                uint8_t* d_w = nullptr; half* d_sc = nullptr;
                CHECK_CUDA(cudaMalloc(&d_w, wb));
                CHECK_CUDA(cudaMalloc(&d_sc, sb));
                CHECK_CUDA(cudaMemset(d_w, 0x38, wb));
                CHECK_CUDA(cudaMemset(d_sc, 0x3C, sb));
                CudaStQuantWeight w;
                w.format = StQuantFormat::Fp8E4M3; w.w_u8 = d_w; w.w_sc = d_sc;
                w.out_dim = N; w.in_dim = K; w.scale_rows = sr; w.scale_cols = sc; w.blk_r = 128; w.blk_c = 128;
                const double ms = bench_ms([&]() {
                    launch_st_quant_gemv(w, nullptr, nullptr, d_xqs, d_xd, d_xs, d_xf32, d_y, hw);
                }, 5, iters);
                const double gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | %6.1f%% Q8\n",
                            sh.name, "ST_FP8_E4M3(128)", bytes / 1048576.0, 8.00, ms * 1e3, gbps,
                            q8_0_gbps > 0 ? (100.0 * gbps / q8_0_gbps) : 0.0);
                cudaFree(d_w); cudaFree(d_sc);
            }
        }
        // 7. ST_FP8_E5M2 (per-row -> 1.0005 B/w = 8.00 bpw)
        {
            const size_t wb = nel;
            const size_t sb = static_cast<size_t>(N) * 2u;
            const size_t bytes = wb + sb;
            if (bytes + (64ULL << 20) < free_b) {
                uint8_t* d_w = nullptr; half* d_sc = nullptr;
                CHECK_CUDA(cudaMalloc(&d_w, wb));
                CHECK_CUDA(cudaMalloc(&d_sc, sb));
                CHECK_CUDA(cudaMemset(d_w, 0x38, wb));
                CHECK_CUDA(cudaMemset(d_sc, 0x3C, sb));
                CudaStQuantWeight w;
                w.format = StQuantFormat::Fp8E5M2; w.w_u8 = d_w; w.w_sc = d_sc;
                w.out_dim = N; w.in_dim = K; w.scale_rows = N; w.scale_cols = 1; w.blk_r = 1; w.blk_c = K;
                const double ms = bench_ms([&]() {
                    launch_st_quant_gemv(w, nullptr, nullptr, d_xqs, d_xd, d_xs, d_xf32, d_y, hw);
                }, 5, iters);
                const double gbps = (static_cast<double>(bytes) / 1e9) / (ms * 1e-3);
                std::printf("%-15s | %-18s | %8.2f | %6.2f | %9.1f | %9.1f | %6.1f%% Q8\n",
                            sh.name, "ST_FP8_E5M2(row)", bytes / 1048576.0, 8.00, ms * 1e3, gbps,
                            q8_0_gbps > 0 ? (100.0 * gbps / q8_0_gbps) : 0.0);
                cudaFree(d_w); cudaFree(d_sc);
            }
        }
        std::printf("----------------+--------------------+----------+--------+-----------+-----------+----------\n");
        cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_xs); cudaFree(d_xf32); cudaFree(d_y);
    }

    // Prefill (M = 128) Benchmark on [4096, 4096] and [11008, 4096]
    std::printf("\n=== PREFILL (M=%d) COMPUTE THROUGHPUT BENCHMARK (MMQ vs Dequant+cuBLAS) ===\n", M_pre);
    std::printf("%-15s | %-24s | %9s | %9s\n", "Shape", "Path", "Lat(ms)", "TFLOPS");
    std::printf("----------------+--------------------------+-----------+----------\n");

    for (int si = 0; si < 2; ++si) {
        const int N = shapes[si].out_dim, K = shapes[si].in_dim;
        const double flops = 2.0 * static_cast<double>(M_pre) * N * K;

        int8_t* d_xqs = nullptr;
        float *d_xd = nullptr, *d_xs = nullptr, *d_y = nullptr;
        half  *d_xf16 = nullptr, *d_wf16 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_xqs, static_cast<size_t>(M_pre) * K));
        CHECK_CUDA(cudaMalloc(&d_xd, static_cast<size_t>(M_pre) * (K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xs, static_cast<size_t>(M_pre) * (K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf16, static_cast<size_t>(M_pre) * K * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_wf16, static_cast<size_t>(N) * K * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(M_pre) * N * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xqs, 1, static_cast<size_t>(M_pre) * K));
        CHECK_CUDA(cudaMemset(d_xd, 0, static_cast<size_t>(M_pre) * (K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xs, 0, static_cast<size_t>(M_pre) * (K >> 5) * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xf16, 0x3C, static_cast<size_t>(M_pre) * K * sizeof(half)));

        // ST_AFFINE_Q4 MMQ + Deq+cuBLAS
        {
            const size_t wb = (static_cast<size_t>(N) * K) / 2u;
            const size_t sb = (static_cast<size_t>(N) * K / 128u) * 4u;
            uint8_t* d_w = nullptr; half2* d_sb = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, wb)); CHECK_CUDA(cudaMalloc(&d_sb, sb));
            CHECK_CUDA(cudaMemset(d_w, 0x55, wb)); CHECK_CUDA(cudaMemset(d_sb, 0x3C, sb));
            CudaStQuantWeight w;
            w.format = StQuantFormat::AffineQ4; w.w_u8 = d_w; w.w_sb = d_sb;
            w.out_dim = N; w.in_dim = K; w.group_size = 128;

            const double ms_mmq = bench_ms([&]() {
                launch_st_quant_mmq_prefill(w, nullptr, nullptr, d_xqs, d_xd, d_xs, d_y, M_pre, hw);
            }, 3, 15);
            std::printf("%-15s | %-24s | %9.3f | %9.2f\n",
                        shapes[si].name, "ST_AFFINE_Q4 MMQ", ms_mmq, (flops / 1e12) / (ms_mmq * 1e-3));

            const float alpha = 1.0f, beta = 0.0f;
            const double ms_deq = bench_ms([&]() {
                launch_st_quant_dequant_rows_to_f16(w, d_wf16, 0, N);
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M_pre, K, &alpha,
                             d_wf16, CUDA_R_16F, K, d_xf16, CUDA_R_16F, K,
                             &beta, d_y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }, 3, 15);
            std::printf("%-15s | %-24s | %9.3f | %9.2f\n",
                        shapes[si].name, "ST_AFFINE_Q4 Deq+cuBLAS", ms_deq, (flops / 1e12) / (ms_deq * 1e-3));
            cudaFree(d_w); cudaFree(d_sb);
        }
        // ST_AFFINE_Q8 MMQ
        {
            const size_t wb = static_cast<size_t>(N) * K;
            const size_t sb = (static_cast<size_t>(N) * K / 128u) * 4u;
            int8_t* d_w = nullptr; half2* d_sb = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, wb)); CHECK_CUDA(cudaMalloc(&d_sb, sb));
            CHECK_CUDA(cudaMemset(d_w, 1, wb)); CHECK_CUDA(cudaMemset(d_sb, 0x3C, sb));
            CudaStQuantWeight w;
            w.format = StQuantFormat::AffineQ8; w.w_i8 = d_w; w.w_sb = d_sb;
            w.out_dim = N; w.in_dim = K; w.group_size = 128;

            const double ms_mmq = bench_ms([&]() {
                launch_st_quant_mmq_prefill(w, nullptr, nullptr, d_xqs, d_xd, d_xs, d_y, M_pre, hw);
            }, 3, 15);
            std::printf("%-15s | %-24s | %9.3f | %9.2f\n",
                        shapes[si].name, "ST_AFFINE_Q8 MMQ", ms_mmq, (flops / 1e12) / (ms_mmq * 1e-3));
            cudaFree(d_w); cudaFree(d_sb);
        }
        // ST_FP8_E4M3 Deq+cuBLAS
        {
            const int sr = (N + 127) / 128, sc = (K + 127) / 128;
            const size_t wb = static_cast<size_t>(N) * K;
            const size_t sb = static_cast<size_t>(sr) * sc * 2u;
            uint8_t* d_w = nullptr; half* d_sc = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, wb)); CHECK_CUDA(cudaMalloc(&d_sc, sb));
            CHECK_CUDA(cudaMemset(d_w, 0x38, wb)); CHECK_CUDA(cudaMemset(d_sc, 0x3C, sb));
            CudaStQuantWeight w;
            w.format = StQuantFormat::Fp8E4M3; w.w_u8 = d_w; w.w_sc = d_sc;
            w.out_dim = N; w.in_dim = K; w.scale_rows = sr; w.scale_cols = sc; w.blk_r = 128; w.blk_c = 128;

            const float alpha = 1.0f, beta = 0.0f;
            const double ms_deq = bench_ms([&]() {
                launch_st_quant_dequant_rows_to_f16(w, d_wf16, 0, N);
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M_pre, K, &alpha,
                             d_wf16, CUDA_R_16F, K, d_xf16, CUDA_R_16F, K,
                             &beta, d_y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }, 3, 15);
            std::printf("%-15s | %-24s | %9.3f | %9.2f\n",
                        shapes[si].name, "ST_FP8_E4M3 Deq+cuBLAS", ms_deq, (flops / 1e12) / (ms_deq * 1e-3));
            cudaFree(d_w); cudaFree(d_sc);
        }
        cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_xs);
        cudaFree(d_xf16); cudaFree(d_wf16); cudaFree(d_y);
    }
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    const CudaStHwInfo hw = CudaStHwInfo::from_device_prop(prop);
    std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MB, VRAM=%.1f GB)\n",
                prop.name, hw.cc_major, hw.cc_minor, hw.sm_count,
                hw.l2_bytes / 1048576.0, prop.totalGlobalMem / 1073741824.0);

    cublasHandle_t cublas = nullptr;
    CHECK_CUBLAS(cublasCreate(&cublas));

    const bool ok_reader = run_streaming_reader_tests();
    const bool ok_fp8lut = run_fp8_lut_test();
    const bool ok_parity = run_numerical_parity_suite(hw, cublas);
    run_gguf_parity_benchmark(hw, cublas);

    cublasDestroy(cublas);

    if (!ok_reader || !ok_fp8lut || !ok_parity) {
        std::fprintf(stderr, "\nOVERALL: FAILED\n");
        return 1;
    }
    std::printf("\nOVERALL: ALL CUDA TESTS PASSED!\n");
    return 0;
}
