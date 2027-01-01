#include "llmoo/model/ltx25_ops_abi.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using bf16 = __nv_bfloat16;
using namespace nvcuda;

void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

#define LTX_CUDA_CHECK(call)                                                                          \
    do {                                                                                              \
        cudaError_t _e = (call);                                                                      \
        if (_e != cudaSuccess) {                                                                      \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e));           \
        }                                                                                             \
    } while (0)

#define LTX_CUBLAS_CHECK(call)                                                                        \
    do {                                                                                              \
        cublasStatus_t _s = (call);                                                                   \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                            \
            throw std::runtime_error("cuBLAS error code " + std::to_string(static_cast<int>(_s)));    \
        }                                                                                             \
    } while (0)

// ============================================================================
// Lightweight mmap Safetensors Reader -> Direct Zero-Copy BF16 VRAM Upload
// ============================================================================
struct StTensorDesc {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t data_off = 0;
    size_t data_len = 0;
};

struct MappedSafetensors {
    int    fd   = -1;
    void*  base = nullptr;
    size_t size = 0;
    size_t data_start = 0;
    std::unordered_map<std::string, StTensorDesc> tensors;
    std::unordered_map<std::string, std::string>  metadata;

    ~MappedSafetensors() { close_map(); }
    void close_map() {
        if (base && base != MAP_FAILED) ::munmap(base, size);
        base = nullptr;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }

    bool open(const char* path, std::string& err) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) { err = std::string("Cannot open ") + path; return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 16) { err = "Invalid file size"; return false; }
        size = static_cast<size_t>(st.st_size);
        base = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; err = "mmap failed"; return false; }
        ::madvise(base, size, MADV_SEQUENTIAL);

        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        if (8 + hlen > size) { err = "Corrupt safetensors header"; return false; }
        data_start = 8 + static_cast<size_t>(hlen);
        const char* hptr = static_cast<const char*>(base) + 8;
        auto j = nlohmann::json::parse(hptr, hptr + hlen, nullptr, false);
        if (!j.is_object()) { err = "Invalid JSON header"; return false; }
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") {
                if (it.value().is_object()) {
                    for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
                        metadata[mit.key()] = mit.value().is_string() ? mit.value().get<std::string>() : mit.value().dump();
                    }
                }
                continue;
            }
            const auto& v = it.value();
            StTensorDesc d;
            d.dtype = v.value("dtype", "");
            if (v.contains("shape")) d.shape = v["shape"].get<std::vector<int64_t>>();
            const auto& offs = v["data_offsets"];
            d.data_off = offs[0].get<size_t>();
            d.data_len = offs[1].get<size_t>() - d.data_off;
            tensors.emplace(it.key(), std::move(d));
        }
        return true;
    }

    const StTensorDesc* find(const std::string& key) const {
        auto it = tensors.find(key);
        if (it != tensors.end()) return &it->second;
        it = tensors.find("model.diffusion_model." + key);
        if (it != tensors.end()) return &it->second;
        return nullptr;
    }

    const uint8_t* ptr(const StTensorDesc& d) const {
        return static_cast<const uint8_t*>(base) + data_start + d.data_off;
    }
};

struct DevBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void reset() { if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; } }
    void alloc(size_t nbytes) {
        if (nbytes <= bytes && ptr) return;
        reset();
        if (nbytes == 0) return;
        LTX_CUDA_CHECK(cudaMalloc(&ptr, nbytes));
        bytes = nbytes;
    }
    bf16*  as_bf16() const { return static_cast<bf16*>(ptr); }
    float* as_f32()  const { return static_cast<float*>(ptr); }
};

void copy_tensor_to_dev_bf16(const MappedSafetensors& sf, const StTensorDesc& d, bf16* dst) {
    size_t numel = 1;
    for (int64_t s : d.shape) numel *= static_cast<size_t>(s);
    if (d.dtype == "BF16") {
        LTX_CUDA_CHECK(cudaMemcpy(dst, sf.ptr(d), numel * sizeof(bf16), cudaMemcpyHostToDevice));
    } else if (d.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(sf.ptr(d));
        std::vector<bf16> tmp(numel);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(src[i]);
        LTX_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), numel * sizeof(bf16), cudaMemcpyHostToDevice));
    } else {
        throw std::runtime_error("Unsupported tensor dtype in LTX-2.5 CUDA loader: " + d.dtype);
    }
}

bf16* upload_bf16_tensor(const MappedSafetensors& sf, const StTensorDesc& d, std::vector<DevBuf>& pool) {
    size_t numel = 1;
    for (int64_t s : d.shape) numel *= static_cast<size_t>(s);
    DevBuf buf;
    buf.alloc(numel * sizeof(bf16));
    copy_tensor_to_dev_bf16(sf, d, buf.as_bf16());
    bf16* p = buf.as_bf16();
    pool.push_back(std::move(buf));
    return p;
}

// ============================================================================
// High-Performance A100 SM_80 Native BF16 Vectorized & WMMA CUDA Kernels
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_f32_kernel(const bf16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void add_bias_bf16_kernel(bf16* __restrict__ y, const bf16* __restrict__ b, int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * cols;
    if (idx < tot) {
        int c = static_cast<int>(idx % cols);
        y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(b[c]));
    }
}

__global__ void silu_inplace_bf16_kernel(bf16* __restrict__ x, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

__global__ void gelu_tanh_inplace_vec8_bf16_kernel(bf16* __restrict__ x, size_t n8) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float4 pack = reinterpret_cast<float4*>(x)[i];
    bf16* elem = reinterpret_cast<bf16*>(&pack);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = __bfloat162float(elem[k]);
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        elem[k] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
    }
    reinterpret_cast<float4*>(x)[i] = pack;
}

__global__ void sinusoidal_t_bf16_kernel(const float* __restrict__ t_scaled, bf16* __restrict__ out, int N) {
    int r = blockIdx.x;
    int k = threadIdx.x; // 0..127
    if (r < N && k < 128) {
        float freq = expf(-9.210340371976184f * (static_cast<float>(k) / 128.0f));
        float ang  = t_scaled[r] * freq;
        out[r * 256 + k]       = __float2bfloat16(cosf(ang));
        out[r * 256 + 128 + k] = __float2bfloat16(sinf(ang));
    }
}

// Vectorized 128-bit (8x bf16) Fused RMSNorm + Compact 2-Row AdaLN!
// If mask_bin != nullptr: mod has 2 rows (0=frozen carry t=0, 1=active t=sigma*1000) -> 100% L2 resident!
// Otherwise: mod has `rows` rows.
__global__ void rmsnorm_adaln_vec8_bf16_kernel(const bf16* __restrict__ x,
                                               const bf16* __restrict__ mod,
                                               const bf16* __restrict__ sst,
                                               const float* __restrict__ mask_bin,
                                               bf16* __restrict__ y,
                                               int rows, int D, int n_slots,
                                               int shift_slot, int scale_slot) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int trow = mask_bin ? ((mask_bin[r] < 0.5f) ? 0 : 1) : r;
    const int D8 = D >> 3;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * D);
    float4*       yr = reinterpret_cast<float4*>(y + static_cast<size_t>(r) * D);
    const float4* mr_sh = reinterpret_cast<const float4*>(mod + (static_cast<size_t>(trow) * n_slots + shift_slot) * D);
    const float4* mr_sc = reinterpret_cast<const float4*>(mod + (static_cast<size_t>(trow) * n_slots + scale_slot) * D);
    const float4* st_sh = reinterpret_cast<const float4*>(sst + static_cast<size_t>(shift_slot) * D);
    const float4* st_sc = reinterpret_cast<const float4*>(sst + static_cast<size_t>(scale_slot) * D);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 v4 = xr[i];
        const bf16* e = reinterpret_cast<const bf16*>(&v4);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = __bfloat162float(e[k]);
            sum += fv * fv;
        }
    }
    __shared__ float s_sum[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(D) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = s_sum[0];

    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 vx = xr[i], vms = mr_sc[i], vmh = mr_sh[i], vss = st_sc[i], vsh = st_sh[i];
        float4 vo;
        const bf16* ex  = reinterpret_cast<const bf16*>(&vx);
        const bf16* ems = reinterpret_cast<const bf16*>(&vms);
        const bf16* emh = reinterpret_cast<const bf16*>(&vmh);
        const bf16* ess = reinterpret_cast<const bf16*>(&vss);
        const bf16* esh = reinterpret_cast<const bf16*>(&vsh);
        bf16*       eo  = reinterpret_cast<bf16*>(&vo);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float rn = __bfloat162float(__float2bfloat16(__bfloat162float(ex[k]) * inv_rms));
            float sc = __bfloat162float(ems[k]) + __bfloat162float(ess[k]);
            float sh = __bfloat162float(emh[k]) + __bfloat162float(esh[k]);
            eo[k] = __float2bfloat16(rn * (1.0f + sc) + sh);
        }
        yr[i] = vo;
    }
}

__global__ void modulate_ctx_vec8_bf16_kernel(const bf16* __restrict__ ctx,
                                              const bf16* __restrict__ psst,
                                              const bf16* __restrict__ pmod, // nullable
                                              bf16* __restrict__ out,
                                              int rows, int D) {
    const int D8 = D >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * D8;
    if (idx >= tot) return;
    int c8 = static_cast<int>(idx % D8);
    float4 vx = reinterpret_cast<const float4*>(ctx)[idx];
    float4 vsh = reinterpret_cast<const float4*>(psst)[c8];
    float4 vsc = reinterpret_cast<const float4*>(psst + D)[c8];
    float4 pmh{}, pmc{};
    if (pmod) {
        pmh = reinterpret_cast<const float4*>(pmod)[c8];
        pmc = reinterpret_cast<const float4*>(pmod + D)[c8];
    }
    float4 vo;
    const bf16* ex = reinterpret_cast<const bf16*>(&vx);
    const bf16* eh = reinterpret_cast<const bf16*>(&vsh);
    const bf16* ec = reinterpret_cast<const bf16*>(&vsc);
    const bf16* ph = reinterpret_cast<const bf16*>(&pmh);
    const bf16* pc = reinterpret_cast<const bf16*>(&pmc);
    bf16* eo = reinterpret_cast<bf16*>(&vo);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sh = __bfloat162float(eh[k]) + (pmod ? __bfloat162float(ph[k]) : 0.0f);
        float sc = __bfloat162float(ec[k]) + (pmod ? __bfloat162float(pc[k]) : 0.0f);
        eo[k] = __float2bfloat16(__bfloat162float(ex[k]) * (1.0f + sc) + sh);
    }
    reinterpret_cast<float4*>(out)[idx] = vo;
}

// Vectorized 128-bit Fused Gate Residual with 2-Row Compact AdaLN!
__global__ void gate_residual_vec8_bf16_kernel(bf16* __restrict__ x,
                                               const bf16* __restrict__ y,
                                               const bf16* __restrict__ mod,
                                               const bf16* __restrict__ sst,
                                               const float* __restrict__ mask_bin,
                                               int rows, int D, int n_slots, int gate_slot,
                                               bool mod_is_scalar) {
    const int D8 = D >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * D8;
    if (idx >= tot) return;
    int r  = static_cast<int>(idx / D8);
    int c8 = static_cast<int>(idx % D8);
    int trow = mod_is_scalar ? 0 : (mask_bin ? ((mask_bin[r] < 0.5f) ? 0 : 1) : r);

    float4 vx = reinterpret_cast<float4*>(x)[idx];
    float4 vy = reinterpret_cast<const float4*>(y)[idx];
    float4 vm = mod_is_scalar
        ? reinterpret_cast<const float4*>(mod)[c8]
        : reinterpret_cast<const float4*>(mod + (static_cast<size_t>(trow) * n_slots + gate_slot) * D)[c8];
    float4 vs = reinterpret_cast<const float4*>(sst + static_cast<size_t>(gate_slot) * D)[c8];

    bf16* ex = reinterpret_cast<bf16*>(&vx);
    const bf16* ey = reinterpret_cast<const bf16*>(&vy);
    const bf16* em = reinterpret_cast<const bf16*>(&vm);
    const bf16* es = reinterpret_cast<const bf16*>(&vs);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float g = __bfloat162float(em[k]) + __bfloat162float(es[k]);
        ex[k] = __float2bfloat16(__bfloat162float(ex[k]) + __bfloat162float(ey[k]) * g);
    }
    reinterpret_cast<float4*>(x)[idx] = vx;
}

// Fused Q+K+V Pack for Self-Attention (reads [L, 3*D] once -> writes Q[H,L,hd], K[H,L,hd], V[H,L,hd]!)
__global__ void qkv_norm_rope_pack_bf16_kernel(const bf16* __restrict__ qkv_l3d,
                                               const bf16* __restrict__ q_norm_w,
                                               const bf16* __restrict__ k_norm_w,
                                               const bf16* __restrict__ cos_hld2,
                                               const bf16* __restrict__ sin_hld2,
                                               bf16* __restrict__ out_q, // [H, L, hd]
                                               bf16* __restrict__ out_k, // [H, L, hd]
                                               bf16* __restrict__ out_v, // [H, L, hd]
                                               int L, int H, int hd) {
    int r = blockIdx.x;
    if (r >= L) return;
    int D = H * hd;
    const bf16* qr = qkv_l3d + static_cast<size_t>(r) * (3 * D);
    const bf16* kr = qr + D;
    const bf16* vr = kr + D;

    float sq = 0.0f, sk = 0.0f;
    const int D8 = D >> 3;
    const float4* q4 = reinterpret_cast<const float4*>(qr);
    const float4* k4 = reinterpret_cast<const float4*>(kr);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 vq = q4[i], vk = k4[i];
        const bf16* eq = reinterpret_cast<const bf16*>(&vq);
        const bf16* ek = reinterpret_cast<const bf16*>(&vk);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fq = __bfloat162float(eq[j]);
            float fk = __bfloat162float(ek[j]);
            sq += fq * fq;
            sk += fk * fk;
        }
    }
    __shared__ float smq[32], smk[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq); sk = warp_reduce_sum(sk);
    if (lane == 0) { smq[wid] = sq; smk[wid] = sk; }
    __syncthreads();
    if (wid == 0) {
        float vq = (lane < (blockDim.x >> 5)) ? smq[lane] : 0.0f;
        float vk = (lane < (blockDim.x >> 5)) ? smk[lane] : 0.0f;
        vq = warp_reduce_sum(vq); vk = warp_reduce_sum(vk);
        if (lane == 0) {
            smq[0] = rsqrtf(vq / static_cast<float>(D) + 1e-6f);
            smk[0] = rsqrtf(vk / static_cast<float>(D) + 1e-6f);
        }
    }
    __syncthreads();
    float inv_q = smq[0], inv_k = smk[0];

    int half = hd >> 1;
    int total_pairs = H * half;
    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        int h = p / half;
        int d = p % half;
        int c0 = h * hd + d;
        int c1 = c0 + half;
        float q0 = __bfloat162float(qr[c0]) * inv_q * __bfloat162float(q_norm_w[c0]);
        float q1 = __bfloat162float(qr[c1]) * inv_q * __bfloat162float(q_norm_w[c1]);
        float k0 = __bfloat162float(kr[c0]) * inv_k * __bfloat162float(k_norm_w[c0]);
        float k1 = __bfloat162float(kr[c1]) * inv_k * __bfloat162float(k_norm_w[c1]);
        if (cos_hld2 && sin_hld2) {
            size_t roff = (static_cast<size_t>(h) * L + r) * half + d;
            float cf = __bfloat162float(cos_hld2[roff]);
            float sf = __bfloat162float(sin_hld2[roff]);
            float nq0 = q0 * cf - q1 * sf, nq1 = q1 * cf + q0 * sf;
            float nk0 = k0 * cf - k1 * sf, nk1 = k1 * cf + k0 * sf;
            q0 = nq0; q1 = nq1; k0 = nk0; k1 = nk1;
        }
        size_t doff = (static_cast<size_t>(h) * L + r) * hd;
        out_q[doff + d]        = __float2bfloat16(q0);
        out_q[doff + d + half] = __float2bfloat16(q1);
        out_k[doff + d]        = __float2bfloat16(k0);
        out_k[doff + d + half] = __float2bfloat16(k1);
        out_v[doff + d]        = vr[c0];
        out_v[doff + d + half] = vr[c1];
    }
}

// Fused K+V Pack for Cross-Attention (reads [Lk, 2*D] once -> writes K[H,Lk,hd], V[H,Lk,hd]!)
__global__ void kv_norm_rope_pack_bf16_kernel(const bf16* __restrict__ kv_l2d,
                                              const bf16* __restrict__ k_norm_w,
                                              const bf16* __restrict__ cos_hld2,
                                              const bf16* __restrict__ sin_hld2,
                                              bf16* __restrict__ out_k,
                                              bf16* __restrict__ out_v,
                                              int L, int H, int hd) {
    int r = blockIdx.x;
    if (r >= L) return;
    int D = H * hd;
    const bf16* kr = kv_l2d + static_cast<size_t>(r) * (2 * D);
    const bf16* vr = kr + D;

    float sk = 0.0f;
    const int D8 = D >> 3;
    const float4* k4 = reinterpret_cast<const float4*>(kr);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 vk = k4[i];
        const bf16* ek = reinterpret_cast<const bf16*>(&vk);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fk = __bfloat162float(ek[j]);
            sk += fk * fk;
        }
    }
    __shared__ float smk[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sk = warp_reduce_sum(sk);
    if (lane == 0) smk[wid] = sk;
    __syncthreads();
    if (wid == 0) {
        float vk = (lane < (blockDim.x >> 5)) ? smk[lane] : 0.0f;
        vk = warp_reduce_sum(vk);
        if (lane == 0) smk[0] = rsqrtf(vk / static_cast<float>(D) + 1e-6f);
    }
    __syncthreads();
    float inv_k = smk[0];

    int half = hd >> 1;
    int total_pairs = H * half;
    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        int h = p / half;
        int d = p % half;
        int c0 = h * hd + d;
        int c1 = c0 + half;
        float k0 = __bfloat162float(kr[c0]) * inv_k * __bfloat162float(k_norm_w[c0]);
        float k1 = __bfloat162float(kr[c1]) * inv_k * __bfloat162float(k_norm_w[c1]);
        if (cos_hld2 && sin_hld2) {
            size_t roff = (static_cast<size_t>(h) * L + r) * half + d;
            float cf = __bfloat162float(cos_hld2[roff]);
            float sf = __bfloat162float(sin_hld2[roff]);
            float nk0 = k0 * cf - k1 * sf, nk1 = k1 * cf + k0 * sf;
            k0 = nk0; k1 = nk1;
        }
        size_t doff = (static_cast<size_t>(h) * L + r) * hd;
        out_k[doff + d]        = __float2bfloat16(k0);
        out_k[doff + d + half] = __float2bfloat16(k1);
        out_v[doff + d]        = vr[c0];
        out_v[doff + d + half] = vr[c1];
    }
}

// Single Q Norm + Optional SPLIT RoPE + Pack [L, H*hd] -> [H, L, hd]
__global__ void qknorm_split_rope_pack_bf16_kernel(const bf16* __restrict__ in,
                                                   const bf16* __restrict__ norm_w,
                                                   const bf16* __restrict__ cos_hld2,
                                                   const bf16* __restrict__ sin_hld2,
                                                   bf16* __restrict__ out_hld,
                                                   int L, int H, int hd) {
    int r = blockIdx.x;
    if (r >= L) return;
    int D = H * hd;
    const bf16* xr = in + static_cast<size_t>(r) * D;

    float sum = 0.0f;
    const int D8 = D >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 vx = x4[i];
        const bf16* ex = reinterpret_cast<const bf16*>(&vx);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(ex[j]);
            sum += fv * fv;
        }
    }
    __shared__ float s_sum[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(D) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = s_sum[0];

    int half = hd >> 1;
    int total_pairs = H * half;
    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        int h = p / half;
        int d = p % half;
        int c0 = h * hd + d;
        int c1 = c0 + half;
        float x0 = __bfloat162float(xr[c0]) * inv_rms * __bfloat162float(norm_w[c0]);
        float x1 = __bfloat162float(xr[c1]) * inv_rms * __bfloat162float(norm_w[c1]);
        float y0 = x0, y1 = x1;
        if (cos_hld2 && sin_hld2) {
            size_t roff = (static_cast<size_t>(h) * L + r) * half + d;
            float cf = __bfloat162float(cos_hld2[roff]);
            float sf = __bfloat162float(sin_hld2[roff]);
            y0 = x0 * cf - x1 * sf;
            y1 = x1 * cf + x0 * sf;
        }
        size_t doff = (static_cast<size_t>(h) * L + r) * hd;
        out_hld[doff + d]        = __float2bfloat16(y0);
        out_hld[doff + d + half] = __float2bfloat16(y1);
    }
}

// ============================================================================
// TRUE REGISTER-RESIDENT SM_80 PTX FLASH-ATTENTION-2 (m16n8k16 + ldmatrix + cp.async)
// ZERO s_S, ZERO s_P, ZERO s_O in SMEM! Only 32KB XOR-swizzled s_K + s_V!
// 100% in-register online softmax (2-cycle warp shuffle) + fused gated unpack!
// Grid: (ceil(Lq / 64), H), Block: 128 threads (4 warps, 16 Q rows per warp)
// ============================================================================
__device__ __forceinline__ int fa_swizzle_c8(int r, int c8) {
    return c8 ^ (r & 7);
}

__device__ __forceinline__ uint32_t fa_pack_bf162(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void fa_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void fa_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void fa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                               const void* smem_ptr) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void fa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                     const void* smem_ptr) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void fa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

template <int HD>
__global__ __launch_bounds__(128, 2)
void flash_attn_mma_bf16_kernel(const bf16* __restrict__ Q,          // [H, Lq, HD]
                                const bf16* __restrict__ K,          // [H, Lk, HD]
                                const bf16* __restrict__ V,          // [H, Lk, HD]
                                const bf16* __restrict__ gate_logits,// [Lq, H] nullable
                                bf16* __restrict__ out_ld,           // [Lq, H*HD]
                                int Lq, int Lk, int H, float scale) {
#if __CUDA_ARCH__ >= 800
    constexpr int Br     = 64;
    constexpr int Bc     = 64;
    constexpr int HD8    = HD >> 3;   // 16 for HD=128, 8 for HD=64 (16B float4 chunks)
    constexpr int HD16   = HD >> 4;   // 8 for HD=128, 4 for HD=64 (k=16 tiles)
    constexpr int HD_N8  = HD >> 3;   // 16 for HD=128, 8 for HD=64 (n=8 output tiles)

    // ONLY s_K + s_V in SMEM: 32KB for HD=128, 16KB for HD=64! (XOR-swizzled -> 0 bank conflicts!)
    __shared__ float4 s_K[Bc * HD8];
    __shared__ float4 s_V[Bc * HD8];

    const int qb         = blockIdx.x * Br;
    const int h          = blockIdx.y;
    const int tid        = threadIdx.x;
    const int wid        = tid >> 5;   // 0..3
    const int lane       = tid & 31;   // 0..31
    const int group_id   = lane >> 2;  // 0..7
    const int tid_in_grp = lane & 3;   // 0..3

    const bf16* Qh = Q + static_cast<size_t>(h) * Lq * HD;
    const bf16* Kh = K + static_cast<size_t>(h) * Lk * HD;
    const bf16* Vh = V + static_cast<size_t>(h) * Lk * HD;

    // 1. Load Q[qb..qb+63, 0..HD-1] -> s_K via cp.async, then permanently hold Q in registers!
    for (int idx = tid; idx < Br * HD8; idx += 128) {
        int r  = idx / HD8;
        int c8 = idx % HD8;
        int gr = qb + r;
        int gr_safe = (gr < Lq) ? gr : (Lq - 1);
        fa_cp_async_cg_16(&s_K[r * HD8 + fa_swizzle_c8(r, c8)],
                          reinterpret_cast<const float4*>(Qh + static_cast<size_t>(gr_safe) * HD) + c8,
                          gr < Lq);
    }
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[HD16][4];
    {
        const int qr = wid * 16 + (lane & 15);
        const int qc_off = lane >> 4;
#pragma unroll
        for (int kd = 0; kd < HD16; ++kd) {
            int c8 = kd * 2 + qc_off;
            fa_ldmatrix_x4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                           &s_K[qr * HD8 + fa_swizzle_c8(qr, c8)]);
        }
    }
    __syncthreads();

    // Initialize in-register O accumulator and running online-softmax stats (in log2 scale!)
    float o_reg[HD_N8][4];
#pragma unroll
    for (int jd = 0; jd < HD_N8; ++jd) {
        o_reg[jd][0] = 0.0f; o_reg[jd][1] = 0.0f;
        o_reg[jd][2] = 0.0f; o_reg[jd][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;

    // Prologue: Prefetch K[0] -> s_K
    for (int idx = tid; idx < Bc * HD8; idx += 128) {
        int r  = idx / HD8;
        int c8 = idx % HD8;
        int gk_safe = (r < Lk) ? r : (Lk - 1);
        fa_cp_async_cg_16(&s_K[r * HD8 + fa_swizzle_c8(r, c8)],
                          reinterpret_cast<const float4*>(Kh + static_cast<size_t>(gk_safe) * HD) + c8,
                          r < Lk);
    }
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    // 2. Main pipelined FlashAttention-2 loop over K/V blocks of Bc=64
    const int k_n_lane = ((lane >> 4) << 3) | (lane & 7);
    const int k_c_lane = (lane >> 3) & 1;
    const int v_k_lane = lane & 15;
    const int v_c_lane = lane >> 4;

    for (int kb = 0; kb < Lk; kb += Bc) {
        // Launch async prefetch of V[kb] -> s_V (overlaps completely with GEMM 1 + Softmax!)
        for (int idx = tid; idx < Bc * HD8; idx += 128) {
            int r  = idx / HD8;
            int c8 = idx % HD8;
            int gk = kb + r;
            int gk_safe = (gk < Lk) ? gk : (Lk - 1);
            fa_cp_async_cg_16(&s_V[r * HD8 + fa_swizzle_c8(r, c8)],
                              reinterpret_cast<const float4*>(Vh + static_cast<size_t>(gk_safe) * HD) + c8,
                              gk < Lk);
        }
        fa_cp_async_commit();

        // GEMM 1 (100% in registers!): S[16, 64] = Q_reg[16, HD] @ s_K[64, HD]^T
        float s_reg[8][4];
#pragma unroll
        for (int jc = 0; jc < 8; ++jc) {
            s_reg[jc][0] = 0.0f; s_reg[jc][1] = 0.0f;
            s_reg[jc][2] = 0.0f; s_reg[jc][3] = 0.0f;
        }
#pragma unroll
        for (int kd = 0; kd < HD16; ++kd) {
            const int c8 = kd * 2 + k_c_lane;
#pragma unroll
            for (int jc2 = 0; jc2 < 4; ++jc2) {
                const int r = jc2 * 16 + k_n_lane;
                uint32_t kb0_lo, kb1_lo, kb0_hi, kb1_hi;
                fa_ldmatrix_x4(kb0_lo, kb1_lo, kb0_hi, kb1_hi,
                               &s_K[r * HD8 + fa_swizzle_c8(r, c8)]);
                fa_mma_m16n8k16_bf16(
                    s_reg[2 * jc2][0], s_reg[2 * jc2][1], s_reg[2 * jc2][2], s_reg[2 * jc2][3],
                    q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                    kb0_lo, kb1_lo,
                    s_reg[2 * jc2][0], s_reg[2 * jc2][1], s_reg[2 * jc2][2], s_reg[2 * jc2][3]);
                fa_mma_m16n8k16_bf16(
                    s_reg[2 * jc2 + 1][0], s_reg[2 * jc2 + 1][1], s_reg[2 * jc2 + 1][2], s_reg[2 * jc2 + 1][3],
                    q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                    kb0_hi, kb1_hi,
                    s_reg[2 * jc2 + 1][0], s_reg[2 * jc2 + 1][1], s_reg[2 * jc2 + 1][2], s_reg[2 * jc2 + 1][3]);
            }
        }

        // In-register Online Softmax (ONLY 2 warp shuffles across 4 threads per row!)
        float rmax0 = -1e30f, rmax1 = -1e30f;
        const bool is_tail = (kb + Bc > Lk);
#pragma unroll
        for (int jc = 0; jc < 8; ++jc) {
            if (is_tail) {
                int c0 = kb + jc * 8 + tid_in_grp * 2;
                int c1 = c0 + 1;
                s_reg[jc][0] = (c0 < Lk) ? (s_reg[jc][0] * scale_log2e) : -1e30f;
                s_reg[jc][1] = (c1 < Lk) ? (s_reg[jc][1] * scale_log2e) : -1e30f;
                s_reg[jc][2] = (c0 < Lk) ? (s_reg[jc][2] * scale_log2e) : -1e30f;
                s_reg[jc][3] = (c1 < Lk) ? (s_reg[jc][3] * scale_log2e) : -1e30f;
            } else {
                s_reg[jc][0] *= scale_log2e;
                s_reg[jc][1] *= scale_log2e;
                s_reg[jc][2] *= scale_log2e;
                s_reg[jc][3] *= scale_log2e;
            }
            rmax0 = fmaxf(rmax0, fmaxf(s_reg[jc][0], s_reg[jc][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_reg[jc][2], s_reg[jc][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        const float m_new0 = fmaxf(m0, rmax0);
        const float m_new1 = fmaxf(m1, rmax1);

        if (kb > 0) {
            const float alpha0 = exp2f(m0 - m_new0);
            const float alpha1 = exp2f(m1 - m_new1);
            l0 *= alpha0;
            l1 *= alpha1;
#pragma unroll
            for (int jd = 0; jd < HD_N8; ++jd) {
                o_reg[jd][0] *= alpha0;
                o_reg[jd][1] *= alpha0;
                o_reg[jd][2] *= alpha1;
                o_reg[jd][3] *= alpha1;
            }
        }
        m0 = m_new0;
        m1 = m_new1;

        // Exponentiate S -> P and pack directly into MMA A-fragments p_reg[4][4] (ZERO SMEM!)
        float rsum0 = 0.0f, rsum1 = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int j0 = 2 * kc;
            const int j1 = 2 * kc + 1;
            float p00 = exp2f(s_reg[j0][0] - m0);
            float p01 = exp2f(s_reg[j0][1] - m0);
            float p02 = exp2f(s_reg[j0][2] - m1);
            float p03 = exp2f(s_reg[j0][3] - m1);
            float p10 = exp2f(s_reg[j1][0] - m0);
            float p11 = exp2f(s_reg[j1][1] - m0);
            float p12 = exp2f(s_reg[j1][2] - m1);
            float p13 = exp2f(s_reg[j1][3] - m1);
            if (is_tail) {
                int c0 = kb + j0 * 8 + tid_in_grp * 2;
                int c1 = kb + j1 * 8 + tid_in_grp * 2;
                if (c0 >= Lk)     { p00 = 0.0f; p02 = 0.0f; }
                if (c0 + 1 >= Lk) { p01 = 0.0f; p03 = 0.0f; }
                if (c1 >= Lk)     { p10 = 0.0f; p12 = 0.0f; }
                if (c1 + 1 >= Lk) { p11 = 0.0f; p13 = 0.0f; }
            }
            rsum0 += (p00 + p01) + (p10 + p11);
            rsum1 += (p02 + p03) + (p12 + p13);
            p_reg[kc][0] = fa_pack_bf162(p00, p01);
            p_reg[kc][1] = fa_pack_bf162(p02, p03);
            p_reg[kc][2] = fa_pack_bf162(p10, p11);
            p_reg[kc][3] = fa_pack_bf162(p12, p13);
        }
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        l0 += rsum0;
        l1 += rsum1;

        // Wait for V[kb] prefetch + ensure all warps finished reading s_K
        fa_cp_async_wait_all();
        __syncthreads();

        // Prefetch K[kb + Bc] -> s_K asynchronously while GEMM 2 runs on s_V!
        const int kb_next = kb + Bc;
        if (kb_next < Lk) {
            for (int idx = tid; idx < Bc * HD8; idx += 128) {
                int r  = idx / HD8;
                int c8 = idx % HD8;
                int gk = kb_next + r;
                int gk_safe = (gk < Lk) ? gk : (Lk - 1);
                fa_cp_async_cg_16(&s_K[r * HD8 + fa_swizzle_c8(r, c8)],
                                  reinterpret_cast<const float4*>(Kh + static_cast<size_t>(gk_safe) * HD) + c8,
                                  gk < Lk);
            }
            fa_cp_async_commit();
        }

        // GEMM 2 (100% in registers!): O_reg[16, HD] += P_reg[16, 64] @ s_V[64, HD]
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int r = kc * 16 + v_k_lane;
#pragma unroll
            for (int jd2 = 0; jd2 < HD16; ++jd2) {
                const int c8 = jd2 * 2 + v_c_lane;
                uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;
                fa_ldmatrix_x4_trans(vb0_lo, vb1_lo, vb0_hi, vb1_hi,
                                     &s_V[r * HD8 + fa_swizzle_c8(r, c8)]);
                fa_mma_m16n8k16_bf16(
                    o_reg[2 * jd2][0], o_reg[2 * jd2][1], o_reg[2 * jd2][2], o_reg[2 * jd2][3],
                    p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3],
                    vb0_lo, vb1_lo,
                    o_reg[2 * jd2][0], o_reg[2 * jd2][1], o_reg[2 * jd2][2], o_reg[2 * jd2][3]);
                fa_mma_m16n8k16_bf16(
                    o_reg[2 * jd2 + 1][0], o_reg[2 * jd2 + 1][1], o_reg[2 * jd2 + 1][2], o_reg[2 * jd2 + 1][3],
                    p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3],
                    vb0_hi, vb1_hi,
                    o_reg[2 * jd2 + 1][0], o_reg[2 * jd2 + 1][1], o_reg[2 * jd2 + 1][2], o_reg[2 * jd2 + 1][3]);
            }
        }

        if (kb_next < Lk) {
            fa_cp_async_wait_all();
            __syncthreads();
        }
    }

    // 3. Zero-SMEM Fused Epilogue: normalize, apply per-head 2*sigmoid(gate), unpack directly to [Lq, H*HD]!
    const int gr0 = qb + wid * 16 + group_id;
    const int gr1 = gr0 + 8;
    const int D   = H * HD;

    if (gr0 < Lq) {
        float sc0 = 1.0f / fmaxf(l0, 1e-20f);
        if (gate_logits) {
            float gl = __bfloat162float(gate_logits[static_cast<size_t>(gr0) * H + h]);
            sc0 *= (2.0f / (1.0f + expf(-gl)));
        }
        bf16* dst0 = out_ld + static_cast<size_t>(gr0) * D + h * HD;
#pragma unroll
        for (int jd = 0; jd < HD_N8; ++jd) {
            int col = jd * 8 + tid_in_grp * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) =
                __floats2bfloat162_rn(o_reg[jd][0] * sc0, o_reg[jd][1] * sc0);
        }
    }
    if (gr1 < Lq) {
        float sc1 = 1.0f / fmaxf(l1, 1e-20f);
        if (gate_logits) {
            float gl = __bfloat162float(gate_logits[static_cast<size_t>(gr1) * H + h]);
            sc1 *= (2.0f / (1.0f + expf(-gl)));
        }
        bf16* dst1 = out_ld + static_cast<size_t>(gr1) * D + h * HD;
#pragma unroll
        for (int jd = 0; jd < HD_N8; ++jd) {
            int col = jd * 8 + tid_in_grp * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) =
                __floats2bfloat162_rn(o_reg[jd][2] * sc1, o_reg[jd][3] * sc1);
        }
    }
#endif
}

// Final Output Head LayerNorm (weightless) + Compact 2-Row AdaLN (Vectorized float4!)
__global__ void layernorm_adaln_vec8_bf16_kernel(const bf16* __restrict__ x,
                                                 const bf16* __restrict__ emb,
                                                 const bf16* __restrict__ head_sst,
                                                 const float* __restrict__ mask_bin,
                                                 bf16* __restrict__ y,
                                                 int rows, int D) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int trow = mask_bin ? ((mask_bin[r] < 0.5f) ? 0 : 1) : r;
    const int D8 = D >> 3;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * D);
    const float4* er = reinterpret_cast<const float4*>(emb + static_cast<size_t>(trow) * D);
    const float4* sh4 = reinterpret_cast<const float4*>(head_sst);
    const float4* sc4 = reinterpret_cast<const float4*>(head_sst + D);
    float4*       yr = reinterpret_cast<float4*>(y + static_cast<size_t>(r) * D);

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 vx = xr[i];
        const bf16* e = reinterpret_cast<const bf16*>(&vx);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = __bfloat162float(e[k]);
            s1 += fv;
            s2 += fv * fv;
        }
    }
    __shared__ float sm1[32], sm2[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2);
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (wid == 0) {
        float v1 = (lane < (blockDim.x >> 5)) ? sm1[lane] : 0.0f;
        float v2 = (lane < (blockDim.x >> 5)) ? sm2[lane] : 0.0f;
        v1 = warp_reduce_sum(v1); v2 = warp_reduce_sum(v2);
        if (lane == 0) {
            float mean = v1 / static_cast<float>(D);
            float var  = fmaxf(0.0f, v2 / static_cast<float>(D) - mean * mean);
            sm1[0] = mean;
            sm2[0] = rsqrtf(var + 1e-6f);
        }
    }
    __syncthreads();
    float mean = sm1[0], inv_std = sm2[0];
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float4 vx = xr[i], ve = er[i], vh = sh4[i], vc = sc4[i], vo;
        const bf16* ex = reinterpret_cast<const bf16*>(&vx);
        const bf16* ee = reinterpret_cast<const bf16*>(&ve);
        const bf16* eh = reinterpret_cast<const bf16*>(&vh);
        const bf16* ec = reinterpret_cast<const bf16*>(&vc);
        bf16* eo = reinterpret_cast<bf16*>(&vo);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float ln = (__bfloat162float(ex[k]) - mean) * inv_std;
            float ev = __bfloat162float(ee[k]);
            float sh = ev + __bfloat162float(eh[k]);
            float sc = ev + __bfloat162float(ec[k]);
            eo[k] = __float2bfloat16(ln * (1.0f + sc) + sh);
        }
        yr[i] = vo;
    }
}

__global__ void euler_x0_update_bf16_kernel(bf16* __restrict__ sample,
                                            const bf16* __restrict__ vel,
                                            const bf16* __restrict__ clean,
                                            const float* __restrict__ mask,
                                            int L, int D, float sigma, float sigma_next) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(L) * D;
    if (idx < tot) {
        int r = static_cast<int>(idx / D);
        float m = mask[r];
        float s = __bfloat162float(sample[idx]);
        float v = __bfloat162float(vel[idx]);
        float c = __bfloat162float(clean[idx]);
        float x0_bf = __bfloat162float(__float2bfloat16(s - v * (sigma * m)));
        float x0_post = x0_bf * m + c * (1.0f - m);
        float v_eff = (s - x0_post) / sigma;
        float s_next = s + v_eff * (sigma_next - sigma);
        sample[idx] = __float2bfloat16(s_next);
    }
}

__global__ void add_keyframes_pos_vec8_bf16_kernel(bf16* __restrict__ vx, const bf16* __restrict__ kf_emb, int n_tok, int D) {
    const int D8 = D >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(n_tok) * D8;
    if (idx >= tot) return;
    int c8 = static_cast<int>(idx % D8);
    float4 v1 = reinterpret_cast<float4*>(vx)[idx];
    float4 v2 = reinterpret_cast<const float4*>(kf_emb)[c8];
    bf16* e1 = reinterpret_cast<bf16*>(&v1);
    const bf16* e2 = reinterpret_cast<const bf16*>(&v2);
#pragma unroll
    for (int k = 0; k < 8; ++k) e1[k] = __float2bfloat16(__bfloat162float(e1[k]) + __bfloat162float(e2[k]));
    reinterpret_cast<float4*>(vx)[idx] = v1;
}

// ============================================================================
// Vectorized GPU Conv3D / VAE / Upsampler Kernels (128-bit float4 = 8x BF16!)
// ============================================================================

// GPU transpose: [128, T, H, W] float32 -> [T, H, W, 128] bf16
__global__ void ncthw_f32_to_thwc_bf16_kernel(const float* __restrict__ in_ncthw, bf16* __restrict__ out_thwc,
                                              int C, int T, int H, int W) {
    size_t N = static_cast<size_t>(T) * H * W;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int c = static_cast<int>(idx % C);
    size_t pix = idx / C;
    out_thwc[idx] = __float2bfloat16(in_ncthw[static_cast<size_t>(c) * N + pix]);
}

// GPU transpose: [T, H, W, 128] bf16 -> [128, T, H, W] float32
__global__ void thwc_bf16_to_ncthw_f32_kernel(const bf16* __restrict__ in_thwc, float* __restrict__ out_ncthw,
                                              int C, int T, int H, int W) {
    size_t N = static_cast<size_t>(T) * H * W;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int c = static_cast<int>(idx % C);
    size_t pix = idx / C;
    out_ncthw[static_cast<size_t>(c) * N + pix] = __bfloat162float(in_thwc[idx]);
}

// 128-bit float4 (8x bf16) vectorized 3D im2col: [t_cnt*H*W, 27 * C_in] (C_in % 8 == 0!)
__global__ void im2col_3d_vec8_bf16_kernel(const bf16* __restrict__ x,
                                           bf16* __restrict__ col,
                                           int T, int H, int W, int C_in,
                                           int t_start, int t_cnt, bool replicate_t) {
    const int C8 = C_in >> 3;
    const size_t total = static_cast<size_t>(t_cnt) * H * W * 27 * C8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c8 = static_cast<int>(idx % C8);
    size_t rem = idx / C8;
    int tap = static_cast<int>(rem % 27);
    rem /= 27;
    int kw = tap % 3 - 1;
    int kh = (tap / 3) % 3 - 1;
    int kt = (tap / 9) - 1;

    int w = static_cast<int>(rem % W);
    rem /= W;
    int h = static_cast<int>(rem % H);
    int lt = static_cast<int>(rem / H);
    int t = t_start + lt;

    int it = t + kt, ih = h + kh, iw = w + kw;
    if (replicate_t) {
        if (it < 0) it = 0;
        if (it >= T) it = T - 1;
    }
    float4* dst = reinterpret_cast<float4*>(col);
    if (it < 0 || it >= T || ih < 0 || ih >= H || iw < 0 || iw >= W) {
        dst[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const float4* src = reinterpret_cast<const float4*>(x + ((static_cast<size_t>(it) * H + ih) * W + iw) * C_in);
        dst[idx] = src[c8];
    }
}

__global__ void im2col_2d_vec8_bf16_kernel(const bf16* __restrict__ x, bf16* __restrict__ col,
                                           int T, int H, int W, int C_in) {
    const int C8 = C_in >> 3;
    const size_t total = static_cast<size_t>(T) * H * W * 9 * C8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c8 = static_cast<int>(idx % C8);
    size_t rem = idx / C8;
    int tap = static_cast<int>(rem % 9);
    rem /= 9;
    int kw = tap % 3 - 1;
    int kh = tap / 3 - 1;
    int w = static_cast<int>(rem % W);
    rem /= W;
    int h = static_cast<int>(rem % H);
    int t = static_cast<int>(rem / H);
    int ih = h + kh, iw = w + kw;
    float4* dst = reinterpret_cast<float4*>(col);
    if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
        dst[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const float4* src = reinterpret_cast<const float4*>(x + ((static_cast<size_t>(t) * H + ih) * W + iw) * C_in);
        dst[idx] = src[c8];
    }
}

__global__ void pixel_norm_silu_vec8_bf16_kernel(const bf16* __restrict__ x, bf16* __restrict__ y,
                                                 int N_pix, int C, float eps) {
    int r = blockIdx.x;
    if (r >= N_pix) return;
    const int C8 = C >> 3;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * C);
    float4*       yr = reinterpret_cast<float4*>(y + static_cast<size_t>(r) * C);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < C8; i += blockDim.x) {
        float4 vx = xr[i];
        const bf16* e = reinterpret_cast<const bf16*>(&vx);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float fv = __bfloat162float(e[k]);
            sum += fv * fv;
        }
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv_rms = sm[0];
    for (int i = threadIdx.x; i < C8; i += blockDim.x) {
        float4 vx = xr[i], vo;
        const bf16* ex = reinterpret_cast<const bf16*>(&vx);
        bf16* eo = reinterpret_cast<bf16*>(&vo);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = __bfloat162float(ex[k]) * inv_rms;
            eo[k] = __float2bfloat16(v / (1.0f + expf(-v)));
        }
        yr[i] = vo;
    }
}

__global__ void add_inplace_vec8_bf16_kernel(bf16* __restrict__ dst, const bf16* __restrict__ add, size_t n8) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float4 vd = reinterpret_cast<float4*>(dst)[i];
    float4 va = reinterpret_cast<const float4*>(add)[i];
    bf16* ed = reinterpret_cast<bf16*>(&vd);
    const bf16* ea = reinterpret_cast<const bf16*>(&va);
#pragma unroll
    for (int k = 0; k < 8; ++k) ed[k] = __float2bfloat16(__bfloat162float(ed[k]) + __bfloat162float(ea[k]));
    reinterpret_cast<float4*>(dst)[i] = vd;
}

__global__ void add_silu_vec8_bf16_kernel(bf16* __restrict__ dst, const bf16* __restrict__ res, size_t n8) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float4 vd = reinterpret_cast<float4*>(dst)[i];
    float4 vr = reinterpret_cast<const float4*>(res)[i];
    bf16* ed = reinterpret_cast<bf16*>(&vd);
    const bf16* er = reinterpret_cast<const bf16*>(&vr);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = __bfloat162float(ed[k]) + __bfloat162float(er[k]);
        ed[k] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
    reinterpret_cast<float4*>(dst)[i] = vd;
}

__global__ void group_norm_32_bf16_kernel(bf16* __restrict__ x,
                                          const bf16* __restrict__ w,
                                          const bf16* __restrict__ b,
                                          int N_pix, int C, float eps, bool do_silu) {
    int g = blockIdx.x;
    int Cg = C / 32;
    size_t grp_n = static_cast<size_t>(N_pix) * Cg;
    float s1 = 0.0f, s2 = 0.0f;
    for (size_t k = threadIdx.x; k < grp_n; k += blockDim.x) {
        int p = static_cast<int>(k / Cg);
        int c = g * Cg + static_cast<int>(k % Cg);
        float v = __bfloat162float(x[static_cast<size_t>(p) * C + c]);
        s1 += v; s2 += v * v;
    }
    __shared__ float sm1[32], sm2[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2);
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (wid == 0) {
        float v1 = (lane < (blockDim.x >> 5)) ? sm1[lane] : 0.0f;
        float v2 = (lane < (blockDim.x >> 5)) ? sm2[lane] : 0.0f;
        v1 = warp_reduce_sum(v1); v2 = warp_reduce_sum(v2);
        if (lane == 0) {
            float mean = v1 / static_cast<float>(grp_n);
            float var  = fmaxf(0.0f, v2 / static_cast<float>(grp_n) - mean * mean);
            sm1[0] = mean;
            sm2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = sm1[0], inv_std = sm2[0];
    for (size_t k = threadIdx.x; k < grp_n; k += blockDim.x) {
        int p = static_cast<int>(k / Cg);
        int c = g * Cg + static_cast<int>(k % Cg);
        size_t off = static_cast<size_t>(p) * C + c;
        float v = (__bfloat162float(x[off]) - mean) * inv_std * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        if (do_silu) v = v / (1.0f + expf(-v));
        x[off] = __float2bfloat16(v);
    }
}

__global__ void depth_to_space_3d_bf16_kernel(const bf16* __restrict__ in, bf16* __restrict__ out,
                                              int T, int H, int W, int Cout, int pt, int ph, int pw) {
    int T_out = (pt == 2) ? (2 * T - 1) : (T * pt);
    int H_out = H * ph, W_out = W * pw;
    size_t tot = static_cast<size_t>(T_out) * H_out * W_out * Cout;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % Cout);
    size_t rem = idx / Cout;
    int wo = static_cast<int>(rem % W_out); rem /= W_out;
    int ho = static_cast<int>(rem % H_out);
    int to = static_cast<int>(rem / H_out);
    int to_raw = (pt == 2) ? (to + 1) : to;
    int t = to_raw / pt, dt = to_raw % pt;
    int h = ho / ph,     dh = ho % ph;
    int w = wo / pw,     dw = wo % pw;
    int cin = ((c * pt + dt) * ph + dh) * pw + dw;
    int C_in = Cout * pt * ph * pw;
    out[idx] = in[((static_cast<size_t>(t) * H + h) * W + w) * C_in + cin];
}

__global__ void pixel_shuffle_2d_bf16_kernel(const bf16* __restrict__ in, bf16* __restrict__ out,
                                             int T, int H, int W, int Cout) {
    int H_out = H * 2, W_out = W * 2;
    size_t tot = static_cast<size_t>(T) * H_out * W_out * Cout;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % Cout);
    size_t rem = idx / Cout;
    int wo = static_cast<int>(rem % W_out); rem /= W_out;
    int ho = static_cast<int>(rem % H_out);
    int t  = static_cast<int>(rem / H_out);
    int cin = (c * 2 + (ho & 1)) * 2 + (wo & 1);
    out[idx] = in[((static_cast<size_t>(t) * H + (ho >> 1)) * W + (wo >> 1)) * (Cout * 4) + cin];
}

__global__ void unpatchify4_to_rgb_f32_kernel(const bf16* __restrict__ in, float* __restrict__ out_rgb,
                                              int F, int H4, int W4) {
    int H = H4 * 4, W = W4 * 4;
    size_t tot = static_cast<size_t>(F) * H * W * 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % 3);
    size_t rem = idx / 3;
    int wo = static_cast<int>(rem % W); rem /= W;
    int ho = static_cast<int>(rem % H);
    int f  = static_cast<int>(rem / H);
    int h4 = ho >> 2, dy = ho & 3;
    int w4 = wo >> 2, dx = wo & 3;
    int cin = (c * 4 + dx) * 4 + dy;
    float v = (__bfloat162float(in[((static_cast<size_t>(f) * H4 + h4) * W4 + w4) * 48 + cin]) + 1.0f) * 0.5f;
    out_rgb[idx] = fminf(1.0f, fmaxf(0.0f, v));
}

// GPU temporal tile blending (eliminates 900 MB PCIe + single-threaded CPU blending!)
__global__ void vae_tile_accum_f32_kernel(const float* __restrict__ sub_rgb,
                                          float* __restrict__ accum_rgb,
                                          int sub_F, int dst_f0, int out_F,
                                          size_t frame_elems, int fade_l, int fade_r) {
    size_t tot = static_cast<size_t>(sub_F) * frame_elems;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int fi = static_cast<int>(idx / frame_elems);
    int gf = dst_f0 + fi;
    if (gf < 0 || gf >= out_F) return;
    size_t pix = idx % frame_elems;
    float wt = 1.0f;
    if (fade_l > 0 && fi < fade_l) wt = fminf(wt, static_cast<float>(fi + 1) / static_cast<float>(fade_l + 1));
    if (fade_r > 0 && fi >= sub_F - fade_r) wt = fminf(wt, static_cast<float>(sub_F - fi) / static_cast<float>(fade_r + 1));
    accum_rgb[static_cast<size_t>(gf) * frame_elems + pix] += wt * sub_rgb[idx];
}

__global__ void vae_tile_norm_f32_kernel(float* __restrict__ accum_rgb,
                                         const float* __restrict__ d_inv_wsum,
                                         int out_F, size_t frame_elems) {
    size_t tot = static_cast<size_t>(out_F) * frame_elems;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int gf = static_cast<int>(idx / frame_elems);
    accum_rgb[idx] *= d_inv_wsum[gf];
}

__global__ void per_channel_unnorm_bf16_kernel(bf16* __restrict__ x, const bf16* __restrict__ mean,
                                               const bf16* __restrict__ std_v, int N_pix, int C, bool inverse) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N_pix) * C;
    if (idx < tot) {
        int c = static_cast<int>(idx % C);
        float v = __bfloat162float(x[idx]);
        float m = __bfloat162float(mean[c]);
        float s = __bfloat162float(std_v[c]);
        x[idx] = __float2bfloat16(inverse ? ((v - m) / s) : (v * s + m));
    }
}

// ============================================================================
// Data Structures for Loaded CUDA BF16 Weights & cuBLASLt Plan Cache
// ============================================================================
struct CuLinear {
    bf16* w = nullptr; // [out, in] row-major
    bf16* b = nullptr; // [out] nullable
    int   in_dim  = 0;
    int   out_dim = 0;
};

struct CuAdaLn {
    CuLinear lin1, lin2, proj;
    bool present = false;
};

struct CuAttn {
    CuLinear to_qkv; // Fused [3*D, D] for self-attention (zero duplicate VRAM!)
    CuLinear to_kv;  // Fused [2*D, D_kv] for cross-attention
    CuLinear to_q, to_k, to_v, to_out, to_gate;
    bf16* q_norm = nullptr;
    bf16* k_norm = nullptr;
    int heads = 32;
    int head_dim = 128;
};

struct CuFF {
    CuLinear proj_in, proj_out;
};

struct CuBlock {
    bf16* v_sst = nullptr;
    bf16* v_psst = nullptr;
    bf16* a_sst = nullptr;
    bf16* a_psst = nullptr;
    bf16* ca_v_sst = nullptr;
    bf16* ca_a_sst = nullptr;
    CuAttn attn1, attn2, audio_attn1, audio_attn2, a2v_attn, v2a_attn;
    CuFF   ff, audio_ff;
};

struct CuConv3d {
    bf16* w = nullptr;
    bf16* b = nullptr;
    int   c_in = 0, c_out = 0;
};

struct CuConv2d {
    bf16* w = nullptr;
    bf16* b = nullptr;
    int   c_in = 0, c_out = 0;
};

struct CuVaeRes { CuConv3d c1, c2; };
struct CuVaeStage {
    bool is_up = false;
    int pt = 1, ph = 1, pw = 1;
    CuConv3d up_conv;
    std::vector<CuVaeRes> res;
};
struct CuUpRes {
    CuConv3d c1, c2;
    bf16 *n1w = nullptr, *n1b = nullptr, *n2w = nullptr, *n2b = nullptr;
};

struct LtCachedAlgo {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
};

uint64_t make_lt_key(int M, int N, int K, int epi) {
    return (static_cast<uint64_t>(M) << 36) ^ (static_cast<uint64_t>(N) << 20) ^
           (static_cast<uint64_t>(K) << 4) ^ static_cast<uint64_t>(epi & 15);
}

CuLinear load_cu_lin(const MappedSafetensors& sf, const std::string& pfx, std::vector<DevBuf>& pool) {
    CuLinear l;
    const auto* dw = sf.find(pfx + ".weight");
    if (!dw || dw->shape.size() != 2) return l;
    l.out_dim = static_cast<int>(dw->shape[0]);
    l.in_dim  = static_cast<int>(dw->shape[1]);
    l.w = upload_bf16_tensor(sf, *dw, pool);
    if (const auto* db = sf.find(pfx + ".bias")) l.b = upload_bf16_tensor(sf, *db, pool);
    return l;
}

CuLinear load_cu_fused_lin(const MappedSafetensors& sf, const std::vector<std::string>& pfxs, std::vector<DevBuf>& pool) {
    CuLinear l;
    std::vector<const StTensorDesc*> ws, bs;
    int tot_out = 0, in_d = -1;
    bool all_bias = true;
    for (const auto& pfx : pfxs) {
        const auto* dw = sf.find(pfx + ".weight");
        if (!dw || dw->shape.size() != 2) return CuLinear{};
        if (in_d < 0) in_d = static_cast<int>(dw->shape[1]);
        if (dw->shape[1] != in_d) return CuLinear{};
        tot_out += static_cast<int>(dw->shape[0]);
        ws.push_back(dw);
        const auto* db = sf.find(pfx + ".bias");
        if (!db) all_bias = false;
        bs.push_back(db);
    }
    l.in_dim = in_d;
    l.out_dim = tot_out;
    DevBuf wb;
    wb.alloc(static_cast<size_t>(tot_out) * in_d * sizeof(bf16));
    size_t off = 0;
    for (const auto* dw : ws) {
        copy_tensor_to_dev_bf16(sf, *dw, wb.as_bf16() + off);
        off += static_cast<size_t>(dw->shape[0]) * in_d;
    }
    l.w = wb.as_bf16();
    pool.push_back(std::move(wb));

    if (all_bias) {
        DevBuf bb;
        bb.alloc(static_cast<size_t>(tot_out) * sizeof(bf16));
        size_t boff = 0;
        for (const auto* db : bs) {
            copy_tensor_to_dev_bf16(sf, *db, bb.as_bf16() + boff);
            boff += static_cast<size_t>(db->shape[0]);
        }
        l.b = bb.as_bf16();
        pool.push_back(std::move(bb));
    }
    return l;
}

CuAdaLn load_cu_adaln(const MappedSafetensors& sf, const std::string& pfx, std::vector<DevBuf>& pool) {
    CuAdaLn a;
    a.lin1 = load_cu_lin(sf, pfx + ".emb.timestep_embedder.linear_1", pool);
    a.lin2 = load_cu_lin(sf, pfx + ".emb.timestep_embedder.linear_2", pool);
    a.proj = load_cu_lin(sf, pfx + ".linear", pool);
    a.present = (a.lin1.w && a.lin2.w && a.proj.w);
    return a;
}

CuAttn load_cu_attn(const MappedSafetensors& sf, const std::string& pfx, int heads, int hd,
                    bool is_self_attn, std::vector<DevBuf>& pool) {
    CuAttn a;
    a.heads = heads;
    a.head_dim = hd;
    if (is_self_attn) {
        a.to_qkv = load_cu_fused_lin(sf, {pfx + ".to_q", pfx + ".to_k", pfx + ".to_v"}, pool);
    } else {
        a.to_q  = load_cu_lin(sf, pfx + ".to_q", pool);
        a.to_kv = load_cu_fused_lin(sf, {pfx + ".to_k", pfx + ".to_v"}, pool);
    }
    a.to_out  = load_cu_lin(sf, pfx + ".to_out.0", pool);
    a.to_gate = load_cu_lin(sf, pfx + ".to_gate_logits", pool);
    if (const auto* qn = sf.find(pfx + ".q_norm.weight")) a.q_norm = upload_bf16_tensor(sf, *qn, pool);
    if (const auto* kn = sf.find(pfx + ".k_norm.weight")) a.k_norm = upload_bf16_tensor(sf, *kn, pool);
    return a;
}

CuConv3d load_cu_conv3d(const MappedSafetensors& sf, const std::string& pfx, std::vector<DevBuf>& pool) {
    CuConv3d c;
    const auto* dw = sf.find(pfx + ".weight");
    if (!dw || dw->shape.size() != 5) return c;
    c.c_out = static_cast<int>(dw->shape[0]);
    c.c_in  = static_cast<int>(dw->shape[1]);
    const size_t numel = static_cast<size_t>(c.c_out) * c.c_in * 27;
    std::vector<bf16> repacked(numel);
    const bf16* src = reinterpret_cast<const bf16*>(sf.ptr(*dw));
    for (int o = 0; o < c.c_out; ++o) {
        for (int i = 0; i < c.c_in; ++i) {
            const bf16* sp = src + (static_cast<size_t>(o) * c.c_in + i) * 27;
            for (int tap = 0; tap < 27; ++tap) {
                repacked[(static_cast<size_t>(o) * 27 + tap) * c.c_in + i] = sp[tap];
            }
        }
    }
    DevBuf buf;
    buf.alloc(numel * sizeof(bf16));
    LTX_CUDA_CHECK(cudaMemcpy(buf.ptr, repacked.data(), numel * sizeof(bf16), cudaMemcpyHostToDevice));
    c.w = buf.as_bf16();
    pool.push_back(std::move(buf));
    if (const auto* db = sf.find(pfx + ".bias")) c.b = upload_bf16_tensor(sf, *db, pool);
    return c;
}

CuConv2d load_cu_conv2d(const MappedSafetensors& sf, const std::string& pfx, std::vector<DevBuf>& pool) {
    CuConv2d c;
    const auto* dw = sf.find(pfx + ".weight");
    if (!dw || dw->shape.size() != 4) return c;
    c.c_out = static_cast<int>(dw->shape[0]);
    c.c_in  = static_cast<int>(dw->shape[1]);
    const size_t numel = static_cast<size_t>(c.c_out) * c.c_in * 9;
    std::vector<bf16> repacked(numel);
    const bf16* src = reinterpret_cast<const bf16*>(sf.ptr(*dw));
    for (int o = 0; o < c.c_out; ++o) {
        for (int i = 0; i < c.c_in; ++i) {
            const bf16* sp = src + (static_cast<size_t>(o) * c.c_in + i) * 9;
            for (int tap = 0; tap < 9; ++tap) {
                repacked[(static_cast<size_t>(o) * 9 + tap) * c.c_in + i] = sp[tap];
            }
        }
    }
    DevBuf buf;
    buf.alloc(numel * sizeof(bf16));
    LTX_CUDA_CHECK(cudaMemcpy(buf.ptr, repacked.data(), numel * sizeof(bf16), cudaMemcpyHostToDevice));
    c.w = buf.as_bf16();
    pool.push_back(std::move(buf));
    if (const auto* db = sf.find(pfx + ".bias")) c.b = upload_bf16_tensor(sf, *db, pool);
    return c;
}

} // namespace

struct llmoo_ltx25_ctx {
    int            device_id = 0;
    cudaStream_t   stream    = nullptr;
    cublasHandle_t cublas    = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    DevBuf         ws_lt;
    size_t         ws_lt_bytes = 32ULL * 1024 * 1024;
    std::unordered_map<uint64_t, LtCachedAlgo> lt_cache;

    std::vector<DevBuf> weight_pool;

    // DiT weights
    bool  dit_loaded    = false;
    int   num_layers    = 48;
    float av_ca_ts_mult = 1000.0f;

    CuLinear v_patchify, v_proj_out, a_patchify, a_proj_out;
    CuAdaLn  v_adaln, a_adaln, v_prompt_adaln, a_prompt_adaln;
    CuAdaLn  av_ca_v_ss, av_ca_a_ss, av_ca_a2v_gate, av_ca_v2a_gate;
    bf16*    v_head_sst = nullptr;
    bf16*    a_head_sst = nullptr;
    bf16*    keyframes_abs_pos = nullptr;
    std::vector<CuBlock> blocks;

    // Reusable GPU workspaces
    DevBuf ws_vx, ws_ax, ws_vx_pre, ws_ax_pre, ws_h, ws_h2, ws_out, ws_ctx_mod;
    DevBuf ws_qkv, ws_q_pack, ws_k_pack, ws_v_pack, ws_gate, ws_ff;
    DevBuf ws_v_mod, ws_v_emb, ws_a_mod, ws_a_emb, ws_v_ca_ss, ws_a_ca_ss, ws_v_a2v_g, ws_a_v2a_g;
    DevBuf ws_v_pmod, ws_a_pmod, ws_t_sin, ws_t_tmp, ws_ts_f32;
    DevBuf ws_v_lat, ws_v_clean, ws_v_mask, ws_a_lat, ws_a_clean, ws_a_mask;
    DevBuf ws_v_ctx, ws_a_ctx, ws_v_cos, ws_v_sin, ws_v_xcos, ws_v_xsin, ws_a_cos, ws_a_sin;
    DevBuf ws_v_vel, ws_a_vel, ws_tmp_f32;

    // Static text KV cache when prompt_adaln_single is absent
    uint64_t kv_cache_id = 0;
    int      kv_cache_lt = 0;
    std::vector<DevBuf> kv_v_k, kv_v_v, kv_a_k, kv_a_v;

    // Conv3D Video VAE
    bool vae_loaded = false;
    bf16 *vae_mean = nullptr, *vae_std = nullptr;
    CuConv3d vae_conv_in, vae_conv_out;
    std::vector<CuVaeStage> vae_stages;
    DevBuf ws_im2col, ws_vae_full, ws_vae_a, ws_vae_b, ws_vae_c, ws_vae_rgb, ws_vae_accum, ws_vae_wsum;

    // Spatial Upsampler
    bool up_loaded = false;
    CuConv3d up_init_conv, up_final_conv;
    bf16 *up_init_nw = nullptr, *up_init_nb = nullptr;
    std::vector<CuUpRes> up_pre_res, up_post_res;
    CuConv2d up_ps_conv;

    ~llmoo_ltx25_ctx() {
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }
};

namespace {

// Fused cuBLASLt TensorCore BF16 GEMM with Bias / GELU Epilogue + Cached Heuristics!
// epi: 0=none, 1=bias, 2=gelu_tanh, 3=gelu_tanh+bias
void cu_lt_gemm(llmoo_ltx25_ctx* ctx,
                const bf16* W_nk, const bf16* bias_n,
                const bf16* X_mk, bf16* Y_mn,
                int M, int N, int K, int epi) {
    if (!bias_n && epi == 1) epi = 0;
    if (!bias_n && epi == 3) epi = 2;

    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr;
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_DEFAULT;
    if (epi == 1) ep = CUBLASLT_EPILOGUE_BIAS;
    else if (epi == 2) ep = CUBLASLT_EPILOGUE_GELU;
    else if (epi == 3) ep = CUBLASLT_EPILOGUE_GELU_BIAS;

    bool ok = false;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16BF, N, M, N) == CUBLAS_STATUS_SUCCESS) {

        bool ep_ok = true;
        if (epi == 1 || epi == 3) {
            cudaDataType_t bdt = CUDA_R_16BF;
            ep_ok = (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_n, sizeof(bias_n)) == CUBLAS_STATUS_SUCCESS &&
                     cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) == CUBLAS_STATUS_SUCCESS);
        }

        if (ep_ok) {
            uint64_t key = make_lt_key(M, N, K, epi);
            auto& entry = ctx->lt_cache[key];
            if (!entry.valid) {
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &ctx->ws_lt_bytes, sizeof(ctx->ws_lt_bytes));
                cublasLtMatmulHeuristicResult_t res{};
                int returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(ctx->cublas_lt, opDesc, Adesc, Bdesc, Cdesc, Cdesc,
                                                   pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    entry.algo = res.algo;
                    entry.valid = true;
                }
                if (pref) cublasLtMatmulPreferenceDestroy(pref);
            }
            if (entry.valid) {
                const float alpha = 1.0f, beta = 0.0f;
                if (cublasLtMatmul(ctx->cublas_lt, opDesc, &alpha,
                                   W_nk, Adesc, X_mk, Bdesc,
                                   &beta, Y_mn, Cdesc, Y_mn, Cdesc,
                                   &entry.algo, ctx->ws_lt.ptr, ctx->ws_lt_bytes,
                                   ctx->stream) == CUBLAS_STATUS_SUCCESS) {
                    ok = true;
                }
            }
        }
    }
    if (Cdesc) cublasLtMatrixLayoutDestroy(Cdesc);
    if (Bdesc) cublasLtMatrixLayoutDestroy(Bdesc);
    if (Adesc) cublasLtMatrixLayoutDestroy(Adesc);
    if (opDesc) cublasLtMatmulDescDestroy(opDesc);

    if (!ok) {
        const float alpha = 1.0f, beta = 0.0f;
        LTX_CUBLAS_CHECK(cublasGemmEx(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W_nk, CUDA_R_16BF, K, X_mk, CUDA_R_16BF, K,
            &beta, Y_mn, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if ((epi == 1 || epi == 3) && bias_n) {
            size_t tot = static_cast<size_t>(M) * N;
            add_bias_bf16_kernel<<<(tot + 255) / 256, 256, 0, ctx->stream>>>(Y_mn, bias_n, M, N);
        }
        if (epi == 2 || epi == 3) {
            size_t n8 = (static_cast<size_t>(M) * N) >> 3;
            gelu_tanh_inplace_vec8_bf16_kernel<<<(n8 + 255) / 256, 256, 0, ctx->stream>>>(Y_mn, n8);
        }
    }
}

void cu_linear(llmoo_ltx25_ctx* ctx, const CuLinear& l, const bf16* x, bf16* y, int M, bool fuse_gelu = false) {
    int epi = fuse_gelu ? (l.b ? 3 : 2) : (l.b ? 1 : 0);
    cu_lt_gemm(ctx, l.w, l.b, x, y, M, l.out_dim, l.in_dim, epi);
}

void cu_eval_adaln(llmoo_ltx25_ctx* ctx, const CuAdaLn& a, const float* d_t_scaled, int N, bf16* d_mod, bf16* d_emb) {
    ctx->ws_t_sin.alloc(static_cast<size_t>(N) * 256 * sizeof(bf16));
    ctx->ws_t_tmp.alloc(static_cast<size_t>(N) * a.lin1.out_dim * sizeof(bf16));
    sinusoidal_t_bf16_kernel<<<N, 128, 0, ctx->stream>>>(d_t_scaled, ctx->ws_t_sin.as_bf16(), N);
    cu_linear(ctx, a.lin1, ctx->ws_t_sin.as_bf16(), ctx->ws_t_tmp.as_bf16(), N);
    size_t n1 = static_cast<size_t>(N) * a.lin1.out_dim;
    silu_inplace_bf16_kernel<<<(n1 + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_t_tmp.as_bf16(), n1);
    cu_linear(ctx, a.lin2, ctx->ws_t_tmp.as_bf16(), d_emb, N);
    LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_t_tmp.ptr, d_emb, n1 * sizeof(bf16), cudaMemcpyDeviceToDevice, ctx->stream));
    silu_inplace_bf16_kernel<<<(n1 + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_t_tmp.as_bf16(), n1);
    cu_linear(ctx, a.proj, ctx->ws_t_tmp.as_bf16(), d_mod, N);
}

void launch_flash_attn(llmoo_ltx25_ctx* ctx,
                       const bf16* q_pack, const bf16* k_pack, const bf16* v_pack,
                       const bf16* d_gate, bf16* out_ld,
                       int Lq, int Lk, int H, int hd) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    dim3 grid((Lq + 63) / 64, H);
    dim3 block(128);
    if (hd == 128) {
        flash_attn_mma_bf16_kernel<128><<<grid, block, 0, ctx->stream>>>(
            q_pack, k_pack, v_pack, d_gate, out_ld, Lq, Lk, H, scale);
    } else {
        flash_attn_mma_bf16_kernel<64><<<grid, block, 0, ctx->stream>>>(
            q_pack, k_pack, v_pack, d_gate, out_ld, Lq, Lk, H, scale);
    }
}

void cu_run_attention(llmoo_ltx25_ctx* ctx, const CuAttn& attn,
                      const bf16* x, int Lq,
                      const bf16* kv, int Lk,
                      const bf16* q_cos, const bf16* q_sin,
                      const bf16* k_cos, const bf16* k_sin,
                      bf16* out,
                      const bf16* cached_k_pack = nullptr,
                      const bf16* cached_v_pack = nullptr) {
    const int H  = attn.heads;
    const int hd = attn.head_dim;
    const int D  = H * hd;

    ctx->ws_q_pack.alloc(static_cast<size_t>(H) * Lq * hd * sizeof(bf16));
    const bf16* k_pack = cached_k_pack;
    const bf16* v_pack = cached_v_pack;

    if (attn.to_qkv.w && x == kv) {
        // Self-Attention: 1 fat fused QKV GEMM + 1 fused QKV norm/rope/pack kernel!
        ctx->ws_qkv.alloc(static_cast<size_t>(Lq) * 3 * D * sizeof(bf16));
        ctx->ws_k_pack.alloc(static_cast<size_t>(H) * Lq * hd * sizeof(bf16));
        ctx->ws_v_pack.alloc(static_cast<size_t>(H) * Lq * hd * sizeof(bf16));
        cu_linear(ctx, attn.to_qkv, x, ctx->ws_qkv.as_bf16(), Lq);
        qkv_norm_rope_pack_bf16_kernel<<<Lq, 256, 0, ctx->stream>>>(
            ctx->ws_qkv.as_bf16(), attn.q_norm, attn.k_norm, q_cos, q_sin,
            ctx->ws_q_pack.as_bf16(), ctx->ws_k_pack.as_bf16(), ctx->ws_v_pack.as_bf16(),
            Lq, H, hd);
        k_pack = ctx->ws_k_pack.as_bf16();
        v_pack = ctx->ws_v_pack.as_bf16();
    } else {
        // Cross-Attention: Q GEMM + optional fused KV GEMM
        ctx->ws_qkv.alloc(static_cast<size_t>(std::max(Lq, Lk * 2)) * D * sizeof(bf16));
        cu_linear(ctx, attn.to_q, x, ctx->ws_qkv.as_bf16(), Lq);
        qknorm_split_rope_pack_bf16_kernel<<<Lq, 256, 0, ctx->stream>>>(
            ctx->ws_qkv.as_bf16(), attn.q_norm, q_cos, q_sin, ctx->ws_q_pack.as_bf16(), Lq, H, hd);
        if (!k_pack || !v_pack) {
            ctx->ws_k_pack.alloc(static_cast<size_t>(H) * Lk * hd * sizeof(bf16));
            ctx->ws_v_pack.alloc(static_cast<size_t>(H) * Lk * hd * sizeof(bf16));
            cu_linear(ctx, attn.to_kv, kv, ctx->ws_qkv.as_bf16(), Lk);
            kv_norm_rope_pack_bf16_kernel<<<Lk, 256, 0, ctx->stream>>>(
                ctx->ws_qkv.as_bf16(), attn.k_norm, k_cos, k_sin,
                ctx->ws_k_pack.as_bf16(), ctx->ws_v_pack.as_bf16(), Lk, H, hd);
            k_pack = ctx->ws_k_pack.as_bf16();
            v_pack = ctx->ws_v_pack.as_bf16();
        }
    }

    bf16* d_gate = nullptr;
    if (attn.to_gate.w) {
        ctx->ws_gate.alloc(static_cast<size_t>(Lq) * H * sizeof(bf16));
        cu_linear(ctx, attn.to_gate, x, ctx->ws_gate.as_bf16(), Lq);
        d_gate = ctx->ws_gate.as_bf16();
    }

    // Fused FlashAttention-2 WMMA -> writes gated unpacked [Lq, D] straight into ws_qkv!
    ctx->ws_qkv.alloc(static_cast<size_t>(Lq) * D * sizeof(bf16));
    launch_flash_attn(ctx, ctx->ws_q_pack.as_bf16(), k_pack, v_pack, d_gate, ctx->ws_qkv.as_bf16(), Lq, Lk, H, hd);
    cu_linear(ctx, attn.to_out, ctx->ws_qkv.as_bf16(), out, Lq);
}

void cu_run_ff(llmoo_ltx25_ctx* ctx, const CuFF& ff, const bf16* x, bf16* out, int L) {
    ctx->ws_ff.alloc(static_cast<size_t>(L) * ff.proj_in.out_dim * sizeof(bf16));
    // Fused cuBLASLt GELU epilogue eliminates 100% of HBM round-trip on [L, 16384]!
    cu_linear(ctx, ff.proj_in, x, ctx->ws_ff.as_bf16(), L, /*fuse_gelu=*/true);
    cu_linear(ctx, ff.proj_out, ctx->ws_ff.as_bf16(), out, L);
}

void cu_dit_forward_gpu(llmoo_ltx25_ctx* ctx,
                        const bf16* d_v_lat, const float* d_v_mask_bin, const float* d_v_ts_scaled, float v_sigma, int Lv, int first_frame_toks,
                        const bf16* d_v_cos, const bf16* d_v_sin, const bf16* d_v_xcos, const bf16* d_v_xsin,
                        const bf16* d_v_ctx, int Lt,
                        const bf16* d_a_lat, const float* d_a_mask_bin, const float* d_a_ts_scaled, float a_sigma, int La,
                        const bf16* d_a_cos, const bf16* d_a_sin,
                        const bf16* d_a_ctx,
                        bf16* d_v_vel, bf16* d_a_vel,
                        uint64_t prompt_cache_id) {
    ctx->ws_vx.alloc(static_cast<size_t>(Lv) * 4096 * sizeof(bf16));
    ctx->ws_ax.alloc(static_cast<size_t>(La) * 2048 * sizeof(bf16));
    ctx->ws_vx_pre.alloc(static_cast<size_t>(Lv) * 4096 * sizeof(bf16));
    ctx->ws_ax_pre.alloc(static_cast<size_t>(La) * 2048 * sizeof(bf16));
    ctx->ws_h.alloc(static_cast<size_t>(std::max(Lv, La)) * 4096 * sizeof(bf16));
    ctx->ws_h2.alloc(static_cast<size_t>(std::max(Lv, La)) * 4096 * sizeof(bf16));
    ctx->ws_out.alloc(static_cast<size_t>(std::max(Lv, La)) * 4096 * sizeof(bf16));
    ctx->ws_ctx_mod.alloc(static_cast<size_t>(Lt) * 4096 * sizeof(bf16));

    const int n_v_ada = d_v_mask_bin ? 2 : Lv;
    const int n_a_ada = d_a_mask_bin ? 2 : La;
    ctx->ws_v_mod.alloc(static_cast<size_t>(n_v_ada) * 9 * 4096 * sizeof(bf16));
    ctx->ws_v_emb.alloc(static_cast<size_t>(n_v_ada) * 4096 * sizeof(bf16));
    ctx->ws_a_mod.alloc(static_cast<size_t>(n_a_ada) * 9 * 2048 * sizeof(bf16));
    ctx->ws_a_emb.alloc(static_cast<size_t>(n_a_ada) * 2048 * sizeof(bf16));
    ctx->ws_v_ca_ss.alloc(static_cast<size_t>(n_v_ada) * 4 * 4096 * sizeof(bf16));
    ctx->ws_a_ca_ss.alloc(static_cast<size_t>(n_a_ada) * 4 * 2048 * sizeof(bf16));
    ctx->ws_v_a2v_g.alloc(4096 * sizeof(bf16));
    ctx->ws_a_v2a_g.alloc(2048 * sizeof(bf16));
    ctx->ws_ts_f32.alloc(8 * sizeof(float));

    // 1. Patchify projections
    cu_linear(ctx, ctx->v_patchify, d_v_lat, ctx->ws_vx.as_bf16(), Lv);
    if (ctx->keyframes_abs_pos && first_frame_toks > 0 && first_frame_toks <= Lv) {
        size_t tot8 = (static_cast<size_t>(first_frame_toks) * 4096) >> 3;
        add_keyframes_pos_vec8_bf16_kernel<<<(tot8 + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_vx.as_bf16(), ctx->keyframes_abs_pos, first_frame_toks, 4096);
    }
    cu_linear(ctx, ctx->a_patchify, d_a_lat, ctx->ws_ax.as_bf16(), La);

    // 2. Compact 2-Row AdaLN Timestep Tables (L2-cached 147KB vs 669MB HBM!)
    float h_scalars[8] = {
        0.0f, v_sigma * 1000.0f,
        0.0f, a_sigma * 1000.0f,
        v_sigma * 1000.0f, a_sigma * 1000.0f,
        a_sigma * ctx->av_ca_ts_mult, v_sigma * ctx->av_ca_ts_mult,
    };
    LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_ts_f32.ptr, h_scalars, sizeof(h_scalars), cudaMemcpyHostToDevice, ctx->stream));

    const float* v_ada_in = d_v_mask_bin ? (ctx->ws_ts_f32.as_f32() + 0) : d_v_ts_scaled;
    const float* a_ada_in = d_a_mask_bin ? (ctx->ws_ts_f32.as_f32() + 2) : d_a_ts_scaled;
    cu_eval_adaln(ctx, ctx->v_adaln, v_ada_in, n_v_ada, ctx->ws_v_mod.as_bf16(), ctx->ws_v_emb.as_bf16());
    cu_eval_adaln(ctx, ctx->a_adaln, a_ada_in, n_a_ada, ctx->ws_a_mod.as_bf16(), ctx->ws_a_emb.as_bf16());
    cu_eval_adaln(ctx, ctx->av_ca_v_ss, v_ada_in, n_v_ada, ctx->ws_v_ca_ss.as_bf16(), ctx->ws_h.as_bf16());
    cu_eval_adaln(ctx, ctx->av_ca_a_ss, a_ada_in, n_a_ada, ctx->ws_a_ca_ss.as_bf16(), ctx->ws_h.as_bf16());
    cu_eval_adaln(ctx, ctx->av_ca_a2v_gate, ctx->ws_ts_f32.as_f32() + 6, 1, ctx->ws_v_a2v_g.as_bf16(), ctx->ws_h.as_bf16());
    cu_eval_adaln(ctx, ctx->av_ca_v2a_gate, ctx->ws_ts_f32.as_f32() + 7, 1, ctx->ws_a_v2a_g.as_bf16(), ctx->ws_h.as_bf16());

    bf16 *d_v_pmod = nullptr, *d_a_pmod = nullptr;
    if (ctx->v_prompt_adaln.present) {
        ctx->ws_v_pmod.alloc(2 * 4096 * sizeof(bf16));
        cu_eval_adaln(ctx, ctx->v_prompt_adaln, ctx->ws_ts_f32.as_f32() + 4, 1, ctx->ws_v_pmod.as_bf16(), ctx->ws_h.as_bf16());
        d_v_pmod = ctx->ws_v_pmod.as_bf16();
    }
    if (ctx->a_prompt_adaln.present) {
        ctx->ws_a_pmod.alloc(2 * 2048 * sizeof(bf16));
        cu_eval_adaln(ctx, ctx->a_prompt_adaln, ctx->ws_ts_f32.as_f32() + 5, 1, ctx->ws_a_pmod.as_bf16(), ctx->ws_h.as_bf16());
        d_a_pmod = ctx->ws_a_pmod.as_bf16();
    }

    const bool use_static_kv = (!d_v_pmod && !d_a_pmod && prompt_cache_id != 0);
    if (use_static_kv && (ctx->kv_cache_id != prompt_cache_id || ctx->kv_cache_lt != Lt)) {
        ctx->kv_cache_id = prompt_cache_id;
        ctx->kv_cache_lt = Lt;
        ctx->kv_v_k.resize(ctx->num_layers); ctx->kv_v_v.resize(ctx->num_layers);
        ctx->kv_a_k.resize(ctx->num_layers); ctx->kv_a_v.resize(ctx->num_layers);
        ctx->ws_qkv.alloc(static_cast<size_t>(Lt) * 2 * 4096 * sizeof(bf16));
        for (int l = 0; l < ctx->num_layers; ++l) {
            const auto& b = ctx->blocks[l];
            size_t nv8 = (static_cast<size_t>(Lt) * 4096) >> 3;
            modulate_ctx_vec8_bf16_kernel<<<(nv8 + 255) / 256, 256, 0, ctx->stream>>>(d_v_ctx, b.v_psst, nullptr, ctx->ws_ctx_mod.as_bf16(), Lt, 4096);
            cu_linear(ctx, b.attn2.to_kv, ctx->ws_ctx_mod.as_bf16(), ctx->ws_qkv.as_bf16(), Lt);
            ctx->kv_v_k[l].alloc(static_cast<size_t>(32) * Lt * 128 * sizeof(bf16));
            ctx->kv_v_v[l].alloc(static_cast<size_t>(32) * Lt * 128 * sizeof(bf16));
            kv_norm_rope_pack_bf16_kernel<<<Lt, 256, 0, ctx->stream>>>(ctx->ws_qkv.as_bf16(), b.attn2.k_norm, nullptr, nullptr, ctx->kv_v_k[l].as_bf16(), ctx->kv_v_v[l].as_bf16(), Lt, 32, 128);

            size_t na8 = (static_cast<size_t>(Lt) * 2048) >> 3;
            modulate_ctx_vec8_bf16_kernel<<<(na8 + 255) / 256, 256, 0, ctx->stream>>>(d_a_ctx, b.a_psst, nullptr, ctx->ws_ctx_mod.as_bf16(), Lt, 2048);
            cu_linear(ctx, b.audio_attn2.to_kv, ctx->ws_ctx_mod.as_bf16(), ctx->ws_qkv.as_bf16(), Lt);
            ctx->kv_a_k[l].alloc(static_cast<size_t>(32) * Lt * 64 * sizeof(bf16));
            ctx->kv_a_v[l].alloc(static_cast<size_t>(32) * Lt * 64 * sizeof(bf16));
            kv_norm_rope_pack_bf16_kernel<<<Lt, 256, 0, ctx->stream>>>(ctx->ws_qkv.as_bf16(), b.audio_attn2.k_norm, nullptr, nullptr, ctx->kv_a_k[l].as_bf16(), ctx->kv_a_v[l].as_bf16(), Lt, 32, 64);
        }
    }

    bf16* vx = ctx->ws_vx.as_bf16();
    bf16* ax = ctx->ws_ax.as_bf16();
    bf16* h  = ctx->ws_h.as_bf16();
    bf16* h2 = ctx->ws_h2.as_bf16();
    bf16* y  = ctx->ws_out.as_bf16();
    const size_t nv8 = (static_cast<size_t>(Lv) * 4096) >> 3;
    const size_t na8 = (static_cast<size_t>(La) * 2048) >> 3;

    for (int l = 0; l < ctx->num_layers; ++l) {
        const auto& b = ctx->blocks[l];

        // 1. Video Self-Attention
        rmsnorm_adaln_vec8_bf16_kernel<<<Lv, 256, 0, ctx->stream>>>(vx, ctx->ws_v_mod.as_bf16(), b.v_sst, d_v_mask_bin, h, Lv, 4096, 9, 0, 1);
        cu_run_attention(ctx, b.attn1, h, Lv, h, Lv, d_v_cos, d_v_sin, d_v_cos, d_v_sin, y);
        gate_residual_vec8_bf16_kernel<<<(nv8 + 255) / 256, 256, 0, ctx->stream>>>(vx, y, ctx->ws_v_mod.as_bf16(), b.v_sst, d_v_mask_bin, Lv, 4096, 9, 2, false);

        // 2. Video Text Cross-Attention
        rmsnorm_adaln_vec8_bf16_kernel<<<Lv, 256, 0, ctx->stream>>>(vx, ctx->ws_v_mod.as_bf16(), b.v_sst, d_v_mask_bin, h, Lv, 4096, 9, 6, 7);
        if (use_static_kv) {
            cu_run_attention(ctx, b.attn2, h, Lv, nullptr, Lt, nullptr, nullptr, nullptr, nullptr, y,
                             ctx->kv_v_k[l].as_bf16(), ctx->kv_v_v[l].as_bf16());
        } else {
            size_t nc8 = (static_cast<size_t>(Lt) * 4096) >> 3;
            modulate_ctx_vec8_bf16_kernel<<<(nc8 + 255) / 256, 256, 0, ctx->stream>>>(d_v_ctx, b.v_psst, d_v_pmod, ctx->ws_ctx_mod.as_bf16(), Lt, 4096);
            cu_run_attention(ctx, b.attn2, h, Lv, ctx->ws_ctx_mod.as_bf16(), Lt, nullptr, nullptr, nullptr, nullptr, y);
        }
        gate_residual_vec8_bf16_kernel<<<(nv8 + 255) / 256, 256, 0, ctx->stream>>>(vx, y, ctx->ws_v_mod.as_bf16(), b.v_sst, d_v_mask_bin, Lv, 4096, 9, 8, false);

        // 3. Audio Self-Attention
        rmsnorm_adaln_vec8_bf16_kernel<<<La, 256, 0, ctx->stream>>>(ax, ctx->ws_a_mod.as_bf16(), b.a_sst, d_a_mask_bin, h, La, 2048, 9, 0, 1);
        cu_run_attention(ctx, b.audio_attn1, h, La, h, La, d_a_cos, d_a_sin, d_a_cos, d_a_sin, y);
        gate_residual_vec8_bf16_kernel<<<(na8 + 255) / 256, 256, 0, ctx->stream>>>(ax, y, ctx->ws_a_mod.as_bf16(), b.a_sst, d_a_mask_bin, La, 2048, 9, 2, false);

        // 4. Audio Text Cross-Attention
        rmsnorm_adaln_vec8_bf16_kernel<<<La, 256, 0, ctx->stream>>>(ax, ctx->ws_a_mod.as_bf16(), b.a_sst, d_a_mask_bin, h, La, 2048, 9, 6, 7);
        if (use_static_kv) {
            cu_run_attention(ctx, b.audio_attn2, h, La, nullptr, Lt, nullptr, nullptr, nullptr, nullptr, y,
                             ctx->kv_a_k[l].as_bf16(), ctx->kv_a_v[l].as_bf16());
        } else {
            size_t nc8 = (static_cast<size_t>(Lt) * 2048) >> 3;
            modulate_ctx_vec8_bf16_kernel<<<(nc8 + 255) / 256, 256, 0, ctx->stream>>>(d_a_ctx, b.a_psst, d_a_pmod, ctx->ws_ctx_mod.as_bf16(), Lt, 2048);
            cu_run_attention(ctx, b.audio_attn2, h, La, ctx->ws_ctx_mod.as_bf16(), Lt, nullptr, nullptr, nullptr, nullptr, y);
        }
        gate_residual_vec8_bf16_kernel<<<(na8 + 255) / 256, 256, 0, ctx->stream>>>(ax, y, ctx->ws_a_mod.as_bf16(), b.a_sst, d_a_mask_bin, La, 2048, 9, 8, false);

        // 5. Bidirectional Audio <-> Video Cross-Attention (snapshot vx/ax before mutation!)
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_vx_pre.ptr, vx, static_cast<size_t>(Lv) * 4096 * sizeof(bf16), cudaMemcpyDeviceToDevice, ctx->stream));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_ax_pre.ptr, ax, static_cast<size_t>(La) * 2048 * sizeof(bf16), cudaMemcpyDeviceToDevice, ctx->stream));

        // A2V: scale=slot 0, shift=slot 1, gate=slot 4
        rmsnorm_adaln_vec8_bf16_kernel<<<Lv, 256, 0, ctx->stream>>>(ctx->ws_vx_pre.as_bf16(), ctx->ws_v_ca_ss.as_bf16(), b.ca_v_sst, d_v_mask_bin, h, Lv, 4096, 4, 1, 0);
        rmsnorm_adaln_vec8_bf16_kernel<<<La, 256, 0, ctx->stream>>>(ctx->ws_ax_pre.as_bf16(), ctx->ws_a_ca_ss.as_bf16(), b.ca_a_sst, d_a_mask_bin, h2, La, 2048, 4, 1, 0);
        cu_run_attention(ctx, b.a2v_attn, h, Lv, h2, La, d_v_xcos, d_v_xsin, d_a_cos, d_a_sin, y);
        gate_residual_vec8_bf16_kernel<<<(nv8 + 255) / 256, 256, 0, ctx->stream>>>(vx, y, ctx->ws_v_a2v_g.as_bf16(), b.ca_v_sst, nullptr, Lv, 4096, 5, 4, true);

        // V2A: scale=slot 2, shift=slot 3, gate=slot 4
        rmsnorm_adaln_vec8_bf16_kernel<<<La, 256, 0, ctx->stream>>>(ctx->ws_ax_pre.as_bf16(), ctx->ws_a_ca_ss.as_bf16(), b.ca_a_sst, d_a_mask_bin, h, La, 2048, 4, 3, 2);
        rmsnorm_adaln_vec8_bf16_kernel<<<Lv, 256, 0, ctx->stream>>>(ctx->ws_vx_pre.as_bf16(), ctx->ws_v_ca_ss.as_bf16(), b.ca_v_sst, d_v_mask_bin, h2, Lv, 4096, 4, 3, 2);
        cu_run_attention(ctx, b.v2a_attn, h, La, h2, Lv, d_a_cos, d_a_sin, d_v_xcos, d_v_xsin, y);
        gate_residual_vec8_bf16_kernel<<<(na8 + 255) / 256, 256, 0, ctx->stream>>>(ax, y, ctx->ws_a_v2a_g.as_bf16(), b.ca_a_sst, nullptr, La, 2048, 5, 4, true);

        // 6. Video FFN (with fused cuBLASLt GELU epilogue!)
        rmsnorm_adaln_vec8_bf16_kernel<<<Lv, 256, 0, ctx->stream>>>(vx, ctx->ws_v_mod.as_bf16(), b.v_sst, d_v_mask_bin, h, Lv, 4096, 9, 3, 4);
        cu_run_ff(ctx, b.ff, h, y, Lv);
        gate_residual_vec8_bf16_kernel<<<(nv8 + 255) / 256, 256, 0, ctx->stream>>>(vx, y, ctx->ws_v_mod.as_bf16(), b.v_sst, d_v_mask_bin, Lv, 4096, 9, 5, false);

        // 7. Audio FFN
        rmsnorm_adaln_vec8_bf16_kernel<<<La, 256, 0, ctx->stream>>>(ax, ctx->ws_a_mod.as_bf16(), b.a_sst, d_a_mask_bin, h, La, 2048, 9, 3, 4);
        cu_run_ff(ctx, b.audio_ff, h, y, La);
        gate_residual_vec8_bf16_kernel<<<(na8 + 255) / 256, 256, 0, ctx->stream>>>(ax, y, ctx->ws_a_mod.as_bf16(), b.a_sst, d_a_mask_bin, La, 2048, 9, 5, false);
    }

    // Output Heads
    layernorm_adaln_vec8_bf16_kernel<<<Lv, 256, 0, ctx->stream>>>(vx, ctx->ws_v_emb.as_bf16(), ctx->v_head_sst, d_v_mask_bin, h, Lv, 4096);
    cu_linear(ctx, ctx->v_proj_out, h, d_v_vel, Lv);

    layernorm_adaln_vec8_bf16_kernel<<<La, 256, 0, ctx->stream>>>(ax, ctx->ws_a_emb.as_bf16(), ctx->a_head_sst, d_a_mask_bin, h, La, 2048);
    cu_linear(ctx, ctx->a_proj_out, h, d_a_vel, La);
}

// GPU BF16 Conv3d via vectorized 128-bit im2col + cuBLASLt fused-bias TensorCore GEMM!
void cu_conv3d(llmoo_ltx25_ctx* ctx, const CuConv3d& c, const bf16* x, bf16* y,
               int T, int H, int W, bool replicate_t) {
    const int K = 27 * c.c_in;
    const size_t pix_per_frame = static_cast<size_t>(H) * W;
    const size_t max_col_bytes = 1024ULL * 1024 * 1024; // 1 GB chunk cap (40+ GB free on A100!)
    const size_t bytes_per_frame = pix_per_frame * K * sizeof(bf16);
    const int chunk_t = std::max(1, std::min(T, static_cast<int>(max_col_bytes / std::max<size_t>(1, bytes_per_frame))));
    ctx->ws_im2col.alloc(static_cast<size_t>(chunk_t) * bytes_per_frame);

    for (int t0 = 0; t0 < T; t0 += chunk_t) {
        const int tc = std::min(chunk_t, T - t0);
        const int M  = tc * H * W;
        const size_t tot_col8 = (static_cast<size_t>(M) * K) >> 3;
        im2col_3d_vec8_bf16_kernel<<<(tot_col8 + 255) / 256, 256, 0, ctx->stream>>>(
            x, ctx->ws_im2col.as_bf16(), T, H, W, c.c_in, t0, tc, replicate_t);

        bf16* y_chunk = y + static_cast<size_t>(t0) * pix_per_frame * c.c_out;
        cu_lt_gemm(ctx, c.w, c.b, ctx->ws_im2col.as_bf16(), y_chunk, M, c.c_out, K, c.b ? 1 : 0);
    }
}

void upload_f32_as_bf16(llmoo_ltx25_ctx* ctx, const float* h_src, size_t n, DevBuf& dst) {
    ctx->ws_tmp_f32.alloc(n * sizeof(float));
    dst.alloc(n * sizeof(bf16));
    LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_tmp_f32.ptr, h_src, n * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_tmp_f32.as_f32(), dst.as_bf16(), n);
}

void download_bf16_as_f32(llmoo_ltx25_ctx* ctx, const bf16* d_src, size_t n, float* h_dst) {
    ctx->ws_tmp_f32.alloc(n * sizeof(float));
    bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, ctx->stream>>>(d_src, ctx->ws_tmp_f32.as_f32(), n);
    LTX_CUDA_CHECK(cudaMemcpyAsync(h_dst, ctx->ws_tmp_f32.ptr, n * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
    LTX_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
}

// ============================================================================
// C99 ABI Entrypoints
// ============================================================================
llmoo_ltx25_ctx_t cu_create(int32_t device_id, char* err_buf, size_t err_cap) {
    try {
        LTX_CUDA_CHECK(cudaSetDevice(device_id));
        auto* ctx = new llmoo_ltx25_ctx();
        ctx->device_id = device_id;
        LTX_CUDA_CHECK(cudaStreamCreate(&ctx->stream));
        LTX_CUBLAS_CHECK(cublasCreate(&ctx->cublas));
        LTX_CUBLAS_CHECK(cublasSetStream(ctx->cublas, ctx->stream));
        LTX_CUBLAS_CHECK(cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH));
        LTX_CUBLAS_CHECK(cublasLtCreate(&ctx->cublas_lt));
        ctx->ws_lt.alloc(ctx->ws_lt_bytes);
        return ctx;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

void cu_destroy(llmoo_ltx25_ctx_t ctx) { delete ctx; }

int32_t cu_load_dit(llmoo_ltx25_ctx_t ctx, const char* dit_path, char* err_buf, size_t err_cap) {
    try {
        MappedSafetensors sf;
        std::string err;
        if (!sf.open(dit_path, err)) { set_err(err_buf, err_cap, err); return -1; }
        ctx->num_layers = 48;
        ctx->av_ca_ts_mult = 1000.0f;
        if (auto it = sf.metadata.find("config"); it != sf.metadata.end()) {
            auto j = nlohmann::json::parse(it->second, nullptr, false);
            if (j.is_object() && j.contains("transformer")) {
                ctx->num_layers = j["transformer"].value("num_layers", 48);
                ctx->av_ca_ts_mult = j["transformer"].value("av_ca_timestep_scale_multiplier", 1000.0f);
            }
        }

        auto& p = ctx->weight_pool;
        ctx->v_patchify = load_cu_lin(sf, "patchify_proj", p);
        ctx->v_proj_out = load_cu_lin(sf, "proj_out", p);
        ctx->a_patchify = load_cu_lin(sf, "audio_patchify_proj", p);
        ctx->a_proj_out = load_cu_lin(sf, "audio_proj_out", p);
        ctx->v_adaln        = load_cu_adaln(sf, "adaln_single", p);
        ctx->a_adaln        = load_cu_adaln(sf, "audio_adaln_single", p);
        ctx->v_prompt_adaln = load_cu_adaln(sf, "prompt_adaln_single", p);
        ctx->a_prompt_adaln = load_cu_adaln(sf, "audio_prompt_adaln_single", p);
        ctx->av_ca_v_ss     = load_cu_adaln(sf, "av_ca_video_scale_shift_adaln_single", p);
        ctx->av_ca_a_ss     = load_cu_adaln(sf, "av_ca_audio_scale_shift_adaln_single", p);
        ctx->av_ca_a2v_gate = load_cu_adaln(sf, "av_ca_a2v_gate_adaln_single", p);
        ctx->av_ca_v2a_gate = load_cu_adaln(sf, "av_ca_v2a_gate_adaln_single", p);

        if (const auto* d = sf.find("scale_shift_table")) ctx->v_head_sst = upload_bf16_tensor(sf, *d, p);
        if (const auto* d = sf.find("audio_scale_shift_table")) ctx->a_head_sst = upload_bf16_tensor(sf, *d, p);
        if (const auto* d = sf.find("keyframes_abs_pos_embedding")) ctx->keyframes_abs_pos = upload_bf16_tensor(sf, *d, p);

        ctx->blocks.clear();
        ctx->blocks.resize(ctx->num_layers);
        for (int l = 0; l < ctx->num_layers; ++l) {
            const std::string pfx = "transformer_blocks." + std::to_string(l) + ".";
            auto& b = ctx->blocks[l];
            b.v_sst    = upload_bf16_tensor(sf, *sf.find(pfx + "scale_shift_table"), p);
            b.v_psst   = upload_bf16_tensor(sf, *sf.find(pfx + "prompt_scale_shift_table"), p);
            b.a_sst    = upload_bf16_tensor(sf, *sf.find(pfx + "audio_scale_shift_table"), p);
            b.a_psst   = upload_bf16_tensor(sf, *sf.find(pfx + "audio_prompt_scale_shift_table"), p);
            b.ca_v_sst = upload_bf16_tensor(sf, *sf.find(pfx + "scale_shift_table_a2v_ca_video"), p);
            b.ca_a_sst = upload_bf16_tensor(sf, *sf.find(pfx + "scale_shift_table_a2v_ca_audio"), p);

            b.attn1 = load_cu_attn(sf, pfx + "attn1", 32, 128, true, p);
            b.attn2 = load_cu_attn(sf, pfx + "attn2", 32, 128, false, p);
            b.ff.proj_in  = load_cu_lin(sf, pfx + "ff.net.0.proj", p);
            b.ff.proj_out = load_cu_lin(sf, pfx + "ff.net.2", p);

            b.audio_attn1 = load_cu_attn(sf, pfx + "audio_attn1", 32, 64, true, p);
            b.audio_attn2 = load_cu_attn(sf, pfx + "audio_attn2", 32, 64, false, p);
            b.audio_ff.proj_in  = load_cu_lin(sf, pfx + "audio_ff.net.0.proj", p);
            b.audio_ff.proj_out = load_cu_lin(sf, pfx + "audio_ff.net.2", p);

            b.a2v_attn = load_cu_attn(sf, pfx + "audio_to_video_attn", 32, 64, false, p);
            b.v2a_attn = load_cu_attn(sf, pfx + "video_to_audio_attn", 32, 64, false, p);
        }
        ctx->dit_loaded = true;
        ctx->kv_cache_id = 0;
        std::fprintf(stderr, "[llmoo-ltx25/cuda] Loaded %d-layer BF16 AV-DiT (FlashAttn2-PTX-MMA + FusedQKV + cuBLASLt + 2-Row AdaLN)\n",
                     ctx->num_layers);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t cu_load_video_vae(llmoo_ltx25_ctx_t ctx, const char* vae_path, char* err_buf, size_t err_cap) {
    try {
        MappedSafetensors sf;
        std::string err;
        if (!sf.open(vae_path, err)) { set_err(err_buf, err_cap, err); return -1; }
        auto& p = ctx->weight_pool;
        ctx->vae_mean = upload_bf16_tensor(sf, *sf.find("per_channel_statistics.mean-of-means"), p);
        ctx->vae_std  = upload_bf16_tensor(sf, *sf.find("per_channel_statistics.std-of-means"), p);
        ctx->vae_conv_in  = load_cu_conv3d(sf, "decoder.conv_in.conv", p);
        ctx->vae_conv_out = load_cu_conv3d(sf, "decoder.conv_out.conv", p);

        ctx->vae_stages.clear();
        nlohmann::json dec_blocks;
        if (auto it = sf.metadata.find("config"); it != sf.metadata.end()) {
            auto j = nlohmann::json::parse(it->second, nullptr, false);
            if (j.is_object() && j.contains("vae") && j["vae"].contains("decoder_blocks")) {
                dec_blocks = j["vae"]["decoder_blocks"];
            }
        }
        if (!dec_blocks.is_array() || dec_blocks.empty()) {
            dec_blocks = nlohmann::json::parse(R"([
                ["res_x", {"num_layers": 4}], ["compress_space", {"multiplier": 2}],
                ["res_x", {"num_layers": 6}], ["compress_time", {"multiplier": 2}],
                ["res_x", {"num_layers": 4}], ["compress_all", {"multiplier": 1}],
                ["res_x", {"num_layers": 2}], ["compress_all", {"multiplier": 2}],
                ["res_x", {"num_layers": 2}]
            ])");
        }
        int n_st = static_cast<int>(dec_blocks.size());
        for (int si = 0; si < n_st; ++si) {
            const auto& entry = dec_blocks[n_st - 1 - si];
            const std::string btype = entry[0].get<std::string>();
            const auto& bcfg = entry[1];
            const std::string pfx = "decoder.up_blocks." + std::to_string(si) + ".";
            CuVaeStage st;
            if (btype == "res_x") {
                int nl = bcfg.is_number_integer() ? bcfg.get<int>() : bcfg.value("num_layers", 2);
                st.is_up = false;
                for (int r = 0; r < nl; ++r) {
                    const std::string rp = pfx + "res_blocks." + std::to_string(r) + ".";
                    st.res.push_back({load_cu_conv3d(sf, rp + "conv1.conv", p),
                                      load_cu_conv3d(sf, rp + "conv2.conv", p)});
                }
            } else {
                st.is_up = true;
                if (btype == "compress_all") { st.pt = 2; st.ph = 2; st.pw = 2; }
                else if (btype == "compress_time") { st.pt = 2; st.ph = 1; st.pw = 1; }
                else if (btype == "compress_space") { st.pt = 1; st.ph = 2; st.pw = 2; }
                st.up_conv = load_cu_conv3d(sf, pfx + "conv.conv", p);
            }
            ctx->vae_stages.push_back(std::move(st));
        }
        ctx->vae_loaded = true;
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t cu_load_upsampler(llmoo_ltx25_ctx_t ctx, const char* up_path, char* err_buf, size_t err_cap) {
    try {
        MappedSafetensors sf;
        std::string err;
        if (!sf.open(up_path, err)) { set_err(err_buf, err_cap, err); return -1; }
        auto& p = ctx->weight_pool;
        ctx->up_init_conv  = load_cu_conv3d(sf, "initial_conv", p);
        ctx->up_final_conv = load_cu_conv3d(sf, "final_conv", p);
        ctx->up_init_nw = upload_bf16_tensor(sf, *sf.find("initial_norm.weight"), p);
        ctx->up_init_nb = upload_bf16_tensor(sf, *sf.find("initial_norm.bias"), p);
        auto load_res = [&](const std::string& pfx) {
            std::vector<CuUpRes> out;
            for (int i = 0; i < 4; ++i) {
                const std::string rp = pfx + "." + std::to_string(i) + ".";
                CuUpRes r;
                r.c1  = load_cu_conv3d(sf, rp + "conv1", p);
                r.c2  = load_cu_conv3d(sf, rp + "conv2", p);
                r.n1w = upload_bf16_tensor(sf, *sf.find(rp + "norm1.weight"), p);
                r.n1b = upload_bf16_tensor(sf, *sf.find(rp + "norm1.bias"), p);
                r.n2w = upload_bf16_tensor(sf, *sf.find(rp + "norm2.weight"), p);
                r.n2b = upload_bf16_tensor(sf, *sf.find(rp + "norm2.bias"), p);
                out.push_back(std::move(r));
            }
            return out;
        };
        ctx->up_pre_res  = load_res("res_blocks");
        ctx->up_post_res = load_res("post_upsample_res_blocks");
        ctx->up_ps_conv  = load_cu_conv2d(sf, "upsampler.0", p);
        ctx->up_loaded   = true;
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t cu_load_audio_vae(llmoo_ltx25_ctx_t, const char*, char*, size_t) { return 0; }
int32_t cu_load_text_encoder(llmoo_ltx25_ctx_t, const char*, char*, size_t) { return 0; }

int32_t cu_dit_step(llmoo_ltx25_ctx_t ctx, const llmoo_ltx25_step_params_t* p, char* err_buf, size_t err_cap) {
    try {
        upload_f32_as_bf16(ctx, p->v_lat, static_cast<size_t>(p->l_vid) * 128, ctx->ws_v_lat);
        upload_f32_as_bf16(ctx, p->a_lat, static_cast<size_t>(p->l_aud) * 128, ctx->ws_a_lat);
        upload_f32_as_bf16(ctx, p->v_ctx, static_cast<size_t>(p->l_txt) * 4096, ctx->ws_v_ctx);
        upload_f32_as_bf16(ctx, p->a_ctx, static_cast<size_t>(p->l_txt) * 2048, ctx->ws_a_ctx);
        upload_f32_as_bf16(ctx, p->v_cos, static_cast<size_t>(32) * p->l_vid * 64, ctx->ws_v_cos);
        upload_f32_as_bf16(ctx, p->v_sin, static_cast<size_t>(32) * p->l_vid * 64, ctx->ws_v_sin);
        upload_f32_as_bf16(ctx, p->v_cross_cos, static_cast<size_t>(32) * p->l_vid * 32, ctx->ws_v_xcos);
        upload_f32_as_bf16(ctx, p->v_cross_sin, static_cast<size_t>(32) * p->l_vid * 32, ctx->ws_v_xsin);
        upload_f32_as_bf16(ctx, p->a_cos, static_cast<size_t>(32) * p->l_aud * 32, ctx->ws_a_cos);
        upload_f32_as_bf16(ctx, p->a_sin, static_cast<size_t>(32) * p->l_aud * 32, ctx->ws_a_sin);

        // Detect binary timesteps (0 or sigma) to use fast 2-row compact AdaLN
        bool v_bin = true, a_bin = true;
        std::vector<float> vm(p->l_vid), am(p->l_aud), vt(p->l_vid), at(p->l_aud);
        for (int i = 0; i < p->l_vid; ++i) {
            float t = p->v_timesteps[i];
            vt[i] = t * 1000.0f;
            if (std::fabs(t) < 1e-6f) vm[i] = 0.0f;
            else if (std::fabs(t - p->v_sigma) < 1e-5f) vm[i] = 1.0f;
            else v_bin = false;
        }
        for (int i = 0; i < p->l_aud; ++i) {
            float t = p->a_timesteps[i];
            at[i] = t * 1000.0f;
            if (std::fabs(t) < 1e-6f) am[i] = 0.0f;
            else if (std::fabs(t - p->a_sigma) < 1e-5f) am[i] = 1.0f;
            else a_bin = false;
        }
        ctx->ws_v_mask.alloc(static_cast<size_t>(p->l_vid) * sizeof(float));
        ctx->ws_a_mask.alloc(static_cast<size_t>(p->l_aud) * sizeof(float));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_v_mask.ptr, v_bin ? vm.data() : vt.data(), vm.size() * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_a_mask.ptr, a_bin ? am.data() : at.data(), am.size() * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));

        ctx->ws_v_vel.alloc(static_cast<size_t>(p->l_vid) * 128 * sizeof(bf16));
        ctx->ws_a_vel.alloc(static_cast<size_t>(p->l_aud) * 128 * sizeof(bf16));

        cu_dit_forward_gpu(ctx,
            ctx->ws_v_lat.as_bf16(), v_bin ? ctx->ws_v_mask.as_f32() : nullptr, v_bin ? nullptr : ctx->ws_v_mask.as_f32(), p->v_sigma, p->l_vid, p->first_frame_toks,
            ctx->ws_v_cos.as_bf16(), ctx->ws_v_sin.as_bf16(), ctx->ws_v_xcos.as_bf16(), ctx->ws_v_xsin.as_bf16(),
            ctx->ws_v_ctx.as_bf16(), p->l_txt,
            ctx->ws_a_lat.as_bf16(), a_bin ? ctx->ws_a_mask.as_f32() : nullptr, a_bin ? nullptr : ctx->ws_a_mask.as_f32(), p->a_sigma, p->l_aud,
            ctx->ws_a_cos.as_bf16(), ctx->ws_a_sin.as_bf16(),
            ctx->ws_a_ctx.as_bf16(),
            ctx->ws_v_vel.as_bf16(), ctx->ws_a_vel.as_bf16(), p->prompt_cache_id);

        download_bf16_as_f32(ctx, ctx->ws_v_vel.as_bf16(), static_cast<size_t>(p->l_vid) * 128, p->out_v_vel);
        download_bf16_as_f32(ctx, ctx->ws_a_vel.as_bf16(), static_cast<size_t>(p->l_aud) * 128, p->out_a_vel);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t cu_dit_euler_loop(llmoo_ltx25_ctx_t ctx, const llmoo_ltx25_loop_params_t* p, char* err_buf, size_t err_cap) {
    try {
        upload_f32_as_bf16(ctx, p->v_lat, static_cast<size_t>(p->l_vid) * 128, ctx->ws_v_lat);
        upload_f32_as_bf16(ctx, p->v_clean, static_cast<size_t>(p->l_vid) * 128, ctx->ws_v_clean);
        upload_f32_as_bf16(ctx, p->a_lat, static_cast<size_t>(p->l_aud) * 128, ctx->ws_a_lat);
        upload_f32_as_bf16(ctx, p->a_clean, static_cast<size_t>(p->l_aud) * 128, ctx->ws_a_clean);
        upload_f32_as_bf16(ctx, p->v_ctx, static_cast<size_t>(p->l_txt) * 4096, ctx->ws_v_ctx);
        upload_f32_as_bf16(ctx, p->a_ctx, static_cast<size_t>(p->l_txt) * 2048, ctx->ws_a_ctx);
        upload_f32_as_bf16(ctx, p->v_cos, static_cast<size_t>(32) * p->l_vid * 64, ctx->ws_v_cos);
        upload_f32_as_bf16(ctx, p->v_sin, static_cast<size_t>(32) * p->l_vid * 64, ctx->ws_v_sin);
        upload_f32_as_bf16(ctx, p->v_cross_cos, static_cast<size_t>(32) * p->l_vid * 32, ctx->ws_v_xcos);
        upload_f32_as_bf16(ctx, p->v_cross_sin, static_cast<size_t>(32) * p->l_vid * 32, ctx->ws_v_xsin);
        upload_f32_as_bf16(ctx, p->a_cos, static_cast<size_t>(32) * p->l_aud * 32, ctx->ws_a_cos);
        upload_f32_as_bf16(ctx, p->a_sin, static_cast<size_t>(32) * p->l_aud * 32, ctx->ws_a_sin);

        ctx->ws_v_mask.alloc(static_cast<size_t>(p->l_vid) * sizeof(float));
        ctx->ws_a_mask.alloc(static_cast<size_t>(p->l_aud) * sizeof(float));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_v_mask.ptr, p->v_mask, static_cast<size_t>(p->l_vid) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_a_mask.ptr, p->a_mask, static_cast<size_t>(p->l_aud) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));

        ctx->ws_v_vel.alloc(static_cast<size_t>(p->l_vid) * 128 * sizeof(bf16));
        ctx->ws_a_vel.alloc(static_cast<size_t>(p->l_aud) * 128 * sizeof(bf16));

        for (int s = 0; s < p->num_steps; ++s) {
            const float sig = p->sigmas[s];
            const float sig_next = p->sigmas[s + 1];

            cu_dit_forward_gpu(ctx,
                ctx->ws_v_lat.as_bf16(), ctx->ws_v_mask.as_f32(), nullptr, sig, p->l_vid, p->first_frame_toks,
                ctx->ws_v_cos.as_bf16(), ctx->ws_v_sin.as_bf16(), ctx->ws_v_xcos.as_bf16(), ctx->ws_v_xsin.as_bf16(),
                ctx->ws_v_ctx.as_bf16(), p->l_txt,
                ctx->ws_a_lat.as_bf16(), ctx->ws_a_mask.as_f32(), nullptr, sig, p->l_aud,
                ctx->ws_a_cos.as_bf16(), ctx->ws_a_sin.as_bf16(),
                ctx->ws_a_ctx.as_bf16(),
                ctx->ws_v_vel.as_bf16(), ctx->ws_a_vel.as_bf16(), p->prompt_cache_id);

            size_t nv = static_cast<size_t>(p->l_vid) * 128;
            size_t na = static_cast<size_t>(p->l_aud) * 128;
            euler_x0_update_bf16_kernel<<<(nv + 255) / 256, 256, 0, ctx->stream>>>(
                ctx->ws_v_lat.as_bf16(), ctx->ws_v_vel.as_bf16(), ctx->ws_v_clean.as_bf16(),
                ctx->ws_v_mask.as_f32(), p->l_vid, 128, sig, sig_next);
            euler_x0_update_bf16_kernel<<<(na + 255) / 256, 256, 0, ctx->stream>>>(
                ctx->ws_a_lat.as_bf16(), ctx->ws_a_vel.as_bf16(), ctx->ws_a_clean.as_bf16(),
                ctx->ws_a_mask.as_f32(), p->l_aud, 128, sig, sig_next);
        }

        download_bf16_as_f32(ctx, ctx->ws_v_lat.as_bf16(), static_cast<size_t>(p->l_vid) * 128, p->v_lat);
        download_bf16_as_f32(ctx, ctx->ws_a_lat.as_bf16(), static_cast<size_t>(p->l_aud) * 128, p->a_lat);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t cu_upsample_video_latent(llmoo_ltx25_ctx_t ctx,
                                 const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                                 float* out_ncthw, char* err_buf, size_t err_cap) {
    try {
        const int N1 = T * H * W;
        const size_t n1_el = static_cast<size_t>(N1) * 128;
        ctx->ws_tmp_f32.alloc(n1_el * sizeof(float));
        ctx->ws_vae_a.alloc(n1_el * sizeof(bf16));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_tmp_f32.ptr, in_ncthw, n1_el * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
        ncthw_f32_to_thwc_bf16_kernel<<<(n1_el + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_tmp_f32.as_f32(), ctx->ws_vae_a.as_bf16(), 128, T, H, W);
        per_channel_unnorm_bf16_kernel<<<(n1_el + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_vae_a.as_bf16(), ctx->vae_mean, ctx->vae_std, N1, 128, false);

        const int N2 = T * (H * 2) * (W * 2);
        ctx->ws_vae_b.alloc(static_cast<size_t>(N2) * 1024 * sizeof(bf16));
        ctx->ws_vae_c.alloc(static_cast<size_t>(N2) * 1024 * sizeof(bf16));

        cu_conv3d(ctx, ctx->up_init_conv, ctx->ws_vae_a.as_bf16(), ctx->ws_vae_b.as_bf16(), T, H, W, false);
        group_norm_32_bf16_kernel<<<32, 256, 0, ctx->stream>>>(ctx->ws_vae_b.as_bf16(), ctx->up_init_nw, ctx->up_init_nb, N1, 1024, 1e-5f, true);

        auto run_up_res = [&](const std::vector<CuUpRes>& list, int h_cur, int w_cur) {
            const int np = T * h_cur * w_cur;
            const size_t nel = static_cast<size_t>(np) * 1024;
            const size_t nel8 = nel >> 3;
            for (const auto& rb : list) {
                cu_conv3d(ctx, rb.c1, ctx->ws_vae_b.as_bf16(), ctx->ws_vae_c.as_bf16(), T, h_cur, w_cur, false);
                group_norm_32_bf16_kernel<<<32, 256, 0, ctx->stream>>>(ctx->ws_vae_c.as_bf16(), rb.n1w, rb.n1b, np, 1024, 1e-5f, true);
                ctx->ws_vae_a.alloc(nel * sizeof(bf16));
                cu_conv3d(ctx, rb.c2, ctx->ws_vae_c.as_bf16(), ctx->ws_vae_a.as_bf16(), T, h_cur, w_cur, false);
                group_norm_32_bf16_kernel<<<32, 256, 0, ctx->stream>>>(ctx->ws_vae_a.as_bf16(), rb.n2w, rb.n2b, np, 1024, 1e-5f, false);
                add_silu_vec8_bf16_kernel<<<(nel8 + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_vae_a.as_bf16(), ctx->ws_vae_b.as_bf16(), nel8);
                std::swap(ctx->ws_vae_b, ctx->ws_vae_a);
            }
        };
        run_up_res(ctx->up_pre_res, H, W);

        // Conv2d 1024 -> 4096 + PixelShuffle2D -> [T, 2H, 2W, 1024]
        const int K2 = 9 * 1024;
        ctx->ws_im2col.alloc(static_cast<size_t>(N1) * K2 * sizeof(bf16));
        size_t tot2_8 = (static_cast<size_t>(N1) * K2) >> 3;
        im2col_2d_vec8_bf16_kernel<<<(tot2_8 + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_vae_b.as_bf16(), ctx->ws_im2col.as_bf16(), T, H, W, 1024);
        ctx->ws_vae_a.alloc(static_cast<size_t>(N1) * 4096 * sizeof(bf16));
        cu_lt_gemm(ctx, ctx->up_ps_conv.w, ctx->up_ps_conv.b, ctx->ws_im2col.as_bf16(), ctx->ws_vae_a.as_bf16(), N1, 4096, K2, 1);

        ctx->ws_vae_b.alloc(static_cast<size_t>(N2) * 1024 * sizeof(bf16));
        size_t tot_ps = static_cast<size_t>(N2) * 1024;
        pixel_shuffle_2d_bf16_kernel<<<(tot_ps + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_vae_a.as_bf16(), ctx->ws_vae_b.as_bf16(), T, H, W, 1024);

        run_up_res(ctx->up_post_res, H * 2, W * 2);

        const size_t n2_el = static_cast<size_t>(N2) * 128;
        ctx->ws_vae_a.alloc(n2_el * sizeof(bf16));
        cu_conv3d(ctx, ctx->up_final_conv, ctx->ws_vae_b.as_bf16(), ctx->ws_vae_a.as_bf16(), T, H * 2, W * 2, false);
        per_channel_unnorm_bf16_kernel<<<(n2_el + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_vae_a.as_bf16(), ctx->vae_mean, ctx->vae_std, N2, 128, true);

        ctx->ws_tmp_f32.alloc(n2_el * sizeof(float));
        thwc_bf16_to_ncthw_f32_kernel<<<(n2_el + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_vae_a.as_bf16(), ctx->ws_tmp_f32.as_f32(), 128, T, H * 2, W * 2);
        LTX_CUDA_CHECK(cudaMemcpyAsync(out_ncthw, ctx->ws_tmp_f32.ptr, n2_el * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
        LTX_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

// Decode a GPU-resident [T, H, W, 128] BF16 latent tile -> GPU-resident ws_vae_rgb [F, H*32, W*32, 3] float32!
void decode_vae_chunk_gpu(llmoo_ltx25_ctx* ctx, const bf16* d_sub_thwc, int T, int H, int W) {
    const int N0 = T * H * W;
    const size_t n0_el = static_cast<size_t>(N0) * 128;
    ctx->ws_vae_a.alloc(n0_el * sizeof(bf16));
    LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_vae_a.ptr, d_sub_thwc, n0_el * sizeof(bf16), cudaMemcpyDeviceToDevice, ctx->stream));
    per_channel_unnorm_bf16_kernel<<<(n0_el + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->ws_vae_a.as_bf16(), ctx->vae_mean, ctx->vae_std, N0, 128, false);

    int t = T, h = H, w = W, c = ctx->vae_conv_in.c_out;
    ctx->ws_vae_b.alloc(static_cast<size_t>(t) * h * w * c * sizeof(bf16));
    cu_conv3d(ctx, ctx->vae_conv_in, ctx->ws_vae_a.as_bf16(), ctx->ws_vae_b.as_bf16(), t, h, w, true);

    for (const auto& st : ctx->vae_stages) {
        if (!st.is_up) {
            const int np = t * h * w;
            const size_t nel = static_cast<size_t>(np) * c;
            const size_t nel8 = nel >> 3;
            for (const auto& rb : st.res) {
                ctx->ws_vae_a.alloc(nel * sizeof(bf16));
                ctx->ws_vae_c.alloc(nel * sizeof(bf16));
                pixel_norm_silu_vec8_bf16_kernel<<<np, 256, 0, ctx->stream>>>(ctx->ws_vae_b.as_bf16(), ctx->ws_vae_a.as_bf16(), np, c, 1e-8f);
                cu_conv3d(ctx, rb.c1, ctx->ws_vae_a.as_bf16(), ctx->ws_vae_c.as_bf16(), t, h, w, true);
                pixel_norm_silu_vec8_bf16_kernel<<<np, 256, 0, ctx->stream>>>(ctx->ws_vae_c.as_bf16(), ctx->ws_vae_a.as_bf16(), np, c, 1e-8f);
                cu_conv3d(ctx, rb.c2, ctx->ws_vae_a.as_bf16(), ctx->ws_vae_c.as_bf16(), t, h, w, true);
                add_inplace_vec8_bf16_kernel<<<(nel8 + 255) / 256, 256, 0, ctx->stream>>>(ctx->ws_vae_b.as_bf16(), ctx->ws_vae_c.as_bf16(), nel8);
            }
        } else {
            const int c_mid = st.up_conv.c_out;
            ctx->ws_vae_a.alloc(static_cast<size_t>(t) * h * w * c_mid * sizeof(bf16));
            cu_conv3d(ctx, st.up_conv, ctx->ws_vae_b.as_bf16(), ctx->ws_vae_a.as_bf16(), t, h, w, true);
            const int t_next = (st.pt == 2) ? (2 * t - 1) : (t * st.pt);
            const int h_next = h * st.ph;
            const int w_next = w * st.pw;
            const int c_next = c_mid / (st.pt * st.ph * st.pw);
            ctx->ws_vae_b.alloc(static_cast<size_t>(t_next) * h_next * w_next * c_next * sizeof(bf16));
            size_t tot = static_cast<size_t>(t_next) * h_next * w_next * c_next;
            depth_to_space_3d_bf16_kernel<<<(tot + 255) / 256, 256, 0, ctx->stream>>>(
                ctx->ws_vae_a.as_bf16(), ctx->ws_vae_b.as_bf16(), t, h, w, c_next, st.pt, st.ph, st.pw);
            t = t_next; h = h_next; w = w_next; c = c_next;
        }
    }

    const int np = t * h * w;
    ctx->ws_vae_a.alloc(static_cast<size_t>(np) * c * sizeof(bf16));
    pixel_norm_silu_vec8_bf16_kernel<<<np, 256, 0, ctx->stream>>>(ctx->ws_vae_b.as_bf16(), ctx->ws_vae_a.as_bf16(), np, c, 1e-8f);
    ctx->ws_vae_c.alloc(static_cast<size_t>(np) * 48 * sizeof(bf16));
    cu_conv3d(ctx, ctx->vae_conv_out, ctx->ws_vae_a.as_bf16(), ctx->ws_vae_c.as_bf16(), t, h, w, true);

    const size_t rgb_elems = static_cast<size_t>(t) * (h * 4) * (w * 4) * 3;
    ctx->ws_vae_rgb.alloc(rgb_elems * sizeof(float));
    unpatchify4_to_rgb_f32_kernel<<<(rgb_elems + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->ws_vae_c.as_bf16(), ctx->ws_vae_rgb.as_f32(), t, h, w);
}

int32_t cu_decode_video_vae(llmoo_ltx25_ctx_t ctx,
                            const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                            float* out_rgb_fhwc, char* err_buf, size_t err_cap) {
    try {
        const size_t lat_el = static_cast<size_t>(T) * H * W * 128;
        ctx->ws_tmp_f32.alloc(lat_el * sizeof(float));
        ctx->ws_vae_full.alloc(lat_el * sizeof(bf16));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_tmp_f32.ptr, in_ncthw, lat_el * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
        ncthw_f32_to_thwc_bf16_kernel<<<(lat_el + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_tmp_f32.as_f32(), ctx->ws_vae_full.as_bf16(), 128, T, H, W);

        const int out_F = 8 * (T - 1) + 1;
        const int out_H = H * 32;
        const int out_W = W * 32;
        const size_t frame_elems = static_cast<size_t>(out_H) * out_W * 3;
        const size_t full_rgb_elems = static_cast<size_t>(out_F) * frame_elems;

        // Exact LTX-2.5 TileSizeConfig.default() temporal tiling (tile_T=10, overlap=3)
        // Exact map_temporal_slice: tile [t0, t1) -> pixel frames [t0*8, 1 + (t1-1)*8)
        if (T <= 10) {
            decode_vae_chunk_gpu(ctx, ctx->ws_vae_full.as_bf16(), T, H, W);
            LTX_CUDA_CHECK(cudaMemcpyAsync(out_rgb_fhwc, ctx->ws_vae_rgb.ptr, full_rgb_elems * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
            LTX_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
            return 0;
        }

        ctx->ws_vae_accum.alloc(full_rgb_elems * sizeof(float));
        LTX_CUDA_CHECK(cudaMemsetAsync(ctx->ws_vae_accum.ptr, 0, full_rgb_elems * sizeof(float), ctx->stream));
        std::vector<float> h_wsum(static_cast<size_t>(out_F), 0.0f);

        const int tile_t = 10, ov_t = 3, step_t = tile_t - ov_t; // 7
        for (int t0 = 0; t0 < T; t0 += step_t) {
            int t1 = std::min(T, t0 + tile_t);
            if (t1 == T && t1 - t0 < 4 && t0 > 0) t0 = std::max(0, T - tile_t);
            const int sub_T = t1 - t0;
            const int sub_F = 8 * (sub_T - 1) + 1;
            const bf16* sub_ptr = ctx->ws_vae_full.as_bf16() + static_cast<size_t>(t0) * H * W * 128;
            decode_vae_chunk_gpu(ctx, sub_ptr, sub_T, H, W);

            const int dst_f0 = t0 * 8;
            const int fade_l = (t0 > 0) ? (1 + (ov_t - 1) * 8) : 0;
            const int fade_r = (t1 < T) ? (ov_t * 8) : 0;

            size_t sub_el = static_cast<size_t>(sub_F) * frame_elems;
            vae_tile_accum_f32_kernel<<<(sub_el + 255) / 256, 256, 0, ctx->stream>>>(
                ctx->ws_vae_rgb.as_f32(), ctx->ws_vae_accum.as_f32(),
                sub_F, dst_f0, out_F, frame_elems, fade_l, fade_r);

            for (int fi = 0; fi < sub_F; ++fi) {
                int gf = dst_f0 + fi;
                if (gf < 0 || gf >= out_F) continue;
                float wt = 1.0f;
                if (fade_l > 0 && fi < fade_l) wt = std::min(wt, static_cast<float>(fi + 1) / static_cast<float>(fade_l + 1));
                if (fade_r > 0 && fi >= sub_F - fade_r) wt = std::min(wt, static_cast<float>(sub_F - fi) / static_cast<float>(fade_r + 1));
                h_wsum[static_cast<size_t>(gf)] += wt;
            }
            if (t1 >= T) break;
        }

        for (float& w : h_wsum) w = (w > 0.0f) ? (1.0f / w) : 1.0f;
        ctx->ws_vae_wsum.alloc(h_wsum.size() * sizeof(float));
        LTX_CUDA_CHECK(cudaMemcpyAsync(ctx->ws_vae_wsum.ptr, h_wsum.data(), h_wsum.size() * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
        vae_tile_norm_f32_kernel<<<(full_rgb_elems + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->ws_vae_accum.as_f32(), ctx->ws_vae_wsum.as_f32(), out_F, frame_elems);

        // ONE single final D2H copy!
        LTX_CUDA_CHECK(cudaMemcpyAsync(out_rgb_fhwc, ctx->ws_vae_accum.ptr, full_rgb_elems * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
        LTX_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

void cu_memory_stats(llmoo_ltx25_ctx_t, double* out_alloc_gb, double* out_free_gb) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
        if (out_alloc_gb) *out_alloc_gb = static_cast<double>(tot_b - free_b) / 1e9;
        if (out_free_gb)  *out_free_gb  = static_cast<double>(free_b) / 1e9;
    }
}

const llmoo_ltx25_ops_v1 kCudaLtx25Ops = {
    LLMOO_LTX25_OPS_ABI_VERSION,
    "CUDA SM_80 (FlashAttn2-PTX-MMA + FusedQKV + cuBLASLt)",
    cu_create,
    cu_destroy,
    cu_load_dit,
    cu_load_video_vae,
    cu_load_upsampler,
    cu_load_audio_vae,
    cu_load_text_encoder,
    cu_dit_step,
    cu_dit_euler_loop,
    cu_upsample_video_latent,
    cu_decode_video_vae,
    nullptr,
    cu_memory_stats,
};

} // namespace

extern "C" __attribute__((visibility("default"))) const llmoo_ltx25_ops_v1* llmoo_ltx25_ops_entry(void) {
    return &kCudaLtx25Ops;
}
