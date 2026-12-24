#pragma once

// ============================================================================
// Shared WGSL 1.0 Compute Shaders for llmoo WebGPU Backend
// 100% identical across Native (wgpu-native Metal/Vulkan/DX12) & Browser WASM!
// Rules enforced:
// - Pure core WGSL 1.0 (zero required extensions; FP16 via unpack2x16float)
// - Every @group(0) @binding(k) statically referenced in entry point
// - Every workgroupBarrier() strictly in uniform control flow
// - Every uniform struct padded to a multiple of 16 bytes
// - Every 1D/2D dispatch safe under maxComputeWorkgroupsPerDimension (65535)
// ============================================================================

namespace llmoo::wgpu_shaders {

// ----------------------------------------------------------------------------
// 1. EMBEDDING (F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K)
// ----------------------------------------------------------------------------

inline constexpr const char* kEmbeddingF32 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    out_buf[t * params.D + c] = w[tok * params.D + c];
}
)wgsl";

inline constexpr const char* kEmbeddingF16 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_u32: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    let elem = tok * params.D + c;
    let pair = unpack2x16float(w_u32[elem >> 1u]);
    out_buf[t * params.D + c] = select(pair.x, pair.y, (elem & 1u) != 0u);
}
)wgsl";

inline constexpr const char* kEmbeddingBF16 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_u32: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    let elem = tok * params.D + c;
    let word = w_u32[elem >> 1u];
    let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, (elem & 1u) != 0u);
    out_buf[t * params.D + c] = bitcast<f32>(bits);
}
)wgsl";

inline constexpr const char* kEmbeddingQ8_0 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}
fn u8_i32(b: u32) -> i32 {
    return select(i32(b), i32(b) - 256, b >= 128u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    let n_blk = params.D >> 5u;
    let b = c >> 5u;
    let l = c & 31u;
    let bp = (tok * n_blk + b) * 34u;
    let d = rd_f16(bp);
    let q = u8_i32(rd_u8(bp + 2u + l));
    out_buf[t * params.D + c] = d * f32(q);
}
)wgsl";

inline constexpr const char* kEmbeddingQ4_0 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    let n_blk = params.D >> 5u;
    let b = c >> 5u;
    let l = c & 31u;
    let bp = (tok * n_blk + b) * 18u;
    let d = rd_f16(bp);
    let byte_v = rd_u8(bp + 2u + (l & 15u));
    let q = select(byte_v >> 4u, byte_v & 0xFu, l < 16u);
    out_buf[t * params.D + c] = d * (f32(q) - 8.0);
}
)wgsl";

inline constexpr const char* kEmbeddingQ4_K = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}
fn get_scale_min_k4(j: u32, sc_off: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(rd_u8(sc_off + j) & 63u, rd_u8(sc_off + j + 4u) & 63u);
    }
    let a = rd_u8(sc_off + j + 4u);
    let b = rd_u8(sc_off + j - 4u);
    let c = rd_u8(sc_off + j);
    return vec2<u32>((a & 0xFu) | ((b >> 6u) << 4u), (a >> 4u) | ((c >> 6u) << 4u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    let n_sb = params.D >> 8u;
    let sb = c >> 8u;
    let rem = c & 255u;
    let g = rem >> 6u;
    let sub = (rem >> 5u) & 1u;
    let l = rem & 31u;
    let bp = (tok * n_sb + sb) * 144u;
    let d = rd_f16(bp);
    let dmin = rd_f16(bp + 2u);
    let sm = get_scale_min_k4(2u * g + sub, bp + 4u);
    let byte_v = rd_u8(bp + 16u + g * 32u + l);
    let q = select(byte_v >> 4u, byte_v & 0xFu, sub == 0u);
    out_buf[t * params.D + c] = d * f32(sm.x) * f32(q) - dmin * f32(sm.y);
}
)wgsl";

inline constexpr const char* kEmbeddingQ6_K = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}
fn u8_i32(b: u32) -> i32 {
    return select(i32(b), i32(b) - 256, b >= 128u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let tok = u32(clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1)));
    let n_sb = params.D >> 8u;
    let sb = c >> 8u;
    let rem = c & 255u;
    let n = rem >> 7u;
    let r128 = rem & 127u;
    let qgrp = r128 >> 5u;
    let l = r128 & 31u;
    let bp = (tok * n_sb + sb) * 210u;
    let ql_off = bp + n * 64u;
    let qh_off = bp + 128u + n * 32u;
    let sc_off = bp + 192u + n * 8u;
    let d = rd_f16(bp + 208u);
    let is_idx = l >> 4u;
    let qh = rd_u8(qh_off + l);
    var q: i32 = 0;
    if (qgrp == 0u) {
        q = i32((rd_u8(ql_off + l) & 0xFu) | (((qh >> 0u) & 3u) << 4u)) - 32;
    } else if (qgrp == 1u) {
        q = i32((rd_u8(ql_off + l + 32u) & 0xFu) | (((qh >> 2u) & 3u) << 4u)) - 32;
    } else if (qgrp == 2u) {
        q = i32((rd_u8(ql_off + l) >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
    } else {
        q = i32((rd_u8(ql_off + l + 32u) >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
    }
    let sc = u8_i32(rd_u8(sc_off + is_idx + qgrp * 2u));
    out_buf[t * params.D + c] = d * f32(sc) * f32(q);
}
)wgsl";

// ----------------------------------------------------------------------------
// 2. LINEAR / MATMUL (F32 Tiled 16x16, F32 GEMV, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K)
// ----------------------------------------------------------------------------

// 16x16 tiled shared-memory GEMM:
//   transpose_b == 1: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
//   transpose_b == 0: Y[M, N] = X[M, K] @ W[K, N]   + bias[N]
inline constexpr const char* kMatmulF32Tiled = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * 16u + lid.y;
    let col = wg.x * 16u + lid.x;
    var acc: f32 = 0.0;

    let n_tiles = (params.K + 15u) >> 4u;
    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        var a_val: f32 = 0.0;
        if (row < params.M && a_col < params.K) {
            a_val = x[row * params.K + a_col];
        }
        tileA[lid.y * 16u + lid.x] = a_val;

        let b_k = t * 16u + lid.y;
        var b_val: f32 = 0.0;
        if (col < params.N && b_k < params.K) {
            if (params.transpose_b != 0u) {
                b_val = w[col * params.K + b_k];
            } else {
                b_val = w[b_k * params.N + col];
            }
        }
        tileB[lid.y * 16u + lid.x] = b_val;

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = fma(tileA[lid.y * 16u + k], tileB[k * 16u + lid.x], acc);
        }

        workgroupBarrier();
    }

    if (row < params.M && col < params.N) {
        if (params.has_bias != 0u) {
            acc = acc + bias[col];
        }
        y[row * params.N + col] = acc;
    }
}
)wgsl";

// Fast F32 GEMV for M == 1 (or small M via wg.z): 1 workgroup of 64 threads per output (m, n)
inline constexpr const char* kGemvF32 = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let x_off = m * params.K;
        let w_off = n * params.K;
        var k = lid.x;
        if (params.transpose_b != 0u) {
            while (k < params.K) {
                acc = fma(x[x_off + k], w[w_off + k], acc);
                k = k + 64u;
            }
        } else {
            while (k < params.K) {
                acc = fma(x[x_off + k], w[k * params.N + n], acc);
                k = k + 64u;
            }
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            smem[lid.x] = smem[lid.x] + smem[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) {
            res = res + bias[n];
        }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// F16 Linear: W[N, K] stored as packed f16 pairs in u32
inline constexpr const char* kLinearF16 = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let x_off = m * params.K;
        let w_elem_base = n * params.K;
        var k = lid.x;
        while (k < params.K) {
            let e = w_elem_base + k;
            let p = unpack2x16float(w_u32[e >> 1u]);
            let wv = select(p.x, p.y, (e & 1u) != 0u);
            acc = fma(x[x_off + k], wv, acc);
            k = k + 64u;
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) { res = res + bias[n]; }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// BF16 Linear: W[N, K] stored as packed bf16 pairs in u32
inline constexpr const char* kLinearBF16 = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let x_off = m * params.K;
        let w_elem_base = n * params.K;
        var k = lid.x;
        while (k < params.K) {
            let e = w_elem_base + k;
            let word = w_u32[e >> 1u];
            let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, (e & 1u) != 0u);
            acc = fma(x[x_off + k], bitcast<f32>(bits), acc);
            k = k + 64u;
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) { res = res + bias[n]; }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// Q8_0 Linear (34 bytes / 32 weights, raw GGUF layout in array<u32>)
inline constexpr const char* kLinearQ8_0 = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_raw: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}
fn u8_i32(b: u32) -> i32 {
    return select(i32(b), i32(b) - 256, b >= 128u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let n_blk = params.K >> 5u;
        let row_byte = n * n_blk * 34u;
        let x_off = m * params.K;
        var b = lid.x;
        while (b < n_blk) {
            let bp = row_byte + b * 34u;
            let d = rd_f16(bp);
            let x_base = x_off + (b << 5u);
            var bsum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                bsum = fma(f32(u8_i32(rd_u8(bp + 2u + i))), x[x_base + i], bsum);
            }
            acc = fma(d, bsum, acc);
            b = b + 64u;
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) { res = res + bias[n]; }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// Q4_0 Linear (18 bytes / 32 weights, raw GGUF layout)
inline constexpr const char* kLinearQ4_0 = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_raw: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let n_blk = params.K >> 5u;
        let row_byte = n * n_blk * 18u;
        let x_off = m * params.K;
        var b = lid.x;
        while (b < n_blk) {
            let bp = row_byte + b * 18u;
            let d = rd_f16(bp);
            let x_base = x_off + (b << 5u);
            var bsum: f32 = 0.0;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let q = rd_u8(bp + 2u + j);
                let q0 = f32(q & 0xFu) - 8.0;
                let q1 = f32(q >> 4u) - 8.0;
                bsum = fma(q0, x[x_base + j], bsum);
                bsum = fma(q1, x[x_base + j + 16u], bsum);
            }
            acc = fma(d, bsum, acc);
            b = b + 64u;
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) { res = res + bias[n]; }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// Q4_K Linear (144 bytes / 256 weights, raw GGUF layout)
inline constexpr const char* kLinearQ4_K = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_raw: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}
fn get_scale_min_k4(j: u32, sc_off: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(rd_u8(sc_off + j) & 63u, rd_u8(sc_off + j + 4u) & 63u);
    }
    let a = rd_u8(sc_off + j + 4u);
    let b = rd_u8(sc_off + j - 4u);
    let c = rd_u8(sc_off + j);
    return vec2<u32>((a & 0xFu) | ((b >> 6u) << 4u), (a >> 4u) | ((c >> 6u) << 4u));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let n_sb = params.K >> 8u;
        let row_byte = n * n_sb * 144u;
        let x_off = m * params.K;
        // 4 sub-groups per super-block: 64 threads cover 16 super-blocks in parallel (4 threads/sb)
        let g = lid.x & 3u;
        var sb = lid.x >> 2u;
        while (sb < n_sb) {
            let bp = row_byte + sb * 144u;
            let d = rd_f16(bp);
            let dmin = rd_f16(bp + 2u);
            let sm0 = get_scale_min_k4(2u * g, bp + 4u);
            let sm1 = get_scale_min_k4(2u * g + 1u, bp + 4u);
            let d0 = d * f32(sm0.x);
            let m0 = dmin * f32(sm0.y);
            let d1 = d * f32(sm1.x);
            let m1 = dmin * f32(sm1.y);
            let q_off = bp + 16u + g * 32u;
            let x_b0 = x_off + (sb << 8u) + (2u * g) * 32u;
            let x_b1 = x_b0 + 32u;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let q = rd_u8(q_off + l);
                acc = fma(d0 * f32(q & 0xFu) - m0, x[x_b0 + l], acc);
                acc = fma(d1 * f32(q >> 4u) - m1, x[x_b1 + l], acc);
            }
            sb = sb + 16u;
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) { res = res + bias[n]; }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// Q6_K Linear (210 bytes / 256 weights, raw GGUF layout)
inline constexpr const char* kLinearQ6_K = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    transpose_b: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_raw: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 64>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}
fn u8_i32(b: u32) -> i32 {
    return select(i32(b), i32(b) - 256, b >= 128u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y * params.grid_x + wg.x;
    let m = wg.z;
    let in_bounds = (n < params.N) && (m < params.M);
    var acc: f32 = 0.0;
    if (in_bounds) {
        let n_sb = params.K >> 8u;
        let row_byte = n * n_sb * 210u;
        let x_off = m * params.K;
        let half_idx = lid.x & 1u;
        var sb = lid.x >> 1u;
        while (sb < n_sb) {
            let bp = row_byte + sb * 210u;
            let ql_off = bp + half_idx * 64u;
            let qh_off = bp + 128u + half_idx * 32u;
            let sc_off = bp + 192u + half_idx * 8u;
            let d = rd_f16(bp + 208u);
            let x_base = x_off + (sb << 8u) + half_idx * 128u;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let is_idx = l >> 4u;
                let qlo0 = rd_u8(ql_off + l);
                let qlo1 = rd_u8(ql_off + l + 32u);
                let qhi  = rd_u8(qh_off + l);
                let q1 = f32(i32((qlo0 & 0xFu) | (((qhi >> 0u) & 3u) << 4u)) - 32);
                let q2 = f32(i32((qlo1 & 0xFu) | (((qhi >> 2u) & 3u) << 4u)) - 32);
                let q3 = f32(i32((qlo0 >> 4u)  | (((qhi >> 4u) & 3u) << 4u)) - 32);
                let q4 = f32(i32((qlo1 >> 4u)  | (((qhi >> 6u) & 3u) << 4u)) - 32);
                let s0 = f32(u8_i32(rd_u8(sc_off + is_idx + 0u)));
                let s2 = f32(u8_i32(rd_u8(sc_off + is_idx + 2u)));
                let s4 = f32(u8_i32(rd_u8(sc_off + is_idx + 4u)));
                let s6 = f32(u8_i32(rd_u8(sc_off + is_idx + 6u)));
                let sub_dot = s0 * q1 * x[x_base + l]
                            + s2 * q2 * x[x_base + l + 32u]
                            + s4 * q3 * x[x_base + l + 64u]
                            + s6 * q4 * x[x_base + l + 96u];
                acc = fma(d, sub_dot, acc);
            }
            sb = sb + 32u;
        }
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u && in_bounds) {
        var res = smem[0];
        if (params.has_bias != 0u) { res = res + bias[n]; }
        y[m * params.N + n] = res;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 3. NORMALIZATIONS (RMS_NORM, LAYER_NORM, GROUP_NORM, L2_NORM)
// ----------------------------------------------------------------------------

inline constexpr const char* kRmsNorm = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    group_dim: u32,
    has_weight: u32,
    add_one: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y;
    let grp = wg.x;
    let gdim = params.group_dim;
    let base = row * params.cols + grp * gdim;

    var ss: f32 = 0.0;
    var i = lid.x;
    while (i < gdim) {
        let v = x[base + i];
        ss = fma(v, v, ss);
        i = i + 256u;
    }
    smem[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(smem[0] / f32(gdim) + params.eps);

    i = lid.x;
    while (i < gdim) {
        var val = x[base + i] * inv_rms;
        if (params.has_weight != 0u) {
            let wk = w[i];
            val = val * select(wk, 1.0 + wk, params.add_one != 0u);
        }
        y[base + i] = val;
        i = i + 256u;
    }
}
)wgsl";

inline constexpr const char* kLayerNorm = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    has_weight: u32,
    has_bias: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let base = row * params.cols;

    var sum: f32 = 0.0;
    var i = lid.x;
    while (i < params.cols) {
        sum = sum + x[base + i];
        i = i + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let mean = smem[0] / f32(params.cols);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    i = lid.x;
    while (i < params.cols) {
        let d = x[base + i] - mean;
        vsum = fma(d, d, vsum);
        i = i + 256u;
    }
    smem[lid.x] = vsum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem[0] / f32(params.cols) + params.eps);

    i = lid.x;
    while (i < params.cols) {
        var v = (x[base + i] - mean) * inv_std;
        if (params.has_weight != 0u) { v = v * w[i]; }
        if (params.has_bias != 0u) { v = v + b[i]; }
        y[base + i] = v;
        i = i + 256u;
    }
}
)wgsl";

inline constexpr const char* kGroupNorm = R"wgsl(
struct Params {
    N: u32,
    C: u32,
    spatial: u32,
    num_groups: u32,
    has_weight: u32,
    has_bias: u32,
    eps: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y;
    let g = wg.x;
    let cpg = params.C / params.num_groups;
    let g_elems = cpg * params.spatial;
    let c_start = g * cpg;
    let base = (n * params.C + c_start) * params.spatial;

    var sum: f32 = 0.0;
    var i = lid.x;
    while (i < g_elems) {
        sum = sum + x[base + i];
        i = i + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let mean = smem[0] / f32(g_elems);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    i = lid.x;
    while (i < g_elems) {
        let d = x[base + i] - mean;
        vsum = fma(d, d, vsum);
        i = i + 256u;
    }
    smem[lid.x] = vsum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem[0] / f32(g_elems) + params.eps);

    i = lid.x;
    while (i < g_elems) {
        let c = c_start + (i / params.spatial);
        var v = (x[base + i] - mean) * inv_std;
        if (params.has_weight != 0u) { v = v * w[c]; }
        if (params.has_bias != 0u) { v = v + b[c]; }
        y[base + i] = v;
        i = i + 256u;
    }
}
)wgsl";

inline constexpr const char* kL2Norm = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * params.cols;
    var ss: f32 = 0.0;
    var i = lid.x;
    while (i < params.cols) {
        let v = x[base + i];
        ss = fma(v, v, ss);
        i = i + 256u;
    }
    smem[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(smem[0] + params.eps);
    i = lid.x;
    while (i < params.cols) {
        y[base + i] = x[base + i] * inv;
        i = i + 256u;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 4. ROPE (Split-Half interleaved=0 AND Karpathy/Llama interleaved=1, Fwd & Inv)
// ----------------------------------------------------------------------------

inline constexpr const char* kRope = R"wgsl(
struct Params {
    L: u32,
    n_head: u32,
    head_dim: u32,
    rope_dim: u32,
    n_past: u32,
    interleaved: u32,
    has_freqs: u32,
    freqs_len: u32,
    freq_base: f32,
    freq_scale: f32,
    inverse: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let half_hd = params.head_dim >> 1u;
    let half_rope = params.rope_dim >> 1u;
    let total = params.L * params.n_head * half_hd;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let i = idx % half_hd;
        let tmp = idx / half_hd;
        let h = tmp % params.n_head;
        let t = tmp / params.n_head;
        let row_base = (t * params.n_head + h) * params.head_dim;

        if (i < half_rope) {
            let pos = f32(params.n_past + t) * params.freq_scale;
            var freq = pow(params.freq_base, -2.0 * f32(i) / f32(params.rope_dim));
            if (params.has_freqs != 0u && i < params.freqs_len) {
                let fv = freqs[i];
                if (fv != 0.0) { freq = freq / fv; }
            }
            let ang = pos * freq;
            let cs = cos(ang);
            var sn = sin(ang);
            if (params.inverse != 0u) { sn = -sn; }

            if (params.interleaved != 0u) {
                let x0 = x[row_base + 2u * i];
                let x1 = x[row_base + 2u * i + 1u];
                y[row_base + 2u * i]      = x0 * cs - x1 * sn;
                y[row_base + 2u * i + 1u] = x0 * sn + x1 * cs;
            } else {
                let x0 = x[row_base + i];
                let x1 = x[row_base + i + half_rope];
                y[row_base + i]             = x0 * cs - x1 * sn;
                y[row_base + i + half_rope] = x0 * sn + x1 * cs;
            }
        } else {
            // Passthrough non-rotary dimensions (partial rotary factor < 1.0)
            let d0 = params.rope_dim + (i - half_rope) * 2u;
            y[row_base + d0]      = x[row_base + d0];
            y[row_base + d0 + 1u] = x[row_base + d0 + 1u];
        }
        idx = idx + stride;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 5. CACHE WRITE & ONLINE FLASH GQA / BIDIR / CROSS ATTENTION
// ----------------------------------------------------------------------------

inline constexpr const char* kCacheWrite = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    n_past: u32,
    cache_len: u32,
    mode: u32,     // 0=Append, 1=Ring, 2=Set
    ring_len: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> cache_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.L * params.D;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let t = idx / params.D;
        let d = idx - t * params.D;
        if (params.mode == 0u) {
            let pos = params.n_past + t;
            if (pos < params.cache_len) {
                cache_buf[pos * params.D + d] = src[idx];
            }
        } else if (params.mode == 1u) {
            let rlen = max(1u, select(params.cache_len, params.ring_len, params.ring_len > 0u));
            let pos = (params.n_past + t) % rlen;
            cache_buf[pos * params.D + d] = src[idx];
        } else {
            if (t < params.cache_len) {
                cache_buf[t * params.D + d] = src[idx];
            }
        }
        idx = idx + stride;
    }
}
)wgsl";

// Online streaming-softmax Attention supporting:
//   attn_mode == 0: Causal GQA / MQA (with sliding window ring_len > 0)
//   attn_mode == 1: Bidirectional Attention
//   attn_mode == 2: Cross-Attention (Q[Lq] x K[Lk], V[Lk])
// Supports arbitrary context lengths and head_dim up to 1024!
inline constexpr const char* kAttention = R"wgsl(
struct Params {
    Lq: u32,
    Lk: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_past: u32,
    ring_len: u32,
    attn_mode: u32,
    scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> smem_dot: array<f32, 64>;
var<workgroup> smem_ctrl: array<f32, 4>; // [0]=alpha, [1]=p, [2]=l_new, [3]=m_new

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    let hd = params.head_dim;
    let q_cols = params.n_head * hd;
    let kv_cols = params.n_head_kv * hd;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let kvh = h / grp;
    let q_base = t * q_cols + h * hd;

    var k_start: u32 = 0u;
    var k_end: u32 = params.Lk;
    if (params.attn_mode == 0u) {
        let q_pos = params.n_past + t;
        k_end = min(params.Lk, q_pos + 1u);
        if (params.ring_len > 0u && k_end > params.ring_len) {
            k_start = k_end - params.ring_len;
        }
    }

    var acc: array<f32, 16>;
    for (var r: u32 = 0u; r < 16u; r = r + 1u) { acc[r] = 0.0; }

    var m_cur: f32 = -1.0e30;
    var l_cur: f32 = 0.0;

    for (var j: u32 = k_start; j < k_end; j = j + 1u) {
        let safe_ring = max(1u, params.ring_len);
        let slot_j = select(j, j % safe_ring, params.attn_mode == 0u && params.ring_len > 0u);
        let k_base = slot_j * kv_cols + kvh * hd;

        var partial: f32 = 0.0;
        var d = lid.x;
        while (d < hd) {
            partial = fma(q[q_base + d], k[k_base + d], partial);
            d = d + 64u;
        }
        smem_dot[lid.x] = partial;
        workgroupBarrier();
        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (lid.x < s) { smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + s]; }
            workgroupBarrier();
        }
        if (lid.x == 0u) {
            var score = smem_dot[0] * params.scale;
            if (params.softcap > 0.0) {
                score = params.softcap * tanh(score / params.softcap);
            }
            let m_new = max(m_cur, score);
            let alpha = select(exp(m_cur - m_new), 0.0, l_cur == 0.0);
            let p = exp(score - m_new);
            let l_new = l_cur * alpha + p;
            smem_ctrl[0] = alpha;
            smem_ctrl[1] = p;
            smem_ctrl[2] = l_new;
            smem_ctrl[3] = m_new;
            m_cur = m_new;
            l_cur = l_new;
        }
        workgroupBarrier();

        let alpha = smem_ctrl[0];
        let p = smem_ctrl[1];
        let v_base = slot_j * kv_cols + kvh * hd;
        for (var r: u32 = 0u; r < 16u; r = r + 1u) {
            let dim = lid.x + r * 64u;
            if (dim < hd) {
                acc[r] = fma(p, v[v_base + dim], acc[r] * alpha);
            }
        }
        workgroupBarrier();
    }

    let inv_l = select(0.0, 1.0 / max(smem_ctrl[2], 1.0e-30), k_end > k_start && smem_ctrl[2] > 0.0);
    let out_base = t * q_cols + h * hd;
    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
        let dim = lid.x + r * 64u;
        if (dim < hd) {
            out_buf[out_base + dim] = acc[r] * inv_l;
        }
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 6. UNARY / ACTIVATIONS / BINARY / SOFTMAX / SHAPE / CONV / ARGMAX
// ----------------------------------------------------------------------------

// op_code:
//   0=RELU, 1=GELU, 2=SILU, 3=SIGMOID, 4=TANH, 5=EXP, 6=SQRT, 7=RSQRT,
//   8=NEG, 9=COS, 10=SIN, 11=SCALE, 12=LOGIT_SOFTCAP, 13=COPY,
//   14=LOG, 15=SQR, 16=ABS, 17=CLAMP, 18=SOFTPLUS, 19=ADD_SCALAR
inline constexpr const char* kUnary = R"wgsl(
struct Params {
    n: u32,
    op_code: u32,
    use_w_scalar: u32,
    pad0: u32,
    alpha: f32,
    beta: f32,
    pad2: u32,
    pad3: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_scalar: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    let sc = select(params.alpha, w_scalar[0], params.use_w_scalar != 0u);
    var i = gid.x;
    while (i < params.n) {
        let v = x[i];
        var r: f32 = v;
        switch (params.op_code) {
            case 0u: { r = max(v, 0.0); }
            case 1u: {
                let c = 0.7978845608 * (v + 0.044715 * v * v * v);
                r = 0.5 * v * (1.0 + tanh(clamp(c, -15.0, 15.0)));
            }
            case 2u: { r = v / (1.0 + exp(-clamp(v, -80.0, 80.0))); }
            case 3u: { r = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0))); }
            case 4u: { r = tanh(clamp(v, -15.0, 15.0)); }
            case 5u: { r = exp(v); }
            case 6u: { r = sqrt(max(v, 0.0)); }
            case 7u: { r = inverseSqrt(max(v, 1.0e-20)); }
            case 8u: { r = -v; }
            case 9u: { r = cos(v); }
            case 10u: { r = sin(v); }
            case 11u: { r = v * sc; }
            case 12u: {
                let cap = select(30.0, sc, sc > 0.0);
                r = cap * tanh(clamp(v / cap, -15.0, 15.0));
            }
            case 14u: { r = log(max(v, 1.0e-20)); }
            case 15u: { r = v * v; }
            case 16u: { r = abs(v); }
            case 17u: { r = clamp(v, params.alpha, params.beta); }
            case 18u: { r = select(log(1.0 + exp(min(v, 20.0))), v, v > 20.0); }
            case 19u: { r = v + params.alpha; }
            default: { r = v; }
        }
        y[i] = r;
        i = i + stride;
    }
}
)wgsl";

// General 2D-broadcast binary kernel supporting full [out_rows, out_cols] broadcasting on both A and B.
// op_code: 0=ADD, 1=SUB, 2=MUL, 3=DIV, 4=SWIGLU(silu(a)*b), 5=GEGLU(gelu(a)*b), 6=MAX, 7=MIN
inline constexpr const char* kBinary = R"wgsl(
struct Params {
    out_rows: u32,
    out_cols: u32,
    a_rows: u32,
    a_cols: u32,
    b_rows: u32,
    b_cols: u32,
    op_code: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.out_rows * params.out_cols;
    let oc = max(1u, params.out_cols);
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let row = i / oc;
        let col = i - row * oc;
        let ar = select(row, 0u, params.a_rows == 1u);
        let ac = select(col, 0u, params.a_cols == 1u);
        let br = select(row, 0u, params.b_rows == 1u);
        let bc = select(col, 0u, params.b_cols == 1u);
        let av = a[ar * params.a_cols + ac];
        let bv = b[br * params.b_cols + bc];
        var r: f32 = 0.0;
        switch (params.op_code) {
            case 0u: { r = av + bv; }
            case 1u: { r = av - bv; }
            case 2u: { r = av * bv; }
            case 3u: { r = av / bv; }
            case 4u: {
                let s = av / (1.0 + exp(-clamp(av, -80.0, 80.0)));
                r = s * bv;
            }
            case 5u: {
                let c = 0.7978845608 * (av + 0.044715 * av * av * av);
                let g = 0.5 * av * (1.0 + tanh(clamp(c, -15.0, 15.0)));
                r = g * bv;
            }
            case 6u: { r = max(av, bv); }
            case 7u: { r = min(av, bv); }
            default: { r = av + bv; }
        }
        y[i] = r;
        i = i + stride;
    }
}
)wgsl";

// 2D Spatial RoPE (y-axis on first half of rotary dims, x-axis on second half)
inline constexpr const char* kRope2D = R"wgsl(
struct Params {
    L: u32,
    n_head: u32,
    head_dim: u32,
    rope_dim: u32,
    H: u32,
    W: u32,
    interleaved: u32,
    has_freqs: u32,
    freqs_len: u32,
    freq_base: f32,
    inverse: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let half_hd = params.head_dim >> 1u;
    let quarter = params.rope_dim >> 2u;
    let axis_dims = quarter * 2u;
    let hw = max(1u, params.H * params.W);
    let safe_w = max(1u, params.W);
    let total = params.L * params.n_head * half_hd;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let i = idx % half_hd;
        let tmp = idx / half_hd;
        let h = tmp % params.n_head;
        let t = tmp / params.n_head;
        let row_base = (t * params.n_head + h) * params.head_dim;
        let pos_f = t % hw;
        let py = f32(pos_f / safe_w);
        let px = f32(pos_f % safe_w);

        if (i < axis_dims) {
            let is_x = i >= quarter;
            let j = select(i, i - quarter, is_x);
            let coord = select(py, px, is_x);
            var freq = pow(params.freq_base, -2.0 * f32(j) / f32(max(1u, axis_dims)));
            if (params.has_freqs != 0u && j < params.freqs_len) {
                let fv = freqs[j];
                if (fv != 0.0) { freq = freq / fv; }
            }
            let ang = coord * freq;
            let cs = cos(ang);
            var sn = sin(ang);
            if (params.inverse != 0u) { sn = -sn; }

            let base_off = select(0u, axis_dims, is_x);
            if (params.interleaved != 0u) {
                let a = row_base + base_off + 2u * j;
                let b = a + 1u;
                let x0 = x[a];
                let x1 = x[b];
                y[a] = x0 * cs - x1 * sn;
                y[b] = x0 * sn + x1 * cs;
            } else {
                let a = row_base + base_off + j;
                let b = a + quarter;
                let x0 = x[a];
                let x1 = x[b];
                y[a] = x0 * cs - x1 * sn;
                y[b] = x0 * sn + x1 * cs;
            }
        } else {
            let d0 = axis_dims * 2u + (i - axis_dims) * 2u;
            y[row_base + d0]      = x[row_base + d0];
            y[row_base + d0 + 1u] = x[row_base + d0 + 1u];
        }
        idx = idx + stride;
    }
}
)wgsl";

// Reduction over last axis (axis_mode=0 -> [rows,1]) or row axis (axis_mode=1 -> [1,cols])
// op_code: 0=MEAN, 1=SUM, 2=MAX
inline constexpr const char* kReduce = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    op_code: u32,
    axis_mode: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let out_i = wg.x;
    let red_len = select(params.cols, params.rows, params.axis_mode != 0u);
    var acc: f32 = select(0.0, -1.0e38, params.op_code == 2u);
    var k = lid.x;
    while (k < red_len) {
        let idx = select(out_i * params.cols + k, k * params.cols + out_i, params.axis_mode != 0u);
        let v = x[idx];
        if (params.op_code == 2u) {
            acc = max(acc, v);
        } else {
            acc = acc + v;
        }
        k = k + 256u;
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            if (params.op_code == 2u) {
                smem[lid.x] = max(smem[lid.x], smem[lid.x + s]);
            } else {
                smem[lid.x] = smem[lid.x] + smem[lid.x + s];
            }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        var res = smem[0];
        if (params.op_code == 0u && red_len > 0u) {
            res = res / f32(red_len);
        }
        y[out_i] = res;
    }
}
)wgsl";

// Softmax along axis 0 / -2 (column-wise)
inline constexpr const char* kSoftmaxAxis0 = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let col = wg.x;
    var mx: f32 = -1.0e30;
    var r = lid.x;
    while (r < params.rows) {
        mx = max(mx, x[r * params.cols + col]);
        r = r + 256u;
    }
    smem[lid.x] = mx;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = max(smem[lid.x], smem[lid.x + s]); }
        workgroupBarrier();
    }
    let col_max = smem[0];
    workgroupBarrier();

    var sum: f32 = 0.0;
    r = lid.x;
    while (r < params.rows) {
        sum = sum + exp(x[r * params.cols + col] - col_max);
        r = r + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(smem[0], 1.0e-30);
    r = lid.x;
    while (r < params.rows) {
        y[r * params.cols + col] = exp(x[r * params.cols + col] - col_max) * inv_sum;
        r = r + 256u;
    }
}
)wgsl";

// Ternary broadcast select: y = (cond > 0) ? t_val : f_val
inline constexpr const char* kWhere = R"wgsl(
struct Params {
    out_rows: u32,
    out_cols: u32,
    c_rows: u32,
    c_cols: u32,
    t_rows: u32,
    t_cols: u32,
    f_rows: u32,
    f_cols: u32,
    has_t: u32,
    has_f: u32,
    scalar: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cond: array<f32>;
@group(0) @binding(2) var<storage, read> t_buf: array<f32>;
@group(0) @binding(3) var<storage, read> f_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.out_rows * params.out_cols;
    let oc = max(1u, params.out_cols);
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let row = i / oc;
        let col = i - row * oc;
        let cr = select(row, 0u, params.c_rows == 1u);
        let cc = select(col, 0u, params.c_cols == 1u);
        let tr = select(row, 0u, params.t_rows == 1u);
        let tc = select(col, 0u, params.t_cols == 1u);
        let fr = select(row, 0u, params.f_rows == 1u);
        let fc = select(col, 0u, params.f_cols == 1u);
        let cv = cond[cr * params.c_cols + cc];
        let tv_raw = t_buf[select(0u, tr * params.t_cols + tc, params.has_t != 0u)];
        let fv_raw = f_buf[select(0u, fr * params.f_cols + fc, params.has_f != 0u)];
        let tv = select(params.scalar, tv_raw, params.has_t != 0u);
        let fv = select(params.scalar, fv_raw, params.has_f != 0u);
        y[i] = select(fv, tv, cv > 0.0);
        i = i + stride;
    }
}
)wgsl";

// General repeat/tile along axis=-1 (axis_mode=0) or axis=0/-2 (axis_mode=1)
inline constexpr const char* kRepeatTile = R"wgsl(
struct Params {
    in_rows: u32,
    in_cols: u32,
    repeats: u32,
    axis_mode: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let out_rows = select(params.in_rows, params.in_rows * params.repeats, params.axis_mode != 0u);
    let out_cols = select(params.in_cols * params.repeats, params.in_cols, params.axis_mode != 0u);
    let total = out_rows * out_cols;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let r = i / max(1u, out_cols);
        let c = i - r * out_cols;
        let sr = r % max(1u, params.in_rows);
        let sc = c % max(1u, params.in_cols);
        dst[i] = src[sr * params.in_cols + sc];
        i = i + stride;
    }
}
)wgsl";

// NHWC GroupNorm: x[N * spatial, C] (spatial=1 for 1D features, spatial=H*W for 2D feature maps)
inline constexpr const char* kGroupNormNhwc = R"wgsl(
struct Params {
    N: u32,
    C: u32,
    spatial: u32,
    num_groups: u32,
    has_weight: u32,
    has_bias: u32,
    eps: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y;
    let g = wg.x;
    let cpg = params.C / max(1u, params.num_groups);
    let g_elems = params.spatial * cpg;
    let c_start = g * cpg;
    let n_row_base = n * params.spatial;

    var sum: f32 = 0.0;
    var i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        sum = sum + x[(n_row_base + s) * params.C + c_start + ci];
        i = i + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { smem[lid.x] = smem[lid.x] + smem[lid.x + st]; }
        workgroupBarrier();
    }
    let mean = smem[0] / f32(max(1u, g_elems));
    workgroupBarrier();

    var vsum: f32 = 0.0;
    i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        let d = x[(n_row_base + s) * params.C + c_start + ci] - mean;
        vsum = fma(d, d, vsum);
        i = i + 256u;
    }
    smem[lid.x] = vsum;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { smem[lid.x] = smem[lid.x] + smem[lid.x + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem[0] / f32(max(1u, g_elems)) + params.eps);

    i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        let ch = c_start + ci;
        let idx = (n_row_base + s) * params.C + ch;
        var v = (x[idx] - mean) * inv_std;
        if (params.has_weight != 0u) { v = v * w[ch]; }
        if (params.has_bias != 0u) { v = v + b[ch]; }
        y[idx] = v;
        i = i + 256u;
    }
}
)wgsl";

// NHWC Conv2D: x[N*H_in*W_in, C_in], w[C_out, KH, KW, w_cin], y[N*H_out*W_out, C_out]
inline constexpr const char* kConv2DNhwc = R"wgsl(
struct Params {
    N: u32,
    H_in: u32,
    W_in: u32,
    C_in: u32,
    H_out: u32,
    W_out: u32,
    C_out: u32,
    KH: u32,
    KW: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    w_cin: u32,
    has_bias: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.N * params.H_out * params.W_out * params.C_out;
    let stride_g = num_wg.x * 256u;
    let cin_g = max(1u, params.C_in / max(1u, params.groups));
    let cout_g = max(1u, params.C_out / max(1u, params.groups));
    let c_lim = min(params.w_cin, cin_g);

    var idx = gid.x;
    while (idx < total) {
        let oc = idx % params.C_out;
        var tmp = idx / params.C_out;
        let ow = tmp % params.W_out;
        tmp = tmp / params.W_out;
        let oh = tmp % params.H_out;
        let n = tmp / params.H_out;

        let g = min(params.groups - 1u, oc / cout_g);
        var acc: f32 = 0.0;
        if (params.has_bias != 0u) { acc = bias[oc]; }
        let w_oc = oc * params.KH * params.KW * params.w_cin;
        for (var kh: u32 = 0u; kh < params.KH; kh = kh + 1u) {
            let ih = i32(oh * params.stride + kh * params.dilation) - i32(params.padding);
            if (ih < 0 || u32(ih) >= params.H_in) { continue; }
            for (var kw: u32 = 0u; kw < params.KW; kw = kw + 1u) {
                let iw = i32(ow * params.stride + kw * params.dilation) - i32(params.padding);
                if (iw < 0 || u32(iw) >= params.W_in) { continue; }
                let x_base = ((n * params.H_in + u32(ih)) * params.W_in + u32(iw)) * params.C_in + g * cin_g;
                let w_base = w_oc + (kh * params.KW + kw) * params.w_cin;
                for (var ci: u32 = 0u; ci < c_lim; ci = ci + 1u) {
                    acc = fma(x[x_base + ci], w[w_base + ci], acc);
                }
            }
        }
        y[idx] = acc;
        idx = idx + stride_g;
    }
}
)wgsl";

// NHWC Spatial2D: mode 0 = avg_pool2d, 1 = max_pool2d, 2 = upsample2d_nearest
inline constexpr const char* kSpatial2D = R"wgsl(
struct Params {
    N: u32,
    H_in: u32,
    W_in: u32,
    C: u32,
    H_out: u32,
    W_out: u32,
    KH: u32,
    KW: u32,
    stride: u32,
    padding: u32,
    scale_factor: u32,
    mode: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.N * params.H_out * params.W_out * params.C;
    let stride_g = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let ch = idx % params.C;
        var tmp = idx / params.C;
        let ow = tmp % params.W_out;
        tmp = tmp / params.W_out;
        let oh = tmp % params.H_out;
        let n = tmp / params.H_out;

        if (params.mode == 2u) {
            let sf = max(1u, params.scale_factor);
            let ih = oh / sf;
            let iw = ow / sf;
            y[idx] = x[((n * params.H_in + ih) * params.W_in + iw) * params.C + ch];
        } else {
            let is_max = params.mode == 1u;
            var acc: f32 = select(0.0, -1.0e38, is_max);
            var cnt: u32 = 0u;
            for (var dy: u32 = 0u; dy < params.KH; dy = dy + 1u) {
                let ih = i32(oh * params.stride + dy) - i32(params.padding);
                if (ih < 0 || u32(ih) >= params.H_in) { continue; }
                for (var dx: u32 = 0u; dx < params.KW; dx = dx + 1u) {
                    let iw = i32(ow * params.stride + dx) - i32(params.padding);
                    if (iw < 0 || u32(iw) >= params.W_in) { continue; }
                    let v = x[((n * params.H_in + u32(ih)) * params.W_in + u32(iw)) * params.C + ch];
                    if (is_max) { acc = max(acc, v); } else { acc = acc + v; }
                    cnt = cnt + 1u;
                }
            }
            if (is_max) {
                y[idx] = select(0.0, acc, cnt > 0u);
            } else {
                y[idx] = select(0.0, acc / f32(max(1u, cnt)), cnt > 0u);
            }
        }
        idx = idx + stride_g;
    }
}
)wgsl";

inline constexpr const char* kAddInplace = R"wgsl(
struct Params {
    n: u32,
    pad0: u32,
    alpha: f32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        dst[i] = fma(src[i], params.alpha, dst[i]);
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kSoftmax = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * params.cols;
    var mx: f32 = -1.0e30;
    var i = lid.x;
    while (i < params.cols) {
        mx = max(mx, x[base + i]);
        i = i + 256u;
    }
    smem[lid.x] = mx;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = max(smem[lid.x], smem[lid.x + s]); }
        workgroupBarrier();
    }
    let row_max = smem[0];
    workgroupBarrier();

    var sum: f32 = 0.0;
    i = lid.x;
    while (i < params.cols) {
        sum = sum + exp(x[base + i] - row_max);
        i = i + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(smem[0], 1.0e-30);
    i = lid.x;
    while (i < params.cols) {
        y[base + i] = exp(x[base + i] - row_max) * inv_sum;
        i = i + 256u;
    }
}
)wgsl";

inline constexpr const char* kSliceFeat = R"wgsl(
struct Params {
    rows: u32,
    in_cols: u32,
    offset: u32,
    out_cols: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.rows * params.out_cols;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let r = i / params.out_cols;
        let c = i - r * params.out_cols;
        dst[i] = src[r * params.in_cols + params.offset + c];
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kSliceQkv = R"wgsl(
struct Params {
    rows: u32,
    d: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.rows * params.d;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let r = i / params.d;
        let c = i - r * params.d;
        let base = r * (3u * params.d);
        q_out[i] = src[base + c];
        k_out[i] = src[base + params.d + c];
        v_out[i] = src[base + 2u * params.d + c];
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kTranspose2D = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.rows * params.cols;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let r = i / params.cols;
        let c = i - r * params.cols;
        dst[c * params.rows + r] = src[i];
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kMeanPool = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    let inv = select(0.0, 1.0 / f32(max(1u, params.rows)), params.rows > 0u);
    var c = gid.x;
    while (c < params.cols) {
        var sum: f32 = 0.0;
        for (var r: u32 = 0u; r < params.rows; r = r + 1u) {
            sum = sum + src[r * params.cols + c];
        }
        dst[c] = sum * inv;
        c = c + stride;
    }
}
)wgsl";

inline constexpr const char* kConcatLast = R"wgsl(
struct Params {
    rows: u32,
    cols_a: u32,
    cols_b: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let cols_out = params.cols_a + params.cols_b;
    let total = params.rows * cols_out;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let r = i / cols_out;
        let c = i - r * cols_out;
        if (c < params.cols_a) {
            out_buf[i] = a[r * params.cols_a + c];
        } else {
            out_buf[i] = b[r * params.cols_b + (c - params.cols_a)];
        }
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kRepeatKv = R"wgsl(
struct Params {
    L: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let q_cols = params.n_head * params.head_dim;
    let kv_cols = params.n_head_kv * params.head_dim;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let total = params.L * q_cols;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let t = i / q_cols;
        let rem = i - t * q_cols;
        let h = rem / params.head_dim;
        let d = rem - h * params.head_dim;
        let kvh = h / grp;
        dst[i] = src[t * kv_cols + kvh * params.head_dim + d];
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kPad2D = R"wgsl(
struct Params {
    in_rows: u32,
    in_cols: u32,
    pad_top: u32,
    pad_left: u32,
    out_rows: u32,
    out_cols: u32,
    pad_val: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.out_rows * params.out_cols;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let r = i / params.out_cols;
        let c = i - r * params.out_cols;
        if (r >= params.pad_top && r < params.pad_top + params.in_rows &&
            c >= params.pad_left && c < params.pad_left + params.in_cols) {
            dst[i] = src[(r - params.pad_top) * params.in_cols + (c - params.pad_left)];
        } else {
            dst[i] = params.pad_val;
        }
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kConv1D = R"wgsl(
struct Params {
    L_in: u32,
    C_in: u32,
    L_out: u32,
    C_out: u32,
    K: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    w_cin: u32,
    has_bias: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.L_out * params.C_out;
    let stride_g = num_wg.x * 256u;
    let cin_g = max(1u, params.C_in / max(1u, params.groups));
    let cout_g = max(1u, params.C_out / max(1u, params.groups));
    let c_lim = min(params.w_cin, cin_g);

    var i = gid.x;
    while (i < total) {
        let t = i / params.C_out;
        let oc = i - t * params.C_out;
        let g = min(params.groups - 1u, oc / cout_g);
        var acc: f32 = 0.0;
        if (params.has_bias != 0u) { acc = bias[oc]; }
        let w_row = oc * (params.K * params.w_cin);
        for (var ki: u32 = 0u; ki < params.K; ki = ki + 1u) {
            let tin = i32(t * params.stride + ki * params.dilation) - i32(params.padding);
            if (tin >= 0 && u32(tin) < params.L_in) {
                let x_row = u32(tin) * params.C_in + g * cin_g;
                let wk = w_row + ki * params.w_cin;
                for (var ci: u32 = 0u; ci < c_lim; ci = ci + 1u) {
                    acc = fma(x[x_row + ci], w[wk + ci], acc);
                }
            }
        }
        y[i] = acc;
        i = i + stride_g;
    }
}
)wgsl";

inline constexpr const char* kConv2D = R"wgsl(
struct Params {
    N: u32,
    C_in: u32,
    H_in: u32,
    W_in: u32,
    C_out: u32,
    H_out: u32,
    W_out: u32,
    KH: u32,
    KW: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    groups: u32,
    has_bias: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.N * params.C_out * params.H_out * params.W_out;
    let stride_g = num_wg.x * 256u;
    let cin_g = max(1u, params.C_in / max(1u, params.groups));
    let cout_g = max(1u, params.C_out / max(1u, params.groups));
    var idx = gid.x;
    while (idx < total) {
        let ow = idx % params.W_out;
        var tmp = idx / params.W_out;
        let oh = tmp % params.H_out;
        tmp = tmp / params.H_out;
        let oc = tmp % params.C_out;
        let n = tmp / params.C_out;
        let g = min(params.groups - 1u, oc / cout_g);
        var acc: f32 = 0.0;
        if (params.has_bias != 0u) { acc = bias[oc]; }
        for (var ci: u32 = 0u; ci < cin_g; ci = ci + 1u) {
            let ic = g * cin_g + ci;
            for (var kh: u32 = 0u; kh < params.KH; kh = kh + 1u) {
                let ih = i32(oh * params.stride_h + kh) - i32(params.pad_h);
                if (ih < 0 || u32(ih) >= params.H_in) { continue; }
                for (var kw: u32 = 0u; kw < params.KW; kw = kw + 1u) {
                    let iw = i32(ow * params.stride_w + kw) - i32(params.pad_w);
                    if (iw < 0 || u32(iw) >= params.W_in) { continue; }
                    let xi = ((n * params.C_in + ic) * params.H_in + u32(ih)) * params.W_in + u32(iw);
                    let wi = ((oc * cin_g + ci) * params.KH + kh) * params.KW + kw;
                    acc = fma(x[xi], w[wi], acc);
                }
            }
        }
        y[idx] = acc;
        idx = idx + stride_g;
    }
}
)wgsl";

// Fast GPU Argmax (single workgroup reduces entire vocab slice -> writes 1 i32)
inline constexpr const char* kArgmax = R"wgsl(
struct Params {
    offset: u32,
    len: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_idx: array<i32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    var best_v: f32 = -1.0e38;
    var best_i: u32 = 0u;
    var i = lid.x;
    while (i < params.len) {
        let v = x[params.offset + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
        i = i + 256u;
    }
    smem_val[lid.x] = best_v;
    smem_idx[lid.x] = best_i;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let v1 = smem_val[lid.x + s];
            let i1 = smem_idx[lid.x + s];
            if (v1 > smem_val[lid.x] || (v1 == smem_val[lid.x] && i1 < smem_idx[lid.x])) {
                smem_val[lid.x] = v1;
                smem_idx[lid.x] = i1;
            }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        out_idx[0] = i32(smem_idx[0]);
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 7. FULL GPU TRAINING: LOSSES, BACKWARD KERNELS, & OPTIMIZERS (AdamW / SGD)
// ----------------------------------------------------------------------------

// Softmax + Cross-Entropy Forward & Backward:
// Works for BOTH 2D classification [B, C] (MNIST) AND Causal LM [B*L, V] (llama2.c)!
inline constexpr const char* kCrossEntropyFwdBwd = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    inv_scale: f32,
    ignore_index: i32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> labels: array<i32>;
@group(0) @binding(3) var<storage, read_write> dlogits: array<f32>;
@group(0) @binding(4) var<storage, read_write> losses: array<f32>;
@group(0) @binding(5) var<storage, read_write> corrects: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.y * params.grid_x + wg.x;
    let in_bounds = r < params.rows;
    let base = r * params.cols;

    var best_v: f32 = -1.0e38;
    var best_i: u32 = 0u;
    if (in_bounds) {
        var c = lid.x;
        while (c < params.cols) {
            let v = logits[base + c];
            if (v > best_v) {
                best_v = v;
                best_i = c;
            }
            c = c + 256u;
        }
    }
    smem_val[lid.x] = best_v;
    smem_idx[lid.x] = best_i;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let v1 = smem_val[lid.x + s];
            let i1 = smem_idx[lid.x + s];
            if (v1 > smem_val[lid.x] || (v1 == smem_val[lid.x] && i1 < smem_idx[lid.x])) {
                smem_val[lid.x] = v1;
                smem_idx[lid.x] = i1;
            }
        }
        workgroupBarrier();
    }
    let row_max = smem_val[0];
    let pred_idx = smem_idx[0];
    workgroupBarrier();

    var sum_e: f32 = 0.0;
    if (in_bounds) {
        var c = lid.x;
        while (c < params.cols) {
            sum_e = sum_e + exp(logits[base + c] - row_max);
            c = c + 256u;
        }
    }
    smem_val[lid.x] = sum_e;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem_val[lid.x] = smem_val[lid.x] + smem_val[lid.x + s]; }
        workgroupBarrier();
    }
    let total_exp = max(smem_val[0], 1.0e-30);
    let inv_exp = 1.0 / total_exp;

    if (in_bounds) {
        let tgt = labels[r];
        let valid = (tgt != params.ignore_index) && (tgt >= 0) && (u32(tgt) < params.cols);
        var c = lid.x;
        while (c < params.cols) {
            if (valid) {
                let prob = exp(logits[base + c] - row_max) * inv_exp;
                let indicator = select(0.0, 1.0, c == u32(tgt));
                dlogits[base + c] = (prob - indicator) * params.inv_scale;
            } else {
                dlogits[base + c] = 0.0;
            }
            c = c + 256u;
        }
        if (lid.x == 0u) {
            if (valid) {
                let t_logit = logits[base + u32(tgt)];
                losses[r] = -(t_logit - row_max - log(total_exp));
                corrects[r] = select(0u, 1u, pred_idx == u32(tgt));
            } else {
                losses[r] = 0.0;
                corrects[r] = 0u;
            }
        }
    }
}
)wgsl";

inline constexpr const char* kMseLossFwdBwd = R"wgsl(
struct Params {
    n: u32,
    inv_n: f32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> tgt_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> dpred: array<f32>;
@group(0) @binding(4) var<storage, read_write> sq_err: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        let diff = pred[i] - tgt_buf[i];
        sq_err[i] = diff * diff;
        dpred[i] = 2.0 * diff * params.inv_n;
        i = i + stride;
    }
}
)wgsl";

// Linear Backward dW[N, K] = (accumulate ? dW : 0) + dY[M, N]^T @ X[M, K]
inline constexpr const char* kLinearBwdDw = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    K: u32,
    accumulate: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.y * 16u + lid.y; // 0..N-1
    let k = wg.x * 16u + lid.x; // 0..K-1
    var acc: f32 = 0.0;

    let n_tiles = (params.M + 15u) >> 4u;
    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let m_a = t * 16u + lid.x;
        var a_val: f32 = 0.0;
        if (o < params.N && m_a < params.M) {
            a_val = dy[m_a * params.N + o];
        }
        tileA[lid.y * 16u + lid.x] = a_val;

        let m_b = t * 16u + lid.y;
        var b_val: f32 = 0.0;
        if (m_b < params.M && k < params.K) {
            b_val = x[m_b * params.K + k];
        }
        tileB[lid.y * 16u + lid.x] = b_val;

        workgroupBarrier();

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = fma(tileA[lid.y * 16u + i], tileB[i * 16u + lid.x], acc);
        }

        workgroupBarrier();
    }

    if (o < params.N && k < params.K) {
        let idx = o * params.K + k;
        if (params.accumulate != 0u) {
            dw[idx] = dw[idx] + acc;
        } else {
            dw[idx] = acc;
        }
    }
}
)wgsl";

// Linear Backward dBias[N] += sum_{m=0..M-1} dY[m, N]
inline constexpr const char* kLinearBwdDbias = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    accumulate: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> db: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x;
    var sum: f32 = 0.0;
    var m = lid.x;
    while (m < params.M) {
        sum = sum + dy[m * params.N + o];
        m = m + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        if (params.accumulate != 0u) {
            db[o] = db[o] + smem[0];
        } else {
            db[o] = smem[0];
        }
    }
}
)wgsl";

// Activation & Unary Pointwise Backward:
//   0=RELU, 1=GELU, 2=SILU, 3=SIGMOID, 4=TANH, 5=LOGIT_SOFTCAP,
//   6=EXP, 7=LOG, 8=SQRT, 9=RSQRT, 10=SQR, 11=ABS, 12=NEG, 13=COS, 14=SIN, 15=CLAMP, 16=SOFTPLUS
inline constexpr const char* kActBwd = R"wgsl(
struct Params {
    n: u32,
    op_code: u32,
    alpha: f32,
    beta: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        let v = x[i];
        let g = dy[i];
        var out_g: f32 = 0.0;
        switch (params.op_code) {
            case 0u: { out_g = select(0.0, g, v > 0.0); }
            case 1u: {
                let k = 0.7978845608;
                let inner = clamp(k * (v + 0.044715 * v * v * v), -15.0, 15.0);
                let th = tanh(inner);
                let sech2 = 1.0 - th * th;
                let deriv = 0.5 * (1.0 + th) + 0.5 * v * sech2 * k * (1.0 + 3.0 * 0.044715 * v * v);
                out_g = g * deriv;
            }
            case 2u: {
                let s = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));
                out_g = g * (s + v * s * (1.0 - s));
            }
            case 3u: {
                let s = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));
                out_g = g * s * (1.0 - s);
            }
            case 4u: {
                let th = tanh(clamp(v, -15.0, 15.0));
                out_g = g * (1.0 - th * th);
            }
            case 5u: {
                let cap = select(30.0, params.alpha, params.alpha > 0.0);
                let th = tanh(clamp(v / cap, -15.0, 15.0));
                out_g = g * (1.0 - th * th);
            }
            case 6u: { out_g = g * exp(v); }
            case 7u: { out_g = select(0.0, g / max(v, 1.0e-20), v > 1.0e-20); }
            case 8u: { out_g = select(0.0, g * 0.5 * inverseSqrt(max(v, 1.0e-20)), v > 0.0); }
            case 9u: {
                let r = inverseSqrt(max(v, 1.0e-20));
                out_g = select(0.0, -0.5 * g * r * r * r, v > 1.0e-20);
            }
            case 10u: { out_g = g * 2.0 * v; }
            case 11u: { out_g = select(select(0.0, -g, v < 0.0), g, v > 0.0); }
            case 12u: { out_g = -g; }
            case 13u: { out_g = -g * sin(v); }
            case 14u: { out_g = g * cos(v); }
            case 15u: { out_g = select(0.0, g, v >= params.alpha && v <= params.beta); }
            case 16u: {
                let s = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));
                out_g = g * s;
            }
            default: { out_g = g; }
        }
        dx[i] = out_g;
        i = i + stride;
    }
}
)wgsl";

// SwiGLU (op_code=0) & GeGLU (op_code=1) Backward:
//   y = act(gate) * up -> dgate = dy * up * act'(gate), dup = dy * act(gate)
inline constexpr const char* kGluBwd = R"wgsl(
struct Params {
    n: u32,
    op_code: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dgate: array<f32>;
@group(0) @binding(5) var<storage, read_write> dup: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        let gv = gate[i];
        let uv = up[i];
        let dyv = dy[i];
        if (params.op_code == 0u) {
            let s = 1.0 / (1.0 + exp(-clamp(gv, -80.0, 80.0)));
            let silu = gv * s;
            let dsilu = s + gv * s * (1.0 - s);
            dgate[i] = dyv * uv * dsilu;
            dup[i] = dyv * silu;
        } else {
            let k = 0.7978845608;
            let inner = clamp(k * (gv + 0.044715 * gv * gv * gv), -15.0, 15.0);
            let th = tanh(inner);
            let gelu = 0.5 * gv * (1.0 + th);
            let dgelu = 0.5 * (1.0 + th) + 0.5 * gv * (1.0 - th * th) * k * (1.0 + 3.0 * 0.044715 * gv * gv);
            dgate[i] = dyv * uv * dgelu;
            dup[i] = dyv * gelu;
        }
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kEwMulBwd = R"wgsl(
struct Params {
    n: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> da: array<f32>;
@group(0) @binding(5) var<storage, read_write> db: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        let g = dy[i];
        da[i] = g * b[i];
        db[i] = g * a[i];
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kRmsNormBwdDx = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    group_dim: u32,
    has_weight: u32,
    add_one: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y;
    let grp = wg.x;
    let gdim = params.group_dim;
    let base = row * params.cols + grp * gdim;

    var ss: f32 = 0.0;
    var i = lid.x;
    while (i < gdim) {
        let v = x[base + i];
        ss = fma(v, v, ss);
        i = i + 256u;
    }
    smem[lid.x] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(smem[0] / f32(gdim) + params.eps);
    workgroupBarrier();

    var dot: f32 = 0.0;
    i = lid.x;
    while (i < gdim) {
        var wi: f32 = 1.0;
        if (params.has_weight != 0u) {
            let wk = w[i];
            wi = select(wk, 1.0 + wk, params.add_one != 0u);
        }
        dot = fma(dy[base + i] * wi, x[base + i], dot);
        i = i + 256u;
    }
    smem[lid.x] = dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let c_coeff = (smem[0] / f32(gdim)) * inv_rms * inv_rms * inv_rms;

    i = lid.x;
    while (i < gdim) {
        var wi: f32 = 1.0;
        if (params.has_weight != 0u) {
            let wk = w[i];
            wi = select(wk, 1.0 + wk, params.add_one != 0u);
        }
        dx[base + i] = dy[base + i] * wi * inv_rms - x[base + i] * c_coeff;
        i = i + 256u;
    }
}
)wgsl";

inline constexpr const char* kRmsNormBwdDw = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    group_dim: u32,
    accumulate: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let gdim = params.group_dim;
    let n_grp = max(1u, params.cols / max(1u, gdim));
    let stride = num_wg.x * 256u;
    var k = gid.x;
    while (k < gdim) {
        var acc: f32 = 0.0;
        for (var r: u32 = 0u; r < params.rows; r = r + 1u) {
            for (var g: u32 = 0u; g < n_grp; g = g + 1u) {
                let base = r * params.cols + g * gdim;
                var ss: f32 = 0.0;
                for (var j: u32 = 0u; j < gdim; j = j + 1u) {
                    let v = x[base + j];
                    ss = fma(v, v, ss);
                }
                let inv_rms = inverseSqrt(ss / f32(gdim) + params.eps);
                acc = fma(dy[base + k], x[base + k] * inv_rms, acc);
            }
        }
        if (params.accumulate != 0u) {
            dw[k] = dw[k] + acc;
        } else {
            dw[k] = acc;
        }
        k = k + stride;
    }
}
)wgsl";

inline constexpr const char* kLayerNormBwdDx = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    has_weight: u32,
    pad0: u32,
    eps: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * params.cols;
    var sum: f32 = 0.0;
    var i = lid.x;
    while (i < params.cols) { sum = sum + x[base + i]; i = i + 256u; }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let mean = smem[0] / f32(params.cols);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    i = lid.x;
    while (i < params.cols) {
        let d = x[base + i] - mean;
        vsum = fma(d, d, vsum);
        i = i + 256u;
    }
    smem[lid.x] = vsum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem[0] / f32(params.cols) + params.eps);
    workgroupBarrier();

    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    i = lid.x;
    while (i < params.cols) {
        var wi: f32 = 1.0;
        if (params.has_weight != 0u) { wi = w[i]; }
        let g = dy[base + i] * wi;
        let xhat = (x[base + i] - mean) * inv_std;
        s1 = s1 + g;
        s2 = fma(g, xhat, s2);
        i = i + 256u;
    }
    smem[lid.x] = s1;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let mean_g = smem[0] / f32(params.cols);
    workgroupBarrier();

    smem[lid.x] = s2;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let mean_gx = smem[0] / f32(params.cols);

    i = lid.x;
    while (i < params.cols) {
        var wi: f32 = 1.0;
        if (params.has_weight != 0u) { wi = w[i]; }
        let g = dy[base + i] * wi;
        let xhat = (x[base + i] - mean) * inv_std;
        dx[base + i] = (g - mean_g - xhat * mean_gx) * inv_std;
        i = i + 256u;
    }
}
)wgsl";

inline constexpr const char* kLayerNormBwdDwDb = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    has_weight: u32,
    has_bias: u32,
    acc_w: u32,
    eps: f32,
    acc_b: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;
@group(0) @binding(4) var<storage, read_write> db: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var k = gid.x;
    while (k < params.cols) {
        var acc_w: f32 = 0.0;
        var acc_b: f32 = 0.0;
        for (var r: u32 = 0u; r < params.rows; r = r + 1u) {
            let base = r * params.cols;
            var mean: f32 = 0.0;
            for (var j: u32 = 0u; j < params.cols; j = j + 1u) { mean = mean + x[base + j]; }
            mean = mean / f32(params.cols);
            var vsum: f32 = 0.0;
            for (var j: u32 = 0u; j < params.cols; j = j + 1u) {
                let d = x[base + j] - mean;
                vsum = fma(d, d, vsum);
            }
            let inv_std = inverseSqrt(vsum / f32(params.cols) + params.eps);
            let xhat = (x[base + k] - mean) * inv_std;
            let g = dy[base + k];
            acc_w = fma(g, xhat, acc_w);
            acc_b = acc_b + g;
        }
        if (params.has_weight != 0u) {
            dw[k] = select(acc_w, dw[k] + acc_w, params.acc_w != 0u);
        }
        if (params.has_bias != 0u) {
            db[k] = select(acc_b, db[k] + acc_b, params.acc_b != 0u);
        }
        k = k + stride;
    }
}
)wgsl";

// Embedding Backward scatter-add (race-free per-channel loop over sequence tokens)
inline constexpr const char* kEmbeddingBwd = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> tokens: array<i32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var c = gid.x;
    while (c < params.D) {
        for (var t: u32 = 0u; t < params.L; t = t + 1u) {
            let raw_tok = tokens[t];
            if (raw_tok >= 0 && u32(raw_tok) < params.vocab_size) {
                let idx = u32(raw_tok) * params.D + c;
                dw[idx] = dw[idx] + dy[t * params.D + c];
            }
        }
        c = c + stride;
    }
}
)wgsl";

// Causal / Bidir / Cross GQA Attention Backward - dQ (exact, zero atomics)
inline constexpr const char* kAttentionBwdDq = R"wgsl(
struct Params {
    L: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    causal: u32,
    scale: f32,
    Lk: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> dout: array<f32>;
@group(0) @binding(5) var<storage, read_write> dq: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    let hd = params.head_dim;
    let q_cols = params.n_head * hd;
    let kv_cols = params.n_head_kv * hd;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let kvh = h / grp;
    let q_base = t * q_cols + h * hd;
    let lk_len = select(params.L, params.Lk, params.Lk > 0u);
    let k_end = select(lk_len, min(lk_len, t + 1u), params.causal != 0u);

    // Pass 1: find max score and denom
    var m_val: f32 = -1.0e30;
    for (var j: u32 = 0u; j < k_end; j = j + 1u) {
        let kb = j * kv_cols + kvh * hd;
        var s: f32 = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            s = fma(q[q_base + d], k[kb + d], s);
        }
        m_val = max(m_val, s * params.scale);
    }
    var sum_e: f32 = 0.0;
    var dt_val: f32 = 0.0;
    for (var j: u32 = 0u; j < k_end; j = j + 1u) {
        let kb = j * kv_cols + kvh * hd;
        var s: f32 = 0.0;
        var dv_dot: f32 = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            s = fma(q[q_base + d], k[kb + d], s);
            dv_dot = fma(dout[q_base + d], v[kb + d], dv_dot);
        }
        let e = exp(s * params.scale - m_val);
        sum_e = sum_e + e;
        dt_val = fma(e, dv_dot, dt_val);
    }
    let inv_e = 1.0 / max(sum_e, 1.0e-30);
    let D_i = dt_val * inv_e;

    // Pass 2: accumulate dQ for dims owned by lid.x
    var dim = lid.x;
    while (dim < hd) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < k_end; j = j + 1u) {
            let kb = j * kv_cols + kvh * hd;
            var s: f32 = 0.0;
            var dv_dot: f32 = 0.0;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                s = fma(q[q_base + d], k[kb + d], s);
                dv_dot = fma(dout[q_base + d], v[kb + d], dv_dot);
            }
            let p = exp(s * params.scale - m_val) * inv_e;
            let ds = p * (dv_dot - D_i) * params.scale;
            acc = fma(ds, k[kb + dim], acc);
        }
        dq[q_base + dim] = acc;
        dim = dim + 64u;
    }
}
)wgsl";

// Causal / Bidir / Cross GQA Attention Backward - dK & dV (exact, zero atomics)
inline constexpr const char* kAttentionBwdDkv = R"wgsl(
struct Params {
    L: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    causal: u32,
    scale: f32,
    Lk: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> dout: array<f32>;
@group(0) @binding(5) var<storage, read_write> dk: array<f32>;
@group(0) @binding(6) var<storage, read_write> dv: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let kvh = wg.x;
    let j = wg.y;
    let hd = params.head_dim;
    let q_cols = params.n_head * hd;
    let kv_cols = params.n_head_kv * hd;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let kv_base = j * kv_cols + kvh * hd;
    let lk_len = select(params.L, params.Lk, params.Lk > 0u);
    let t_start = select(0u, j, params.causal != 0u);

    var dim = lid.x;
    while (dim < hd) {
        var acc_k: f32 = 0.0;
        var acc_v: f32 = 0.0;
        for (var g: u32 = 0u; g < grp; g = g + 1u) {
            let h = kvh * grp + g;
            if (h >= params.n_head) { continue; }
            for (var t: u32 = t_start; t < params.L; t = t + 1u) {
                let q_base = t * q_cols + h * hd;
                let k_end = select(lk_len, min(lk_len, t + 1u), params.causal != 0u);
                var m_val: f32 = -1.0e30;
                for (var jj: u32 = 0u; jj < k_end; jj = jj + 1u) {
                    let kb = jj * kv_cols + kvh * hd;
                    var s: f32 = 0.0;
                    for (var d: u32 = 0u; d < hd; d = d + 1u) {
                        s = fma(q[q_base + d], k[kb + d], s);
                    }
                    m_val = max(m_val, s * params.scale);
                }
                var sum_e: f32 = 0.0;
                var dt_val: f32 = 0.0;
                var s_j: f32 = 0.0;
                var dv_dot_j: f32 = 0.0;
                for (var jj: u32 = 0u; jj < k_end; jj = jj + 1u) {
                    let kb = jj * kv_cols + kvh * hd;
                    var s: f32 = 0.0;
                    var dv_dot: f32 = 0.0;
                    for (var d: u32 = 0u; d < hd; d = d + 1u) {
                        s = fma(q[q_base + d], k[kb + d], s);
                        dv_dot = fma(dout[q_base + d], v[kb + d], dv_dot);
                    }
                    let e = exp(s * params.scale - m_val);
                    sum_e = sum_e + e;
                    dt_val = fma(e, dv_dot, dt_val);
                    if (jj == j) {
                        s_j = s * params.scale;
                        dv_dot_j = dv_dot;
                    }
                }
                let inv_e = 1.0 / max(sum_e, 1.0e-30);
                let p_j = exp(s_j - m_val) * inv_e;
                let D_i = dt_val * inv_e;
                let ds_j = p_j * (dv_dot_j - D_i) * params.scale;
                acc_v = fma(p_j, dout[q_base + dim], acc_v);
                acc_k = fma(ds_j, q[q_base + dim], acc_k);
            }
        }
        dk[kv_base + dim] = acc_k;
        dv[kv_base + dim] = acc_v;
        dim = dim + 64u;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 7b. EXTENDED FOUNDATIONAL BACKWARD SHADERS (CPU/WGPU AUTODIFF PARITY)
// ----------------------------------------------------------------------------

// General Broadcast & Learned-Weight Binary Backward:
//   op_code: 0=ADD, 1=SUB, 2=MUL, 3=DIV, 6=MAX, 7=MIN
//   target_is_b: 0 -> dA[dst_rows, dst_cols], 1 -> dB/dW[dst_rows, dst_cols]
inline constexpr const char* kBinaryBwdArg = R"wgsl(
struct Params {
    out_rows: u32,
    out_cols: u32,
    a_rows: u32,
    a_cols: u32,
    b_rows: u32,
    b_cols: u32,
    dst_rows: u32,
    dst_cols: u32,
    op_code: u32,
    target_is_b: u32,
    accumulate: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.dst_rows * params.dst_cols;
    let dc_stride = max(1u, params.dst_cols);
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let dr = idx / dc_stride;
        let dc = idx - dr * dc_stride;

        let r_bcast = (params.dst_rows == 1u) && (params.out_rows > 1u);
        let c_bcast = (params.dst_cols == 1u) && (params.out_cols > 1u);
        let r0 = select(dr, 0u, r_bcast);
        let r1 = select(dr + 1u, params.out_rows, r_bcast);
        let c0 = select(dc, 0u, c_bcast);
        let c1 = select(dc + 1u, params.out_cols, c_bcast);

        var acc: f32 = 0.0;
        for (var r: u32 = r0; r < r1; r = r + 1u) {
            let ar = select(r, 0u, params.a_rows == 1u);
            let br = select(r, 0u, params.b_rows == 1u);
            for (var c: u32 = c0; c < c1; c = c + 1u) {
                let ac = select(c, 0u, params.a_cols == 1u);
                let bc = select(c, 0u, params.b_cols == 1u);
                let av = a[ar * params.a_cols + ac];
                let bv = b[br * params.b_cols + bc];
                let g  = dy[r * params.out_cols + c];
                var gv: f32 = 0.0;
                if (params.target_is_b == 0u) {
                    switch (params.op_code) {
                        case 0u: { gv = g; }
                        case 1u: { gv = g; }
                        case 2u: { gv = g * bv; }
                        case 3u: { gv = g / bv; }
                        case 6u: { gv = select(select(0.0, 0.5 * g, av == bv), g, av > bv); }
                        case 7u: { gv = select(select(0.0, 0.5 * g, av == bv), g, av < bv); }
                        default: { gv = g; }
                    }
                } else {
                    switch (params.op_code) {
                        case 0u: { gv = g; }
                        case 1u: { gv = -g; }
                        case 2u: { gv = g * av; }
                        case 3u: { gv = -g * av / (bv * bv); }
                        case 6u: { gv = select(select(0.0, 0.5 * g, av == bv), g, bv > av); }
                        case 7u: { gv = select(select(0.0, 0.5 * g, av == bv), g, bv < av); }
                        default: { gv = g; }
                    }
                }
                acc = acc + gv;
            }
        }
        dst[idx] = select(acc, dst[idx] + acc, params.accumulate != 0u);
        idx = idx + stride;
    }
}
)wgsl";

// Fast 256-thread workgroup reduction for [1, 1] scalar operand/weight gradient in binary ops & SCALE
inline constexpr const char* kBinaryBwdScalar = R"wgsl(
struct Params {
    out_rows: u32,
    out_cols: u32,
    a_rows: u32,
    a_cols: u32,
    b_rows: u32,
    b_cols: u32,
    dst_rows: u32,
    dst_cols: u32,
    op_code: u32,
    target_is_b: u32,
    accumulate: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let total = params.out_rows * params.out_cols;
    let oc = max(1u, params.out_cols);
    var acc: f32 = 0.0;
    var i = lid.x;
    while (i < total) {
        let r = i / oc;
        let c = i - r * oc;
        let ar = select(r, 0u, params.a_rows == 1u);
        let ac = select(c, 0u, params.a_cols == 1u);
        let br = select(r, 0u, params.b_rows == 1u);
        let bc = select(c, 0u, params.b_cols == 1u);
        let av = a[ar * params.a_cols + ac];
        let bv = b[br * params.b_cols + bc];
        let g  = dy[i];
        var gv: f32 = 0.0;
        if (params.target_is_b == 0u) {
            switch (params.op_code) {
                case 0u: { gv = g; }
                case 1u: { gv = g; }
                case 2u: { gv = g * bv; }
                case 3u: { gv = g / bv; }
                case 6u: { gv = select(select(0.0, 0.5 * g, av == bv), g, av > bv); }
                case 7u: { gv = select(select(0.0, 0.5 * g, av == bv), g, av < bv); }
                default: { gv = g; }
            }
        } else {
            switch (params.op_code) {
                case 0u: { gv = g; }
                case 1u: { gv = -g; }
                case 2u: { gv = g * av; }
                case 3u: { gv = -g * av / (bv * bv); }
                case 6u: { gv = select(select(0.0, 0.5 * g, av == bv), g, bv > av); }
                case 7u: { gv = select(select(0.0, 0.5 * g, av == bv), g, bv < av); }
                default: { gv = g; }
            }
        }
        acc = acc + gv;
        i = i + 256u;
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        dst[0] = select(smem[0], dst[0] + smem[0], params.accumulate != 0u);
    }
}
)wgsl";

// Reduction Backward: 0=MEAN (incl. MEAN_POOL), 1=SUM, 2=MAX; axis_mode: 0=last, 1=axis0
inline constexpr const char* kReduceBwd = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    op_code: u32,
    axis_mode: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.rows * params.cols;
    let cols = max(1u, params.cols);
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let r = idx / cols;
        let c = idx - r * cols;
        var out_v: f32 = 0.0;
        if (params.op_code == 0u) {
            if (params.axis_mode != 0u) {
                out_v = dy[c] / f32(max(1u, params.rows));
            } else {
                out_v = dy[r] / f32(max(1u, params.cols));
            }
        } else if (params.op_code == 1u) {
            out_v = select(dy[r], dy[c], params.axis_mode != 0u);
        } else {
            if (params.axis_mode != 0u) {
                var best_r: u32 = 0u;
                var best_v: f32 = -3.4028234e38;
                for (var rr: u32 = 0u; rr < params.rows; rr = rr + 1u) {
                    let v = x[rr * params.cols + c];
                    if (rr == 0u || v > best_v) { best_v = v; best_r = rr; }
                }
                out_v = select(0.0, dy[c], r == best_r);
            } else {
                var best_c: u32 = 0u;
                var best_v: f32 = -3.4028234e38;
                let base = r * params.cols;
                for (var cc: u32 = 0u; cc < params.cols; cc = cc + 1u) {
                    let v = x[base + cc];
                    if (cc == 0u || v > best_v) { best_v = v; best_c = cc; }
                }
                out_v = select(0.0, dy[r], c == best_c);
            }
        }
        dx[idx] = out_v;
        idx = idx + stride;
    }
}
)wgsl";

// Softmax Backward (axis_mode 0 = last dim, 1 = axis 0; strictly uniform barriers)
inline constexpr const char* kSoftmaxBwd = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    axis_mode: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let outer = wg.x;
    let inner_len = select(params.cols, params.rows, params.axis_mode != 0u);
    var dot: f32 = 0.0;
    var k = lid.x;
    while (k < inner_len) {
        let idx = select(outer * params.cols + k, k * params.cols + outer, params.axis_mode != 0u);
        dot = fma(dy[idx], y[idx], dot);
        k = k + 256u;
    }
    smem[lid.x] = dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    let total_dot = smem[0];

    k = lid.x;
    while (k < inner_len) {
        let idx = select(outer * params.cols + k, k * params.cols + outer, params.axis_mode != 0u);
        dx[idx] = y[idx] * (dy[idx] - total_dot);
        k = k + 256u;
    }
}
)wgsl";

// L2 Norm Backward: dx = dy * inv - x * dot(dy, x) * inv^3
inline constexpr const char* kL2NormBwdDx = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

var<workgroup> smem_ss: array<f32, 256>;
var<workgroup> smem_dot: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * params.cols;
    var ss: f32 = 0.0;
    var dot: f32 = 0.0;
    var c = lid.x;
    while (c < params.cols) {
        let xv = x[base + c];
        ss = fma(xv, xv, ss);
        dot = fma(dy[base + c], xv, dot);
        c = c + 256u;
    }
    smem_ss[lid.x] = ss;
    smem_dot[lid.x] = dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            smem_ss[lid.x] = smem_ss[lid.x] + smem_ss[lid.x + s];
            smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + s];
        }
        workgroupBarrier();
    }
    let inv = inverseSqrt(smem_ss[0] + params.eps);
    let coeff = smem_dot[0] * inv * inv * inv;

    c = lid.x;
    while (c < params.cols) {
        dx[base + c] = dy[base + c] * inv - x[base + c] * coeff;
        c = c + 256u;
    }
}
)wgsl";

// Slice Feature Backward: scatter dy[rows, out_cols] into dx[rows, in_cols] at [offset..offset+out_cols)
inline constexpr const char* kSliceFeatBwd = R"wgsl(
struct Params {
    rows: u32,
    in_cols: u32,
    offset: u32,
    out_cols: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.rows * params.in_cols;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let r = idx / params.in_cols;
        let c = idx - r * params.in_cols;
        if (c >= params.offset && c < params.offset + params.out_cols) {
            dx[idx] = dy[r * params.out_cols + (c - params.offset)];
        } else {
            dx[idx] = 0.0;
        }
        idx = idx + stride;
    }
}
)wgsl";

// Repeat Backward: sum gradients over repeated tiles (mode 0=axis0, 1=grouped rdim, 2=whole-row tile)
inline constexpr const char* kRepeatBwd = R"wgsl(
struct Params {
    in_rows: u32,
    in_cols: u32,
    repeats: u32,
    rdim: u32,
    mode: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.in_rows * params.in_cols;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let r = idx / params.in_cols;
        let c = idx - r * params.in_cols;
        var acc: f32 = 0.0;
        if (params.mode == 0u) {
            for (var t: u32 = 0u; t < params.repeats; t = t + 1u) {
                acc = acc + dy[(t * params.in_rows + r) * params.in_cols + c];
            }
        } else if (params.mode == 1u) {
            let out_c = params.in_cols * params.repeats;
            let b = c / params.rdim;
            let j = c - b * params.rdim;
            for (var t: u32 = 0u; t < params.repeats; t = t + 1u) {
                acc = acc + dy[r * out_c + (b * params.repeats + t) * params.rdim + j];
            }
        } else {
            let out_c = params.in_cols * params.repeats;
            for (var t: u32 = 0u; t < params.repeats; t = t + 1u) {
                acc = acc + dy[r * out_c + t * params.in_cols + c];
            }
        }
        dx[idx] = acc;
        idx = idx + stride;
    }
}
)wgsl";

// Spatial 2D Backward (atomic-free gather per input pixel):
//   mode 0 = avg_pool2d, mode 1 = max_pool2d, mode 2 = upsample2d
inline constexpr const char* kSpatial2DBwd = R"wgsl(
struct Params {
    N: u32,
    H_in: u32,
    W_in: u32,
    C: u32,
    H_out: u32,
    W_out: u32,
    KH: u32,
    KW: u32,
    stride: u32,
    padding: u32,
    scale_factor: u32,
    mode: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.N * params.H_in * params.W_in * params.C;
    let stride_g = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let ch = idx % params.C;
        var tmp = idx / params.C;
        let iw = tmp % params.W_in;
        tmp = tmp / params.W_in;
        let ih = tmp % params.H_in;
        let n = tmp / params.H_in;

        var acc: f32 = 0.0;
        if (params.mode == 2u) {
            let sf = max(1u, params.scale_factor);
            for (var ky: u32 = 0u; ky < sf; ky = ky + 1u) {
                let oh = ih * sf + ky;
                if (oh >= params.H_out) { continue; }
                for (var kx: u32 = 0u; kx < sf; kx = kx + 1u) {
                    let ow = iw * sf + kx;
                    if (ow >= params.W_out) { continue; }
                    acc = acc + dy[((n * params.H_out + oh) * params.W_out + ow) * params.C + ch];
                }
            }
        } else {
            let st = i32(max(1u, params.stride));
            let pad = i32(params.padding);
            let kh = i32(params.KH);
            let kw = i32(params.KW);
            let h_num = i32(ih) + pad;
            let w_num = i32(iw) + pad;
            let oh_lo = select(0, (h_num - kh + st) / st, h_num >= kh);
            let oh_hi = min(i32(params.H_out) - 1, h_num / st);
            let ow_lo = select(0, (w_num - kw + st) / st, w_num >= kw);
            let ow_hi = min(i32(params.W_out) - 1, w_num / st);

            for (var oh: i32 = oh_lo; oh <= oh_hi; oh = oh + 1) {
                let h_start = oh * st - pad;
                for (var ow: i32 = ow_lo; ow <= ow_hi; ow = ow + 1) {
                    let w_start = ow * st - pad;
                    let gval = dy[((n * params.H_out + u32(oh)) * params.W_out + u32(ow)) * params.C + ch];
                    if (params.mode == 0u) {
                        let h0 = max(0, h_start);
                        let h1 = min(i32(params.H_in), h_start + kh);
                        let w0 = max(0, w_start);
                        let w1 = min(i32(params.W_in), w_start + kw);
                        let cnt = max(0, h1 - h0) * max(0, w1 - w0);
                        if (cnt > 0) {
                            acc = acc + gval / f32(cnt);
                        }
                    } else {
                        var best_v: f32 = -3.4028234e38;
                        var best_ih: i32 = -1;
                        var best_iw: i32 = -1;
                        for (var ky: i32 = 0; ky < kh; ky = ky + 1) {
                            let y_in = h_start + ky;
                            if (y_in < 0 || y_in >= i32(params.H_in)) { continue; }
                            for (var kx: i32 = 0; kx < kw; kx = kx + 1) {
                                let x_in = w_start + kx;
                                if (x_in < 0 || x_in >= i32(params.W_in)) { continue; }
                                let xv = x[((n * params.H_in + u32(y_in)) * params.W_in + u32(x_in)) * params.C + ch];
                                if (best_ih < 0 || xv > best_v) {
                                    best_v = xv;
                                    best_ih = y_in;
                                    best_iw = x_in;
                                }
                            }
                        }
                        if (best_ih == i32(ih) && best_iw == i32(iw)) {
                            acc = acc + gval;
                        }
                    }
                }
            }
        }
        dx[idx] = acc;
        idx = idx + stride_g;
    }
}
)wgsl";

// GroupNorm Backward dX + saves per-(n, g) (mean, inv_std) into stats[N * G * 2] for O(N*S) dW/dB
inline constexpr const char* kGroupNormBwdDx = R"wgsl(
struct Params {
    N: u32,
    C: u32,
    spatial: u32,
    num_groups: u32,
    has_weight: u32,
    has_bias: u32,
    eps: f32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
@group(0) @binding(5) var<storage, read_write> stats: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.y;
    let g = wg.x;
    let cpg = params.C / max(1u, params.num_groups);
    let g_elems = params.spatial * cpg;
    let c_start = g * cpg;
    let n_row_base = n * params.spatial;

    var sum: f32 = 0.0;
    var i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        sum = sum + x[(n_row_base + s) * params.C + c_start + ci];
        i = i + 256u;
    }
    smem[lid.x] = sum;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { smem[lid.x] = smem[lid.x] + smem[lid.x + st]; }
        workgroupBarrier();
    }
    let mean = smem[0] / f32(max(1u, g_elems));
    workgroupBarrier();

    var vsum: f32 = 0.0;
    i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        let d = x[(n_row_base + s) * params.C + c_start + ci] - mean;
        vsum = fma(d, d, vsum);
        i = i + 256u;
    }
    smem[lid.x] = vsum;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { smem[lid.x] = smem[lid.x] + smem[lid.x + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem[0] / f32(max(1u, g_elems)) + params.eps);
    if (lid.x == 0u) {
        let sidx = (n * params.num_groups + g) * 2u;
        stats[sidx] = mean;
        stats[sidx + 1u] = inv_std;
    }
    workgroupBarrier();

    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        let ch = c_start + ci;
        let off = (n_row_base + s) * params.C + ch;
        let wi = select(1.0, w[ch], params.has_weight != 0u);
        let gv = dy[off] * wi;
        let xhat = (x[off] - mean) * inv_std;
        s1 = s1 + gv;
        s2 = fma(gv, xhat, s2);
        i = i + 256u;
    }
    smem[lid.x] = s1;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { smem[lid.x] = smem[lid.x] + smem[lid.x + st]; }
        workgroupBarrier();
    }
    let mean_g = smem[0] / f32(max(1u, g_elems));
    workgroupBarrier();

    smem[lid.x] = s2;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { smem[lid.x] = smem[lid.x] + smem[lid.x + st]; }
        workgroupBarrier();
    }
    let mean_gx = smem[0] / f32(max(1u, g_elems));

    i = lid.x;
    while (i < g_elems) {
        let s = i / cpg;
        let ci = i - s * cpg;
        let ch = c_start + ci;
        let off = (n_row_base + s) * params.C + ch;
        let wi = select(1.0, w[ch], params.has_weight != 0u);
        let gv = dy[off] * wi;
        let xhat = (x[off] - mean) * inv_std;
        dx[off] = (gv - mean_g - xhat * mean_gx) * inv_std;
        i = i + 256u;
    }
}
)wgsl";

// GroupNorm Backward dW & dB using stats[N * G * 2]
inline constexpr const char* kGroupNormBwdDwDb = R"wgsl(
struct Params {
    N: u32,
    C: u32,
    spatial: u32,
    num_groups: u32,
    has_weight: u32,
    has_bias: u32,
    acc_w: u32,
    acc_b: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read> stats: array<f32>;
@group(0) @binding(4) var<storage, read_write> dw: array<f32>;
@group(0) @binding(5) var<storage, read_write> db: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let cpg = max(1u, params.C / max(1u, params.num_groups));
    let stride = num_wg.x * 256u;
    var ch = gid.x;
    while (ch < params.C) {
        let g = ch / cpg;
        var acc_w: f32 = 0.0;
        var acc_b: f32 = 0.0;
        for (var n: u32 = 0u; n < params.N; n = n + 1u) {
            let sidx = (n * params.num_groups + g) * 2u;
            let mean = stats[sidx];
            let inv_std = stats[sidx + 1u];
            let n_base = n * params.spatial;
            for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
                let off = (n_base + s) * params.C + ch;
                let gv = dy[off];
                let xhat = (x[off] - mean) * inv_std;
                acc_w = fma(gv, xhat, acc_w);
                acc_b = acc_b + gv;
            }
        }
        if (params.has_weight != 0u) {
            dw[ch] = select(acc_w, dw[ch] + acc_w, params.acc_w != 0u);
        }
        if (params.has_bias != 0u) {
            db[ch] = select(acc_b, db[ch] + acc_b, params.acc_b != 0u);
        }
        ch = ch + stride;
    }
}
)wgsl";

// Conv1D Backward dX (atomic-free gather per input (tin, cin))
inline constexpr const char* kConv1DBwdDx = R"wgsl(
struct Params {
    L_in: u32,
    C_in: u32,
    L_out: u32,
    C_out: u32,
    K: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    w_cin: u32,
    has_bias: u32,
    accumulate: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.L_in * params.C_in;
    let stride_g = num_wg.x * 256u;
    let groups = max(1u, params.groups);
    let cin_g = max(1u, params.C_in / groups);
    let cout_g = max(1u, params.C_out / groups);
    let c_lim = min(params.w_cin, cin_g);

    var idx = gid.x;
    while (idx < total) {
        let cin = idx % params.C_in;
        let tin = idx / params.C_in;
        let g = min(groups - 1u, cin / cin_g);
        let ci = cin - g * cin_g;
        let oc_start = g * cout_g;
        let oc_end = select(min(params.C_out, (g + 1u) * cout_g), params.C_out, g + 1u == groups);

        var acc: f32 = 0.0;
        if (ci < c_lim) {
            for (var ki: u32 = 0u; ki < params.K; ki = ki + 1u) {
                let num = i32(tin) + i32(params.padding) - i32(ki * params.dilation);
                if (num < 0 || (num % i32(params.stride)) != 0) { continue; }
                let t = u32(num / i32(params.stride));
                if (t >= params.L_out) { continue; }
                for (var oc: u32 = oc_start; oc < oc_end; oc = oc + 1u) {
                    acc = fma(dy[t * params.C_out + oc], w[(oc * params.K + ki) * params.w_cin + ci], acc);
                }
            }
        }
        dx[idx] = acc;
        idx = idx + stride_g;
    }
}
)wgsl";

// Conv1D Backward dW (atomic-free per weight element (oc, ki, ci))
inline constexpr const char* kConv1DBwdDw = R"wgsl(
struct Params {
    L_in: u32,
    C_in: u32,
    L_out: u32,
    C_out: u32,
    K: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    w_cin: u32,
    has_bias: u32,
    accumulate: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.C_out * params.K * params.w_cin;
    let stride_g = num_wg.x * 256u;
    let groups = max(1u, params.groups);
    let cin_g = max(1u, params.C_in / groups);
    let cout_g = max(1u, params.C_out / groups);
    let c_lim = min(params.w_cin, cin_g);

    var idx = gid.x;
    while (idx < total) {
        let ci = idx % params.w_cin;
        var tmp = idx / params.w_cin;
        let ki = tmp % params.K;
        let oc = tmp / params.K;
        let g = min(groups - 1u, oc / cout_g);

        var acc: f32 = 0.0;
        if (ci < c_lim) {
            for (var t: u32 = 0u; t < params.L_out; t = t + 1u) {
                let tin = i32(t * params.stride + ki * params.dilation) - i32(params.padding);
                if (tin < 0 || u32(tin) >= params.L_in) { continue; }
                acc = fma(dy[t * params.C_out + oc], x[u32(tin) * params.C_in + g * cin_g + ci], acc);
            }
        }
        dw[idx] = select(acc, dw[idx] + acc, params.accumulate != 0u);
        idx = idx + stride_g;
    }
}
)wgsl";

// Conv2D Backward dX (atomic-free gather per input (n, ih, iw, cin))
inline constexpr const char* kConv2DBwdDx = R"wgsl(
struct Params {
    N: u32,
    H_in: u32,
    W_in: u32,
    C_in: u32,
    H_out: u32,
    W_out: u32,
    C_out: u32,
    KH: u32,
    KW: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    w_cin: u32,
    has_bias: u32,
    accumulate: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.N * params.H_in * params.W_in * params.C_in;
    let stride_g = num_wg.x * 256u;
    let groups = max(1u, params.groups);
    let cin_g = max(1u, params.C_in / groups);
    let cout_g = max(1u, params.C_out / groups);
    let c_lim = min(params.w_cin, cin_g);

    var idx = gid.x;
    while (idx < total) {
        let cin = idx % params.C_in;
        var tmp = idx / params.C_in;
        let iw = tmp % params.W_in;
        tmp = tmp / params.W_in;
        let ih = tmp % params.H_in;
        let n = tmp / params.H_in;

        let g = min(groups - 1u, cin / cin_g);
        let ci = cin - g * cin_g;
        let oc_start = g * cout_g;
        let oc_end = select(min(params.C_out, (g + 1u) * cout_g), params.C_out, g + 1u == groups);

        var acc: f32 = 0.0;
        if (ci < c_lim) {
            for (var kh: u32 = 0u; kh < params.KH; kh = kh + 1u) {
                let nh = i32(ih) + i32(params.padding) - i32(kh * params.dilation);
                if (nh < 0 || (nh % i32(params.stride)) != 0) { continue; }
                let oh = u32(nh / i32(params.stride));
                if (oh >= params.H_out) { continue; }
                for (var kw: u32 = 0u; kw < params.KW; kw = kw + 1u) {
                    let nw = i32(iw) + i32(params.padding) - i32(kw * params.dilation);
                    if (nw < 0 || (nw % i32(params.stride)) != 0) { continue; }
                    let ow = u32(nw / i32(params.stride));
                    if (ow >= params.W_out) { continue; }
                    let dy_base = ((n * params.H_out + oh) * params.W_out + ow) * params.C_out;
                    let k_off = (kh * params.KW + kw) * params.w_cin + ci;
                    let w_stride = params.KH * params.KW * params.w_cin;
                    for (var oc: u32 = oc_start; oc < oc_end; oc = oc + 1u) {
                        acc = fma(dy[dy_base + oc], w[oc * w_stride + k_off], acc);
                    }
                }
            }
        }
        dx[idx] = acc;
        idx = idx + stride_g;
    }
}
)wgsl";

// Conv2D Backward dW (atomic-free per weight element (oc, kh, kw, ci))
inline constexpr const char* kConv2DBwdDw = R"wgsl(
struct Params {
    N: u32,
    H_in: u32,
    W_in: u32,
    C_in: u32,
    H_out: u32,
    W_out: u32,
    C_out: u32,
    KH: u32,
    KW: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    w_cin: u32,
    has_bias: u32,
    accumulate: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.C_out * params.KH * params.KW * params.w_cin;
    let stride_g = num_wg.x * 256u;
    let groups = max(1u, params.groups);
    let cin_g = max(1u, params.C_in / groups);
    let cout_g = max(1u, params.C_out / groups);
    let c_lim = min(params.w_cin, cin_g);

    var idx = gid.x;
    while (idx < total) {
        let ci = idx % params.w_cin;
        var tmp = idx / params.w_cin;
        let kw = tmp % params.KW;
        tmp = tmp / params.KW;
        let kh = tmp % params.KH;
        let oc = tmp / params.KH;
        let g = min(groups - 1u, oc / cout_g);

        var acc: f32 = 0.0;
        if (ci < c_lim) {
            let x_ch = g * cin_g + ci;
            for (var n: u32 = 0u; n < params.N; n = n + 1u) {
                for (var oh: u32 = 0u; oh < params.H_out; oh = oh + 1u) {
                    let ih = i32(oh * params.stride + kh * params.dilation) - i32(params.padding);
                    if (ih < 0 || u32(ih) >= params.H_in) { continue; }
                    for (var ow: u32 = 0u; ow < params.W_out; ow = ow + 1u) {
                        let iw = i32(ow * params.stride + kw * params.dilation) - i32(params.padding);
                        if (iw < 0 || u32(iw) >= params.W_in) { continue; }
                        let dy_idx = ((n * params.H_out + oh) * params.W_out + ow) * params.C_out + oc;
                        let x_idx  = ((n * params.H_in + u32(ih)) * params.W_in + u32(iw)) * params.C_in + x_ch;
                        acc = fma(dy[dy_idx], x[x_idx], acc);
                    }
                }
            }
        }
        dw[idx] = select(acc, dw[idx] + acc, params.accumulate != 0u);
        idx = idx + stride_g;
    }
}
)wgsl";

// Partial L2 norm squared reduction for gradient clipping
inline constexpr const char* kGradNormSq = R"wgsl(
struct Params {
    n: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial_out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = wg.x * 256u + lid.x;
    var acc: f32 = 0.0;
    while (i < params.n) {
        let v = g[i];
        acc = fma(v, v, acc);
        i = i + stride;
    }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partial_out[wg.x] = smem[0];
    }
}
)wgsl";

// AdamW optimizer step on GPU (decoupled weight decay, bias correction bc1/bc2, grad_scale)
inline constexpr const char* kAdamW = R"wgsl(
struct Params {
    n: u32,
    pad0: u32,
    lr: f32,
    weight_decay: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    grad_scale: f32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        let g = grad[i] * params.grad_scale;
        let w_dec = w[i] * (1.0 - params.lr * params.weight_decay);
        let mi = params.beta1 * m[i] + (1.0 - params.beta1) * g;
        let vi = params.beta2 * v[i] + (1.0 - params.beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        let mhat = mi / params.bc1;
        let vhat = vi / params.bc2;
        w[i] = w_dec - params.lr * mhat / (sqrt(vhat) + params.eps);
        i = i + stride;
    }
}
)wgsl";

// SGD optimizer step on GPU (with optional momentum & weight decay)
inline constexpr const char* kSgd = R"wgsl(
struct Params {
    n: u32,
    use_momentum: u32,
    lr: f32,
    weight_decay: f32,
    momentum: f32,
    grad_scale: f32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> vel: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        let g = grad[i] * params.grad_scale + params.weight_decay * w[i];
        if (params.use_momentum != 0u) {
            let v_new = params.momentum * vel[i] + g;
            vel[i] = v_new;
            w[i] = w[i] - params.lr * v_new;
        } else {
            w[i] = w[i] - params.lr * g;
        }
        i = i + stride;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 10. PHASE 3A: @optimize(<moe_fn>) TOPK & TOKEN-BUCKETED GROUPED GEMM SHADERS
// ----------------------------------------------------------------------------

// Per-row Top-K selection with deterministic smaller-index tie-breaking + optional norm + scale.
// Supports arbitrary E and K <= 64. 100% uniform workgroupBarrier() control flow.
inline constexpr const char* kTopK = R"wgsl(
struct Params {
    rows: u32,
    E: u32,
    K: u32,
    norm_topk: u32,
    routed_scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_probs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_idx: array<f32>;

var<workgroup> smem_val: array<f32, 64>;
var<workgroup> smem_idx: array<u32, 64>;
var<workgroup> smem_sel_val: array<f32, 64>;
var<workgroup> smem_sel_idx: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x;
    let E = params.E;
    let K = min(params.K, 64u);
    let row_off = r * E;

    for (var k: u32 = 0u; k < K; k = k + 1u) {
        var best_v: f32 = -3.4028234e38;
        var best_e: u32 = 0xFFFFFFFFu;
        var e: u32 = lid.x;
        while (e < E) {
            var already = false;
            for (var p: u32 = 0u; p < k; p = p + 1u) {
                if (smem_sel_idx[p] == e) { already = true; }
            }
            if (!already) {
                let v = scores[row_off + e];
                if (best_e == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            e = e + 64u;
        }
        smem_val[lid.x] = best_v;
        smem_idx[lid.x] = best_e;
        workgroupBarrier();

        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (lid.x < s) {
                let va = smem_val[lid.x];
                let ia = smem_idx[lid.x];
                let vb = smem_val[lid.x + s];
                let ib = smem_idx[lid.x + s];
                let take_b = (ib != 0xFFFFFFFFu) &&
                             ((ia == 0xFFFFFFFFu) || (vb > va) || (vb == va && ib < ia));
                if (take_b) {
                    smem_val[lid.x] = vb;
                    smem_idx[lid.x] = ib;
                }
            }
            workgroupBarrier();
        }
        if (lid.x == 0u) {
            smem_sel_val[k] = select(smem_val[0], 0.0, smem_idx[0] == 0xFFFFFFFFu);
            smem_sel_idx[k] = select(smem_idx[0], 0u, smem_idx[0] == 0xFFFFFFFFu);
        }
        workgroupBarrier();
    }

    var sum_v: f32 = 0.0;
    for (var k: u32 = 0u; k < K; k = k + 1u) {
        sum_v = sum_v + smem_sel_val[k];
    }
    if (lid.x < K) {
        var w = smem_sel_val[lid.x];
        if (params.norm_topk != 0u) {
            w = select(1.0 / f32(max(1u, K)), w / sum_v, sum_v > 1.0e-12);
        }
        out_probs[r * K + lid.x] = w * params.routed_scale;
        out_idx[r * K + lid.x]   = f32(smem_sel_idx[lid.x]);
    }
}
)wgsl";

// Unscheduled Reference MoE Stage 1: per (t, k, ff) Gate + Up + Activation -> h_tmp[T*K, FF]
inline constexpr const char* kMoeRefStage1 = R"wgsl(
struct Params {
    T: u32,
    D: u32,
    FF: u32,
    E: u32,
    K: u32,
    act_mode: u32,
    gate_gguf: u32,
    up_gguf: u32,
    packed_gu: u32,
    has_up: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> idx_f: array<f32>;
@group(0) @binding(3) var<storage, read> w_gate: array<f32>;
@group(0) @binding(4) var<storage, read> w_up: array<f32>;
@group(0) @binding(5) var<storage, read_write> h_tmp: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ff = gid.x;
    let k  = gid.y;
    let t  = gid.z;
    if (ff >= params.FF || k >= params.K || t >= params.T) { return; }

    let raw_e = i32(round(idx_f[t * params.K + k]));
    let e = u32(clamp(raw_e, 0, max(0, i32(params.E) - 1)));
    let x_base = t * params.D;
    let stride_ff = select(params.FF, params.FF * 2u, params.packed_gu != 0u);

    var acc_g: f32 = 0.0;
    if (params.gate_gguf != 0u) {
        let g_base = (e * stride_ff + ff) * params.D;
        for (var i: u32 = 0u; i < params.D; i = i + 1u) {
            acc_g = fma(x[x_base + i], w_gate[g_base + i], acc_g);
        }
    } else {
        let g_base = ff * params.D * params.E + e;
        for (var i: u32 = 0u; i < params.D; i = i + 1u) {
            acc_g = fma(x[x_base + i], w_gate[g_base + i * params.E], acc_g);
        }
    }

    var acc_u: f32 = 1.0;
    if (params.act_mode <= 1u && params.has_up != 0u) {
        acc_u = 0.0;
        let off_ff = select(ff, params.FF + ff, params.packed_gu != 0u);
        if (params.up_gguf != 0u) {
            let u_base = (e * stride_ff + off_ff) * params.D;
            for (var i: u32 = 0u; i < params.D; i = i + 1u) {
                acc_u = fma(x[x_base + i], w_up[u_base + i], acc_u);
            }
        } else {
            let u_base = off_ff * params.D * params.E + e;
            for (var i: u32 = 0u; i < params.D; i = i + 1u) {
                acc_u = fma(x[x_base + i], w_up[u_base + i * params.E], acc_u);
            }
        }
    }

    var hv: f32 = 0.0;
    if (params.act_mode == 0u) {
        hv = (acc_g / (1.0 + exp(-clamp(acc_g, -80.0, 80.0)))) * acc_u;
    } else if (params.act_mode == 1u) {
        let gc = 0.7978845608 * (acc_g + 0.044715 * acc_g * acc_g * acc_g);
        hv = (0.5 * acc_g * (1.0 + tanh(clamp(gc, -15.0, 15.0)))) * acc_u;
    } else if (params.act_mode == 2u) {
        let gc = 0.7978845608 * (acc_g + 0.044715 * acc_g * acc_g * acc_g);
        hv = 0.5 * acc_g * (1.0 + tanh(clamp(gc, -15.0, 15.0)));
    } else {
        hv = max(acc_g, 0.0);
    }
    h_tmp[(t * params.K + k) * params.FF + ff] = hv;
}
)wgsl";

// Unscheduled Reference MoE Stage 2: Down projection + weighted combine across K experts -> out[T, D]
inline constexpr const char* kMoeRefDownCombine = R"wgsl(
struct Params {
    T: u32,
    D: u32,
    FF: u32,
    E: u32,
    K: u32,
    down_gguf: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> h_tmp: array<f32>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> idx_f: array<f32>;
@group(0) @binding(4) var<storage, read> w_down: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let t = gid.y;
    if (d >= params.D || t >= params.T) { return; }

    var sum_y: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        let raw_e = i32(round(idx_f[t * params.K + k]));
        let e = u32(clamp(raw_e, 0, max(0, i32(params.E) - 1)));
        let w = probs[t * params.K + k];
        let h_base = (t * params.K + k) * params.FF;

        var dot: f32 = 0.0;
        if (params.down_gguf != 0u) {
            let d_base = (e * params.D + d) * params.FF;
            for (var f: u32 = 0u; f < params.FF; f = f + 1u) {
                dot = fma(h_tmp[h_base + f], w_down[d_base + f], dot);
            }
        } else {
            let d_base = d * params.FF * params.E + e;
            for (var f: u32 = 0u; f < params.FF; f = f + 1u) {
                dot = fma(h_tmp[h_base + f], w_down[d_base + f * params.E], dot);
            }
        }
        sum_y = fma(w, dot, sum_y);
    }
    out_buf[t * params.D + d] = sum_y;
}
)wgsl";

// @optimize(moe) GPU Bucket Planner: Zero-readback histogram + tile_align(block_m) bucket packing
inline constexpr const char* kMoeBuildBuckets = R"wgsl(
struct Params {
    T: u32,
    K: u32,
    E: u32,
    block_m: u32,
    max_tiles: u32,
    max_m_padded: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> idx_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> meta_counts: array<u32>; // [0..E): count, [E..2E): cursor
@group(0) @binding(3) var<storage, read_write> tile_expert: array<u32>; // [max_tiles]
@group(0) @binding(4) var<storage, read_write> bucket_tok: array<i32>;  // [max_m_padded]
@group(0) @binding(5) var<storage, read_write> inv_pos: array<u32>;     // [T * K]

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) { return; }
    let E = params.E;
    let total_assign = params.T * params.K;
    for (var e: u32 = 0u; e < E; e = e + 1u) {
        meta_counts[e] = 0u;
    }
    for (var ti: u32 = 0u; ti < params.max_tiles; ti = ti + 1u) {
        tile_expert[ti] = 0xFFFFFFFFu;
    }
    for (var m: u32 = 0u; m < params.max_m_padded; m = m + 1u) {
        bucket_tok[m] = -1;
    }
    for (var a: u32 = 0u; a < total_assign; a = a + 1u) {
        let raw_e = i32(round(idx_f[a]));
        let e = u32(clamp(raw_e, 0, max(0, i32(E) - 1)));
        meta_counts[e] = meta_counts[e] + 1u;
    }
    var cur_tile: u32 = 0u;
    for (var e: u32 = 0u; e < E; e = e + 1u) {
        let c = meta_counts[e];
        meta_counts[E + e] = cur_tile * params.block_m;
        if (c > 0u) {
            let nt = (c + params.block_m - 1u) / params.block_m;
            for (var t_off: u32 = 0u; t_off < nt; t_off = t_off + 1u) {
                if (cur_tile < params.max_tiles) {
                    tile_expert[cur_tile] = e;
                }
                cur_tile = cur_tile + 1u;
            }
        }
    }
    for (var t: u32 = 0u; t < params.T; t = t + 1u) {
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            let a = t * params.K + k;
            let raw_e = i32(round(idx_f[a]));
            let e = u32(clamp(raw_e, 0, max(0, i32(E) - 1)));
            let pos = meta_counts[E + e];
            meta_counts[E + e] = pos + 1u;
            if (pos < params.max_m_padded) {
                bucket_tok[pos] = i32(t);
            }
            inv_pos[a] = pos;
        }
    }
}
)wgsl";

// @optimize(moe) Gather token hidden rows into tile-aligned bucket matrix X_bucket[max_m_padded, D]
inline constexpr const char* kMoeGather = R"wgsl(
struct Params {
    max_m_padded: u32,
    D: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> bucket_tok: array<i32>;
@group(0) @binding(3) var<storage, read_write> x_bucket: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.max_m_padded * params.D;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let m = idx / params.D;
        let d = idx - m * params.D;
        let tok = bucket_tok[m];
        if (tok >= 0) {
            x_bucket[idx] = x[u32(tok) * params.D + d];
        } else {
            x_bucket[idx] = 0.0;
        }
        idx = idx + stride;
    }
}
)wgsl";

// @optimize(moe) Tiled 16x16 Grouped GEMM Stage 1: Fused Gate + Up + Activation over tile-aligned buckets
// Grid: (ceil(FF/16), ceil(block_m/16), max_tiles). Strictly uniform workgroupBarrier() control flow!
inline constexpr const char* kMoeGroupedGemmGateUpAct = R"wgsl(
struct Params {
    D: u32,
    FF: u32,
    E: u32,
    block_m: u32,
    act_mode: u32,
    gate_gguf: u32,
    up_gguf: u32,
    packed_gu: u32,
    has_up: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_bucket: array<f32>;
@group(0) @binding(2) var<storage, read> tile_expert: array<u32>;
@group(0) @binding(3) var<storage, read> w_gate: array<f32>;
@group(0) @binding(4) var<storage, read> w_up: array<f32>;
@group(0) @binding(5) var<storage, read_write> h_bucket: array<f32>;

var<workgroup> tile_x: array<f32, 256>;
var<workgroup> tile_wg: array<f32, 256>;
var<workgroup> tile_wu: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tile_id   = wg.z;
    let raw_e     = tile_expert[tile_id];
    let is_active = raw_e < params.E;
    let e         = select(0u, raw_e, is_active);
    let local_m   = wg.y * 16u + lid.y;
    let global_m  = tile_id * params.block_m + local_m;
    let col       = wg.x * 16u + lid.x;
    let stride_ff = select(params.FF, params.FF * 2u, params.packed_gu != 0u);
    let off_col   = select(col, params.FF + col, params.packed_gu != 0u);

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    let n_k_tiles = (params.D + 15u) / 16u;

    for (var kt: u32 = 0u; kt < n_k_tiles; kt = kt + 1u) {
        let kx = kt * 16u + lid.x;
        let kw = kt * 16u + lid.y;

        var xv: f32 = 0.0;
        if (is_active && local_m < params.block_m && kx < params.D) {
            xv = x_bucket[global_m * params.D + kx];
        }
        tile_x[lid.y * 16u + lid.x] = xv;

        var wgv: f32 = 0.0;
        var wuv: f32 = 0.0;
        if (is_active && col < params.FF && kw < params.D) {
            if (params.gate_gguf != 0u) {
                wgv = w_gate[(e * stride_ff + col) * params.D + kw];
            } else {
                wgv = w_gate[(col * params.D + kw) * params.E + e];
            }
            if (params.act_mode <= 1u && params.has_up != 0u) {
                if (params.up_gguf != 0u) {
                    wuv = w_up[(e * stride_ff + off_col) * params.D + kw];
                } else {
                    wuv = w_up[(off_col * params.D + kw) * params.E + e];
                }
            }
        }
        tile_wg[lid.y * 16u + lid.x] = wgv;
        tile_wu[lid.y * 16u + lid.x] = wuv;
        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let a = tile_x[lid.y * 16u + k];
            acc_g = fma(a, tile_wg[k * 16u + lid.x], acc_g);
            acc_u = fma(a, tile_wu[k * 16u + lid.x], acc_u);
        }
        workgroupBarrier();
    }

    if (is_active && local_m < params.block_m && col < params.FF) {
        let u_eff = select(1.0, acc_u, params.has_up != 0u);
        var hv: f32 = 0.0;
        if (params.act_mode == 0u) {
            hv = (acc_g / (1.0 + exp(-clamp(acc_g, -80.0, 80.0)))) * u_eff;
        } else if (params.act_mode == 1u) {
            let gc = 0.7978845608 * (acc_g + 0.044715 * acc_g * acc_g * acc_g);
            hv = (0.5 * acc_g * (1.0 + tanh(clamp(gc, -15.0, 15.0)))) * u_eff;
        } else if (params.act_mode == 2u) {
            let gc = 0.7978845608 * (acc_g + 0.044715 * acc_g * acc_g * acc_g);
            hv = 0.5 * acc_g * (1.0 + tanh(clamp(gc, -15.0, 15.0)));
        } else {
            hv = max(acc_g, 0.0);
        }
        h_bucket[global_m * params.FF + col] = hv;
    }
}
)wgsl";

// @optimize(moe) Tiled 16x16 Grouped GEMM Stage 2: Down Projection over tile-aligned buckets
// Grid: (ceil(D/16), ceil(block_m/16), max_tiles).
inline constexpr const char* kMoeGroupedGemmDown = R"wgsl(
struct Params {
    D: u32,
    FF: u32,
    E: u32,
    block_m: u32,
    down_gguf: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> h_bucket: array<f32>;
@group(0) @binding(2) var<storage, read> tile_expert: array<u32>;
@group(0) @binding(3) var<storage, read> w_down: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_bucket: array<f32>;

var<workgroup> tile_h: array<f32, 256>;
var<workgroup> tile_wd: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tile_id   = wg.z;
    let raw_e     = tile_expert[tile_id];
    let is_active = raw_e < params.E;
    let e         = select(0u, raw_e, is_active);
    let local_m   = wg.y * 16u + lid.y;
    let global_m  = tile_id * params.block_m + local_m;
    let col       = wg.x * 16u + lid.x;

    var acc: f32 = 0.0;
    let n_k_tiles = (params.FF + 15u) / 16u;

    for (var kt: u32 = 0u; kt < n_k_tiles; kt = kt + 1u) {
        let kh = kt * 16u + lid.x;
        let kw = kt * 16u + lid.y;

        var hv: f32 = 0.0;
        if (is_active && local_m < params.block_m && kh < params.FF) {
            hv = h_bucket[global_m * params.FF + kh];
        }
        tile_h[lid.y * 16u + lid.x] = hv;

        var wdv: f32 = 0.0;
        if (is_active && col < params.D && kw < params.FF) {
            if (params.down_gguf != 0u) {
                wdv = w_down[(e * params.D + col) * params.FF + kw];
            } else {
                wdv = w_down[(col * params.FF + kw) * params.E + e];
            }
        }
        tile_wd[lid.y * 16u + lid.x] = wdv;
        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = fma(tile_h[lid.y * 16u + k], tile_wd[k * 16u + lid.x], acc);
        }
        workgroupBarrier();
    }

    if (is_active && local_m < params.block_m && col < params.D) {
        y_bucket[global_m * params.D + col] = acc;
    }
}
)wgsl";

// @optimize(moe) Weighted Gather-Reduce Combine Epilogue: out[t, d] = sum_k probs[t, k] * Y_bucket[inv_pos[t*K+k], d]
inline constexpr const char* kMoeWeightedCombine = R"wgsl(
struct Params {
    T: u32,
    D: u32,
    K: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> y_bucket: array<f32>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> inv_pos: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.T * params.D;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let t = idx / params.D;
        let d = idx - t * params.D;
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            let a = t * params.K + k;
            let pos = inv_pos[a];
            acc = fma(probs[a], y_bucket[pos * params.D + d], acc);
        }
        out_buf[idx] = acc;
        idx = idx + stride;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// 11. PHASE 3B: @optimize(forward) RAGGED BATCHING & PAGED ATTENTION SHADERS
// ----------------------------------------------------------------------------

// Explicit-pos_ids Ragged RoPE (each flattened token t uses pos_ids[t])
inline constexpr const char* kRopeRagged = R"wgsl(
struct Params {
    L: u32,
    n_head: u32,
    head_dim: u32,
    rope_dim: u32,
    interleaved: u32,
    has_freqs: u32,
    freqs_len: u32,
    pad0: u32,
    freq_base: f32,
    freq_scale: f32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;
@group(0) @binding(3) var<storage, read> pos_ids: array<i32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let half_hd = params.head_dim >> 1u;
    let half_rope = params.rope_dim >> 1u;
    let total = params.L * params.n_head * half_hd;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let i = idx % half_hd;
        let tmp = idx / half_hd;
        let h = tmp % params.n_head;
        let t = tmp / params.n_head;
        let row_base = (t * params.n_head + h) * params.head_dim;

        if (i < half_rope) {
            let pos = f32(pos_ids[t]) * params.freq_scale;
            var freq = pow(params.freq_base, -2.0 * f32(i) / f32(params.rope_dim));
            if (params.has_freqs != 0u && i < params.freqs_len) {
                let fv = freqs[i];
                if (fv != 0.0) { freq = freq / fv; }
            }
            let ang = pos * freq;
            let cs = cos(ang);
            let sn = sin(ang);
            if (params.interleaved != 0u) {
                let x0 = x[row_base + 2u * i];
                let x1 = x[row_base + 2u * i + 1u];
                y[row_base + 2u * i]      = x0 * cs - x1 * sn;
                y[row_base + 2u * i + 1u] = x0 * sn + x1 * cs;
            } else {
                let x0 = x[row_base + i];
                let x1 = x[row_base + i + half_rope];
                y[row_base + i]             = x0 * cs - x1 * sn;
                y[row_base + i + half_rope] = x0 * sn + x1 * cs;
            }
        } else {
            let d0 = params.rope_dim + (i - half_rope) * 2u;
            y[row_base + d0]      = x[row_base + d0];
            y[row_base + d0 + 1u] = x[row_base + d0 + 1u];
        }
        idx = idx + stride;
    }
}
)wgsl";

// Paged KV Scatter: scatters flattened [T_total, D] KV rows into [num_pages, page_size, D] via page_table
inline constexpr const char* kPagedKvScatter = R"wgsl(
struct Params {
    T_total: u32,
    D: u32,
    page_size: u32,
    max_pages_per_seq: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> pos_ids: array<i32>;
@group(0) @binding(3) var<storage, read> seq_ids: array<i32>;
@group(0) @binding(4) var<storage, read> page_table: array<i32>;
@group(0) @binding(5) var<storage, read_write> paged_kv: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.T_total * params.D;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let t = idx / params.D;
        let d = idx - t * params.D;
        let b = u32(seq_ids[t]);
        let pos = u32(pos_ids[t]);
        let lp = pos / params.page_size;
        let off = pos - lp * params.page_size;
        let phys = u32(page_table[b * params.max_pages_per_seq + lp]);
        let dst_row = phys * params.page_size + off;
        paged_kv[dst_row * params.D + d] = src[idx];
        idx = idx + stride;
    }
}
)wgsl";

// Varlen Ragged Paged GQA Attention (supports mixed prefill+decode, Radix shared pages, Append & Ring windows!)
// 7 storage bindings (strictly within WebGPU's 8-storage-buffer limit), strictly uniform workgroupBarrier().
inline constexpr const char* kVarlenPagedGqaAttention = R"wgsl(
struct Params {
    T_total: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    page_size: u32,
    max_pages_per_seq: u32,
    window: u32,
    pad0: u32,
    scale: f32,
    softcap: f32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> paged_k: array<f32>;
@group(0) @binding(3) var<storage, read> paged_v: array<f32>;
@group(0) @binding(4) var<storage, read> pos_ids: array<i32>;
@group(0) @binding(5) var<storage, read> seq_ids: array<i32>;
@group(0) @binding(6) var<storage, read> page_table: array<i32>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<f32>;

var<workgroup> smem_dot: array<f32, 64>;
var<workgroup> smem_ctrl: array<f32, 4>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    let hd = params.head_dim;
    let q_cols = params.n_head * hd;
    let kv_cols = params.n_head_kv * hd;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let kvh = h / grp;
    let q_base = t * q_cols + h * hd;

    let b = u32(seq_ids[t]);
    let q_pos = u32(pos_ids[t]);
    let k_end = q_pos + 1u;
    var k_start: u32 = 0u;
    if (params.window > 0u && k_end > params.window) {
        k_start = k_end - params.window;
    }

    var acc: array<f32, 16>;
    for (var r: u32 = 0u; r < 16u; r = r + 1u) { acc[r] = 0.0; }

    var m_cur: f32 = -1.0e30;
    var l_cur: f32 = 0.0;

    // Note: in WGSL uniformity analysis, k_start and k_end derive from storage buffers, so we
    // drive the loop via uniform workgroup-shared broadcast or avoid storage-dependent loop bounds?
    // Wait: every thread in the workgroup reads the SAME t=wg.y -> identical b, k_start, k_end;
    // however Naga/Tint uniformity treats storage loads as non-uniform! To satisfy strict WGSL
    // uniformity analysis without error, read uniform params.pad0=max_k_steps across the batch
    // and gate work inside the loop with `if (j < k_end)` while keeping workgroupBarrier() unconditional!
    let max_steps = params.pad0;
    for (var step: u32 = 0u; step < max_steps; step = step + 1u) {
        let j = k_start + step;
        let valid_j = j < k_end;
        let safe_j = select(k_start, j, valid_j);
        let lp = safe_j / params.page_size;
        let off = safe_j - lp * params.page_size;
        let phys = u32(page_table[b * params.max_pages_per_seq + lp]);
        let kv_row = phys * params.page_size + off;
        let k_base = kv_row * kv_cols + kvh * hd;

        var partial: f32 = 0.0;
        var d = lid.x;
        while (d < hd) {
            partial = fma(q[q_base + d], paged_k[k_base + d], partial);
            d = d + 64u;
        }
        smem_dot[lid.x] = select(0.0, partial, valid_j);
        workgroupBarrier();
        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (lid.x < s) { smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + s]; }
            workgroupBarrier();
        }
        if (lid.x == 0u) {
            if (valid_j) {
                var score = smem_dot[0] * params.scale;
                if (params.softcap > 0.0) {
                    score = params.softcap * tanh(score / params.softcap);
                }
                let m_new = max(m_cur, score);
                let alpha = select(exp(m_cur - m_new), 0.0, l_cur == 0.0);
                let p = exp(score - m_new);
                let l_new = l_cur * alpha + p;
                smem_ctrl[0] = alpha;
                smem_ctrl[1] = p;
                smem_ctrl[2] = l_new;
                smem_ctrl[3] = m_new;
                m_cur = m_new;
                l_cur = l_new;
            } else {
                smem_ctrl[0] = 1.0;
                smem_ctrl[1] = 0.0;
                smem_ctrl[2] = l_cur;
                smem_ctrl[3] = m_cur;
            }
        }
        workgroupBarrier();

        let alpha = smem_ctrl[0];
        let p = smem_ctrl[1];
        let v_base = kv_row * kv_cols + kvh * hd;
        for (var r: u32 = 0u; r < 16u; r = r + 1u) {
            let dim = lid.x + r * 64u;
            if (dim < hd) {
                acc[r] = fma(p, paged_v[v_base + dim], acc[r] * alpha);
            }
        }
        workgroupBarrier();
    }

    let inv_l = select(0.0, 1.0 / max(smem_ctrl[2], 1.0e-30), smem_ctrl[2] > 0.0);
    let out_base = t * q_cols + h * hd;
    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
        let dim = lid.x + r * 64u;
        if (dim < hd) {
            out_buf[out_base + dim] = acc[r] * inv_l;
        }
    }
}
)wgsl";

// SlotState Write: per-sequence isolated state write into [max_concurrent_seqs, state_len, D]
inline constexpr const char* kSlotStateWrite = R"wgsl(
struct Params {
    B: u32,
    state_len: u32,
    D: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> cu_seqlens: array<i32>;
@group(0) @binding(3) var<storage, read> state_slots: array<i32>;
@group(0) @binding(4) var<storage, read_write> slot_bank: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.B * params.state_len * params.D;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let d = idx % params.D;
        let tmp = idx / params.D;
        let r = tmp % params.state_len;
        let b = tmp / params.state_len;
        let t0 = cu_seqlens[b];
        let t1 = cu_seqlens[b + 1u];
        let seq_len = t1 - t0;
        let slot = state_slots[b];
        if (slot >= 0 && seq_len > 0) {
            let copy_rows = min(u32(seq_len), params.state_len);
            if (r < copy_rows) {
                let src_t = u32(t1) - copy_rows + r;
                let dst_idx = (u32(slot) * params.state_len + r) * params.D + d;
                slot_bank[dst_idx] = src[src_t * params.D + d];
            }
        }
        idx = idx + stride;
    }
}
)wgsl";

} // namespace llmoo::wgpu_shaders
