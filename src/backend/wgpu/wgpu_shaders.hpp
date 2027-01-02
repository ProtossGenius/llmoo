#pragma once

// ============================================================================
// Shared WGSL 1.0 Compute Shaders for llmoo WebGPU Backend
// 100% identical across Native (wgpu-native Metal/Vulkan/DX12) & Browser WASM!
// Rules enforced:
// - Pure core WGSL 1.0 (zero required extensions; FTZ-safe IEEE-754 FP16 unpack/pack)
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
    extra0: u32,
    extra1: u32,
    pad0: u32, // row_start
    pad1: u32, // row_count (0 = full table)
    pad2: u32,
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
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    out_buf[t * params.D + c] = w[tok * params.D + c];
}
)wgsl";

inline constexpr const char* kEmbeddingF16 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_u32: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let elem = tok * params.D + c;
    let pair = unpack_f16x2_ieee(w_u32[elem >> 1u]);
    out_buf[t * params.D + c] = select(pair.x, pair.y, (elem & 1u) != 0u);
}
)wgsl";

inline constexpr const char* kEmbeddingBF16 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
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
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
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
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
}
fn u8_f32_s(b: u32) -> f32 {
    return f32((b & 0xFFu) ^ 0x80u) - 128.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_blk = params.D >> 5u;
    let b = c >> 5u;
    let l = c & 31u;
    let bp = (tok * n_blk + b) * 34u;
    let d = rd_f16(bp);
    let q = u8_f32_s(rd_u8(bp + 2u + l));
    out_buf[t * params.D + c] = d * q;
}
)wgsl";

inline constexpr const char* kEmbeddingQ4_0 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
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
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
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
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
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
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
}
fn u8_f32_s(b: u32) -> f32 {
    return f32((b & 0xFFu) ^ 0x80u) - 128.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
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
    let sc = u8_f32_s(rd_u8(sc_off + is_idx + qgrp * 2u));
    out_buf[t * params.D + c] = d * sc * f32(q);
}
)wgsl";

inline constexpr const char* kEmbeddingQ5_K = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32,
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_raw: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn rd_u8(off: u32) -> u32 {
    return (w_raw[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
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
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_sb = params.D >> 8u;
    let sb = c >> 8u;
    let rem = c & 255u;
    let g = rem >> 6u;
    let sub = (rem >> 5u) & 1u;
    let l = rem & 31u;
    let sub_idx = 2u * g + sub;
    let bp = (tok * n_sb + sb) * 176u;
    let d = rd_f16(bp);
    let dmin = rd_f16(bp + 2u);
    let sm = get_scale_min_k4(sub_idx, bp + 4u);
    let qh_b = rd_u8(bp + 16u + l);
    let byte_v = rd_u8(bp + 48u + g * 32u + l);
    let q_lo = select(byte_v >> 4u, byte_v & 0xFu, sub == 0u);
    let q = q_lo | (((qh_b >> sub_idx) & 1u) << 4u);
    out_buf[t * params.D + c] = d * f32(sm.x) * f32(q) - dmin * f32(sm.y);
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

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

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
            let p = unpack_f16x2_ieee(w_u32[e >> 1u]);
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
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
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
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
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
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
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
fn f16_to_f32_ieee(h_in: u32) -> f32 {
    let h = h_in & 0xFFFFu;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    let ne = select(e + 112u, 255u, e == 31u);
    let nf = bitcast<f32>(s | (ne << 23u) | (m << 13u));
    let sf = bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == 0u);
}
fn rd_f16(off: u32) -> f32 {
    let lo = rd_u8(off);
    let hi = rd_u8(off + 1u);
    return f16_to_f32_ieee(lo | (hi << 8u));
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
    if (lid.x < 32u) {
        smem[lid.x] = smem[lid.x] + smem[lid.x + 32u] + smem[lid.x + 64u] + smem[lid.x + 96u]
                    + smem[lid.x + 128u] + smem[lid.x + 160u] + smem[lid.x + 192u] + smem[lid.x + 224u];
    }
    workgroupBarrier();
    var total_ss: f32 = 0.0;
    for (var k: u32 = 0u; k < 32u; k = k + 4u) {
        total_ss = total_ss + smem[k] + smem[k + 1u] + smem[k + 2u] + smem[k + 3u];
    }
    let inv_rms = inverseSqrt(total_ss / f32(gdim) + params.eps);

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
            var freq = exp(-2.0 * f32(i) / f32(params.rope_dim) * log(params.freq_base));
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
            if (t + rlen >= params.L) {
                let pos = (params.n_past + t) % rlen;
                cache_buf[pos * params.D + d] = src[idx];
            }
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
            case 20u: {
                let z = abs(v) * 0.7071067811865475;
                let t = 1.0 / (1.0 + 0.3275911 * z);
                let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
                let e = (1.0 - poly * exp(-z * z)) * select(-1.0, 1.0, v >= 0.0);
                r = 0.5 * v * (1.0 + e);
            }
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
            var freq = exp(-2.0 * f32(j) / f32(max(1u, axis_dims)) * log(params.freq_base));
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
    head_dim: u32,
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
        if (params.head_dim > 0u) {
            let h = c / params.head_dim;
            let e = c - h * params.head_dim;
            let hb = base + h * (3u * params.head_dim);
            q_out[i] = src[hb + e];
            k_out[i] = src[hb + params.head_dim + e];
            v_out[i] = src[hb + 2u * params.head_dim + e];
        } else {
            q_out[i] = src[base + c];
            k_out[i] = src[base + params.d + c];
            v_out[i] = src[base + 2u * params.d + c];
        }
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
    if (lid.x < 32u) {
        smem[lid.x] = smem[lid.x] + smem[lid.x + 32u] + smem[lid.x + 64u] + smem[lid.x + 96u]
                    + smem[lid.x + 128u] + smem[lid.x + 160u] + smem[lid.x + 192u] + smem[lid.x + 224u];
    }
    workgroupBarrier();
    var total_ss: f32 = 0.0;
    for (var k: u32 = 0u; k < 32u; k = k + 4u) {
        total_ss = total_ss + smem[k] + smem[k + 1u] + smem[k + 2u] + smem[k + 3u];
    }
    let inv_rms = inverseSqrt(total_ss / f32(gdim) + params.eps);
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
            var freq = exp(-2.0 * f32(i) / f32(params.rope_dim) * log(params.freq_base));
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

// ============================================================================
// HIGH-PERFORMANCE CORE WGSL 1.0 KERNELS (Apple M5 Max & Browser WebGPU)
// Rules strictly enforced:
// - Pure core WGSL 1.0 (zero required extensions)
// - Every shader uses <= 8 storage bindings (WebGPU browser default limit)
// - Every shader uses <= 16,384 bytes var<workgroup> & <= 256 invocations
// - Every workgroupBarrier() strictly in uniform control flow
// ============================================================================

// ----------------------------------------------------------------------------
// A1. Split-Layout Quantized & MLX Affine Embeddings
// ----------------------------------------------------------------------------

// Split Q8_0 Embedding: w_qs [N * (D/32) * 2 vec4<u32>], w_scales [N * row_sc_u32 u32]
// Storage bindings: 4 (<= 8)
inline constexpr const char* kEmbeddingQ8_0Split = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32, // row_sc_u32
    extra1: u32,
    pad0: u32, // row_start
    pad1: u32, // row_count (0 = full table)
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let b = c >> 5u;
    let sc_word = w_scales[tok * params.extra0 + (b >> 1u)];
    let sc_pair = unpack_f16x2_ieee(sc_word);
    let d = select(sc_pair.x, sc_pair.y, (b & 1u) != 0u);
    let elem = tok * params.D + c;
    let word = w_qs[elem >> 2u];
    let b_u8 = (word >> ((elem & 3u) * 8u)) & 0xFFu;
    let q = f32(b_u8 ^ 0x80u) - 128.0;
    out_buf[t * params.D + c] = d * q;
}
)wgsl";

// Split Q4_0 Embedding: w_qs [N * (D/32) * 4 u32], w_scales [N * row_sc_u32 u32]
// Storage bindings: 4 (<= 8)
inline constexpr const char* kEmbeddingQ4_0Split = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32, // row_sc_u32
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_blk = params.D >> 5u;
    let b = c >> 5u;
    let l = c & 31u;
    let sc_word = w_scales[tok * params.extra0 + (b >> 1u)];
    let sc_pair = unpack_f16x2_ieee(sc_word);
    let d = select(sc_pair.x, sc_pair.y, (b & 1u) != 0u);
    let blk_u32 = (tok * n_blk + b) * 4u;
    let byte_idx = l & 15u;
    let word = w_qs[blk_u32 + (byte_idx >> 2u)];
    let byte_v = (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
    let q = select(byte_v >> 4u, byte_v & 0xFu, l < 16u);
    out_buf[t * params.D + c] = d * (f32(q) - 8.0);
}
)wgsl";

// Split Q5_0 Embedding: w_qs [N * n_blk * 4 u32], w_meta [N * row_meta_u32 u32]
// w_meta row layout: [0..n_blk-1] = qh u32 per block; [n_blk..row_meta-1] = packed f16 d pairs
// Storage bindings: 4 (<= 8)
inline constexpr const char* kEmbeddingQ5_0Split = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32, // row_meta_u32 = n_blk + ((n_blk + 1) / 2)
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_meta: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_blk = params.D >> 5u;
    let b = c >> 5u;
    let l = c & 31u;
    let meta_base = tok * params.extra0;
    let qh = w_meta[meta_base + b];
    let sc_word = w_meta[meta_base + n_blk + (b >> 1u)];
    let sc_pair = unpack_f16x2_ieee(sc_word);
    let d = select(sc_pair.x, sc_pair.y, (b & 1u) != 0u);
    let blk_u32 = (tok * n_blk + b) * 4u;
    let byte_idx = l & 15u;
    let word = w_qs[blk_u32 + (byte_idx >> 2u)];
    let byte_v = (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
    let q_lo = select(byte_v >> 4u, byte_v & 0xFu, l < 16u);
    let q = q_lo | (((qh >> l) & 1u) << 4u);
    out_buf[t * params.D + c] = d * (f32(q) - 16.0);
}
)wgsl";

// Split Q6_K Embedding: w_qs [N * n_sb * 13 vec4<u32> = 52 u32], w_scales [N * row_sc_u32 u32]
// Storage bindings: 4 (<= 8)
inline constexpr const char* kEmbeddingQ6_KSplit = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32, // row_sc_u32
    extra1: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn rd_qs_u8(byte_off: u32) -> u32 {
    return (w_qs[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
fn u8_f32_s(b: u32) -> f32 {
    return f32((b & 0xFFu) ^ 0x80u) - 128.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_sb = params.D >> 8u;
    let sb = c >> 8u;
    let rem = c & 255u;
    let n = rem >> 7u;
    let r128 = rem & 127u;
    let qgrp = r128 >> 5u;
    let l = r128 & 31u;
    let bp = (tok * n_sb + sb) * 208u;
    let ql_off = bp + n * 64u;
    let qh_off = bp + 128u + n * 32u;
    let sc_off = bp + 192u + n * 8u;
    let d_word = w_scales[tok * params.extra0 + (sb >> 1u)];
    let d_pair = unpack_f16x2_ieee(d_word);
    let d = select(d_pair.x, d_pair.y, (sb & 1u) != 0u);
    let is_idx = l >> 4u;
    let qh = rd_qs_u8(qh_off + l);
    var q: i32 = 0;
    if (qgrp == 0u) {
        q = i32((rd_qs_u8(ql_off + l) & 0xFu) | (((qh >> 0u) & 3u) << 4u)) - 32;
    } else if (qgrp == 1u) {
        q = i32((rd_qs_u8(ql_off + l + 32u) & 0xFu) | (((qh >> 2u) & 3u) << 4u)) - 32;
    } else if (qgrp == 2u) {
        q = i32((rd_qs_u8(ql_off + l) >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
    } else {
        q = i32((rd_qs_u8(ql_off + l + 32u) >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
    }
    let sc = u8_f32_s(rd_qs_u8(sc_off + is_idx + qgrp * 2u));
    out_buf[t * params.D + c] = d * sc * f32(q);
}
)wgsl";

// MLX Affine 4-bit / 8-bit Embedding: w = q * scale + bias
// extra0 = group_size; extra1 = (row_sc_u32 << 2u) | (bits_is_4 << 1u) | scale_is_bf16
// Storage bindings: 5 (<= 8)
inline constexpr const char* kEmbeddingMlxAffine = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    vocab_size: u32,
    extra0: u32, // group_size
    extra1: u32, // (row_sc_u32 << 2u) | (bits_is_4 << 1u) | scale_is_bf16
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> w_biases: array<u32>;
@group(0) @binding(4) var<storage, read> tokens: array<i32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let gs = max(1u, params.extra0);
    let row_sc_u32 = params.extra1 >> 2u;
    let is_4bit = ((params.extra1 >> 1u) & 1u) != 0u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let g = c / gs;
    let sc_idx = tok * row_sc_u32 + (g >> 1u);
    let g_hi = (g & 1u) != 0u;
    let sc = rd_half(w_scales[sc_idx], g_hi, is_bf16);
    let bi = rd_half(w_biases[sc_idx], g_hi, is_bf16);
    var q: u32 = 0u;
    if (is_4bit) {
        let u32_per_row = params.D >> 3u;
        let word = w_qs[tok * u32_per_row + (c >> 3u)];
        q = (word >> ((c & 7u) * 4u)) & 0xFu;
    } else {
        let u32_per_row = params.D >> 2u;
        let word = w_qs[tok * u32_per_row + (c >> 2u)];
        q = (word >> ((c & 3u) * 8u)) & 0xFFu;
    }
    out_buf[t * params.D + c] = fma(f32(q), sc, bi);
}
)wgsl";

// ----------------------------------------------------------------------------
// A2. Fused Residual Add + RMSNorm (writes BOTH out_res = a + b and out_norm = rmsnorm(a + b, w))
// Storage bindings: 5 (<= 8), shared memory: 1,024 B (<= 16 KB)
// ----------------------------------------------------------------------------
inline constexpr const char* kFusedResidualRmsNorm = R"wgsl(
struct Params {
    rows: u32,
    cols: u32,
    has_weight: u32,
    add_one: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_res: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_norm: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let cols = params.cols;
    let base = row * cols;

    var ss: f32 = 0.0;
    var i = lid.x;
    while (i < cols) {
        let v = a[base + i] + b[base + i];
        out_res[base + i] = v;
        ss = fma(v, v, ss);
        i = i + 256u;
    }
    smem[lid.x] = ss;
    workgroupBarrier();
    if (lid.x < 32u) {
        var s: f32 = smem[lid.x] + smem[lid.x + 32u] + smem[lid.x + 64u] + smem[lid.x + 96u]
                   + smem[lid.x + 128u] + smem[lid.x + 160u] + smem[lid.x + 192u] + smem[lid.x + 224u];
        smem[lid.x] = s;
    }
    workgroupBarrier();
    var total_ss: f32 = 0.0;
    for (var k: u32 = 0u; k < 32u; k = k + 4u) {
        total_ss = total_ss + smem[k] + smem[k + 1u] + smem[k + 2u] + smem[k + 3u];
    }
    let inv_rms = inverseSqrt(total_ss / f32(cols) + params.eps);

    i = lid.x;
    while (i < cols) {
        var val = out_res[base + i] * inv_rms;
        if (params.has_weight != 0u) {
            let wk = w[i];
            val = val * select(wk, 1.0 + wk, params.add_one != 0u);
        }
        out_norm[base + i] = val;
        i = i + 256u;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// A3. F16 KV Cache Write & Fused RoPE + Cache Write (F32 & F16)
// ----------------------------------------------------------------------------

// F16 Cache Write: packs 2 consecutive f32 elements into 1 u32 via pack2x16float (D must be even)
// Storage bindings: 2 (<= 8)
inline constexpr const char* kCacheWriteF16 = R"wgsl(
struct Params {
    L: u32,
    D: u32,
    n_past: u32,
    cache_len: u32,
    mode: u32,     // 0=Append, 1=Ring
    ring_len: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> cache_u32: array<u32>;

fn pack_f16x2_safe(v: vec2<f32>) -> u32 {
    let bits = bitcast<vec2<u32>>(v);
    let abs_b = bits & vec2<u32>(0x7FFFFFFFu);
    let is_nan = abs_b > vec2<u32>(0x7F800000u);
    let is_huge = abs_b >= vec2<u32>(0x477FE000u);
    let clamped = bitcast<vec2<f32>>((bits & vec2<u32>(0x80000000u)) | vec2<u32>(0x477FE000u));
    let clean = select(select(v, clamped, is_huge), vec2<f32>(0.0), is_nan);
    return pack2x16float(clean);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let d_u32 = params.D >> 1u;
    let total = params.L * d_u32;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let t = idx / d_u32;
        let p = idx - t * d_u32;
        let src_base = t * params.D + p * 2u;
        let packed = pack_f16x2_safe(vec2<f32>(src[src_base], src[src_base + 1u]));
        if (params.mode == 0u) {
            let pos = params.n_past + t;
            if (pos < params.cache_len) {
                cache_u32[pos * d_u32 + p] = packed;
            }
        } else {
            let rlen = max(1u, select(params.cache_len, params.ring_len, params.ring_len > 0u));
            if (t + rlen >= params.L) {
                let pos = (params.n_past + t) % rlen;
                cache_u32[pos * d_u32 + p] = packed;
            }
        }
        idx = idx + stride;
    }
}
)wgsl";

// Fused RoPE + F32 Cache Write (Append / Ring) in 1 dispatch!
// Storage bindings: 3 (<= 8)
inline constexpr const char* kRopeCacheF32 = R"wgsl(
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
    cache_len: u32,
    cache_mode: u32, // 0=Append, 1=Ring
    ring_len: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;
@group(0) @binding(3) var<storage, read_write> cache_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let half_hd = params.head_dim >> 1u;
    let half_rope = params.rope_dim >> 1u;
    let D = params.n_head * params.head_dim;
    let total = params.L * params.n_head * half_hd;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let i = idx % half_hd;
        let tmp = idx / half_hd;
        let h = tmp % params.n_head;
        let t = tmp / params.n_head;
        let src_base = (t * params.n_head + h) * params.head_dim;
        var dst_pos = params.n_past + t;
        var in_bounds = true;
        if (params.cache_mode == 0u) {
            in_bounds = dst_pos < params.cache_len;
        } else {
            let rlen = max(1u, select(params.cache_len, params.ring_len, params.ring_len > 0u));
            in_bounds = (t + rlen >= params.L);
            dst_pos = dst_pos % rlen;
        }
        if (in_bounds) {
            let dst_base = dst_pos * D + h * params.head_dim;
            if (i < half_rope) {
                let pos = f32(params.n_past + t) * params.freq_scale;
                var freq = exp(-2.0 * f32(i) / f32(params.rope_dim) * log(params.freq_base));
                if (params.has_freqs != 0u && i < params.freqs_len) {
                    let fv = freqs[i];
                    if (fv != 0.0) { freq = freq / fv; }
                }
                let ang = pos * freq;
                let cs = cos(ang);
                let sn = sin(ang);
                if (params.interleaved != 0u) {
                    let x0 = x[src_base + 2u * i];
                    let x1 = x[src_base + 2u * i + 1u];
                    cache_buf[dst_base + 2u * i]      = x0 * cs - x1 * sn;
                    cache_buf[dst_base + 2u * i + 1u] = x0 * sn + x1 * cs;
                } else {
                    let x0 = x[src_base + i];
                    let x1 = x[src_base + i + half_rope];
                    cache_buf[dst_base + i]             = x0 * cs - x1 * sn;
                    cache_buf[dst_base + i + half_rope] = x0 * sn + x1 * cs;
                }
            } else {
                let d0 = params.rope_dim + (i - half_rope) * 2u;
                cache_buf[dst_base + d0]      = x[src_base + d0];
                cache_buf[dst_base + d0 + 1u] = x[src_base + d0 + 1u];
            }
        }
        idx = idx + stride;
    }
}
)wgsl";

// Fused RoPE + F16 Cache Write (Append / Ring) in 1 dispatch with zero race conditions!
// Requires head_dim % 4 == 0 and rope_dim % 4 == 0 (all real LLMs: 64, 128, 256).
// Storage bindings: 3 (<= 8)
inline constexpr const char* kRopeCacheF16 = R"wgsl(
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
    cache_len: u32,
    cache_mode: u32, // 0=Append, 1=Ring
    ring_len: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;
@group(0) @binding(3) var<storage, read_write> cache_u32: array<u32>;

fn pack_f16x2_safe(v: vec2<f32>) -> u32 {
    let bits = bitcast<vec2<u32>>(v);
    let abs_b = bits & vec2<u32>(0x7FFFFFFFu);
    let is_nan = abs_b > vec2<u32>(0x7F800000u);
    let is_huge = abs_b >= vec2<u32>(0x477FE000u);
    let clamped = bitcast<vec2<f32>>((bits & vec2<u32>(0x80000000u)) | vec2<u32>(0x477FE000u));
    let clean = select(select(v, clamped, is_huge), vec2<f32>(0.0), is_nan);
    return pack2x16float(clean);
}

fn calc_freq(i: u32) -> f32 {
    var freq = exp(-2.0 * f32(i) / f32(params.rope_dim) * log(params.freq_base));
    if (params.has_freqs != 0u && i < params.freqs_len) {
        let fv = freqs[i];
        if (fv != 0.0) { freq = freq / fv; }
    }
    return freq;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let q_hd = params.head_dim >> 2u;   // number of 4-element groups per head
    let q_rope = params.rope_dim >> 2u;
    let half_rope = params.rope_dim >> 1u;
    let d_u32 = (params.n_head * params.head_dim) >> 1u;
    let hd_u32 = params.head_dim >> 1u;
    let total = params.L * params.n_head * q_hd;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let p = idx % q_hd;
        let tmp = idx / q_hd;
        let h = tmp % params.n_head;
        let t = tmp / params.n_head;
        let src_base = (t * params.n_head + h) * params.head_dim;
        var dst_pos = params.n_past + t;
        var in_bounds = true;
        if (params.cache_mode == 0u) {
            in_bounds = dst_pos < params.cache_len;
        } else {
            let rlen = max(1u, select(params.cache_len, params.ring_len, params.ring_len > 0u));
            in_bounds = (t + rlen >= params.L);
            dst_pos = dst_pos % rlen;
        }
        if (in_bounds) {
            let dst_u32_base = dst_pos * d_u32 + h * hd_u32;
            if (p < q_rope) {
                let pos = f32(params.n_past + t) * params.freq_scale;
                let i0 = p * 2u;
                let i1 = i0 + 1u;
                let ang0 = pos * calc_freq(i0);
                let ang1 = pos * calc_freq(i1);
                let c0 = cos(ang0); let s0 = sin(ang0);
                let c1 = cos(ang1); let s1 = sin(ang1);
                if (params.interleaved != 0u) {
                    let a0 = x[src_base + 2u * i0];
                    let b0 = x[src_base + 2u * i0 + 1u];
                    let a1 = x[src_base + 2u * i1];
                    let b1 = x[src_base + 2u * i1 + 1u];
                    cache_u32[dst_u32_base + i0] = pack_f16x2_safe(vec2<f32>(a0 * c0 - b0 * s0, a0 * s0 + b0 * c0));
                    cache_u32[dst_u32_base + i1] = pack_f16x2_safe(vec2<f32>(a1 * c1 - b1 * s1, a1 * s1 + b1 * c1));
                } else {
                    let a0 = x[src_base + i0];
                    let b0 = x[src_base + i0 + half_rope];
                    let a1 = x[src_base + i1];
                    let b1 = x[src_base + i1 + half_rope];
                    let y_lo0 = a0 * c0 - b0 * s0;
                    let y_hi0 = a0 * s0 + b0 * c0;
                    let y_lo1 = a1 * c1 - b1 * s1;
                    let y_hi1 = a1 * s1 + b1 * c1;
                    cache_u32[dst_u32_base + p]                = pack_f16x2_safe(vec2<f32>(y_lo0, y_lo1));
                    cache_u32[dst_u32_base + q_rope + p]       = pack_f16x2_safe(vec2<f32>(y_hi0, y_hi1));
                }
            } else {
                let d0 = params.rope_dim + (p - q_rope) * 4u;
                let u_off = d0 >> 1u;
                cache_u32[dst_u32_base + u_off]      = pack_f16x2_safe(vec2<f32>(x[src_base + d0],      x[src_base + d0 + 1u]));
                cache_u32[dst_u32_base + u_off + 1u] = pack_f16x2_safe(vec2<f32>(x[src_base + d0 + 2u], x[src_base + d0 + 3u]));
            }
        }
        idx = idx + stride;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// A4. Cached-Q Low-Barrier Multi-Key Parallel Flash Attention (F32 & F16 KV Cache)
// - Caches Q[0..head_dim) in var<workgroup> sq ONCE before key loop
// - Processes 32 keys in parallel per tile (4 threads/key, vec4 dot products)
// - Only 3 workgroupBarrier()s per 32 keys (74x fewer barriers than old kAttention!)
// - Shared memory: 1,792 bytes (<= 16 KB), workgroup_size: 128, storage bindings: 4
// - Supports head_dim <= 256 and (head_dim % 4 == 0)
// ----------------------------------------------------------------------------

inline constexpr const char* kAttentionFastF32 = R"wgsl(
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
@group(0) @binding(2) var<storage, read> k_buf: array<f32>;
@group(0) @binding(3) var<storage, read> v_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> sq: array<f32, 256>;
var<workgroup> smem_part: array<f32, 128>;
var<workgroup> smem_scores: array<f32, 32>;
var<workgroup> smem_p: array<f32, 32>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    let hd = params.head_dim;
    let hd_v4 = hd >> 2u;
    let q_cols = params.n_head * hd;
    let kv_cols = params.n_head_kv * hd;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let kvh = h / grp;
    let q_base = t * q_cols + h * hd;

    // 1. Cache Q[0..hd) into workgroup memory ONCE
    var d_ld = lid.x;
    while (d_ld < hd) {
        sq[d_ld] = q[q_base + d_ld];
        d_ld = d_ld + 128u;
    }
    workgroupBarrier();

    var k_start: u32 = 0u;
    var k_end: u32 = params.Lk;
    if (params.attn_mode == 0u) {
        let q_pos = params.n_past + t;
        k_end = min(params.Lk, q_pos + 1u);
        if (params.ring_len > 0u && k_end > params.ring_len) {
            k_start = k_end - params.ring_len;
        }
    }

    let safe_ring = max(1u, params.ring_len);
    let k_local = lid.x >> 2u; // 0..31
    let lane = lid.x & 3u;     // 0..3

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var m_cur: f32 = -1.0e30;
    var l_cur: f32 = 0.0;

    for (var jb: u32 = k_start; jb < k_end; jb = jb + 32u) {
        let j = jb + k_local;
        var psum: f32 = 0.0;
        if (j < k_end) {
            let slot_j = select(j, j % safe_ring, params.attn_mode == 0u && params.ring_len > 0u);
            let k_base = slot_j * kv_cols + kvh * hd;
            var v = lane;
            while (v < hd_v4) {
                let d0 = v * 4u;
                let qv = vec4<f32>(sq[d0], sq[d0 + 1u], sq[d0 + 2u], sq[d0 + 3u]);
                let kv = vec4<f32>(k_buf[k_base + d0], k_buf[k_base + d0 + 1u],
                                   k_buf[k_base + d0 + 2u], k_buf[k_base + d0 + 3u]);
                psum = psum + dot(qv, kv);
                v = v + 4u;
            }
        }
        smem_part[lid.x] = psum;
        workgroupBarrier();

        if (lid.x < 32u) {
            let jj = jb + lid.x;
            if (jj < k_end) {
                let b4 = lid.x * 4u;
                var sc = (smem_part[b4] + smem_part[b4 + 1u] + smem_part[b4 + 2u] + smem_part[b4 + 3u]) * params.scale;
                if (params.softcap > 0.0) {
                    sc = params.softcap * tanh(sc / params.softcap);
                }
                smem_scores[lid.x] = sc;
            } else {
                smem_scores[lid.x] = -1.0e30;
            }
        }
        workgroupBarrier();

        var tile_max: f32 = -1.0e30;
        for (var kk: u32 = 0u; kk < 32u; kk = kk + 4u) {
            let m0 = max(smem_scores[kk], smem_scores[kk + 1u]);
            let m1 = max(smem_scores[kk + 2u], smem_scores[kk + 3u]);
            tile_max = max(tile_max, max(m0, m1));
        }
        let m_new = max(m_cur, tile_max);
        let alpha = select(exp(m_cur - m_new), 0.0, l_cur == 0.0);

        if (lid.x < 32u) {
            let valid_k = (jb + lid.x) < k_end;
            smem_p[lid.x] = select(0.0, exp(smem_scores[lid.x] - m_new), valid_k);
        }
        workgroupBarrier();

        acc0 = acc0 * alpha;
        acc1 = acc1 * alpha;
        var tile_l: f32 = 0.0;
        let k_cnt = min(32u, k_end - jb);
        for (var kk: u32 = 0u; kk < k_cnt; kk = kk + 1u) {
            let p = smem_p[kk];
            tile_l = tile_l + p;
            let jj = jb + kk;
            let slot_j = select(jj, jj % safe_ring, params.attn_mode == 0u && params.ring_len > 0u);
            let v_base = slot_j * kv_cols + kvh * hd;
            if (lid.x < hd) {
                acc0 = fma(p, v_buf[v_base + lid.x], acc0);
            }
            if (lid.x + 128u < hd) {
                acc1 = fma(p, v_buf[v_base + lid.x + 128u], acc1);
            }
        }
        m_cur = m_new;
        l_cur = l_cur * alpha + tile_l;
    }

    let inv_l = select(0.0, 1.0 / max(l_cur, 1.0e-30), k_end > k_start && l_cur > 0.0);
    let out_base = t * q_cols + h * hd;
    if (lid.x < hd) {
        out_buf[out_base + lid.x] = acc0 * inv_l;
    }
    if (lid.x + 128u < hd) {
        out_buf[out_base + lid.x + 128u] = acc1 * inv_l;
    }
}
)wgsl";

inline constexpr const char* kAttentionFastF16 = R"wgsl(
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
@group(0) @binding(2) var<storage, read> k_u32: array<u32>;
@group(0) @binding(3) var<storage, read> v_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> sq: array<f32, 256>;
var<workgroup> smem_part: array<f32, 128>;
var<workgroup> smem_scores: array<f32, 32>;
var<workgroup> smem_p: array<f32, 32>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    let hd = params.head_dim;
    let hd_v4 = hd >> 2u;
    let hd_u32 = hd >> 1u;
    let q_cols = params.n_head * hd;
    let kv_u32 = (params.n_head_kv * hd) >> 1u;
    let grp = max(1u, params.n_head / max(1u, params.n_head_kv));
    let kvh = h / grp;
    let q_base = t * q_cols + h * hd;

    var d_ld = lid.x;
    while (d_ld < hd) {
        sq[d_ld] = q[q_base + d_ld];
        d_ld = d_ld + 128u;
    }
    workgroupBarrier();

    var k_start: u32 = 0u;
    var k_end: u32 = params.Lk;
    if (params.attn_mode == 0u) {
        let q_pos = params.n_past + t;
        k_end = min(params.Lk, q_pos + 1u);
        if (params.ring_len > 0u && k_end > params.ring_len) {
            k_start = k_end - params.ring_len;
        }
    }

    let safe_ring = max(1u, params.ring_len);
    let k_local = lid.x >> 2u;
    let lane = lid.x & 3u;
    let d0_hi = (lid.x & 1u) != 0u;
    let d0_u = lid.x >> 1u;
    let d1_u = (lid.x + 128u) >> 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var m_cur: f32 = -1.0e30;
    var l_cur: f32 = 0.0;

    for (var jb: u32 = k_start; jb < k_end; jb = jb + 32u) {
        let j = jb + k_local;
        var psum: f32 = 0.0;
        if (j < k_end) {
            let slot_j = select(j, j % safe_ring, params.attn_mode == 0u && params.ring_len > 0u);
            let k_base = slot_j * kv_u32 + kvh * hd_u32;
            var v = lane;
            while (v < hd_v4) {
                let d0 = v * 4u;
                let qv = vec4<f32>(sq[d0], sq[d0 + 1u], sq[d0 + 2u], sq[d0 + 3u]);
                let p0 = unpack_f16x2_ieee(k_u32[k_base + v * 2u]);
                let p1 = unpack_f16x2_ieee(k_u32[k_base + v * 2u + 1u]);
                psum = psum + dot(qv, vec4<f32>(p0.x, p0.y, p1.x, p1.y));
                v = v + 4u;
            }
        }
        smem_part[lid.x] = psum;
        workgroupBarrier();

        if (lid.x < 32u) {
            let jj = jb + lid.x;
            if (jj < k_end) {
                let b4 = lid.x * 4u;
                var sc = (smem_part[b4] + smem_part[b4 + 1u] + smem_part[b4 + 2u] + smem_part[b4 + 3u]) * params.scale;
                if (params.softcap > 0.0) {
                    sc = params.softcap * tanh(sc / params.softcap);
                }
                smem_scores[lid.x] = sc;
            } else {
                smem_scores[lid.x] = -1.0e30;
            }
        }
        workgroupBarrier();

        var tile_max: f32 = -1.0e30;
        for (var kk: u32 = 0u; kk < 32u; kk = kk + 4u) {
            let m0 = max(smem_scores[kk], smem_scores[kk + 1u]);
            let m1 = max(smem_scores[kk + 2u], smem_scores[kk + 3u]);
            tile_max = max(tile_max, max(m0, m1));
        }
        let m_new = max(m_cur, tile_max);
        let alpha = select(exp(m_cur - m_new), 0.0, l_cur == 0.0);

        if (lid.x < 32u) {
            let valid_k = (jb + lid.x) < k_end;
            smem_p[lid.x] = select(0.0, exp(smem_scores[lid.x] - m_new), valid_k);
        }
        workgroupBarrier();

        acc0 = acc0 * alpha;
        acc1 = acc1 * alpha;
        var tile_l: f32 = 0.0;
        let k_cnt = min(32u, k_end - jb);
        for (var kk: u32 = 0u; kk < k_cnt; kk = kk + 1u) {
            let p = smem_p[kk];
            tile_l = tile_l + p;
            let jj = jb + kk;
            let slot_j = select(jj, jj % safe_ring, params.attn_mode == 0u && params.ring_len > 0u);
            let v_base = slot_j * kv_u32 + kvh * hd_u32;
            if (lid.x < hd) {
                let vp0 = unpack_f16x2_ieee(v_u32[v_base + d0_u]);
                acc0 = fma(p, select(vp0.x, vp0.y, d0_hi), acc0);
            }
            if (lid.x + 128u < hd) {
                let vp1 = unpack_f16x2_ieee(v_u32[v_base + d1_u]);
                acc1 = fma(p, select(vp1.x, vp1.y, d0_hi), acc1);
            }
        }
        m_cur = m_new;
        l_cur = l_cur * alpha + tile_l;
    }

    let inv_l = select(0.0, 1.0 / max(l_cur, 1.0e-30), k_end > k_start && l_cur > 0.0);
    let out_base = t * q_cols + h * hd;
    if (lid.x < hd) {
        out_buf[out_base + lid.x] = acc0 * inv_l;
    }
    if (lid.x + 128u < hd) {
        out_buf[out_base + lid.x + 128u] = acc1 * inv_l;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// A5. Fast 2-Stage Parallel Argmax (saturates all GPU cores on 128K-152K vocab!)
// ----------------------------------------------------------------------------
inline constexpr const char* kArgmaxStage1 = R"wgsl(
struct Params {
    offset: u32,
    len: u32,
    n_wg: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> part_val: array<f32>;
@group(0) @binding(3) var<storage, read_write> part_idx: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let stride = params.n_wg * 256u;
    var best_v: f32 = -3.4028234e38;
    var best_i: u32 = 0u;
    var i = wg.x * 256u + lid.x;
    while (i < params.len) {
        let v = x[params.offset + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
        i = i + stride;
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
        part_val[wg.x] = smem_val[0];
        part_idx[wg.x] = smem_idx[0];
    }
}
)wgsl";

inline constexpr const char* kArgmaxStage2 = R"wgsl(
struct Params {
    offset: u32,
    len: u32,
    n_wg: u32,
    pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> part_val: array<f32>;
@group(0) @binding(2) var<storage, read> part_idx: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_idx: array<i32>;

var<workgroup> smem_val: array<f32, 64>;
var<workgroup> smem_idx: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x < params.n_wg) {
        smem_val[lid.x] = part_val[lid.x];
        smem_idx[lid.x] = part_idx[lid.x];
    } else {
        smem_val[lid.x] = -3.4028234e38;
        smem_idx[lid.x] = 0xFFFFFFFFu;
    }
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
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

// Split [M, Nq + Nk + Nv] into yq[M, Nq], yk[M, Nk], yv[M, Nv]
// Storage bindings: 4 (<= 8)
inline constexpr const char* kSplit3 = R"wgsl(
struct Params {
    M: u32,
    Nq: u32,
    Nk: u32,
    Nv: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> yq: array<f32>;
@group(0) @binding(3) var<storage, read_write> yk: array<f32>;
@group(0) @binding(4) var<storage, read_write> yv: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let Ntot = params.Nq + params.Nk + params.Nv;
    let total = params.M * Ntot;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let m = i / Ntot;
        let c = i - m * Ntot;
        let v = src[i];
        if (c < params.Nq) {
            yq[m * params.Nq + c] = v;
        } else if (c < params.Nq + params.Nk) {
            yk[m * params.Nk + (c - params.Nq)] = v;
        } else {
            yv[m * params.Nv + (c - params.Nq - params.Nk)] = v;
        }
        i = i + stride;
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// B1. Multi-Row Vectorized vec4<u32> Decode GEMV (M = 1..3) + Bias/Residual Epilogue
// - @workgroup_size(32, 2) = 64 threads, 8 output rows per workgroup (4 rows/thread)
// - Loads x ONCE into registers, reuses across 4 rows (4x less x bandwidth)
// - 100% 128-bit coalesced vec4<u32> / vec4<f32> loads across SIMDgroup (512B/burst)
// - ONLY 1 workgroupBarrier() per 8 output rows! Shared memory: 1,056 B (<= 16 KB)
// ----------------------------------------------------------------------------

// F32 Vectorized Multi-Row GEMV (requires K % 4 == 0, transpose_b == 1)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemvF32Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let k_v4 = params.K >> 2u;
    let x_base = m * k_v4;

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * k_v4;
        let w1 = r1 * k_v4;
        let w2 = r2 * k_v4;
        let w3 = r3 * k_v4;
        var v = lx;
        while (v < k_v4) {
            let xv = x[x_base + v];
            acc0 = acc0 + dot(w[w0 + v], xv);
            acc1 = acc1 + dot(w[w1 + v], xv);
            acc2 = acc2 + dot(w[w2 + v], xv);
            acc3 = acc3 + dot(w[w3 + v], xv);
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// F16 Vectorized Multi-Row GEMV (requires K % 8 == 0; 1 vec4<u32> = 8 f16 weights)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemvF16Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn dot_f16_v4(qv: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let p0 = unpack_f16x2_ieee(qv.x);
    let p1 = unpack_f16x2_ieee(qv.y);
    let p2 = unpack_f16x2_ieee(qv.z);
    let p3 = unpack_f16x2_ieee(qv.w);
    return dot(vec4<f32>(p0.x, p0.y, p1.x, p1.y), x0) + dot(vec4<f32>(p2.x, p2.y, p3.x, p3.y), x1);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 3u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4;
        let w1 = r1 * n_v4;
        let w2 = r2 * n_v4;
        let w3 = r3 * n_v4;
        var v = lx;
        while (v < n_v4) {
            let xv0 = x[x_base + v * 2u];
            let xv1 = x[x_base + v * 2u + 1u];
            acc0 = acc0 + dot_f16_v4(w[w0 + v], xv0, xv1);
            acc1 = acc1 + dot_f16_v4(w[w1 + v], xv0, xv1);
            acc2 = acc2 + dot_f16_v4(w[w2 + v], xv0, xv1);
            acc3 = acc3 + dot_f16_v4(w[w3 + v], xv0, xv1);
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// BF16 Vectorized Multi-Row GEMV (requires K % 8 == 0; 1 vec4<u32> = 8 bf16 weights)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemvBF16Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_bf16x2(u: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(vec2<u32>((u & 0xFFFFu) << 16u, u & 0xFFFF0000u));
}

fn dot_bf16_v4(qv: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let p0 = unpack_bf16x2(qv.x);
    let p1 = unpack_bf16x2(qv.y);
    let p2 = unpack_bf16x2(qv.z);
    let p3 = unpack_bf16x2(qv.w);
    return dot(vec4<f32>(p0.x, p0.y, p1.x, p1.y), x0) + dot(vec4<f32>(p2.x, p2.y, p3.x, p3.y), x1);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 3u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4;
        let w1 = r1 * n_v4;
        let w2 = r2 * n_v4;
        let w3 = r3 * n_v4;
        var v = lx;
        while (v < n_v4) {
            let xv0 = x[x_base + v * 2u];
            let xv1 = x[x_base + v * 2u + 1u];
            acc0 = acc0 + dot_bf16_v4(w[w0 + v], xv0, xv1);
            acc1 = acc1 + dot_bf16_v4(w[w1 + v], xv0, xv1);
            acc2 = acc2 + dot_bf16_v4(w[w2 + v], xv0, xv1);
            acc3 = acc3 + dot_bf16_v4(w[w3 + v], xv0, xv1);
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split Q8_0 Vectorized Multi-Row GEMV (16-byte aligned qs + packed f16 scales)
// Storage bindings: 6 (<= 8)
inline constexpr const char* kGemvQ8_0Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = row_sc_u32
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}

fn dot_q8_v4(q: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    return dot(unpack_s8x4(q.x), x0) + dot(unpack_s8x4(q.y), x1)
         + dot(unpack_s8x4(q.z), x2) + dot(unpack_s8x4(q.w), x3);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 4u; // 16 int8s per vec4<u32>
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        let w2 = r2 * n_v4; let s2 = r2 * row_sc;
        let w3 = r3 * n_v4; let s3 = r3 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let b = v >> 1u;
            let b_u = b >> 1u;
            let b_hi = (b & 1u) != 0u;
            let xv0 = x[x_base + v * 4u + 0u];
            let xv1 = x[x_base + v * 4u + 1u];
            let xv2 = x[x_base + v * 4u + 2u];
            let xv3 = x[x_base + v * 4u + 3u];

            let sp0 = unpack_f16x2_ieee(w_scales[s0 + b_u]);
            acc0 = fma(select(sp0.x, sp0.y, b_hi), dot_q8_v4(w_qs[w0 + v], xv0, xv1, xv2, xv3), acc0);
            let sp1 = unpack_f16x2_ieee(w_scales[s1 + b_u]);
            acc1 = fma(select(sp1.x, sp1.y, b_hi), dot_q8_v4(w_qs[w1 + v], xv0, xv1, xv2, xv3), acc1);
            let sp2 = unpack_f16x2_ieee(w_scales[s2 + b_u]);
            acc2 = fma(select(sp2.x, sp2.y, b_hi), dot_q8_v4(w_qs[w2 + v], xv0, xv1, xv2, xv3), acc2);
            let sp3 = unpack_f16x2_ieee(w_scales[s3 + b_u]);
            acc3 = fma(select(sp3.x, sp3.y, b_hi), dot_q8_v4(w_qs[w3 + v], xv0, xv1, xv2, xv3), acc3);
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split Q4_0 Vectorized Multi-Row GEMV (1 vec4<u32> = 32 weights per block + packed f16 scales)
// Storage bindings: 6 (<= 8)
inline constexpr const char* kGemvQ4_0Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = row_sc_u32
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn lo_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 16u) & 0xFu), f32((u >> 24u) & 0xFu));
}
fn hi_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 4u) & 0xFu), f32((u >> 12u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn dot_q4_blk(q: vec4<u32>,
              x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
              x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>,
              x_sum8: f32) -> f32 {
    let s_lo = dot(lo_nib4(q.x), x0) + dot(lo_nib4(q.y), x1) + dot(lo_nib4(q.z), x2) + dot(lo_nib4(q.w), x3);
    let s_hi = dot(hi_nib4(q.x), x4) + dot(hi_nib4(q.y), x5) + dot(hi_nib4(q.z), x6) + dot(hi_nib4(q.w), x7);
    return (s_lo + s_hi) - x_sum8;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_blk = params.K >> 5u;
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_blk; let s0 = r0 * row_sc;
        let w1 = r1 * n_blk; let s1 = r1 * row_sc;
        let w2 = r2 * n_blk; let s2 = r2 * row_sc;
        let w3 = r3 * n_blk; let s3 = r3 * row_sc;
        var b = lx;
        while (b < n_blk) {
            let b_u = b >> 1u;
            let b_hi = (b & 1u) != 0u;
            let xb = x_base + b * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let x_sum8 = 8.0 * (xs.x + xs.y + xs.z + xs.w);

            let sp0 = unpack_f16x2_ieee(w_scales[s0 + b_u]);
            acc0 = fma(select(sp0.x, sp0.y, b_hi), dot_q4_blk(w_qs[w0 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum8), acc0);
            let sp1 = unpack_f16x2_ieee(w_scales[s1 + b_u]);
            acc1 = fma(select(sp1.x, sp1.y, b_hi), dot_q4_blk(w_qs[w1 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum8), acc1);
            let sp2 = unpack_f16x2_ieee(w_scales[s2 + b_u]);
            acc2 = fma(select(sp2.x, sp2.y, b_hi), dot_q4_blk(w_qs[w2 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum8), acc2);
            let sp3 = unpack_f16x2_ieee(w_scales[s3 + b_u]);
            acc3 = fma(select(sp3.x, sp3.y, b_hi), dot_q4_blk(w_qs[w3 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum8), acc3);
            b = b + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Q4_K Vectorized Multi-Row GEMV (144 bytes = 9 x vec4<u32>, zero unaligned reads!)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemvQ4_KVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn lo_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 16u) & 0xFu), f32((u >> 24u) & 0xFu));
}
fn hi_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 4u) & 0xFu), f32((u >> 12u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) {
        let sh = j * 8u;
        return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u));
    }
    let jj = j - 4u;
    let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu;
    let b = (s0 >> sh) & 0xFFu;
    let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 8u; // 8 sub-chunks of 32 elems (actually 4 groups x 2 halves of 16 bytes)
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        // Each chunk c covers 16 bytes of qs = 16 lo elems (sub 2g) + 16 hi elems (sub 2g+1)!
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u;
            let rem8 = c & 7u;
            let g = rem8 >> 1u;     // 0..3
            let half = rem8 & 1u;   // 0..1 (first 16 bytes vs second 16 bytes of qs[g])
            let xb_lo = x_base + sb * 64u + (2u * g) * 8u + half * 4u;
            let xb_hi = xb_lo + 8u;
            let xl0 = x[xb_lo + 0u]; let xl1 = x[xb_lo + 1u]; let xl2 = x[xb_lo + 2u]; let xl3 = x[xb_lo + 3u];
            let xh0 = x[xb_hi + 0u]; let xh1 = x[xb_hi + 1u]; let xh2 = x[xb_hi + 2u]; let xh3 = x[xb_hi + 3u];
            let slv = (xl0 + xl1) + (xl2 + xl3);
            let shv = (xh0 + xh1) + (xh2 + xh3);
            let xsum_lo = slv.x + slv.y + slv.z + slv.w;
            let xsum_hi = shv.x + shv.y + shv.z + shv.w;

            // Row 0
            {
                let base_v4 = (r0 * n_sb + sb) * 9u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(2u * g, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(2u * g + 1u, v0.y, v0.z, v0.w);
                let q = w_v4[base_v4 + 1u + rem8];
                let dlo = dot(lo_nib4(q.x), xl0) + dot(lo_nib4(q.y), xl1) + dot(lo_nib4(q.z), xl2) + dot(lo_nib4(q.w), xl3);
                let dhi = dot(hi_nib4(q.x), xh0) + dot(hi_nib4(q.y), xh1) + dot(hi_nib4(q.z), xh2) + dot(hi_nib4(q.w), xh3);
                acc0 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc0))));
            }
            // Row 1
            {
                let base_v4 = (r1 * n_sb + sb) * 9u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(2u * g, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(2u * g + 1u, v0.y, v0.z, v0.w);
                let q = w_v4[base_v4 + 1u + rem8];
                let dlo = dot(lo_nib4(q.x), xl0) + dot(lo_nib4(q.y), xl1) + dot(lo_nib4(q.z), xl2) + dot(lo_nib4(q.w), xl3);
                let dhi = dot(hi_nib4(q.x), xh0) + dot(hi_nib4(q.y), xh1) + dot(hi_nib4(q.z), xh2) + dot(hi_nib4(q.w), xh3);
                acc1 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc1))));
            }
            // Row 2
            {
                let base_v4 = (r2 * n_sb + sb) * 9u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(2u * g, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(2u * g + 1u, v0.y, v0.z, v0.w);
                let q = w_v4[base_v4 + 1u + rem8];
                let dlo = dot(lo_nib4(q.x), xl0) + dot(lo_nib4(q.y), xl1) + dot(lo_nib4(q.z), xl2) + dot(lo_nib4(q.w), xl3);
                let dhi = dot(hi_nib4(q.x), xh0) + dot(hi_nib4(q.y), xh1) + dot(hi_nib4(q.z), xh2) + dot(hi_nib4(q.w), xh3);
                acc2 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc2))));
            }
            // Row 3
            {
                let base_v4 = (r3 * n_sb + sb) * 9u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(2u * g, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(2u * g + 1u, v0.y, v0.z, v0.w);
                let q = w_v4[base_v4 + 1u + rem8];
                let dlo = dot(lo_nib4(q.x), xl0) + dot(lo_nib4(q.y), xl1) + dot(lo_nib4(q.z), xl2) + dot(lo_nib4(q.w), xl3);
                let dhi = dot(hi_nib4(q.x), xh0) + dot(hi_nib4(q.y), xh1) + dot(hi_nib4(q.z), xh2) + dot(hi_nib4(q.w), xh3);
                acc3 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc3))));
            }
            c = c + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split Q6_K Vectorized Multi-Row GEMV (13 vec4<u32>/super-block + packed f16 d scales)
// Storage bindings: 6 (<= 8)
inline constexpr const char* kGemvQ6_KVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = row_sc_u32
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q6_unpack4(ql_w: u32, qh_w: u32, ql_sh: u32, qh_sh: u32) -> vec4<f32> {
    let q0 = ((ql_w >> ql_sh) & 0xFu) | (((qh_w >> qh_sh) & 3u) << 4u);
    let q1 = ((ql_w >> (8u + ql_sh)) & 0xFu) | (((qh_w >> (8u + qh_sh)) & 3u) << 4u);
    let q2 = ((ql_w >> (16u + ql_sh)) & 0xFu) | (((qh_w >> (16u + qh_sh)) & 3u) << 4u);
    let q3 = ((ql_w >> (24u + ql_sh)) & 0xFu) | (((qh_w >> (24u + qh_sh)) & 3u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3));
}

fn rd_sc_i8(sc_v: vec4<u32>, idx: u32) -> f32 {
    let w = select(select(sc_v.x, sc_v.y, (idx >> 2u) == 1u),
                   select(sc_v.z, sc_v.w, (idx >> 2u) == 3u), (idx >> 2u) >= 2u);
    let b = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return f32(b ^ 0x80u) - 128.0;
}

fn dot_q6_16(ql: vec4<u32>, qh: vec4<u32>, ql_sh: u32, qh_sh: u32,
             x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>, xsum32: f32) -> f32 {
    return (dot(q6_unpack4(ql.x, qh.x, ql_sh, qh_sh), x0)
          + dot(q6_unpack4(ql.y, qh.y, ql_sh, qh_sh), x1)
          + dot(q6_unpack4(ql.z, qh.z, ql_sh, qh_sh), x2)
          + dot(q6_unpack4(ql.w, qh.w, ql_sh, qh_sh), x3)) - xsum32;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 16u; // 16 chunks of 16 elems per super-block
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 4u;
            let sub16 = c & 15u;
            let half_blk = sub16 >> 3u;       // 0..1 (128-elem half)
            let qgrp = (sub16 >> 1u) & 3u;    // 0..3 (32-elem sub-group)
            let h = sub16 & 1u;               // 0..1 (is_idx: 0..15 vs 16..31)
            let ql_off = half_blk * 4u + (qgrp & 1u) * 2u + h;
            let qh_off = 8u + half_blk * 2u + h;
            let sc_idx = half_blk * 8u + h + qgrp * 2u;
            let ql_sh = select(0u, 4u, qgrp >= 2u);
            let qh_sh = qgrp * 2u;
            let sb_u = sb >> 1u;
            let sb_hi = (sb & 1u) != 0u;

            let xb = x_base + c * 4u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let xs = (x0 + x1) + (x2 + x3);
            let xsum32 = 32.0 * (xs.x + xs.y + xs.z + xs.w);

            {
                let b0 = (r0 * n_sb + sb) * 13u;
                let dp = unpack_f16x2_ieee(w_scales[r0 * row_sc + sb_u]);
                let ds = select(dp.x, dp.y, sb_hi) * rd_sc_i8(w_qs[b0 + 12u], sc_idx);
                acc0 = fma(ds, dot_q6_16(w_qs[b0 + ql_off], w_qs[b0 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), acc0);
            }
            {
                let b1 = (r1 * n_sb + sb) * 13u;
                let dp = unpack_f16x2_ieee(w_scales[r1 * row_sc + sb_u]);
                let ds = select(dp.x, dp.y, sb_hi) * rd_sc_i8(w_qs[b1 + 12u], sc_idx);
                acc1 = fma(ds, dot_q6_16(w_qs[b1 + ql_off], w_qs[b1 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), acc1);
            }
            {
                let b2 = (r2 * n_sb + sb) * 13u;
                let dp = unpack_f16x2_ieee(w_scales[r2 * row_sc + sb_u]);
                let ds = select(dp.x, dp.y, sb_hi) * rd_sc_i8(w_qs[b2 + 12u], sc_idx);
                acc2 = fma(ds, dot_q6_16(w_qs[b2 + ql_off], w_qs[b2 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), acc2);
            }
            {
                let b3 = (r3 * n_sb + sb) * 13u;
                let dp = unpack_f16x2_ieee(w_scales[r3 * row_sc + sb_u]);
                let ds = select(dp.x, dp.y, sb_hi) * rd_sc_i8(w_qs[b3 + 12u], sc_idx);
                acc3 = fma(ds, dot_q6_16(w_qs[b3 + ql_off], w_qs[b3 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), acc3);
            }
            c = c + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// MLX Affine 8-bit Vectorized Multi-Row GEMV (1 vec4<u32> = 16 uint8 weights, w = q * scale + bias)
// extra0 = group_size (>= 16, mult of 16); extra1 = (row_sc_u32 << 1u) | scale_is_bf16
// Storage bindings: 7 (<= 8)
inline constexpr const char* kGemvMlx8Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn dot_u8_v4(q: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    return dot(unpack_u8x4(q.x), x0) + dot(unpack_u8x4(q.y), x1)
         + dot(unpack_u8x4(q.z), x2) + dot(unpack_u8x4(q.w), x3);
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 4u;
    let gs_v4 = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        let w2 = r2 * n_v4; let s2 = r2 * row_sc;
        let w3 = r3 * n_v4; let s3 = r3 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let g = v / gs_v4;
            let g_u = g >> 1u;
            let g_hi = (g & 1u) != 0u;
            let xv0 = x[x_base + v * 4u + 0u];
            let xv1 = x[x_base + v * 4u + 1u];
            let xv2 = x[x_base + v * 4u + 2u];
            let xv3 = x[x_base + v * 4u + 3u];
            let xs = (xv0 + xv1) + (xv2 + xv3);
            let xsum = xs.x + xs.y + xs.z + xs.w;

            acc0 = fma(rd_half(w_scales[s0 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w0 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s0 + g_u], g_hi, is_bf16), xsum, acc0));
            acc1 = fma(rd_half(w_scales[s1 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w1 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s1 + g_u], g_hi, is_bf16), xsum, acc1));
            acc2 = fma(rd_half(w_scales[s2 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w2 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s2 + g_u], g_hi, is_bf16), xsum, acc2));
            acc3 = fma(rd_half(w_scales[s3 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w3 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s3 + g_u], g_hi, is_bf16), xsum, acc3));
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// MLX Affine 4-bit Vectorized Multi-Row GEMV (1 vec4<u32> = 32 uint4 weights, w = q * scale + bias)
// Storage bindings: 7 (<= 8)
inline constexpr const char* kGemvMlx4Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn mlx4_lo(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 4u) & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 12u) & 0xFu));
}
fn mlx4_hi(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 16u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 24u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn dot_u4_v4(q: vec4<u32>,
             x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
             x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
    return dot(mlx4_lo(q.x), x0) + dot(mlx4_hi(q.x), x1)
         + dot(mlx4_lo(q.y), x2) + dot(mlx4_hi(q.y), x3)
         + dot(mlx4_lo(q.z), x4) + dot(mlx4_hi(q.z), x5)
         + dot(mlx4_lo(q.w), x6) + dot(mlx4_hi(q.w), x7);
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 5u; // 32 4-bit weights per vec4<u32>
    let gs_v4 = max(1u, params.extra0 >> 5u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        let w2 = r2 * n_v4; let s2 = r2 * row_sc;
        let w3 = r3 * n_v4; let s3 = r3 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let g = v / gs_v4;
            let g_u = g >> 1u;
            let g_hi = (g & 1u) != 0u;
            let xb = x_base + v * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let xsum = xs.x + xs.y + xs.z + xs.w;

            acc0 = fma(rd_half(w_scales[s0 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w0 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s0 + g_u], g_hi, is_bf16), xsum, acc0));
            acc1 = fma(rd_half(w_scales[s1 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w1 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s1 + g_u], g_hi, is_bf16), xsum, acc1));
            acc2 = fma(rd_half(w_scales[s2 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w2 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s2 + g_u], g_hi, is_bf16), xsum, acc2));
            acc3 = fma(rd_half(w_scales[s3 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w3 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s3 + g_u], g_hi, is_bf16), xsum, acc3));
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// B2. Direct 3-Output Fused QKV Decode GEMV (1 dispatch -> yq, yk, yv directly!)
// ----------------------------------------------------------------------------

// Split Q8_0 Direct QKV GEMV (Storage bindings: 7 <= 8)
inline constexpr const char* kGemvQkvQ8_0Vec4 = R"wgsl(
struct Params {
    M: u32, Nq: u32, Nk: u32, Nv: u32,
    K: u32, has_bias: u32, grid_x: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> yq: array<f32>;
@group(0) @binding(6) var<storage, read_write> yk: array<f32>;
@group(0) @binding(7) var<storage, read_write> yv: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}
fn dot_q8_v4(q: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    return dot(unpack_s8x4(q.x), x0) + dot(unpack_s8x4(q.y), x1)
         + dot(unpack_s8x4(q.z), x2) + dot(unpack_s8x4(q.w), x3);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let Ntot = params.Nq + params.Nk + params.Nv;
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 4u;
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = Ntot - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;
    if (n_base < Ntot && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        let w2 = r2 * n_v4; let s2 = r2 * row_sc;
        let w3 = r3 * n_v4; let s3 = r3 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let b = v >> 1u; let b_u = b >> 1u; let b_hi = (b & 1u) != 0u;
            let xv0 = x[x_base + v * 4u + 0u]; let xv1 = x[x_base + v * 4u + 1u];
            let xv2 = x[x_base + v * 4u + 2u]; let xv3 = x[x_base + v * 4u + 3u];
            let sp0 = unpack_f16x2_ieee(w_scales[s0 + b_u]);
            acc0 = fma(select(sp0.x, sp0.y, b_hi), dot_q8_v4(w_qs[w0 + v], xv0, xv1, xv2, xv3), acc0);
            let sp1 = unpack_f16x2_ieee(w_scales[s1 + b_u]);
            acc1 = fma(select(sp1.x, sp1.y, b_hi), dot_q8_v4(w_qs[w1 + v], xv0, xv1, xv2, xv3), acc1);
            let sp2 = unpack_f16x2_ieee(w_scales[s2 + b_u]);
            acc2 = fma(select(sp2.x, sp2.y, b_hi), dot_q8_v4(w_qs[w2 + v], xv0, xv1, xv2, xv3), acc2);
            let sp3 = unpack_f16x2_ieee(w_scales[s3 + b_u]);
            acc3 = fma(select(sp3.x, sp3.y, b_hi), dot_q8_v4(w_qs[w3 + v], xv0, xv1, xv2, xv3), acc3);
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < Ntot && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (n_out < params.Nq) {
                yq[m * params.Nq + n_out] = sum;
            } else if (n_out < params.Nq + params.Nk) {
                yk[m * params.Nk + (n_out - params.Nq)] = sum;
            } else {
                yv[m * params.Nv + (n_out - params.Nq - params.Nk)] = sum;
            }
        }
    }
}
)wgsl";

// MLX Affine 8-bit Direct QKV GEMV (Storage bindings: 8 <= 8)
inline constexpr const char* kGemvQkvMlx8Vec4 = R"wgsl(
struct Params {
    M: u32, Nq: u32, Nk: u32, Nv: u32,
    K: u32, has_bias: u32, grid_x: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> yq: array<f32>;
@group(0) @binding(7) var<storage, read_write> yk: array<f32>;
@group(0) @binding(8) var<storage, read_write> yv: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn dot_u8_v4(q: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    return dot(unpack_u8x4(q.x), x0) + dot(unpack_u8x4(q.y), x1)
         + dot(unpack_u8x4(q.z), x2) + dot(unpack_u8x4(q.w), x3);
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let Ntot = params.Nq + params.Nk + params.Nv;
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 4u;
    let gs_v4 = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let x_base = m * (params.K >> 2u);

    let max_r = Ntot - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;
    if (n_base < Ntot && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        let w2 = r2 * n_v4; let s2 = r2 * row_sc;
        let w3 = r3 * n_v4; let s3 = r3 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let g = v / gs_v4; let g_u = g >> 1u; let g_hi = (g & 1u) != 0u;
            let xv0 = x[x_base + v * 4u + 0u]; let xv1 = x[x_base + v * 4u + 1u];
            let xv2 = x[x_base + v * 4u + 2u]; let xv3 = x[x_base + v * 4u + 3u];
            let xs = (xv0 + xv1) + (xv2 + xv3);
            let xsum = xs.x + xs.y + xs.z + xs.w;

            acc0 = fma(rd_half(w_scales[s0 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w0 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s0 + g_u], g_hi, is_bf16), xsum, acc0));
            acc1 = fma(rd_half(w_scales[s1 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w1 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s1 + g_u], g_hi, is_bf16), xsum, acc1));
            acc2 = fma(rd_half(w_scales[s2 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w2 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s2 + g_u], g_hi, is_bf16), xsum, acc2));
            acc3 = fma(rd_half(w_scales[s3 + g_u], g_hi, is_bf16), dot_u8_v4(w_qs[w3 + v], xv0, xv1, xv2, xv3),
                       fma(rd_half(w_biases[s3 + g_u], g_hi, is_bf16), xsum, acc3));
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < Ntot && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (n_out < params.Nq) {
                yq[m * params.Nq + n_out] = sum;
            } else if (n_out < params.Nq + params.Nk) {
                yk[m * params.Nk + (n_out - params.Nq)] = sum;
            } else {
                yv[m * params.Nv + (n_out - params.Nq - params.Nk)] = sum;
            }
        }
    }
}
)wgsl";

// MLX Affine 4-bit Direct QKV GEMV (Storage bindings: 8 <= 8)
inline constexpr const char* kGemvQkvMlx4Vec4 = R"wgsl(
struct Params {
    M: u32, Nq: u32, Nk: u32, Nv: u32,
    K: u32, has_bias: u32, grid_x: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> yq: array<f32>;
@group(0) @binding(7) var<storage, read_write> yk: array<f32>;
@group(0) @binding(8) var<storage, read_write> yv: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn mlx4_lo(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 4u) & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 12u) & 0xFu));
}
fn mlx4_hi(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 16u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 24u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn dot_u4_v4(q: vec4<u32>,
             x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
             x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
    return dot(mlx4_lo(q.x), x0) + dot(mlx4_hi(q.x), x1)
         + dot(mlx4_lo(q.y), x2) + dot(mlx4_hi(q.y), x3)
         + dot(mlx4_lo(q.z), x4) + dot(mlx4_hi(q.z), x5)
         + dot(mlx4_lo(q.w), x6) + dot(mlx4_hi(q.w), x7);
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let Ntot = params.Nq + params.Nk + params.Nv;
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_v4 = params.K >> 5u;
    let gs_v4 = max(1u, params.extra0 >> 5u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let x_base = m * (params.K >> 2u);

    let max_r = Ntot - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;
    if (n_base < Ntot && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        let w2 = r2 * n_v4; let s2 = r2 * row_sc;
        let w3 = r3 * n_v4; let s3 = r3 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let g = v / gs_v4; let g_u = g >> 1u; let g_hi = (g & 1u) != 0u;
            let xb = x_base + v * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let xsum = xs.x + xs.y + xs.z + xs.w;

            acc0 = fma(rd_half(w_scales[s0 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w0 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s0 + g_u], g_hi, is_bf16), xsum, acc0));
            acc1 = fma(rd_half(w_scales[s1 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w1 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s1 + g_u], g_hi, is_bf16), xsum, acc1));
            acc2 = fma(rd_half(w_scales[s2 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w2 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s2 + g_u], g_hi, is_bf16), xsum, acc2));
            acc3 = fma(rd_half(w_scales[s3 + g_u], g_hi, is_bf16), dot_u4_v4(w_qs[w3 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                       fma(rd_half(w_biases[s3 + g_u], g_hi, is_bf16), xsum, acc3));
            v = v + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < Ntot && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (n_out < params.Nq) {
                yq[m * params.Nq + n_out] = sum;
            } else if (n_out < params.Nq + params.Nk) {
                yk[m * params.Nk + (n_out - params.Nq)] = sum;
            } else {
                yv[m * params.Nv + (n_out - params.Nq - params.Nk)] = sum;
            }
        }
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// C1. Tiled Register-Blocked BM=32, BN=64, BK=32 Cooperative-Dequant Prefill GEMM (M >= 4)
// - @workgroup_size(16, 8) = 128 threads, 4x4 = 16 outputs per thread in registers
// - tileA[32*32] (4,096 B) + tileB[32*64] (8,192 B) = 12,288 B (<= 16 KB WebGPU limit!)
// - Optional fused + bias and + residual epilogue (supports FusedLinearResidual for M >= 4!)
// - Every shader uses <= 7 storage bindings (<= 8 WebGPU limit!)
// ----------------------------------------------------------------------------

// F32 Tiled 32x64x32 GEMM (supports both transpose_b = 1 and transpose_b = 0, arbitrary M, N, K)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemmF32Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = transpose_b
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u];
            y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u];
            y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u;
    let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u;
    let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let n_tiles = (params.K + 31u) >> 5u;
    let rm0_l = lid.y * 4u;
    let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let k_base = t * 32u;
        let gk0 = k_base + a_k0;
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M && gk0 + 7u < params.K) {
            let xb = gm * params.K + gk0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                var av: f32 = 0.0;
                if (gm < params.M && gk0 + i < params.K) { av = x[gm * params.K + gk0 + i]; }
                tileA[ta_base + i] = av;
            }
        }

        let bk0 = k_base + k_off_b;
        if (gn < params.N) {
            if (params.extra0 != 0u) {
                let wb = gn * params.K + bk0;
                if (bk0 + 15u < params.K) {
                    for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = w[wb + i]; }
                } else {
                    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                        var bv: f32 = 0.0;
                        if (bk0 + i < params.K) { bv = w[wb + i]; }
                        tileB[(k_off_b + i) * 64u + b_row] = bv;
                    }
                }
            } else {
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    var bv: f32 = 0.0;
                    if (bk0 + i < params.K) { bv = w[(bk0 + i) * params.N + gn]; }
                    tileB[(k_off_b + i) * 64u + b_row] = bv;
                }
            }
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// F16 Tiled 32x64x32 Cooperative-Dequant GEMM (requires K % 8 == 0; w as array<vec4<u32>>)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemmF16Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn store_b8_f16(k0: u32, col: u32, q: vec4<u32>) {
    let p0 = unpack_f16x2_ieee(q.x); let p1 = unpack_f16x2_ieee(q.y);
    let p2 = unpack_f16x2_ieee(q.z); let p3 = unpack_f16x2_ieee(q.w);
    tileB[(k0 + 0u) * 64u + col] = p0.x; tileB[(k0 + 1u) * 64u + col] = p0.y;
    tileB[(k0 + 2u) * 64u + col] = p1.x; tileB[(k0 + 3u) * 64u + col] = p1.y;
    tileB[(k0 + 4u) * 64u + col] = p2.x; tileB[(k0 + 5u) * 64u + col] = p2.y;
    tileB[(k0 + 6u) * 64u + col] = p3.x; tileB[(k0 + 7u) * 64u + col] = p3.y;
}

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_v4 = params.K >> 3u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let n_tiles = (params.K + 31u) >> 5u;
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let k_base = t * 32u;
        let gk0 = k_base + a_k0;
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M && gk0 + 7u < params.K) {
            let xb = gm * params.K + gk0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                var av: f32 = 0.0;
                if (gm < params.M && gk0 + i < params.K) { av = x[gm * params.K + gk0 + i]; }
                tileA[ta_base + i] = av;
            }
        }

        let v4_idx = t * 4u + b_half * 2u;
        if (gn < params.N && v4_idx < n_v4) {
            let wrow = gn * n_v4 + v4_idx;
            store_b8_f16(k_off_b, b_row, w[wrow]);
            if (v4_idx + 1u < n_v4) {
                store_b8_f16(k_off_b + 8u, b_row, w[wrow + 1u]);
            } else {
                for (var i: u32 = 8u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
            }
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// BF16 Tiled 32x64x32 Cooperative-Dequant GEMM (requires K % 8 == 0; w as array<vec4<u32>>)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemmBF16Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_bf16x2(u: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(vec2<u32>((u & 0xFFFFu) << 16u, u & 0xFFFF0000u));
}

fn store_b8_bf16(k0: u32, col: u32, q: vec4<u32>) {
    let p0 = unpack_bf16x2(q.x); let p1 = unpack_bf16x2(q.y);
    let p2 = unpack_bf16x2(q.z); let p3 = unpack_bf16x2(q.w);
    tileB[(k0 + 0u) * 64u + col] = p0.x; tileB[(k0 + 1u) * 64u + col] = p0.y;
    tileB[(k0 + 2u) * 64u + col] = p1.x; tileB[(k0 + 3u) * 64u + col] = p1.y;
    tileB[(k0 + 4u) * 64u + col] = p2.x; tileB[(k0 + 5u) * 64u + col] = p2.y;
    tileB[(k0 + 6u) * 64u + col] = p3.x; tileB[(k0 + 7u) * 64u + col] = p3.y;
}

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_v4 = params.K >> 3u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let n_tiles = (params.K + 31u) >> 5u;
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let k_base = t * 32u;
        let gk0 = k_base + a_k0;
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M && gk0 + 7u < params.K) {
            let xb = gm * params.K + gk0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                var av: f32 = 0.0;
                if (gm < params.M && gk0 + i < params.K) { av = x[gm * params.K + gk0 + i]; }
                tileA[ta_base + i] = av;
            }
        }

        let v4_idx = t * 4u + b_half * 2u;
        if (gn < params.N && v4_idx < n_v4) {
            let wrow = gn * n_v4 + v4_idx;
            store_b8_bf16(k_off_b, b_row, w[wrow]);
            if (v4_idx + 1u < n_v4) {
                store_b8_bf16(k_off_b + 8u, b_row, w[wrow + 1u]);
            } else {
                for (var i: u32 = 8u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
            }
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split Q8_0 Tiled 32x64x32 Cooperative-Dequant GEMM (1 vec4<u32> = 16 weights/thread!)
// Storage bindings: 6 (<= 8)
inline constexpr const char* kGemmQ8_0Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = row_sc_u32
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}

fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_blk = params.K >> 5u;
    let n_v4 = n_blk << 1u;
    let row_sc = params.extra0;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + b * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let sp = unpack_f16x2_ieee(w_scales[gn * row_sc + (b >> 1u)]);
            let d = select(sp.x, sp.y, (b & 1u) != 0u);
            let q = w_qs[gn * n_v4 + b * 2u + b_half];
            store_b4(k_off_b + 0u,  b_row, unpack_s8x4(q.x) * d);
            store_b4(k_off_b + 4u,  b_row, unpack_s8x4(q.y) * d);
            store_b4(k_off_b + 8u,  b_row, unpack_s8x4(q.z) * d);
            store_b4(k_off_b + 12u, b_row, unpack_s8x4(q.w) * d);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split Q4_0 Tiled 32x64x32 Cooperative-Dequant GEMM
// Storage bindings: 6 (<= 8)
inline constexpr const char* kGemmQ4_0Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn nib4_sel(u: u32, is_hi: bool) -> vec4<f32> {
    let sh = select(0u, 4u, is_hi);
    return vec4<f32>(f32((u >> sh) & 0xFu), f32((u >> (8u + sh)) & 0xFu),
                     f32((u >> (16u + sh)) & 0xFu), f32((u >> (24u + sh)) & 0xFu)) - vec4<f32>(8.0);
}

fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let is_hi = b_half != 0u;
    let n_blk = params.K >> 5u;
    let row_sc = params.extra0;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + b * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let sp = unpack_f16x2_ieee(w_scales[gn * row_sc + (b >> 1u)]);
            let d = select(sp.x, sp.y, (b & 1u) != 0u);
            let q = w_qs[gn * n_blk + b];
            store_b4(k_off_b + 0u,  b_row, nib4_sel(q.x, is_hi) * d);
            store_b4(k_off_b + 4u,  b_row, nib4_sel(q.y, is_hi) * d);
            store_b4(k_off_b + 8u,  b_row, nib4_sel(q.z, is_hi) * d);
            store_b4(k_off_b + 12u, b_row, nib4_sel(q.w, is_hi) * d);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Q4_K Tiled 32x64x32 Cooperative-Dequant GEMM (9 x vec4<u32> per super-block)
// Storage bindings: 5 (<= 8)
inline constexpr const char* kGemmQ4_KTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn nib4_sel(u: u32, is_hi: bool) -> vec4<f32> {
    let sh = select(0u, 4u, is_hi);
    return vec4<f32>(f32((u >> sh) & 0xFu), f32((u >> (8u + sh)) & 0xFu),
                     f32((u >> (16u + sh)) & 0xFu), f32((u >> (24u + sh)) & 0xFu));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) {
        let sh = j * 8u;
        return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u));
    }
    let jj = j - 4u;
    let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu; let b = (s0 >> sh) & 0xFFu; let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let sb = t >> 3u;
            let sub_idx = t & 7u;
            let g = sub_idx >> 1u;
            let is_hi = (sub_idx & 1u) != 0u;
            let sb_v4 = (gn * n_sb + sb) * 9u;
            let v0 = w_v4[sb_v4];
            let dm = unpack_f16x2_ieee(v0.x);
            let sm = get_sm_k4(sub_idx, v0.y, v0.z, v0.w);
            let d_eff = vec4<f32>(dm.x * sm.x);
            let m_eff = vec4<f32>(-dm.y * sm.y);
            let q = w_v4[sb_v4 + 1u + g * 2u + b_half];
            store_b4(k_off_b + 0u,  b_row, fma(nib4_sel(q.x, is_hi), d_eff, m_eff));
            store_b4(k_off_b + 4u,  b_row, fma(nib4_sel(q.y, is_hi), d_eff, m_eff));
            store_b4(k_off_b + 8u,  b_row, fma(nib4_sel(q.z, is_hi), d_eff, m_eff));
            store_b4(k_off_b + 12u, b_row, fma(nib4_sel(q.w, is_hi), d_eff, m_eff));
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split Q6_K Tiled 32x64x32 Cooperative-Dequant GEMM (13 vec4<u32>/super-block + packed f16 d)
// Storage bindings: 6 (<= 8)
inline constexpr const char* kGemmQ6_KTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q6_unpack4(ql_w: u32, qh_w: u32, ql_sh: u32, qh_sh: u32) -> vec4<f32> {
    let q0 = ((ql_w >> ql_sh) & 0xFu) | (((qh_w >> qh_sh) & 3u) << 4u);
    let q1 = ((ql_w >> (8u + ql_sh)) & 0xFu) | (((qh_w >> (8u + qh_sh)) & 3u) << 4u);
    let q2 = ((ql_w >> (16u + ql_sh)) & 0xFu) | (((qh_w >> (16u + qh_sh)) & 3u) << 4u);
    let q3 = ((ql_w >> (24u + ql_sh)) & 0xFu) | (((qh_w >> (24u + qh_sh)) & 3u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3)) - vec4<f32>(32.0);
}
fn rd_sc_i8(sc_v: vec4<u32>, idx: u32) -> f32 {
    let w = select(select(sc_v.x, sc_v.y, (idx >> 2u) == 1u),
                   select(sc_v.z, sc_v.w, (idx >> 2u) == 3u), (idx >> 2u) >= 2u);
    let b = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return f32(b ^ 0x80u) - 128.0;
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;
    let row_sc = params.extra0;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let sb = t >> 3u;
            let sub32 = t & 7u;
            let half_blk = sub32 >> 2u;
            let qgrp = sub32 & 3u;
            let sb_v4 = (gn * n_sb + sb) * 13u;
            let dp = unpack_f16x2_ieee(w_scales[gn * row_sc + (sb >> 1u)]);
            let d = select(dp.x, dp.y, (sb & 1u) != 0u);
            let sc_idx = half_blk * 8u + b_half + qgrp * 2u;
            let ds = d * rd_sc_i8(w_qs[sb_v4 + 12u], sc_idx);
            let ql = w_qs[sb_v4 + half_blk * 4u + (qgrp & 1u) * 2u + b_half];
            let qh = w_qs[sb_v4 + 8u + half_blk * 2u + b_half];
            let ql_sh = select(0u, 4u, qgrp >= 2u);
            let qh_sh = qgrp * 2u;
            store_b4(k_off_b + 0u,  b_row, q6_unpack4(ql.x, qh.x, ql_sh, qh_sh) * ds);
            store_b4(k_off_b + 4u,  b_row, q6_unpack4(ql.y, qh.y, ql_sh, qh_sh) * ds);
            store_b4(k_off_b + 8u,  b_row, q6_unpack4(ql.z, qh.z, ql_sh, qh_sh) * ds);
            store_b4(k_off_b + 12u, b_row, q6_unpack4(ql.w, qh.w, ql_sh, qh_sh) * ds);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// MLX Affine 8-bit Tiled 32x64x32 Cooperative-Dequant GEMM
// Storage bindings: 7 (<= 8)
inline constexpr const char* kGemmMlx8Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_tiles = params.K >> 5u;
    let n_v4 = params.K >> 4u;
    let gs_v4 = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let v = t * 2u + b_half;
            let g = v / gs_v4;
            let sc_idx = gn * row_sc + (g >> 1u);
            let g_hi = (g & 1u) != 0u;
            let sc = vec4<f32>(rd_half(w_scales[sc_idx], g_hi, is_bf16));
            let bi = vec4<f32>(rd_half(w_biases[sc_idx], g_hi, is_bf16));
            let q = w_qs[gn * n_v4 + v];
            store_b4(k_off_b + 0u,  b_row, fma(unpack_u8x4(q.x), sc, bi));
            store_b4(k_off_b + 4u,  b_row, fma(unpack_u8x4(q.y), sc, bi));
            store_b4(k_off_b + 8u,  b_row, fma(unpack_u8x4(q.z), sc, bi));
            store_b4(k_off_b + 12u, b_row, fma(unpack_u8x4(q.w), sc, bi));
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// MLX Affine 4-bit Tiled 32x64x32 Cooperative-Dequant GEMM
// Storage bindings: 7 (<= 8)
inline constexpr const char* kGemmMlx4Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn mlx4_lo(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 4u) & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 12u) & 0xFu));
}
fn mlx4_hi(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 16u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 24u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_tiles = params.K >> 5u; // 32 4-bit weights per vec4<u32>
    let gs_v4 = max(1u, params.extra0 >> 5u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let g = t / gs_v4;
            let sc_idx = gn * row_sc + (g >> 1u);
            let g_hi = (g & 1u) != 0u;
            let sc = vec4<f32>(rd_half(w_scales[sc_idx], g_hi, is_bf16));
            let bi = vec4<f32>(rd_half(w_biases[sc_idx], g_hi, is_bf16));
            let q = w_qs[gn * n_tiles + t];
            let w0 = select(q.x, q.z, b_half != 0u);
            let w1 = select(q.y, q.w, b_half != 0u);
            store_b4(k_off_b + 0u,  b_row, fma(mlx4_lo(w0), sc, bi));
            store_b4(k_off_b + 4u,  b_row, fma(mlx4_hi(w0), sc, bi));
            store_b4(k_off_b + 8u,  b_row, fma(mlx4_lo(w1), sc, bi));
            store_b4(k_off_b + 12u, b_row, fma(mlx4_hi(w1), sc, bi));
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// ----------------------------------------------------------------------------
// C2. Fused Gate+Up+SwiGLU/GeGLU Multi-Row Vectorized GEMV (M = 1..3)
// - @workgroup_size(32, 2) = 64 threads, 4 output rows/wg (2 rows x {gate, up}/thread)
// - Reads x ONCE, computes silu(gate)*up or gelu(gate)*up in registers (ZERO intermediate write!)
// - ONLY 1 workgroupBarrier()! Shared memory: 1,056 B (<= 16 KB), storage bindings <= 8!
// ----------------------------------------------------------------------------

// F32 Fused Gate+Up GEMV (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemvF32 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> wu_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>; // 4 gate rows [0..3] + 4 up rows [4..7], stride 33

fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) {
        return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u;
    }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let k_v4 = params.K >> 2u;
    let x_base = m * k_v4;

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * k_v4; let w1 = r1 * k_v4;
        var v = lx;
        while (v < k_v4) {
            let xv = x[x_base + v];
            g0 = g0 + dot(wg_buf[w0 + v], xv); u0 = u0 + dot(wu_buf[w0 + v], xv);
            g1 = g1 + dot(wg_buf[w1 + v], xv); u1 = u1 + dot(wu_buf[w1 + v], xv);
            v = v + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// F16 Fused Gate+Up GEMV (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemvF16 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_buf: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn dot_f16_v4(qv: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let p0 = unpack_f16x2_ieee(qv.x); let p1 = unpack_f16x2_ieee(qv.y);
    let p2 = unpack_f16x2_ieee(qv.z); let p3 = unpack_f16x2_ieee(qv.w);
    return dot(vec4<f32>(p0.x, p0.y, p1.x, p1.y), x0) + dot(vec4<f32>(p2.x, p2.y, p3.x, p3.y), x1);
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_v4 = params.K >> 3u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let w1 = r1 * n_v4;
        var v = lx;
        while (v < n_v4) {
            let x0 = x[x_base + v * 2u]; let x1 = x[x_base + v * 2u + 1u];
            g0 = g0 + dot_f16_v4(wg_buf[w0 + v], x0, x1); u0 = u0 + dot_f16_v4(wu_buf[w0 + v], x0, x1);
            g1 = g1 + dot_f16_v4(wg_buf[w1 + v], x0, x1); u1 = u1 + dot_f16_v4(wu_buf[w1 + v], x0, x1);
            v = v + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// BF16 Fused Gate+Up GEMV (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemvBF16 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_buf: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_bf16x2(u: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(vec2<u32>((u & 0xFFFFu) << 16u, u & 0xFFFF0000u));
}
fn dot_bf16_v4(qv: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let p0 = unpack_bf16x2(qv.x); let p1 = unpack_bf16x2(qv.y);
    let p2 = unpack_bf16x2(qv.z); let p3 = unpack_bf16x2(qv.w);
    return dot(vec4<f32>(p0.x, p0.y, p1.x, p1.y), x0) + dot(vec4<f32>(p2.x, p2.y, p3.x, p3.y), x1);
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_v4 = params.K >> 3u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let w1 = r1 * n_v4;
        var v = lx;
        while (v < n_v4) {
            let x0 = x[x_base + v * 2u]; let x1 = x[x_base + v * 2u + 1u];
            g0 = g0 + dot_bf16_v4(wg_buf[w0 + v], x0, x1); u0 = u0 + dot_bf16_v4(wu_buf[w0 + v], x0, x1);
            g1 = g1 + dot_bf16_v4(wg_buf[w1 + v], x0, x1); u1 = u1 + dot_bf16_v4(wu_buf[w1 + v], x0, x1);
            v = v + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split Q8_0 Fused Gate+Up GEMV (Storage bindings: 6 <= 8)
inline constexpr const char* kFusedGateUpGemvQ8_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}
fn dot_q8_v4(q: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    return dot(unpack_s8x4(q.x), x0) + dot(unpack_s8x4(q.y), x1)
         + dot(unpack_s8x4(q.z), x2) + dot(unpack_s8x4(q.w), x3);
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_v4 = params.K >> 4u;
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let b = v >> 1u; let b_u = b >> 1u; let b_hi = (b & 1u) != 0u;
            let x0 = x[x_base + v * 4u + 0u]; let x1 = x[x_base + v * 4u + 1u];
            let x2 = x[x_base + v * 4u + 2u]; let x3 = x[x_base + v * 4u + 3u];
            let gp0 = unpack_f16x2_ieee(wg_sc[s0 + b_u]);
            g0 = fma(select(gp0.x, gp0.y, b_hi), dot_q8_v4(wg_qs[w0 + v], x0, x1, x2, x3), g0);
            let up0 = unpack_f16x2_ieee(wu_sc[s0 + b_u]);
            u0 = fma(select(up0.x, up0.y, b_hi), dot_q8_v4(wu_qs[w0 + v], x0, x1, x2, x3), u0);
            let gp1 = unpack_f16x2_ieee(wg_sc[s1 + b_u]);
            g1 = fma(select(gp1.x, gp1.y, b_hi), dot_q8_v4(wg_qs[w1 + v], x0, x1, x2, x3), g1);
            let up1 = unpack_f16x2_ieee(wu_sc[s1 + b_u]);
            u1 = fma(select(up1.x, up1.y, b_hi), dot_q8_v4(wu_qs[w1 + v], x0, x1, x2, x3), u1);
            v = v + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split Q4_0 Fused Gate+Up GEMV (Storage bindings: 6 <= 8)
inline constexpr const char* kFusedGateUpGemvQ4_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn lo_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 16u) & 0xFu), f32((u >> 24u) & 0xFu));
}
fn hi_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 4u) & 0xFu), f32((u >> 12u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn dot_q4_blk(q: vec4<u32>,
              x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
              x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>, x_sum8: f32) -> f32 {
    let s_lo = dot(lo_nib4(q.x), x0) + dot(lo_nib4(q.y), x1) + dot(lo_nib4(q.z), x2) + dot(lo_nib4(q.w), x3);
    let s_hi = dot(hi_nib4(q.x), x4) + dot(hi_nib4(q.y), x5) + dot(hi_nib4(q.z), x6) + dot(hi_nib4(q.w), x7);
    return (s_lo + s_hi) - x_sum8;
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_blk = params.K >> 5u;
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_blk; let s0 = r0 * row_sc;
        let w1 = r1 * n_blk; let s1 = r1 * row_sc;
        var b = lx;
        while (b < n_blk) {
            let b_u = b >> 1u; let b_hi = (b & 1u) != 0u;
            let xb = x_base + b * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let xsum8 = 8.0 * (xs.x + xs.y + xs.z + xs.w);
            let gp0 = unpack_f16x2_ieee(wg_sc[s0 + b_u]);
            g0 = fma(select(gp0.x, gp0.y, b_hi), dot_q4_blk(wg_qs[w0 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum8), g0);
            let up0 = unpack_f16x2_ieee(wu_sc[s0 + b_u]);
            u0 = fma(select(up0.x, up0.y, b_hi), dot_q4_blk(wu_qs[w0 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum8), u0);
            let gp1 = unpack_f16x2_ieee(wg_sc[s1 + b_u]);
            g1 = fma(select(gp1.x, gp1.y, b_hi), dot_q4_blk(wg_qs[w1 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum8), g1);
            let up1 = unpack_f16x2_ieee(wu_sc[s1 + b_u]);
            u1 = fma(select(up1.x, up1.y, b_hi), dot_q4_blk(wu_qs[w1 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum8), u1);
            b = b + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Q4_K Fused Gate+Up GEMV (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemvQ4_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_v4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn lo_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 16u) & 0xFu), f32((u >> 24u) & 0xFu));
}
fn hi_nib4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 4u) & 0xFu), f32((u >> 12u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) { let sh = j * 8u; return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u)); }
    let jj = j - 4u; let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu; let b = (s0 >> sh) & 0xFFu; let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let rem8 = c & 7u; let g = rem8 >> 1u; let half = rem8 & 1u;
            let xb_lo = x_base + sb * 64u + (2u * g) * 8u + half * 4u;
            let xb_hi = xb_lo + 8u;
            let xl0 = x[xb_lo + 0u]; let xl1 = x[xb_lo + 1u]; let xl2 = x[xb_lo + 2u]; let xl3 = x[xb_lo + 3u];
            let xh0 = x[xb_hi + 0u]; let xh1 = x[xb_hi + 1u]; let xh2 = x[xb_hi + 2u]; let xh3 = x[xb_hi + 3u];
            let slv = (xl0 + xl1) + (xl2 + xl3); let shv = (xh0 + xh1) + (xh2 + xh3);
            let xsum_lo = slv.x + slv.y + slv.z + slv.w;
            let xsum_hi = shv.x + shv.y + shv.z + shv.w;

            {
                let b0 = (r0 * n_sb + sb) * 9u;
                let vg = wg_v4[b0]; let dmg = unpack_f16x2_ieee(vg.x);
                let sm0g = get_sm_k4(2u * g, vg.y, vg.z, vg.w); let sm1g = get_sm_k4(2u * g + 1u, vg.y, vg.z, vg.w);
                let qg = wg_v4[b0 + 1u + rem8];
                let dlo = dot(lo_nib4(qg.x), xl0) + dot(lo_nib4(qg.y), xl1) + dot(lo_nib4(qg.z), xl2) + dot(lo_nib4(qg.w), xl3);
                let dhi = dot(hi_nib4(qg.x), xh0) + dot(hi_nib4(qg.y), xh1) + dot(hi_nib4(qg.z), xh2) + dot(hi_nib4(qg.w), xh3);
                g0 = fma(dmg.x * sm0g.x, dlo, fma(-dmg.y * sm0g.y, xsum_lo, fma(dmg.x * sm1g.x, dhi, fma(-dmg.y * sm1g.y, xsum_hi, g0))));

                let vu = wu_v4[b0]; let dmu = unpack_f16x2_ieee(vu.x);
                let sm0u = get_sm_k4(2u * g, vu.y, vu.z, vu.w); let sm1u = get_sm_k4(2u * g + 1u, vu.y, vu.z, vu.w);
                let qu = wu_v4[b0 + 1u + rem8];
                let ulo = dot(lo_nib4(qu.x), xl0) + dot(lo_nib4(qu.y), xl1) + dot(lo_nib4(qu.z), xl2) + dot(lo_nib4(qu.w), xl3);
                let uhi = dot(hi_nib4(qu.x), xh0) + dot(hi_nib4(qu.y), xh1) + dot(hi_nib4(qu.z), xh2) + dot(hi_nib4(qu.w), xh3);
                u0 = fma(dmu.x * sm0u.x, ulo, fma(-dmu.y * sm0u.y, xsum_lo, fma(dmu.x * sm1u.x, uhi, fma(-dmu.y * sm1u.y, xsum_hi, u0))));
            }
            {
                let b1 = (r1 * n_sb + sb) * 9u;
                let vg = wg_v4[b1]; let dmg = unpack_f16x2_ieee(vg.x);
                let sm0g = get_sm_k4(2u * g, vg.y, vg.z, vg.w); let sm1g = get_sm_k4(2u * g + 1u, vg.y, vg.z, vg.w);
                let qg = wg_v4[b1 + 1u + rem8];
                let dlo = dot(lo_nib4(qg.x), xl0) + dot(lo_nib4(qg.y), xl1) + dot(lo_nib4(qg.z), xl2) + dot(lo_nib4(qg.w), xl3);
                let dhi = dot(hi_nib4(qg.x), xh0) + dot(hi_nib4(qg.y), xh1) + dot(hi_nib4(qg.z), xh2) + dot(hi_nib4(qg.w), xh3);
                g1 = fma(dmg.x * sm0g.x, dlo, fma(-dmg.y * sm0g.y, xsum_lo, fma(dmg.x * sm1g.x, dhi, fma(-dmg.y * sm1g.y, xsum_hi, g1))));

                let vu = wu_v4[b1]; let dmu = unpack_f16x2_ieee(vu.x);
                let sm0u = get_sm_k4(2u * g, vu.y, vu.z, vu.w); let sm1u = get_sm_k4(2u * g + 1u, vu.y, vu.z, vu.w);
                let qu = wu_v4[b1 + 1u + rem8];
                let ulo = dot(lo_nib4(qu.x), xl0) + dot(lo_nib4(qu.y), xl1) + dot(lo_nib4(qu.z), xl2) + dot(lo_nib4(qu.w), xl3);
                let uhi = dot(hi_nib4(qu.x), xh0) + dot(hi_nib4(qu.y), xh1) + dot(hi_nib4(qu.z), xh2) + dot(hi_nib4(qu.w), xh3);
                u1 = fma(dmu.x * sm0u.x, ulo, fma(-dmu.y * sm0u.y, xsum_lo, fma(dmu.x * sm1u.x, uhi, fma(-dmu.y * sm1u.y, xsum_hi, u1))));
            }
            c = c + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split Q6_K Fused Gate+Up GEMV (Storage bindings: 6 <= 8)
inline constexpr const char* kFusedGateUpGemvQ6_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q6_unpack4(ql_w: u32, qh_w: u32, ql_sh: u32, qh_sh: u32) -> vec4<f32> {
    let q0 = ((ql_w >> ql_sh) & 0xFu) | (((qh_w >> qh_sh) & 3u) << 4u);
    let q1 = ((ql_w >> (8u + ql_sh)) & 0xFu) | (((qh_w >> (8u + qh_sh)) & 3u) << 4u);
    let q2 = ((ql_w >> (16u + ql_sh)) & 0xFu) | (((qh_w >> (16u + qh_sh)) & 3u) << 4u);
    let q3 = ((ql_w >> (24u + ql_sh)) & 0xFu) | (((qh_w >> (24u + qh_sh)) & 3u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3));
}
fn rd_sc_i8(sc_v: vec4<u32>, idx: u32) -> f32 {
    let w = select(select(sc_v.x, sc_v.y, (idx >> 2u) == 1u),
                   select(sc_v.z, sc_v.w, (idx >> 2u) == 3u), (idx >> 2u) >= 2u);
    let b = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return f32(b ^ 0x80u) - 128.0;
}
fn dot_q6_16(ql: vec4<u32>, qh: vec4<u32>, ql_sh: u32, qh_sh: u32,
             x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>, xsum32: f32) -> f32 {
    return (dot(q6_unpack4(ql.x, qh.x, ql_sh, qh_sh), x0)
          + dot(q6_unpack4(ql.y, qh.y, ql_sh, qh_sh), x1)
          + dot(q6_unpack4(ql.z, qh.z, ql_sh, qh_sh), x2)
          + dot(q6_unpack4(ql.w, qh.w, ql_sh, qh_sh), x3)) - xsum32;
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 16u;
    let row_sc = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 4u; let sub16 = c & 15u;
            let half_blk = sub16 >> 3u; let qgrp = (sub16 >> 1u) & 3u; let h = sub16 & 1u;
            let ql_off = half_blk * 4u + (qgrp & 1u) * 2u + h;
            let qh_off = 8u + half_blk * 2u + h;
            let sc_idx = half_blk * 8u + h + qgrp * 2u;
            let ql_sh = select(0u, 4u, qgrp >= 2u); let qh_sh = qgrp * 2u;
            let sb_u = sb >> 1u; let sb_hi = (sb & 1u) != 0u;
            let xb = x_base + c * 4u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let xs = (x0 + x1) + (x2 + x3);
            let xsum32 = 32.0 * (xs.x + xs.y + xs.z + xs.w);

            {
                let b0 = (r0 * n_sb + sb) * 13u;
                let dpg = unpack_f16x2_ieee(wg_sc[r0 * row_sc + sb_u]);
                let dsg = select(dpg.x, dpg.y, sb_hi) * rd_sc_i8(wg_qs[b0 + 12u], sc_idx);
                g0 = fma(dsg, dot_q6_16(wg_qs[b0 + ql_off], wg_qs[b0 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), g0);
                let dpu = unpack_f16x2_ieee(wu_sc[r0 * row_sc + sb_u]);
                let dsu = select(dpu.x, dpu.y, sb_hi) * rd_sc_i8(wu_qs[b0 + 12u], sc_idx);
                u0 = fma(dsu, dot_q6_16(wu_qs[b0 + ql_off], wu_qs[b0 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), u0);
            }
            {
                let b1 = (r1 * n_sb + sb) * 13u;
                let dpg = unpack_f16x2_ieee(wg_sc[r1 * row_sc + sb_u]);
                let dsg = select(dpg.x, dpg.y, sb_hi) * rd_sc_i8(wg_qs[b1 + 12u], sc_idx);
                g1 = fma(dsg, dot_q6_16(wg_qs[b1 + ql_off], wg_qs[b1 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), g1);
                let dpu = unpack_f16x2_ieee(wu_sc[r1 * row_sc + sb_u]);
                let dsu = select(dpu.x, dpu.y, sb_hi) * rd_sc_i8(wu_qs[b1 + 12u], sc_idx);
                u1 = fma(dsu, dot_q6_16(wu_qs[b1 + ql_off], wu_qs[b1 + qh_off], ql_sh, qh_sh, x0, x1, x2, x3, xsum32), u1);
            }
            c = c + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// MLX Affine 8-bit Fused Gate+Up GEMV (EXACTLY 8 storage bindings <= 8 WebGPU limit!)
inline constexpr const char* kFusedGateUpGemvMlx8 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wg_bi: array<u32>;
@group(0) @binding(5) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(7) var<storage, read> wu_bi: array<u32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn dot_u8_v4(q: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    return dot(unpack_u8x4(q.x), x0) + dot(unpack_u8x4(q.y), x1)
         + dot(unpack_u8x4(q.z), x2) + dot(unpack_u8x4(q.w), x3);
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_v4 = params.K >> 4u;
    let gs_v4 = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let g = v / gs_v4; let g_u = g >> 1u; let g_hi = (g & 1u) != 0u;
            let x0 = x[x_base + v * 4u + 0u]; let x1 = x[x_base + v * 4u + 1u];
            let x2 = x[x_base + v * 4u + 2u]; let x3 = x[x_base + v * 4u + 3u];
            let xs = (x0 + x1) + (x2 + x3);
            let xsum = xs.x + xs.y + xs.z + xs.w;

            g0 = fma(rd_half(wg_sc[s0 + g_u], g_hi, is_bf16), dot_u8_v4(wg_qs[w0 + v], x0, x1, x2, x3),
                     fma(rd_half(wg_bi[s0 + g_u], g_hi, is_bf16), xsum, g0));
            u0 = fma(rd_half(wu_sc[s0 + g_u], g_hi, is_bf16), dot_u8_v4(wu_qs[w0 + v], x0, x1, x2, x3),
                     fma(rd_half(wu_bi[s0 + g_u], g_hi, is_bf16), xsum, u0));
            g1 = fma(rd_half(wg_sc[s1 + g_u], g_hi, is_bf16), dot_u8_v4(wg_qs[w1 + v], x0, x1, x2, x3),
                     fma(rd_half(wg_bi[s1 + g_u], g_hi, is_bf16), xsum, g1));
            u1 = fma(rd_half(wu_sc[s1 + g_u], g_hi, is_bf16), dot_u8_v4(wu_qs[w1 + v], x0, x1, x2, x3),
                     fma(rd_half(wu_bi[s1 + g_u], g_hi, is_bf16), xsum, u1));
            v = v + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// MLX Affine 4-bit Fused Gate+Up GEMV (EXACTLY 8 storage bindings <= 8 WebGPU limit!)
inline constexpr const char* kFusedGateUpGemvMlx4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wg_bi: array<u32>;
@group(0) @binding(5) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(7) var<storage, read> wu_bi: array<u32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn mlx4_lo(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 4u) & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 12u) & 0xFu));
}
fn mlx4_hi(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 16u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 24u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn dot_u4_v4(q: vec4<u32>,
             x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
             x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
    return dot(mlx4_lo(q.x), x0) + dot(mlx4_hi(q.x), x1)
         + dot(mlx4_lo(q.y), x2) + dot(mlx4_hi(q.y), x3)
         + dot(mlx4_lo(q.z), x4) + dot(mlx4_hi(q.z), x5)
         + dot(mlx4_lo(q.w), x6) + dot(mlx4_hi(q.w), x7);
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_v4 = params.K >> 5u;
    let gs_v4 = max(1u, params.extra0 >> 5u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_v4; let s0 = r0 * row_sc;
        let w1 = r1 * n_v4; let s1 = r1 * row_sc;
        var v = lx;
        while (v < n_v4) {
            let g = v / gs_v4; let g_u = g >> 1u; let g_hi = (g & 1u) != 0u;
            let xb = x_base + v * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let xsum = xs.x + xs.y + xs.z + xs.w;

            g0 = fma(rd_half(wg_sc[s0 + g_u], g_hi, is_bf16), dot_u4_v4(wg_qs[w0 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                     fma(rd_half(wg_bi[s0 + g_u], g_hi, is_bf16), xsum, g0));
            u0 = fma(rd_half(wu_sc[s0 + g_u], g_hi, is_bf16), dot_u4_v4(wu_qs[w0 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                     fma(rd_half(wu_bi[s0 + g_u], g_hi, is_bf16), xsum, u0));
            g1 = fma(rd_half(wg_sc[s1 + g_u], g_hi, is_bf16), dot_u4_v4(wg_qs[w1 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                     fma(rd_half(wg_bi[s1 + g_u], g_hi, is_bf16), xsum, g1));
            u1 = fma(rd_half(wu_sc[s1 + g_u], g_hi, is_bf16), dot_u4_v4(wu_qs[w1 + v], x0, x1, x2, x3, x4, x5, x6, x7),
                     fma(rd_half(wu_bi[s1 + g_u], g_hi, is_bf16), xsum, u1));
            v = v + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// ----------------------------------------------------------------------------
// C3. Fused Gate+Up+SwiGLU/GeGLU Tiled BM=32, BN=32, BK=32 Prefill GEMM (M >= 4)
// - @workgroup_size(16, 8) = 128 threads, 4x2 x 2 = 16 accumulators/thread in registers
// - tileA[32*32] + tileBg[32*32] + tileBu[32*32] = 12,288 B (<= 16 KB WebGPU limit!)
// - Zero global write of gate/up intermediates! All shaders strictly <= 8 storage bindings!
// ----------------------------------------------------------------------------

// F32 Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemmF32 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_buf: array<f32>;
@group(0) @binding(3) var<storage, read> wu_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);

    let n_tiles = (params.K + 31u) >> 5u;
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let k_base = t * 32u;
        let gk0 = k_base + a_k0;
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M && gk0 + 7u < params.K) {
            let xb = gm * params.K + gk0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                var av: f32 = 0.0;
                if (gm < params.M && gk0 + i < params.K) { av = x[gm * params.K + gk0 + i]; }
                tileA[ta_base + i] = av;
            }
        }

        let bk0 = k_base + k_off_b;
        if (!is_up) {
            if (gn < params.N) {
                let wb = gn * params.K + bk0;
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    var bv: f32 = 0.0;
                    if (bk0 + i < params.K) { bv = wg_buf[wb + i]; }
                    tileBg[(k_off_b + i) * 32u + b_row] = bv;
                }
            } else {
                for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; }
            }
        } else {
            if (gn < params.N) {
                let wb = gn * params.K + bk0;
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    var bv: f32 = 0.0;
                    if (bk0 + i < params.K) { bv = wu_buf[wb + i]; }
                    tileBu[(k_off_b + i) * 32u + b_row] = bv;
                }
            } else {
                for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; }
            }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// F16 Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemmF16 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_buf: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn store_bg8(k0: u32, col: u32, q: vec4<u32>) {
    let p0 = unpack_f16x2_ieee(q.x); let p1 = unpack_f16x2_ieee(q.y);
    let p2 = unpack_f16x2_ieee(q.z); let p3 = unpack_f16x2_ieee(q.w);
    tileBg[(k0 + 0u) * 32u + col] = p0.x; tileBg[(k0 + 1u) * 32u + col] = p0.y;
    tileBg[(k0 + 2u) * 32u + col] = p1.x; tileBg[(k0 + 3u) * 32u + col] = p1.y;
    tileBg[(k0 + 4u) * 32u + col] = p2.x; tileBg[(k0 + 5u) * 32u + col] = p2.y;
    tileBg[(k0 + 6u) * 32u + col] = p3.x; tileBg[(k0 + 7u) * 32u + col] = p3.y;
}
fn store_bu8(k0: u32, col: u32, q: vec4<u32>) {
    let p0 = unpack_f16x2_ieee(q.x); let p1 = unpack_f16x2_ieee(q.y);
    let p2 = unpack_f16x2_ieee(q.z); let p3 = unpack_f16x2_ieee(q.w);
    tileBu[(k0 + 0u) * 32u + col] = p0.x; tileBu[(k0 + 1u) * 32u + col] = p0.y;
    tileBu[(k0 + 2u) * 32u + col] = p1.x; tileBu[(k0 + 3u) * 32u + col] = p1.y;
    tileBu[(k0 + 4u) * 32u + col] = p2.x; tileBu[(k0 + 5u) * 32u + col] = p2.y;
    tileBu[(k0 + 6u) * 32u + col] = p3.x; tileBu[(k0 + 7u) * 32u + col] = p3.y;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_v4 = params.K >> 3u;
    let n_tiles = (params.K + 31u) >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let gk0 = t * 32u + a_k0;
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M && gk0 + 7u < params.K) {
            let xb = gm * params.K + gk0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                var av: f32 = 0.0;
                if (gm < params.M && gk0 + i < params.K) { av = x[gm * params.K + gk0 + i]; }
                tileA[ta_base + i] = av;
            }
        }
        let v4_idx = t * 4u + b_half * 2u;
        if (!is_up) {
            if (gn < params.N && v4_idx < n_v4) {
                let wr = gn * n_v4 + v4_idx;
                store_bg8(k_off_b, b_row, wg_buf[wr]);
                if (v4_idx + 1u < n_v4) { store_bg8(k_off_b + 8u, b_row, wg_buf[wr + 1u]); }
                else { for (var i: u32 = 8u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N && v4_idx < n_v4) {
                let wr = gn * n_v4 + v4_idx;
                store_bu8(k_off_b, b_row, wu_buf[wr]);
                if (v4_idx + 1u < n_v4) { store_bu8(k_off_b + 8u, b_row, wu_buf[wr + 1u]); }
                else { for (var i: u32 = 8u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// BF16 Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemmBF16 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_buf: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_bf16x2(u: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(vec2<u32>((u & 0xFFFFu) << 16u, u & 0xFFFF0000u));
}
fn store_bg8(k0: u32, col: u32, q: vec4<u32>) {
    let p0 = unpack_bf16x2(q.x); let p1 = unpack_bf16x2(q.y);
    let p2 = unpack_bf16x2(q.z); let p3 = unpack_bf16x2(q.w);
    tileBg[(k0 + 0u) * 32u + col] = p0.x; tileBg[(k0 + 1u) * 32u + col] = p0.y;
    tileBg[(k0 + 2u) * 32u + col] = p1.x; tileBg[(k0 + 3u) * 32u + col] = p1.y;
    tileBg[(k0 + 4u) * 32u + col] = p2.x; tileBg[(k0 + 5u) * 32u + col] = p2.y;
    tileBg[(k0 + 6u) * 32u + col] = p3.x; tileBg[(k0 + 7u) * 32u + col] = p3.y;
}
fn store_bu8(k0: u32, col: u32, q: vec4<u32>) {
    let p0 = unpack_bf16x2(q.x); let p1 = unpack_bf16x2(q.y);
    let p2 = unpack_bf16x2(q.z); let p3 = unpack_bf16x2(q.w);
    tileBu[(k0 + 0u) * 32u + col] = p0.x; tileBu[(k0 + 1u) * 32u + col] = p0.y;
    tileBu[(k0 + 2u) * 32u + col] = p1.x; tileBu[(k0 + 3u) * 32u + col] = p1.y;
    tileBu[(k0 + 4u) * 32u + col] = p2.x; tileBu[(k0 + 5u) * 32u + col] = p2.y;
    tileBu[(k0 + 6u) * 32u + col] = p3.x; tileBu[(k0 + 7u) * 32u + col] = p3.y;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_v4 = params.K >> 3u;
    let n_tiles = (params.K + 31u) >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let gk0 = t * 32u + a_k0;
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M && gk0 + 7u < params.K) {
            let xb = gm * params.K + gk0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                var av: f32 = 0.0;
                if (gm < params.M && gk0 + i < params.K) { av = x[gm * params.K + gk0 + i]; }
                tileA[ta_base + i] = av;
            }
        }
        let v4_idx = t * 4u + b_half * 2u;
        if (!is_up) {
            if (gn < params.N && v4_idx < n_v4) {
                let wr = gn * n_v4 + v4_idx;
                store_bg8(k_off_b, b_row, wg_buf[wr]);
                if (v4_idx + 1u < n_v4) { store_bg8(k_off_b + 8u, b_row, wg_buf[wr + 1u]); }
                else { for (var i: u32 = 8u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N && v4_idx < n_v4) {
                let wr = gn * n_v4 + v4_idx;
                store_bu8(k_off_b, b_row, wu_buf[wr]);
                if (v4_idx + 1u < n_v4) { store_bu8(k_off_b + 8u, b_row, wu_buf[wr + 1u]); }
                else { for (var i: u32 = 8u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split Q8_0 Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 6 <= 8)
inline constexpr const char* kFusedGateUpGemmQ8_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_blk = params.K >> 5u;
    let n_v4 = n_blk << 1u;
    let row_sc = params.extra0;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + b * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (!is_up) {
            if (gn < params.N) {
                let sp = unpack_f16x2_ieee(wg_sc[gn * row_sc + (b >> 1u)]);
                let d = select(sp.x, sp.y, (b & 1u) != 0u);
                let q = wg_qs[gn * n_v4 + b * 2u + b_half];
                store_bg4(k_off_b + 0u,  b_row, unpack_s8x4(q.x) * d);
                store_bg4(k_off_b + 4u,  b_row, unpack_s8x4(q.y) * d);
                store_bg4(k_off_b + 8u,  b_row, unpack_s8x4(q.z) * d);
                store_bg4(k_off_b + 12u, b_row, unpack_s8x4(q.w) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sp = unpack_f16x2_ieee(wu_sc[gn * row_sc + (b >> 1u)]);
                let d = select(sp.x, sp.y, (b & 1u) != 0u);
                let q = wu_qs[gn * n_v4 + b * 2u + b_half];
                store_bu4(k_off_b + 0u,  b_row, unpack_s8x4(q.x) * d);
                store_bu4(k_off_b + 4u,  b_row, unpack_s8x4(q.y) * d);
                store_bu4(k_off_b + 8u,  b_row, unpack_s8x4(q.z) * d);
                store_bu4(k_off_b + 12u, b_row, unpack_s8x4(q.w) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split Q4_0 Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 6 <= 8)
inline constexpr const char* kFusedGateUpGemmQ4_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn nib4_sel(u: u32, is_hi: bool) -> vec4<f32> {
    let sh = select(0u, 4u, is_hi);
    return vec4<f32>(f32((u >> sh) & 0xFu), f32((u >> (8u + sh)) & 0xFu),
                     f32((u >> (16u + sh)) & 0xFu), f32((u >> (24u + sh)) & 0xFu)) - vec4<f32>(8.0);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let is_hi = b_half != 0u;
    let n_blk = params.K >> 5u;
    let row_sc = params.extra0;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + b * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (!is_up) {
            if (gn < params.N) {
                let sp = unpack_f16x2_ieee(wg_sc[gn * row_sc + (b >> 1u)]);
                let d = select(sp.x, sp.y, (b & 1u) != 0u);
                let q = wg_qs[gn * n_blk + b];
                store_bg4(k_off_b + 0u,  b_row, nib4_sel(q.x, is_hi) * d);
                store_bg4(k_off_b + 4u,  b_row, nib4_sel(q.y, is_hi) * d);
                store_bg4(k_off_b + 8u,  b_row, nib4_sel(q.z, is_hi) * d);
                store_bg4(k_off_b + 12u, b_row, nib4_sel(q.w, is_hi) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sp = unpack_f16x2_ieee(wu_sc[gn * row_sc + (b >> 1u)]);
                let d = select(sp.x, sp.y, (b & 1u) != 0u);
                let q = wu_qs[gn * n_blk + b];
                store_bu4(k_off_b + 0u,  b_row, nib4_sel(q.x, is_hi) * d);
                store_bu4(k_off_b + 4u,  b_row, nib4_sel(q.y, is_hi) * d);
                store_bu4(k_off_b + 8u,  b_row, nib4_sel(q.z, is_hi) * d);
                store_bu4(k_off_b + 12u, b_row, nib4_sel(q.w, is_hi) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Q4_K Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 4 <= 8)
inline constexpr const char* kFusedGateUpGemmQ4_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_v4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn nib4_sel(u: u32, is_hi: bool) -> vec4<f32> {
    let sh = select(0u, 4u, is_hi);
    return vec4<f32>(f32((u >> sh) & 0xFu), f32((u >> (8u + sh)) & 0xFu),
                     f32((u >> (16u + sh)) & 0xFu), f32((u >> (24u + sh)) & 0xFu));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) { let sh = j * 8u; return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u)); }
    let jj = j - 4u; let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu; let b = (s0 >> sh) & 0xFFu; let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let sb = t >> 3u; let sub_idx = t & 7u; let g = sub_idx >> 1u; let is_hi = (sub_idx & 1u) != 0u;
        if (!is_up) {
            if (gn < params.N) {
                let sb_v4 = (gn * n_sb + sb) * 9u;
                let v0 = wg_v4[sb_v4]; let dm = unpack_f16x2_ieee(v0.x);
                let sm = get_sm_k4(sub_idx, v0.y, v0.z, v0.w);
                let de = vec4<f32>(dm.x * sm.x); let me = vec4<f32>(-dm.y * sm.y);
                let q = wg_v4[sb_v4 + 1u + g * 2u + b_half];
                store_bg4(k_off_b + 0u,  b_row, fma(nib4_sel(q.x, is_hi), de, me));
                store_bg4(k_off_b + 4u,  b_row, fma(nib4_sel(q.y, is_hi), de, me));
                store_bg4(k_off_b + 8u,  b_row, fma(nib4_sel(q.z, is_hi), de, me));
                store_bg4(k_off_b + 12u, b_row, fma(nib4_sel(q.w, is_hi), de, me));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sb_v4 = (gn * n_sb + sb) * 9u;
                let v0 = wu_v4[sb_v4]; let dm = unpack_f16x2_ieee(v0.x);
                let sm = get_sm_k4(sub_idx, v0.y, v0.z, v0.w);
                let de = vec4<f32>(dm.x * sm.x); let me = vec4<f32>(-dm.y * sm.y);
                let q = wu_v4[sb_v4 + 1u + g * 2u + b_half];
                store_bu4(k_off_b + 0u,  b_row, fma(nib4_sel(q.x, is_hi), de, me));
                store_bu4(k_off_b + 4u,  b_row, fma(nib4_sel(q.y, is_hi), de, me));
                store_bu4(k_off_b + 8u,  b_row, fma(nib4_sel(q.z, is_hi), de, me));
                store_bu4(k_off_b + 12u, b_row, fma(nib4_sel(q.w, is_hi), de, me));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split Q6_K Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 6 <= 8)
inline constexpr const char* kFusedGateUpGemmQ6_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q6_unpack4(ql_w: u32, qh_w: u32, ql_sh: u32, qh_sh: u32) -> vec4<f32> {
    let q0 = ((ql_w >> ql_sh) & 0xFu) | (((qh_w >> qh_sh) & 3u) << 4u);
    let q1 = ((ql_w >> (8u + ql_sh)) & 0xFu) | (((qh_w >> (8u + qh_sh)) & 3u) << 4u);
    let q2 = ((ql_w >> (16u + ql_sh)) & 0xFu) | (((qh_w >> (16u + qh_sh)) & 3u) << 4u);
    let q3 = ((ql_w >> (24u + ql_sh)) & 0xFu) | (((qh_w >> (24u + qh_sh)) & 3u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3)) - vec4<f32>(32.0);
}
fn rd_sc_i8(sc_v: vec4<u32>, idx: u32) -> f32 {
    let w = select(select(sc_v.x, sc_v.y, (idx >> 2u) == 1u),
                   select(sc_v.z, sc_v.w, (idx >> 2u) == 3u), (idx >> 2u) >= 2u);
    let b = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return f32(b ^ 0x80u) - 128.0;
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;
    let row_sc = params.extra0;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let sb = t >> 3u; let sub32 = t & 7u; let half_blk = sub32 >> 2u; let qgrp = sub32 & 3u;
        let sc_idx = half_blk * 8u + b_half + qgrp * 2u;
        let ql_off = half_blk * 4u + (qgrp & 1u) * 2u + b_half;
        let qh_off = 8u + half_blk * 2u + b_half;
        let ql_sh = select(0u, 4u, qgrp >= 2u); let qh_sh = qgrp * 2u;
        if (!is_up) {
            if (gn < params.N) {
                let sb_v4 = (gn * n_sb + sb) * 13u;
                let dp = unpack_f16x2_ieee(wg_sc[gn * row_sc + (sb >> 1u)]);
                let ds = select(dp.x, dp.y, (sb & 1u) != 0u) * rd_sc_i8(wg_qs[sb_v4 + 12u], sc_idx);
                let ql = wg_qs[sb_v4 + ql_off]; let qh = wg_qs[sb_v4 + qh_off];
                store_bg4(k_off_b + 0u,  b_row, q6_unpack4(ql.x, qh.x, ql_sh, qh_sh) * ds);
                store_bg4(k_off_b + 4u,  b_row, q6_unpack4(ql.y, qh.y, ql_sh, qh_sh) * ds);
                store_bg4(k_off_b + 8u,  b_row, q6_unpack4(ql.z, qh.z, ql_sh, qh_sh) * ds);
                store_bg4(k_off_b + 12u, b_row, q6_unpack4(ql.w, qh.w, ql_sh, qh_sh) * ds);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sb_v4 = (gn * n_sb + sb) * 13u;
                let dp = unpack_f16x2_ieee(wu_sc[gn * row_sc + (sb >> 1u)]);
                let ds = select(dp.x, dp.y, (sb & 1u) != 0u) * rd_sc_i8(wu_qs[sb_v4 + 12u], sc_idx);
                let ql = wu_qs[sb_v4 + ql_off]; let qh = wu_qs[sb_v4 + qh_off];
                store_bu4(k_off_b + 0u,  b_row, q6_unpack4(ql.x, qh.x, ql_sh, qh_sh) * ds);
                store_bu4(k_off_b + 4u,  b_row, q6_unpack4(ql.y, qh.y, ql_sh, qh_sh) * ds);
                store_bu4(k_off_b + 8u,  b_row, q6_unpack4(ql.z, qh.z, ql_sh, qh_sh) * ds);
                store_bu4(k_off_b + 12u, b_row, q6_unpack4(ql.w, qh.w, ql_sh, qh_sh) * ds);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// MLX Affine 8-bit Fused Gate+Up Tiled 32x32x32 GEMM (EXACTLY 8 storage bindings <= 8!)
inline constexpr const char* kFusedGateUpGemmMlx8 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wg_bi: array<u32>;
@group(0) @binding(5) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(7) var<storage, read> wu_bi: array<u32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_tiles = params.K >> 5u;
    let n_v4 = params.K >> 4u;
    let gs_v4 = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let v = t * 2u + b_half;
        let g = v / gs_v4;
        let g_u = g >> 1u; let g_hi = (g & 1u) != 0u;
        if (!is_up) {
            if (gn < params.N) {
                let sc_idx = gn * row_sc + g_u;
                let sc = vec4<f32>(rd_half(wg_sc[sc_idx], g_hi, is_bf16));
                let bi = vec4<f32>(rd_half(wg_bi[sc_idx], g_hi, is_bf16));
                let q = wg_qs[gn * n_v4 + v];
                store_bg4(k_off_b + 0u,  b_row, fma(unpack_u8x4(q.x), sc, bi));
                store_bg4(k_off_b + 4u,  b_row, fma(unpack_u8x4(q.y), sc, bi));
                store_bg4(k_off_b + 8u,  b_row, fma(unpack_u8x4(q.z), sc, bi));
                store_bg4(k_off_b + 12u, b_row, fma(unpack_u8x4(q.w), sc, bi));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sc_idx = gn * row_sc + g_u;
                let sc = vec4<f32>(rd_half(wu_sc[sc_idx], g_hi, is_bf16));
                let bi = vec4<f32>(rd_half(wu_bi[sc_idx], g_hi, is_bf16));
                let q = wu_qs[gn * n_v4 + v];
                store_bu4(k_off_b + 0u,  b_row, fma(unpack_u8x4(q.x), sc, bi));
                store_bu4(k_off_b + 4u,  b_row, fma(unpack_u8x4(q.y), sc, bi));
                store_bu4(k_off_b + 8u,  b_row, fma(unpack_u8x4(q.z), sc, bi));
                store_bu4(k_off_b + 12u, b_row, fma(unpack_u8x4(q.w), sc, bi));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// MLX Affine 4-bit Fused Gate+Up Tiled 32x32x32 GEMM (EXACTLY 8 storage bindings <= 8!)
inline constexpr const char* kFusedGateUpGemmMlx4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wg_bi: array<u32>;
@group(0) @binding(5) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(7) var<storage, read> wu_bi: array<u32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn mlx4_lo(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFu), f32((u >> 4u) & 0xFu), f32((u >> 8u) & 0xFu), f32((u >> 12u) & 0xFu));
}
fn mlx4_hi(u: u32) -> vec4<f32> {
    return vec4<f32>(f32((u >> 16u) & 0xFu), f32((u >> 20u) & 0xFu), f32((u >> 24u) & 0xFu), f32((u >> 28u) & 0xFu));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_tiles = params.K >> 5u;
    let gs_v4 = max(1u, params.extra0 >> 5u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let g = t / gs_v4;
        let g_u = g >> 1u; let g_hi = (g & 1u) != 0u;
        if (!is_up) {
            if (gn < params.N) {
                let sc_idx = gn * row_sc + g_u;
                let sc = vec4<f32>(rd_half(wg_sc[sc_idx], g_hi, is_bf16));
                let bi = vec4<f32>(rd_half(wg_bi[sc_idx], g_hi, is_bf16));
                let q = wg_qs[gn * n_tiles + t];
                let w0 = select(q.x, q.z, b_half != 0u);
                let w1 = select(q.y, q.w, b_half != 0u);
                store_bg4(k_off_b + 0u,  b_row, fma(mlx4_lo(w0), sc, bi));
                store_bg4(k_off_b + 4u,  b_row, fma(mlx4_hi(w0), sc, bi));
                store_bg4(k_off_b + 8u,  b_row, fma(mlx4_lo(w1), sc, bi));
                store_bg4(k_off_b + 12u, b_row, fma(mlx4_hi(w1), sc, bi));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sc_idx = gn * row_sc + g_u;
                let sc = vec4<f32>(rd_half(wu_sc[sc_idx], g_hi, is_bf16));
                let bi = vec4<f32>(rd_half(wu_bi[sc_idx], g_hi, is_bf16));
                let q = wu_qs[gn * n_tiles + t];
                let w0 = select(q.x, q.z, b_half != 0u);
                let w1 = select(q.y, q.w, b_half != 0u);
                store_bu4(k_off_b + 0u,  b_row, fma(mlx4_lo(w0), sc, bi));
                store_bu4(k_off_b + 4u,  b_row, fma(mlx4_hi(w0), sc, bi));
                store_bu4(k_off_b + 8u,  b_row, fma(mlx4_lo(w1), sc, bi));
                store_bu4(k_off_b + 12u, b_row, fma(mlx4_hi(w1), sc, bi));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// ============================================================================
// PART D: Ultra-High-Occupancy 64x64x16 & Fused 64x32x16 Vectorized vec4-LDS Prefill GEMM
// - BM=64, BN=64, BK=16, @workgroup_size(8, 8) = 64 threads (2 Apple SIMDgroups)
// - 8x8 = 64 outputs per thread (16 vec4 accumulators)
// - tileA: array<vec4<f32>, 256> (4 KB) + tileB: array<vec4<f32>, 256> (4 KB) = 8,192 B (<= 16 KB!)
// - ONLY 4 128-bit vec4<f32> shared loads per 64 FP32 FMAs (16:1 FMA-to-LDS, ZERO bank conflicts!)
// - Pure core WGSL 1.0, <= 8 storage bindings, strictly uniform workgroupBarrier()
// ============================================================================

// Q8_0 Split 64x64x16 vec4-LDS Prefill GEMM (K % 32 == 0, Storage bindings: 6 <= 8)
inline constexpr const char* kGemmQ8_0Tiled64x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = row_sc_u32
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}

fn load_q8_4(gn: u32, row_u32: u32, u_idx: u32, row_sc: u32, blk: u32) -> vec4<f32> {
    if (gn >= params.N) { return vec4<f32>(0.0); }
    let sp = unpack_f16x2_ieee(w_scales[gn * row_sc + (blk >> 1u)]);
    let d = select(sp.x, sp.y, (blk & 1u) != 0u);
    return unpack_s8x4(w_qs[gn * row_u32 + u_idx]) * d;
}

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let n0 = wg.x * 64u + g4 * 4u;
    let k_v4 = params.K >> 2u;
    let n_tiles = params.K >> 4u;
    let row_sc = params.extra0;

    var c0 = vec4<f32>(0.0); var d0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0); var d1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0); var d2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0); var d3 = vec4<f32>(0.0);
    var c4 = vec4<f32>(0.0); var d4 = vec4<f32>(0.0);
    var c5 = vec4<f32>(0.0); var d5 = vec4<f32>(0.0);
    var c6 = vec4<f32>(0.0); var d6 = vec4<f32>(0.0);
    var c7 = vec4<f32>(0.0); var d7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;
    let bx0 = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
        if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
        if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
        if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
        tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
        tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
        tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
        tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);

        let blk = t >> 1u;
        let b0 = load_q8_4(n0 + 0u, k_v4, v_idx, row_sc, blk);
        let b1 = load_q8_4(n0 + 1u, k_v4, v_idx, row_sc, blk);
        let b2 = load_q8_4(n0 + 2u, k_v4, v_idx, row_sc, blk);
        let b3 = load_q8_4(n0 + 3u, k_v4, v_idx, row_sc, blk);
        tileB[(lk0 + 0u) * 16u + g4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
        tileB[(lk0 + 1u) * 16u + g4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
        tileB[(lk0 + 2u) * 16u + g4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
        tileB[(lk0 + 3u) * 16u + g4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let tb0 = tileB[k * 16u + bx0];
            let tb1 = tileB[k * 16u + bx0 + 1u];
            c0 = fma(vec4<f32>(ta0.x), tb0, c0); d0 = fma(vec4<f32>(ta0.x), tb1, d0);
            c1 = fma(vec4<f32>(ta0.y), tb0, c1); d1 = fma(vec4<f32>(ta0.y), tb1, d1);
            c2 = fma(vec4<f32>(ta0.z), tb0, c2); d2 = fma(vec4<f32>(ta0.z), tb1, d2);
            c3 = fma(vec4<f32>(ta0.w), tb0, c3); d3 = fma(vec4<f32>(ta0.w), tb1, d3);
            c4 = fma(vec4<f32>(ta1.x), tb0, c4); d4 = fma(vec4<f32>(ta1.x), tb1, d4);
            c5 = fma(vec4<f32>(ta1.y), tb0, c5); d5 = fma(vec4<f32>(ta1.y), tb1, d5);
            c6 = fma(vec4<f32>(ta1.z), tb0, c6); d6 = fma(vec4<f32>(ta1.z), tb1, d6);
            c7 = fma(vec4<f32>(ta1.w), tb0, c7); d7 = fma(vec4<f32>(ta1.w), tb1, d7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + lid.x * 8u;
    var bv0 = vec4<f32>(0.0); var bv1 = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bv0.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bv0.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bv0.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bv0.w = bias[cn0 + 3u]; }
        if (cn0 + 4u < params.N) { bv1.x = bias[cn0 + 4u]; }
        if (cn0 + 5u < params.N) { bv1.y = bias[cn0 + 5u]; }
        if (cn0 + 6u < params.N) { bv1.z = bias[cn0 + 6u]; }
        if (cn0 + 7u < params.N) { bv1.w = bias[cn0 + 7u]; }
    }
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, c0 + bv0); write_row4(rm0 + 0u, cn0 + 4u, d0 + bv1); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, c1 + bv0); write_row4(rm0 + 1u, cn0 + 4u, d1 + bv1); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, c2 + bv0); write_row4(rm0 + 2u, cn0 + 4u, d2 + bv1); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, c3 + bv0); write_row4(rm0 + 3u, cn0 + 4u, d3 + bv1); }
    if (rm0 + 4u < params.M) { write_row4(rm0 + 4u, cn0, c4 + bv0); write_row4(rm0 + 4u, cn0 + 4u, d4 + bv1); }
    if (rm0 + 5u < params.M) { write_row4(rm0 + 5u, cn0, c5 + bv0); write_row4(rm0 + 5u, cn0 + 4u, d5 + bv1); }
    if (rm0 + 6u < params.M) { write_row4(rm0 + 6u, cn0, c6 + bv0); write_row4(rm0 + 6u, cn0 + 4u, d6 + bv1); }
    if (rm0 + 7u < params.M) { write_row4(rm0 + 7u, cn0, c7 + bv0); write_row4(rm0 + 7u, cn0 + 4u, d7 + bv1); }
}
)wgsl";

// MLX Affine 8-bit 64x64x16 vec4-LDS Prefill GEMM (K % 16 == 0, gs % 16 == 0, Storage bindings: 7 <= 8)
inline constexpr const char* kGemmMlx8Tiled64x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn load_mlx8_4(gn: u32, row_u32: u32, u_idx: u32, row_sc: u32, g: u32, is_bf16: bool) -> vec4<f32> {
    if (gn >= params.N) { return vec4<f32>(0.0); }
    let sc_idx = gn * row_sc + (g >> 1u);
    let g_hi = (g & 1u) != 0u;
    let sc = vec4<f32>(rd_half(w_scales[sc_idx], g_hi, is_bf16));
    let bi = vec4<f32>(rd_half(w_biases[sc_idx], g_hi, is_bf16));
    return fma(unpack_u8x4(w_qs[gn * row_u32 + u_idx]), sc, bi);
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let n0 = wg.x * 64u + g4 * 4u;
    let k_v4 = params.K >> 2u;
    let n_tiles = params.K >> 4u;
    let gs_t = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;

    var c0 = vec4<f32>(0.0); var d0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0); var d1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0); var d2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0); var d3 = vec4<f32>(0.0);
    var c4 = vec4<f32>(0.0); var d4 = vec4<f32>(0.0);
    var c5 = vec4<f32>(0.0); var d5 = vec4<f32>(0.0);
    var c6 = vec4<f32>(0.0); var d6 = vec4<f32>(0.0);
    var c7 = vec4<f32>(0.0); var d7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;
    let bx0 = lid.x * 2u;

    var sc0 = vec4<f32>(0.0); var bi0 = vec4<f32>(0.0);
    var sc1 = vec4<f32>(0.0); var bi1 = vec4<f32>(0.0);
    var sc2 = vec4<f32>(0.0); var bi2 = vec4<f32>(0.0);
    var sc3 = vec4<f32>(0.0); var bi3 = vec4<f32>(0.0);

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        {
            var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
            var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
            if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
            if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
            if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
            if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
            tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
            tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
            tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
            tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);
        }

        if ((t % gs_t) == 0u) {
            let g = t / gs_t;
            let g_hi = (g & 1u) != 0u;
            let g_w = g >> 1u;
            if (n0 + 0u < params.N) { let si = (n0 + 0u) * row_sc + g_w; sc0 = vec4<f32>(rd_half(w_scales[si], g_hi, is_bf16)); bi0 = vec4<f32>(rd_half(w_biases[si], g_hi, is_bf16)); }
            if (n0 + 1u < params.N) { let si = (n0 + 1u) * row_sc + g_w; sc1 = vec4<f32>(rd_half(w_scales[si], g_hi, is_bf16)); bi1 = vec4<f32>(rd_half(w_biases[si], g_hi, is_bf16)); }
            if (n0 + 2u < params.N) { let si = (n0 + 2u) * row_sc + g_w; sc2 = vec4<f32>(rd_half(w_scales[si], g_hi, is_bf16)); bi2 = vec4<f32>(rd_half(w_biases[si], g_hi, is_bf16)); }
            if (n0 + 3u < params.N) { let si = (n0 + 3u) * row_sc + g_w; sc3 = vec4<f32>(rd_half(w_scales[si], g_hi, is_bf16)); bi3 = vec4<f32>(rd_half(w_biases[si], g_hi, is_bf16)); }
        }
        {
            var b0 = vec4<f32>(0.0); var b1 = vec4<f32>(0.0);
            var b2 = vec4<f32>(0.0); var b3 = vec4<f32>(0.0);
            if (n0 + 0u < params.N) { b0 = fma(unpack_u8x4(w_qs[(n0 + 0u) * k_v4 + v_idx]), sc0, bi0); }
            if (n0 + 1u < params.N) { b1 = fma(unpack_u8x4(w_qs[(n0 + 1u) * k_v4 + v_idx]), sc1, bi1); }
            if (n0 + 2u < params.N) { b2 = fma(unpack_u8x4(w_qs[(n0 + 2u) * k_v4 + v_idx]), sc2, bi2); }
            if (n0 + 3u < params.N) { b3 = fma(unpack_u8x4(w_qs[(n0 + 3u) * k_v4 + v_idx]), sc3, bi3); }
            tileB[(lk0 + 0u) * 16u + g4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
            tileB[(lk0 + 1u) * 16u + g4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
            tileB[(lk0 + 2u) * 16u + g4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
            tileB[(lk0 + 3u) * 16u + g4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let tb0 = tileB[k * 16u + bx0];
            let tb1 = tileB[k * 16u + bx0 + 1u];
            c0 = fma(vec4<f32>(ta0.x), tb0, c0); d0 = fma(vec4<f32>(ta0.x), tb1, d0);
            c1 = fma(vec4<f32>(ta0.y), tb0, c1); d1 = fma(vec4<f32>(ta0.y), tb1, d1);
            c2 = fma(vec4<f32>(ta0.z), tb0, c2); d2 = fma(vec4<f32>(ta0.z), tb1, d2);
            c3 = fma(vec4<f32>(ta0.w), tb0, c3); d3 = fma(vec4<f32>(ta0.w), tb1, d3);
            c4 = fma(vec4<f32>(ta1.x), tb0, c4); d4 = fma(vec4<f32>(ta1.x), tb1, d4);
            c5 = fma(vec4<f32>(ta1.y), tb0, c5); d5 = fma(vec4<f32>(ta1.y), tb1, d5);
            c6 = fma(vec4<f32>(ta1.z), tb0, c6); d6 = fma(vec4<f32>(ta1.z), tb1, d6);
            c7 = fma(vec4<f32>(ta1.w), tb0, c7); d7 = fma(vec4<f32>(ta1.w), tb1, d7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + lid.x * 8u;
    var bv0 = vec4<f32>(0.0); var bv1 = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bv0.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bv0.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bv0.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bv0.w = bias[cn0 + 3u]; }
        if (cn0 + 4u < params.N) { bv1.x = bias[cn0 + 4u]; }
        if (cn0 + 5u < params.N) { bv1.y = bias[cn0 + 5u]; }
        if (cn0 + 6u < params.N) { bv1.z = bias[cn0 + 6u]; }
        if (cn0 + 7u < params.N) { bv1.w = bias[cn0 + 7u]; }
    }
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, c0 + bv0); write_row4(rm0 + 0u, cn0 + 4u, d0 + bv1); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, c1 + bv0); write_row4(rm0 + 1u, cn0 + 4u, d1 + bv1); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, c2 + bv0); write_row4(rm0 + 2u, cn0 + 4u, d2 + bv1); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, c3 + bv0); write_row4(rm0 + 3u, cn0 + 4u, d3 + bv1); }
    if (rm0 + 4u < params.M) { write_row4(rm0 + 4u, cn0, c4 + bv0); write_row4(rm0 + 4u, cn0 + 4u, d4 + bv1); }
    if (rm0 + 5u < params.M) { write_row4(rm0 + 5u, cn0, c5 + bv0); write_row4(rm0 + 5u, cn0 + 4u, d5 + bv1); }
    if (rm0 + 6u < params.M) { write_row4(rm0 + 6u, cn0, c6 + bv0); write_row4(rm0 + 6u, cn0 + 4u, d6 + bv1); }
    if (rm0 + 7u < params.M) { write_row4(rm0 + 7u, cn0, c7 + bv0); write_row4(rm0 + 7u, cn0 + 4u, d7 + bv1); }
}
)wgsl";

// MLX Affine 4-bit 64x64x16 vec4-LDS Prefill GEMM (K % 32 == 0, gs % 32 == 0, Storage bindings: 7 <= 8)
inline constexpr const char* kGemmMlx4Tiled64x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> w_biases: array<u32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u4x4(u: u32, is_hi: bool) -> vec4<f32> {
    let v = select(u, u >> 16u, is_hi);
    return vec4<f32>(f32(v & 0xFu), f32((v >> 4u) & 0xFu), f32((v >> 8u) & 0xFu), f32((v >> 12u) & 0xFu));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn load_mlx4_4(gn: u32, row_u32: u32, u_idx: u32, is_hi: bool, row_sc: u32, g: u32, is_bf16: bool) -> vec4<f32> {
    if (gn >= params.N) { return vec4<f32>(0.0); }
    let sc_idx = gn * row_sc + (g >> 1u);
    let g_hi = (g & 1u) != 0u;
    let sc = vec4<f32>(rd_half(w_scales[sc_idx], g_hi, is_bf16));
    let bi = vec4<f32>(rd_half(w_biases[sc_idx], g_hi, is_bf16));
    return fma(unpack_u4x4(w_qs[gn * row_u32 + u_idx], is_hi), sc, bi);
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let n0 = wg.x * 64u + g4 * 4u;
    let k_v4 = params.K >> 2u;
    let row_u32 = params.K >> 3u;
    let n_tiles = params.K >> 4u;
    let gs_t = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let q_hi = (k4 & 1u) != 0u;

    var c0 = vec4<f32>(0.0); var d0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0); var d1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0); var d2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0); var d3 = vec4<f32>(0.0);
    var c4 = vec4<f32>(0.0); var d4 = vec4<f32>(0.0);
    var c5 = vec4<f32>(0.0); var d5 = vec4<f32>(0.0);
    var c6 = vec4<f32>(0.0); var d6 = vec4<f32>(0.0);
    var c7 = vec4<f32>(0.0); var d7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;
    let bx0 = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
        if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
        if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
        if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
        tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
        tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
        tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
        tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);

        let g = t / gs_t;
        let qu = t * 2u + (k4 >> 1u);
        let b0 = load_mlx4_4(n0 + 0u, row_u32, qu, q_hi, row_sc, g, is_bf16);
        let b1 = load_mlx4_4(n0 + 1u, row_u32, qu, q_hi, row_sc, g, is_bf16);
        let b2 = load_mlx4_4(n0 + 2u, row_u32, qu, q_hi, row_sc, g, is_bf16);
        let b3 = load_mlx4_4(n0 + 3u, row_u32, qu, q_hi, row_sc, g, is_bf16);
        tileB[(lk0 + 0u) * 16u + g4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
        tileB[(lk0 + 1u) * 16u + g4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
        tileB[(lk0 + 2u) * 16u + g4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
        tileB[(lk0 + 3u) * 16u + g4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let tb0 = tileB[k * 16u + bx0];
            let tb1 = tileB[k * 16u + bx0 + 1u];
            c0 = fma(vec4<f32>(ta0.x), tb0, c0); d0 = fma(vec4<f32>(ta0.x), tb1, d0);
            c1 = fma(vec4<f32>(ta0.y), tb0, c1); d1 = fma(vec4<f32>(ta0.y), tb1, d1);
            c2 = fma(vec4<f32>(ta0.z), tb0, c2); d2 = fma(vec4<f32>(ta0.z), tb1, d2);
            c3 = fma(vec4<f32>(ta0.w), tb0, c3); d3 = fma(vec4<f32>(ta0.w), tb1, d3);
            c4 = fma(vec4<f32>(ta1.x), tb0, c4); d4 = fma(vec4<f32>(ta1.x), tb1, d4);
            c5 = fma(vec4<f32>(ta1.y), tb0, c5); d5 = fma(vec4<f32>(ta1.y), tb1, d5);
            c6 = fma(vec4<f32>(ta1.z), tb0, c6); d6 = fma(vec4<f32>(ta1.z), tb1, d6);
            c7 = fma(vec4<f32>(ta1.w), tb0, c7); d7 = fma(vec4<f32>(ta1.w), tb1, d7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + lid.x * 8u;
    var bv0 = vec4<f32>(0.0); var bv1 = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bv0.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bv0.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bv0.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bv0.w = bias[cn0 + 3u]; }
        if (cn0 + 4u < params.N) { bv1.x = bias[cn0 + 4u]; }
        if (cn0 + 5u < params.N) { bv1.y = bias[cn0 + 5u]; }
        if (cn0 + 6u < params.N) { bv1.z = bias[cn0 + 6u]; }
        if (cn0 + 7u < params.N) { bv1.w = bias[cn0 + 7u]; }
    }
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, c0 + bv0); write_row4(rm0 + 0u, cn0 + 4u, d0 + bv1); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, c1 + bv0); write_row4(rm0 + 1u, cn0 + 4u, d1 + bv1); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, c2 + bv0); write_row4(rm0 + 2u, cn0 + 4u, d2 + bv1); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, c3 + bv0); write_row4(rm0 + 3u, cn0 + 4u, d3 + bv1); }
    if (rm0 + 4u < params.M) { write_row4(rm0 + 4u, cn0, c4 + bv0); write_row4(rm0 + 4u, cn0 + 4u, d4 + bv1); }
    if (rm0 + 5u < params.M) { write_row4(rm0 + 5u, cn0, c5 + bv0); write_row4(rm0 + 5u, cn0 + 4u, d5 + bv1); }
    if (rm0 + 6u < params.M) { write_row4(rm0 + 6u, cn0, c6 + bv0); write_row4(rm0 + 6u, cn0 + 4u, d6 + bv1); }
    if (rm0 + 7u < params.M) { write_row4(rm0 + 7u, cn0, c7 + bv0); write_row4(rm0 + 7u, cn0 + 4u, d7 + bv1); }
}
)wgsl";

// F16 64x64x16 vec4-LDS Prefill GEMM (K % 16 == 0, Storage bindings: 5 <= 8)
inline constexpr const char* kGemmF16Tiled64x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn load_f16_4(gn: u32, row_u32: u32, u0: u32) -> vec4<f32> {
    if (gn >= params.N) { return vec4<f32>(0.0); }
    let base = gn * row_u32 + u0;
    let p0 = unpack_f16x2_ieee(w[base]);
    let p1 = unpack_f16x2_ieee(w[base + 1u]);
    return vec4<f32>(p0.x, p0.y, p1.x, p1.y);
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let n0 = wg.x * 64u + g4 * 4u;
    let k_v4 = params.K >> 2u;
    let row_u32 = params.K >> 1u;
    let n_tiles = params.K >> 4u;

    var c0 = vec4<f32>(0.0); var d0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0); var d1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0); var d2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0); var d3 = vec4<f32>(0.0);
    var c4 = vec4<f32>(0.0); var d4 = vec4<f32>(0.0);
    var c5 = vec4<f32>(0.0); var d5 = vec4<f32>(0.0);
    var c6 = vec4<f32>(0.0); var d6 = vec4<f32>(0.0);
    var c7 = vec4<f32>(0.0); var d7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;
    let bx0 = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
        if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
        if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
        if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
        tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
        tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
        tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
        tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);

        let u0 = v_idx * 2u;
        let b0 = load_f16_4(n0 + 0u, row_u32, u0);
        let b1 = load_f16_4(n0 + 1u, row_u32, u0);
        let b2 = load_f16_4(n0 + 2u, row_u32, u0);
        let b3 = load_f16_4(n0 + 3u, row_u32, u0);
        tileB[(lk0 + 0u) * 16u + g4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
        tileB[(lk0 + 1u) * 16u + g4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
        tileB[(lk0 + 2u) * 16u + g4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
        tileB[(lk0 + 3u) * 16u + g4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let tb0 = tileB[k * 16u + bx0];
            let tb1 = tileB[k * 16u + bx0 + 1u];
            c0 = fma(vec4<f32>(ta0.x), tb0, c0); d0 = fma(vec4<f32>(ta0.x), tb1, d0);
            c1 = fma(vec4<f32>(ta0.y), tb0, c1); d1 = fma(vec4<f32>(ta0.y), tb1, d1);
            c2 = fma(vec4<f32>(ta0.z), tb0, c2); d2 = fma(vec4<f32>(ta0.z), tb1, d2);
            c3 = fma(vec4<f32>(ta0.w), tb0, c3); d3 = fma(vec4<f32>(ta0.w), tb1, d3);
            c4 = fma(vec4<f32>(ta1.x), tb0, c4); d4 = fma(vec4<f32>(ta1.x), tb1, d4);
            c5 = fma(vec4<f32>(ta1.y), tb0, c5); d5 = fma(vec4<f32>(ta1.y), tb1, d5);
            c6 = fma(vec4<f32>(ta1.z), tb0, c6); d6 = fma(vec4<f32>(ta1.z), tb1, d6);
            c7 = fma(vec4<f32>(ta1.w), tb0, c7); d7 = fma(vec4<f32>(ta1.w), tb1, d7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + lid.x * 8u;
    var bv0 = vec4<f32>(0.0); var bv1 = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bv0.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bv0.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bv0.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bv0.w = bias[cn0 + 3u]; }
        if (cn0 + 4u < params.N) { bv1.x = bias[cn0 + 4u]; }
        if (cn0 + 5u < params.N) { bv1.y = bias[cn0 + 5u]; }
        if (cn0 + 6u < params.N) { bv1.z = bias[cn0 + 6u]; }
        if (cn0 + 7u < params.N) { bv1.w = bias[cn0 + 7u]; }
    }
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, c0 + bv0); write_row4(rm0 + 0u, cn0 + 4u, d0 + bv1); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, c1 + bv0); write_row4(rm0 + 1u, cn0 + 4u, d1 + bv1); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, c2 + bv0); write_row4(rm0 + 2u, cn0 + 4u, d2 + bv1); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, c3 + bv0); write_row4(rm0 + 3u, cn0 + 4u, d3 + bv1); }
    if (rm0 + 4u < params.M) { write_row4(rm0 + 4u, cn0, c4 + bv0); write_row4(rm0 + 4u, cn0 + 4u, d4 + bv1); }
    if (rm0 + 5u < params.M) { write_row4(rm0 + 5u, cn0, c5 + bv0); write_row4(rm0 + 5u, cn0 + 4u, d5 + bv1); }
    if (rm0 + 6u < params.M) { write_row4(rm0 + 6u, cn0, c6 + bv0); write_row4(rm0 + 6u, cn0 + 4u, d6 + bv1); }
    if (rm0 + 7u < params.M) { write_row4(rm0 + 7u, cn0, c7 + bv0); write_row4(rm0 + 7u, cn0 + 4u, d7 + bv1); }
}
)wgsl";

// F32 64x64x16 vec4-LDS Prefill GEMM (K % 16 == 0, transpose_b == 1, Storage bindings: 5 <= 8)
inline constexpr const char* kGemmF32Tiled64x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;

fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let n0 = wg.x * 64u + g4 * 4u;
    let k_v4 = params.K >> 2u;
    let n_tiles = params.K >> 4u;

    var c0 = vec4<f32>(0.0); var d0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0); var d1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0); var d2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0); var d3 = vec4<f32>(0.0);
    var c4 = vec4<f32>(0.0); var d4 = vec4<f32>(0.0);
    var c5 = vec4<f32>(0.0); var d5 = vec4<f32>(0.0);
    var c6 = vec4<f32>(0.0); var d6 = vec4<f32>(0.0);
    var c7 = vec4<f32>(0.0); var d7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;
    let bx0 = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
        if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
        if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
        if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
        tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
        tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
        tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
        tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);

        var b0 = vec4<f32>(0.0); var b1 = vec4<f32>(0.0);
        var b2 = vec4<f32>(0.0); var b3 = vec4<f32>(0.0);
        if (n0 + 0u < params.N) { b0 = w[(n0 + 0u) * k_v4 + v_idx]; }
        if (n0 + 1u < params.N) { b1 = w[(n0 + 1u) * k_v4 + v_idx]; }
        if (n0 + 2u < params.N) { b2 = w[(n0 + 2u) * k_v4 + v_idx]; }
        if (n0 + 3u < params.N) { b3 = w[(n0 + 3u) * k_v4 + v_idx]; }
        tileB[(lk0 + 0u) * 16u + g4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
        tileB[(lk0 + 1u) * 16u + g4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
        tileB[(lk0 + 2u) * 16u + g4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
        tileB[(lk0 + 3u) * 16u + g4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let tb0 = tileB[k * 16u + bx0];
            let tb1 = tileB[k * 16u + bx0 + 1u];
            c0 = fma(vec4<f32>(ta0.x), tb0, c0); d0 = fma(vec4<f32>(ta0.x), tb1, d0);
            c1 = fma(vec4<f32>(ta0.y), tb0, c1); d1 = fma(vec4<f32>(ta0.y), tb1, d1);
            c2 = fma(vec4<f32>(ta0.z), tb0, c2); d2 = fma(vec4<f32>(ta0.z), tb1, d2);
            c3 = fma(vec4<f32>(ta0.w), tb0, c3); d3 = fma(vec4<f32>(ta0.w), tb1, d3);
            c4 = fma(vec4<f32>(ta1.x), tb0, c4); d4 = fma(vec4<f32>(ta1.x), tb1, d4);
            c5 = fma(vec4<f32>(ta1.y), tb0, c5); d5 = fma(vec4<f32>(ta1.y), tb1, d5);
            c6 = fma(vec4<f32>(ta1.z), tb0, c6); d6 = fma(vec4<f32>(ta1.z), tb1, d6);
            c7 = fma(vec4<f32>(ta1.w), tb0, c7); d7 = fma(vec4<f32>(ta1.w), tb1, d7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + lid.x * 8u;
    var bv0 = vec4<f32>(0.0); var bv1 = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bv0.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bv0.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bv0.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bv0.w = bias[cn0 + 3u]; }
        if (cn0 + 4u < params.N) { bv1.x = bias[cn0 + 4u]; }
        if (cn0 + 5u < params.N) { bv1.y = bias[cn0 + 5u]; }
        if (cn0 + 6u < params.N) { bv1.z = bias[cn0 + 6u]; }
        if (cn0 + 7u < params.N) { bv1.w = bias[cn0 + 7u]; }
    }
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, c0 + bv0); write_row4(rm0 + 0u, cn0 + 4u, d0 + bv1); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, c1 + bv0); write_row4(rm0 + 1u, cn0 + 4u, d1 + bv1); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, c2 + bv0); write_row4(rm0 + 2u, cn0 + 4u, d2 + bv1); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, c3 + bv0); write_row4(rm0 + 3u, cn0 + 4u, d3 + bv1); }
    if (rm0 + 4u < params.M) { write_row4(rm0 + 4u, cn0, c4 + bv0); write_row4(rm0 + 4u, cn0 + 4u, d4 + bv1); }
    if (rm0 + 5u < params.M) { write_row4(rm0 + 5u, cn0, c5 + bv0); write_row4(rm0 + 5u, cn0 + 4u, d5 + bv1); }
    if (rm0 + 6u < params.M) { write_row4(rm0 + 6u, cn0, c6 + bv0); write_row4(rm0 + 6u, cn0 + 4u, d6 + bv1); }
    if (rm0 + 7u < params.M) { write_row4(rm0 + 7u, cn0, c7 + bv0); write_row4(rm0 + 7u, cn0 + 4u, d7 + bv1); }
}
)wgsl";

// Fused Gate+Up+SwiGLU/GeGLU 64x32x16 vec4-LDS Prefill GEMM — Split Q8_0 (8 KB shared mem, 6 storage bindings)
inline constexpr const char* kFusedGateUpGemm64x32Q8_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<u32>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<u32>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA:  array<vec4<f32>, 256>;
var<workgroup> tileBg: array<vec4<f32>, 128>;
var<workgroup> tileBu: array<vec4<f32>, 128>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_s8x4(u: u32) -> vec4<f32> {
    let b = vec4<u32>(u, u >> 8u, u >> 16u, u >> 24u) & vec4<u32>(0xFFu);
    return vec4<f32>(b ^ vec4<u32>(0x80u)) - vec4<f32>(128.0);
}
fn act_glu4(g: vec4<f32>, u: vec4<f32>) -> vec4<f32> {
    if (params.act_mode == 0u) {
        return (g / (vec4<f32>(1.0) + exp(-clamp(g, vec4<f32>(-80.0), vec4<f32>(80.0))))) * u;
    }
    let gc = vec4<f32>(0.7978845608) * (g + vec4<f32>(0.044715) * g * g * g);
    return (vec4<f32>(0.5) * g * (vec4<f32>(1.0) + tanh(clamp(gc, vec4<f32>(-15.0), vec4<f32>(15.0))))) * u;
}
fn write_gu4(row: u32, cn0: u32, g: vec4<f32>, u: vec4<f32>) {
    let v = act_glu4(g, u);
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
    } else {
        if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
        if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
        if (cn0 + 2u < params.N) { y[base + 2u] = v.z; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let is_up = tid >= 32u;
    let c4 = (tid & 31u) >> 2u;
    let n0 = wg.x * 32u + c4 * 4u;
    let k_v4 = params.K >> 2u;
    let n_tiles = params.K >> 4u;
    let row_sc = params.extra0;

    var g0 = vec4<f32>(0.0); var u0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0);
    var g2 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0);
    var g3 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);
    var g4v = vec4<f32>(0.0); var u4 = vec4<f32>(0.0);
    var g5 = vec4<f32>(0.0); var u5 = vec4<f32>(0.0);
    var g6 = vec4<f32>(0.0); var u6 = vec4<f32>(0.0);
    var g7 = vec4<f32>(0.0); var u7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
        if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
        if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
        if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
        tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
        tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
        tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
        tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);

        let blk = t >> 1u;
        let blk_hi = (blk & 1u) != 0u;
        var b0 = vec4<f32>(0.0); var b1 = vec4<f32>(0.0);
        var b2 = vec4<f32>(0.0); var b3 = vec4<f32>(0.0);
        if (!is_up) {
            if (n0 + 0u < params.N) { let sp = unpack_f16x2_ieee(wg_sc[(n0 + 0u) * row_sc + (blk >> 1u)]); b0 = unpack_s8x4(wg_qs[(n0 + 0u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            if (n0 + 1u < params.N) { let sp = unpack_f16x2_ieee(wg_sc[(n0 + 1u) * row_sc + (blk >> 1u)]); b1 = unpack_s8x4(wg_qs[(n0 + 1u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            if (n0 + 2u < params.N) { let sp = unpack_f16x2_ieee(wg_sc[(n0 + 2u) * row_sc + (blk >> 1u)]); b2 = unpack_s8x4(wg_qs[(n0 + 2u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            if (n0 + 3u < params.N) { let sp = unpack_f16x2_ieee(wg_sc[(n0 + 3u) * row_sc + (blk >> 1u)]); b3 = unpack_s8x4(wg_qs[(n0 + 3u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            tileBg[(lk0 + 0u) * 8u + c4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
            tileBg[(lk0 + 1u) * 8u + c4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
            tileBg[(lk0 + 2u) * 8u + c4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
            tileBg[(lk0 + 3u) * 8u + c4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
        } else {
            if (n0 + 0u < params.N) { let sp = unpack_f16x2_ieee(wu_sc[(n0 + 0u) * row_sc + (blk >> 1u)]); b0 = unpack_s8x4(wu_qs[(n0 + 0u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            if (n0 + 1u < params.N) { let sp = unpack_f16x2_ieee(wu_sc[(n0 + 1u) * row_sc + (blk >> 1u)]); b1 = unpack_s8x4(wu_qs[(n0 + 1u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            if (n0 + 2u < params.N) { let sp = unpack_f16x2_ieee(wu_sc[(n0 + 2u) * row_sc + (blk >> 1u)]); b2 = unpack_s8x4(wu_qs[(n0 + 2u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            if (n0 + 3u < params.N) { let sp = unpack_f16x2_ieee(wu_sc[(n0 + 3u) * row_sc + (blk >> 1u)]); b3 = unpack_s8x4(wu_qs[(n0 + 3u) * k_v4 + v_idx]) * select(sp.x, sp.y, blk_hi); }
            tileBu[(lk0 + 0u) * 8u + c4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
            tileBu[(lk0 + 1u) * 8u + c4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
            tileBu[(lk0 + 2u) * 8u + c4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
            tileBu[(lk0 + 3u) * 8u + c4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let bg  = tileBg[k * 8u + lid.x];
            let bu  = tileBu[k * 8u + lid.x];
            g0  = fma(vec4<f32>(ta0.x), bg, g0);  u0 = fma(vec4<f32>(ta0.x), bu, u0);
            g1  = fma(vec4<f32>(ta0.y), bg, g1);  u1 = fma(vec4<f32>(ta0.y), bu, u1);
            g2  = fma(vec4<f32>(ta0.z), bg, g2);  u2 = fma(vec4<f32>(ta0.z), bu, u2);
            g3  = fma(vec4<f32>(ta0.w), bg, g3);  u3 = fma(vec4<f32>(ta0.w), bu, u3);
            g4v = fma(vec4<f32>(ta1.x), bg, g4v); u4 = fma(vec4<f32>(ta1.x), bu, u4);
            g5  = fma(vec4<f32>(ta1.y), bg, g5);  u5 = fma(vec4<f32>(ta1.y), bu, u5);
            g6  = fma(vec4<f32>(ta1.z), bg, g6);  u6 = fma(vec4<f32>(ta1.z), bu, u6);
            g7  = fma(vec4<f32>(ta1.w), bg, g7);  u7 = fma(vec4<f32>(ta1.w), bu, u7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 32u + lid.x * 4u;
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_gu4(rm0 + 0u, cn0, g0,  u0); }
    if (rm0 + 1u < params.M) { write_gu4(rm0 + 1u, cn0, g1,  u1); }
    if (rm0 + 2u < params.M) { write_gu4(rm0 + 2u, cn0, g2,  u2); }
    if (rm0 + 3u < params.M) { write_gu4(rm0 + 3u, cn0, g3,  u3); }
    if (rm0 + 4u < params.M) { write_gu4(rm0 + 4u, cn0, g4v, u4); }
    if (rm0 + 5u < params.M) { write_gu4(rm0 + 5u, cn0, g5,  u5); }
    if (rm0 + 6u < params.M) { write_gu4(rm0 + 6u, cn0, g6,  u6); }
    if (rm0 + 7u < params.M) { write_gu4(rm0 + 7u, cn0, g7,  u7); }
}
)wgsl";

// Fused Gate+Up+SwiGLU/GeGLU 64x32x16 vec4-LDS Prefill GEMM — MLX Affine 8-bit (8 KB shared mem, 8 storage bindings)
inline constexpr const char* kFusedGateUpGemm64x32Mlx8 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<u32>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wg_bi: array<u32>;
@group(0) @binding(5) var<storage, read> wu_qs: array<u32>;
@group(0) @binding(6) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(7) var<storage, read> wu_bi: array<u32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> tileA:  array<vec4<f32>, 256>;
var<workgroup> tileBg: array<vec4<f32>, 128>;
var<workgroup> tileBu: array<vec4<f32>, 128>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u8x4(u: u32) -> vec4<f32> {
    return vec4<f32>(f32(u & 0xFFu), f32((u >> 8u) & 0xFFu), f32((u >> 16u) & 0xFFu), f32(u >> 24u));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn act_glu4(g: vec4<f32>, u: vec4<f32>) -> vec4<f32> {
    if (params.act_mode == 0u) {
        return (g / (vec4<f32>(1.0) + exp(-clamp(g, vec4<f32>(-80.0), vec4<f32>(80.0))))) * u;
    }
    let gc = vec4<f32>(0.7978845608) * (g + vec4<f32>(0.044715) * g * g * g);
    return (vec4<f32>(0.5) * g * (vec4<f32>(1.0) + tanh(clamp(gc, vec4<f32>(-15.0), vec4<f32>(15.0))))) * u;
}
fn write_gu4(row: u32, cn0: u32, g: vec4<f32>, u: vec4<f32>) {
    let v = act_glu4(g, u);
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
    } else {
        if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
        if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
        if (cn0 + 2u < params.N) { y[base + 2u] = v.z; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let is_up = tid >= 32u;
    let c4 = (tid & 31u) >> 2u;
    let n0 = wg.x * 32u + c4 * 4u;
    let k_v4 = params.K >> 2u;
    let n_tiles = params.K >> 4u;
    let gs_t = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;

    var g0 = vec4<f32>(0.0); var u0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0);
    var g2 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0);
    var g3 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);
    var g4v = vec4<f32>(0.0); var u4 = vec4<f32>(0.0);
    var g5 = vec4<f32>(0.0); var u5 = vec4<f32>(0.0);
    var g6 = vec4<f32>(0.0); var u6 = vec4<f32>(0.0);
    var g7 = vec4<f32>(0.0); var u7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;

    var sc0 = vec4<f32>(0.0); var bi0 = vec4<f32>(0.0);
    var sc1 = vec4<f32>(0.0); var bi1 = vec4<f32>(0.0);
    var sc2 = vec4<f32>(0.0); var bi2 = vec4<f32>(0.0);
    var sc3 = vec4<f32>(0.0); var bi3 = vec4<f32>(0.0);

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        {
            var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
            var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
            if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
            if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
            if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
            if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
            tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
            tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
            tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
            tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);
        }

        if ((t % gs_t) == 0u) {
            let g = t / gs_t;
            let g_hi = (g & 1u) != 0u;
            let g_w = g >> 1u;
            if (!is_up) {
                if (n0 + 0u < params.N) { let si = (n0 + 0u) * row_sc + g_w; sc0 = vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)); bi0 = vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16)); }
                if (n0 + 1u < params.N) { let si = (n0 + 1u) * row_sc + g_w; sc1 = vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)); bi1 = vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16)); }
                if (n0 + 2u < params.N) { let si = (n0 + 2u) * row_sc + g_w; sc2 = vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)); bi2 = vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16)); }
                if (n0 + 3u < params.N) { let si = (n0 + 3u) * row_sc + g_w; sc3 = vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)); bi3 = vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16)); }
            } else {
                if (n0 + 0u < params.N) { let si = (n0 + 0u) * row_sc + g_w; sc0 = vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)); bi0 = vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16)); }
                if (n0 + 1u < params.N) { let si = (n0 + 1u) * row_sc + g_w; sc1 = vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)); bi1 = vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16)); }
                if (n0 + 2u < params.N) { let si = (n0 + 2u) * row_sc + g_w; sc2 = vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)); bi2 = vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16)); }
                if (n0 + 3u < params.N) { let si = (n0 + 3u) * row_sc + g_w; sc3 = vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)); bi3 = vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16)); }
            }
        }
        {
            var b0 = vec4<f32>(0.0); var b1 = vec4<f32>(0.0);
            var b2 = vec4<f32>(0.0); var b3 = vec4<f32>(0.0);
            if (!is_up) {
                if (n0 + 0u < params.N) { b0 = fma(unpack_u8x4(wg_qs[(n0 + 0u) * k_v4 + v_idx]), sc0, bi0); }
                if (n0 + 1u < params.N) { b1 = fma(unpack_u8x4(wg_qs[(n0 + 1u) * k_v4 + v_idx]), sc1, bi1); }
                if (n0 + 2u < params.N) { b2 = fma(unpack_u8x4(wg_qs[(n0 + 2u) * k_v4 + v_idx]), sc2, bi2); }
                if (n0 + 3u < params.N) { b3 = fma(unpack_u8x4(wg_qs[(n0 + 3u) * k_v4 + v_idx]), sc3, bi3); }
                tileBg[(lk0 + 0u) * 8u + c4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
                tileBg[(lk0 + 1u) * 8u + c4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
                tileBg[(lk0 + 2u) * 8u + c4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
                tileBg[(lk0 + 3u) * 8u + c4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
            } else {
                if (n0 + 0u < params.N) { b0 = fma(unpack_u8x4(wu_qs[(n0 + 0u) * k_v4 + v_idx]), sc0, bi0); }
                if (n0 + 1u < params.N) { b1 = fma(unpack_u8x4(wu_qs[(n0 + 1u) * k_v4 + v_idx]), sc1, bi1); }
                if (n0 + 2u < params.N) { b2 = fma(unpack_u8x4(wu_qs[(n0 + 2u) * k_v4 + v_idx]), sc2, bi2); }
                if (n0 + 3u < params.N) { b3 = fma(unpack_u8x4(wu_qs[(n0 + 3u) * k_v4 + v_idx]), sc3, bi3); }
                tileBu[(lk0 + 0u) * 8u + c4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
                tileBu[(lk0 + 1u) * 8u + c4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
                tileBu[(lk0 + 2u) * 8u + c4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
                tileBu[(lk0 + 3u) * 8u + c4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
            }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let bg  = tileBg[k * 8u + lid.x];
            let bu  = tileBu[k * 8u + lid.x];
            g0  = fma(vec4<f32>(ta0.x), bg, g0);  u0 = fma(vec4<f32>(ta0.x), bu, u0);
            g1  = fma(vec4<f32>(ta0.y), bg, g1);  u1 = fma(vec4<f32>(ta0.y), bu, u1);
            g2  = fma(vec4<f32>(ta0.z), bg, g2);  u2 = fma(vec4<f32>(ta0.z), bu, u2);
            g3  = fma(vec4<f32>(ta0.w), bg, g3);  u3 = fma(vec4<f32>(ta0.w), bu, u3);
            g4v = fma(vec4<f32>(ta1.x), bg, g4v); u4 = fma(vec4<f32>(ta1.x), bu, u4);
            g5  = fma(vec4<f32>(ta1.y), bg, g5);  u5 = fma(vec4<f32>(ta1.y), bu, u5);
            g6  = fma(vec4<f32>(ta1.z), bg, g6);  u6 = fma(vec4<f32>(ta1.z), bu, u6);
            g7  = fma(vec4<f32>(ta1.w), bg, g7);  u7 = fma(vec4<f32>(ta1.w), bu, u7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 32u + lid.x * 4u;
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_gu4(rm0 + 0u, cn0, g0,  u0); }
    if (rm0 + 1u < params.M) { write_gu4(rm0 + 1u, cn0, g1,  u1); }
    if (rm0 + 2u < params.M) { write_gu4(rm0 + 2u, cn0, g2,  u2); }
    if (rm0 + 3u < params.M) { write_gu4(rm0 + 3u, cn0, g3,  u3); }
    if (rm0 + 4u < params.M) { write_gu4(rm0 + 4u, cn0, g4v, u4); }
    if (rm0 + 5u < params.M) { write_gu4(rm0 + 5u, cn0, g5,  u5); }
    if (rm0 + 6u < params.M) { write_gu4(rm0 + 6u, cn0, g6,  u6); }
    if (rm0 + 7u < params.M) { write_gu4(rm0 + 7u, cn0, g7,  u7); }
}
)wgsl";

// Fused Gate+Up+SwiGLU/GeGLU 64x32x16 vec4-LDS Prefill GEMM — MLX Affine 4-bit (8 KB shared mem, 8 storage bindings)
inline constexpr const char* kFusedGateUpGemm64x32Mlx4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<u32>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wg_bi: array<u32>;
@group(0) @binding(5) var<storage, read> wu_qs: array<u32>;
@group(0) @binding(6) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(7) var<storage, read> wu_bi: array<u32>;
@group(0) @binding(8) var<storage, read_write> y: array<f32>;

var<workgroup> tileA:  array<vec4<f32>, 256>;
var<workgroup> tileBg: array<vec4<f32>, 128>;
var<workgroup> tileBu: array<vec4<f32>, 128>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn unpack_u4x4(u: u32, is_hi: bool) -> vec4<f32> {
    let v = select(u, u >> 16u, is_hi);
    return vec4<f32>(f32(v & 0xFu), f32((v >> 4u) & 0xFu), f32((v >> 8u) & 0xFu), f32((v >> 12u) & 0xFu));
}
fn rd_half(word: u32, is_hi: bool, is_bf16: bool) -> f32 {
    if (is_bf16) {
        let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, is_hi);
        return bitcast<f32>(bits);
    }
    let p = unpack_f16x2_ieee(word);
    return select(p.x, p.y, is_hi);
}
fn act_glu4(g: vec4<f32>, u: vec4<f32>) -> vec4<f32> {
    if (params.act_mode == 0u) {
        return (g / (vec4<f32>(1.0) + exp(-clamp(g, vec4<f32>(-80.0), vec4<f32>(80.0))))) * u;
    }
    let gc = vec4<f32>(0.7978845608) * (g + vec4<f32>(0.044715) * g * g * g);
    return (vec4<f32>(0.5) * g * (vec4<f32>(1.0) + tanh(clamp(gc, vec4<f32>(-15.0), vec4<f32>(15.0))))) * u;
}
fn write_gu4(row: u32, cn0: u32, g: vec4<f32>, u: vec4<f32>) {
    let v = act_glu4(g, u);
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
    } else {
        if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
        if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
        if (cn0 + 2u < params.N) { y[base + 2u] = v.z; }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 8u + lid.x;
    let g4 = tid >> 2u;
    let k4 = tid & 3u;
    let lk0 = k4 * 4u;
    let m0 = wg.y * 64u + g4 * 4u;
    let is_up = tid >= 32u;
    let c4 = (tid & 31u) >> 2u;
    let n0 = wg.x * 32u + c4 * 4u;
    let k_v4 = params.K >> 2u;
    let row_u32 = params.K >> 3u;
    let n_tiles = params.K >> 4u;
    let gs_t = max(1u, params.extra0 >> 4u);
    let row_sc = params.extra1 >> 1u;
    let is_bf16 = (params.extra1 & 1u) != 0u;
    let q_hi = (k4 & 1u) != 0u;

    var g0 = vec4<f32>(0.0); var u0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0);
    var g2 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0);
    var g3 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);
    var g4v = vec4<f32>(0.0); var u4 = vec4<f32>(0.0);
    var g5 = vec4<f32>(0.0); var u5 = vec4<f32>(0.0);
    var g6 = vec4<f32>(0.0); var u6 = vec4<f32>(0.0);
    var g7 = vec4<f32>(0.0); var u7 = vec4<f32>(0.0);

    let ay0 = lid.y * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let v_idx = t * 4u + k4;
        var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
        if (m0 + 0u < params.M) { a0 = x[(m0 + 0u) * k_v4 + v_idx]; }
        if (m0 + 1u < params.M) { a1 = x[(m0 + 1u) * k_v4 + v_idx]; }
        if (m0 + 2u < params.M) { a2 = x[(m0 + 2u) * k_v4 + v_idx]; }
        if (m0 + 3u < params.M) { a3 = x[(m0 + 3u) * k_v4 + v_idx]; }
        tileA[(lk0 + 0u) * 16u + g4] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
        tileA[(lk0 + 1u) * 16u + g4] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
        tileA[(lk0 + 2u) * 16u + g4] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
        tileA[(lk0 + 3u) * 16u + g4] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);

        let g = t / gs_t;
        let g_hi = (g & 1u) != 0u;
        let g_w = g >> 1u;
        let qu = t * 2u + (k4 >> 1u);
        var b0 = vec4<f32>(0.0); var b1 = vec4<f32>(0.0);
        var b2 = vec4<f32>(0.0); var b3 = vec4<f32>(0.0);
        if (!is_up) {
            if (n0 + 0u < params.N) { let si = (n0 + 0u) * row_sc + g_w; b0 = fma(unpack_u4x4(wg_qs[(n0 + 0u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16))); }
            if (n0 + 1u < params.N) { let si = (n0 + 1u) * row_sc + g_w; b1 = fma(unpack_u4x4(wg_qs[(n0 + 1u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16))); }
            if (n0 + 2u < params.N) { let si = (n0 + 2u) * row_sc + g_w; b2 = fma(unpack_u4x4(wg_qs[(n0 + 2u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16))); }
            if (n0 + 3u < params.N) { let si = (n0 + 3u) * row_sc + g_w; b3 = fma(unpack_u4x4(wg_qs[(n0 + 3u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wg_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wg_bi[si], g_hi, is_bf16))); }
            tileBg[(lk0 + 0u) * 8u + c4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
            tileBg[(lk0 + 1u) * 8u + c4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
            tileBg[(lk0 + 2u) * 8u + c4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
            tileBg[(lk0 + 3u) * 8u + c4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
        } else {
            if (n0 + 0u < params.N) { let si = (n0 + 0u) * row_sc + g_w; b0 = fma(unpack_u4x4(wu_qs[(n0 + 0u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16))); }
            if (n0 + 1u < params.N) { let si = (n0 + 1u) * row_sc + g_w; b1 = fma(unpack_u4x4(wu_qs[(n0 + 1u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16))); }
            if (n0 + 2u < params.N) { let si = (n0 + 2u) * row_sc + g_w; b2 = fma(unpack_u4x4(wu_qs[(n0 + 2u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16))); }
            if (n0 + 3u < params.N) { let si = (n0 + 3u) * row_sc + g_w; b3 = fma(unpack_u4x4(wu_qs[(n0 + 3u) * row_u32 + qu], q_hi), vec4<f32>(rd_half(wu_sc[si], g_hi, is_bf16)), vec4<f32>(rd_half(wu_bi[si], g_hi, is_bf16))); }
            tileBu[(lk0 + 0u) * 8u + c4] = vec4<f32>(b0.x, b1.x, b2.x, b3.x);
            tileBu[(lk0 + 1u) * 8u + c4] = vec4<f32>(b0.y, b1.y, b2.y, b3.y);
            tileBu[(lk0 + 2u) * 8u + c4] = vec4<f32>(b0.z, b1.z, b2.z, b3.z);
            tileBu[(lk0 + 3u) * 8u + c4] = vec4<f32>(b0.w, b1.w, b2.w, b3.w);
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let ta0 = tileA[k * 16u + ay0];
            let ta1 = tileA[k * 16u + ay0 + 1u];
            let bg  = tileBg[k * 8u + lid.x];
            let bu  = tileBu[k * 8u + lid.x];
            g0  = fma(vec4<f32>(ta0.x), bg, g0);  u0 = fma(vec4<f32>(ta0.x), bu, u0);
            g1  = fma(vec4<f32>(ta0.y), bg, g1);  u1 = fma(vec4<f32>(ta0.y), bu, u1);
            g2  = fma(vec4<f32>(ta0.z), bg, g2);  u2 = fma(vec4<f32>(ta0.z), bu, u2);
            g3  = fma(vec4<f32>(ta0.w), bg, g3);  u3 = fma(vec4<f32>(ta0.w), bu, u3);
            g4v = fma(vec4<f32>(ta1.x), bg, g4v); u4 = fma(vec4<f32>(ta1.x), bu, u4);
            g5  = fma(vec4<f32>(ta1.y), bg, g5);  u5 = fma(vec4<f32>(ta1.y), bu, u5);
            g6  = fma(vec4<f32>(ta1.z), bg, g6);  u6 = fma(vec4<f32>(ta1.z), bu, u6);
            g7  = fma(vec4<f32>(ta1.w), bg, g7);  u7 = fma(vec4<f32>(ta1.w), bu, u7);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 32u + lid.x * 4u;
    let rm0 = wg.y * 64u + lid.y * 8u;
    if (rm0 + 0u < params.M) { write_gu4(rm0 + 0u, cn0, g0,  u0); }
    if (rm0 + 1u < params.M) { write_gu4(rm0 + 1u, cn0, g1,  u1); }
    if (rm0 + 2u < params.M) { write_gu4(rm0 + 2u, cn0, g2,  u2); }
    if (rm0 + 3u < params.M) { write_gu4(rm0 + 3u, cn0, g3,  u3); }
    if (rm0 + 4u < params.M) { write_gu4(rm0 + 4u, cn0, g4v, u4); }
    if (rm0 + 5u < params.M) { write_gu4(rm0 + 5u, cn0, g5,  u5); }
    if (rm0 + 6u < params.M) { write_gu4(rm0 + 6u, cn0, g6,  u6); }
    if (rm0 + 7u < params.M) { write_gu4(rm0 + 7u, cn0, g7,  u7); }
}
)wgsl";

// ----------------------------------------------------------------------------
// 19. Row-Sharded Paste Kernel + Native Split Q5_0 & Path-C Q5_K Kernels
//     (ALL strictly <= 8 storage bindings and <= 16,384 B workgroup memory!)
// ----------------------------------------------------------------------------

// Paste columns src[M, col_count] into dst[M, N] at col_start (+ optional residual[M, N])
// Storage bindings: 3 (<= 8)
inline constexpr const char* kPasteCols = R"wgsl(
struct Params {
    M: u32,
    N: u32,
    col_start: u32,
    col_count: u32,
    has_residual: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> residual: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.M * params.col_count;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let m = idx / params.col_count;
        let c = idx % params.col_count;
        let dst_idx = m * params.N + params.col_start + c;
        var v = src[idx];
        if (params.has_residual != 0u) {
            v = v + residual[dst_idx];
        }
        dst[dst_idx] = v;
        idx = idx + stride;
    }
}
)wgsl";

// Split Q5_0 Vectorized Multi-Row GEMV
// w_qs: N * n_blk vec4<u32> (low 4-bit nibbles identical to Q4_0)
// w_meta: N * row_meta_u32 u32 ([0..n_blk-1] = qh u32; [n_blk..row_meta-1] = packed f16 d pairs)
// Storage bindings: 6 (<= 8), shared memory: 1,056 B
inline constexpr const char* kGemvQ5_0Vec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32, // extra0 = row_meta_u32
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_meta: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5_lo4(u: u32, qh4: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((u & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> 8u) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> 16u) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> 24u) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u)));
}
fn q5_hi4(u: u32, qh4: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(((u >> 4u) & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> 12u) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> 20u) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> 28u) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u)));
}
fn dot_q5_blk(q: vec4<u32>, qh: u32,
              x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
              x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>,
              x_sum16: f32) -> f32 {
    let s_lo = dot(q5_lo4(q.x, qh), x0)
             + dot(q5_lo4(q.y, qh >> 4u), x1)
             + dot(q5_lo4(q.z, qh >> 8u), x2)
             + dot(q5_lo4(q.w, qh >> 12u), x3);
    let s_hi = dot(q5_hi4(q.x, qh >> 16u), x4)
             + dot(q5_hi4(q.y, qh >> 20u), x5)
             + dot(q5_hi4(q.z, qh >> 24u), x6)
             + dot(q5_hi4(q.w, qh >> 28u), x7);
    return (s_lo + s_hi) - x_sum16;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_blk = params.K >> 5u;
    let row_meta = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_blk; let s0 = r0 * row_meta;
        let w1 = r1 * n_blk; let s1 = r1 * row_meta;
        let w2 = r2 * n_blk; let s2 = r2 * row_meta;
        let w3 = r3 * n_blk; let s3 = r3 * row_meta;
        var b = lx;
        while (b < n_blk) {
            let b_u = n_blk + (b >> 1u);
            let b_hi = (b & 1u) != 0u;
            let xb = x_base + b * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let x_sum16 = 16.0 * (xs.x + xs.y + xs.z + xs.w);

            let sp0 = unpack_f16x2_ieee(w_meta[s0 + b_u]);
            acc0 = fma(select(sp0.x, sp0.y, b_hi), dot_q5_blk(w_qs[w0 + b], w_meta[s0 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum16), acc0);
            let sp1 = unpack_f16x2_ieee(w_meta[s1 + b_u]);
            acc1 = fma(select(sp1.x, sp1.y, b_hi), dot_q5_blk(w_qs[w1 + b], w_meta[s1 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum16), acc1);
            let sp2 = unpack_f16x2_ieee(w_meta[s2 + b_u]);
            acc2 = fma(select(sp2.x, sp2.y, b_hi), dot_q5_blk(w_qs[w2 + b], w_meta[s2 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum16), acc2);
            let sp3 = unpack_f16x2_ieee(w_meta[s3 + b_u]);
            acc3 = fma(select(sp3.x, sp3.y, b_hi), dot_q5_blk(w_qs[w3 + b], w_meta[s3 + b], x0, x1, x2, x3, x4, x5, x6, x7, x_sum16), acc3);
            b = b + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split Q5_0 Tiled 32x64x32 Cooperative-Dequant GEMM
// Storage bindings: 6 (<= 8), shared memory: 12,288 B (<= 16,384 B)
inline constexpr const char* kGemmQ5_0Tiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_meta: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5_sel4(u: u32, qh4: u32, is_hi: bool) -> vec4<f32> {
    let sh = select(0u, 4u, is_hi);
    return vec4<f32>(
        f32(((u >> sh) & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> (8u + sh)) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> (16u + sh)) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> (24u + sh)) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u))) - vec4<f32>(16.0);
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let is_hi = b_half != 0u;
    let n_blk = params.K >> 5u;
    let row_meta = params.extra0;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + b * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let mbase = gn * row_meta;
            let qh_raw = w_meta[mbase + b];
            let qh_h = select(qh_raw, qh_raw >> 16u, is_hi);
            let sp = unpack_f16x2_ieee(w_meta[mbase + n_blk + (b >> 1u)]);
            let d = select(sp.x, sp.y, (b & 1u) != 0u);
            let q = w_qs[gn * n_blk + b];
            store_b4(k_off_b + 0u,  b_row, q5_sel4(q.x, qh_h, is_hi) * d);
            store_b4(k_off_b + 4u,  b_row, q5_sel4(q.y, qh_h >> 4u, is_hi) * d);
            store_b4(k_off_b + 8u,  b_row, q5_sel4(q.z, qh_h >> 8u, is_hi) * d);
            store_b4(k_off_b + 12u, b_row, q5_sel4(q.w, qh_h >> 12u, is_hi) * d);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split Q5_0 Fused Gate+Up GEMV (Storage bindings: 6 <= 8, smem: 1,056 B)
inline constexpr const char* kFusedGateUpGemvQ5_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_meta: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5_lo4(u: u32, qh4: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((u & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> 8u) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> 16u) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> 24u) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u)));
}
fn q5_hi4(u: u32, qh4: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(((u >> 4u) & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> 12u) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> 20u) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> 28u) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u)));
}
fn dot_q5_blk(q: vec4<u32>, qh: u32,
              x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
              x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>,
              x_sum16: f32) -> f32 {
    let s_lo = dot(q5_lo4(q.x, qh), x0)
             + dot(q5_lo4(q.y, qh >> 4u), x1)
             + dot(q5_lo4(q.z, qh >> 8u), x2)
             + dot(q5_lo4(q.w, qh >> 12u), x3);
    let s_hi = dot(q5_hi4(q.x, qh >> 16u), x4)
             + dot(q5_hi4(q.y, qh >> 20u), x5)
             + dot(q5_hi4(q.z, qh >> 24u), x6)
             + dot(q5_hi4(q.w, qh >> 28u), x7);
    return (s_lo + s_hi) - x_sum16;
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_blk = params.K >> 5u;
    let row_meta = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        let w0 = r0 * n_blk; let s0 = r0 * row_meta;
        let w1 = r1 * n_blk; let s1 = r1 * row_meta;
        var b = lx;
        while (b < n_blk) {
            let b_u = n_blk + (b >> 1u); let b_hi = (b & 1u) != 0u;
            let xb = x_base + b * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let xsum16 = 16.0 * (xs.x + xs.y + xs.z + xs.w);

            let gp0 = unpack_f16x2_ieee(wg_meta[s0 + b_u]);
            g0 = fma(select(gp0.x, gp0.y, b_hi), dot_q5_blk(wg_qs[w0 + b], wg_meta[s0 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), g0);
            let up0 = unpack_f16x2_ieee(wu_meta[s0 + b_u]);
            u0 = fma(select(up0.x, up0.y, b_hi), dot_q5_blk(wu_qs[w0 + b], wu_meta[s0 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), u0);
            let gp1 = unpack_f16x2_ieee(wg_meta[s1 + b_u]);
            g1 = fma(select(gp1.x, gp1.y, b_hi), dot_q5_blk(wg_qs[w1 + b], wg_meta[s1 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), g1);
            let up1 = unpack_f16x2_ieee(wu_meta[s1 + b_u]);
            u1 = fma(select(up1.x, up1.y, b_hi), dot_q5_blk(wu_qs[w1 + b], wu_meta[s1 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), u1);
            b = b + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split Q5_0 Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 6 <= 8, smem: 12,288 B)
inline constexpr const char* kFusedGateUpGemmQ5_0 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_meta: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5_sel4(u: u32, qh4: u32, is_hi: bool) -> vec4<f32> {
    let sh = select(0u, 4u, is_hi);
    return vec4<f32>(
        f32(((u >> sh) & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> (8u + sh)) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> (16u + sh)) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> (24u + sh)) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u))) - vec4<f32>(16.0);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let is_hi = b_half != 0u;
    let n_blk = params.K >> 5u;
    let row_meta = params.extra0;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + b * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (!is_up) {
            if (gn < params.N) {
                let mbase = gn * row_meta;
                let qh_raw = wg_meta[mbase + b];
                let qh_h = select(qh_raw, qh_raw >> 16u, is_hi);
                let sp = unpack_f16x2_ieee(wg_meta[mbase + n_blk + (b >> 1u)]);
                let d = select(sp.x, sp.y, (b & 1u) != 0u);
                let q = wg_qs[gn * n_blk + b];
                store_bg4(k_off_b + 0u,  b_row, q5_sel4(q.x, qh_h, is_hi) * d);
                store_bg4(k_off_b + 4u,  b_row, q5_sel4(q.y, qh_h >> 4u, is_hi) * d);
                store_bg4(k_off_b + 8u,  b_row, q5_sel4(q.z, qh_h >> 8u, is_hi) * d);
                store_bg4(k_off_b + 12u, b_row, q5_sel4(q.w, qh_h >> 12u, is_hi) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let mbase = gn * row_meta;
                let qh_raw = wu_meta[mbase + b];
                let qh_h = select(qh_raw, qh_raw >> 16u, is_hi);
                let sp = unpack_f16x2_ieee(wu_meta[mbase + n_blk + (b >> 1u)]);
                let d = select(sp.x, sp.y, (b & 1u) != 0u);
                let q = wu_qs[gn * n_blk + b];
                store_bu4(k_off_b + 0u,  b_row, q5_sel4(q.x, qh_h, is_hi) * d);
                store_bu4(k_off_b + 4u,  b_row, q5_sel4(q.y, qh_h >> 4u, is_hi) * d);
                store_bu4(k_off_b + 8u,  b_row, q5_sel4(q.z, qh_h >> 8u, is_hi) * d);
                store_bu4(k_off_b + 12u, b_row, q5_sel4(q.w, qh_h >> 12u, is_hi) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split Q5_0 Direct QKV GEMV (Storage bindings: 7 <= 8, smem: 1,056 B)
inline constexpr const char* kGemvQkvQ5_0Vec4 = R"wgsl(
struct Params {
    M: u32, Nq: u32, Nk: u32, Nv: u32,
    K: u32, has_bias: u32, grid_x: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_meta: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> yq: array<f32>;
@group(0) @binding(6) var<storage, read_write> yk: array<f32>;
@group(0) @binding(7) var<storage, read_write> yv: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5_lo4(u: u32, qh4: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((u & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> 8u) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> 16u) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> 24u) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u)));
}
fn q5_hi4(u: u32, qh4: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(((u >> 4u) & 0xFu) | ((qh4 & 1u) << 4u)),
        f32(((u >> 12u) & 0xFu) | (((qh4 >> 1u) & 1u) << 4u)),
        f32(((u >> 20u) & 0xFu) | (((qh4 >> 2u) & 1u) << 4u)),
        f32(((u >> 28u) & 0xFu) | (((qh4 >> 3u) & 1u) << 4u)));
}
fn dot_q5_blk(q: vec4<u32>, qh: u32,
              x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
              x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>,
              x_sum16: f32) -> f32 {
    let s_lo = dot(q5_lo4(q.x, qh), x0)
             + dot(q5_lo4(q.y, qh >> 4u), x1)
             + dot(q5_lo4(q.z, qh >> 8u), x2)
             + dot(q5_lo4(q.w, qh >> 12u), x3);
    let s_hi = dot(q5_hi4(q.x, qh >> 16u), x4)
             + dot(q5_hi4(q.y, qh >> 20u), x5)
             + dot(q5_hi4(q.z, qh >> 24u), x6)
             + dot(q5_hi4(q.w, qh >> 28u), x7);
    return (s_lo + s_hi) - x_sum16;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let Ntot = params.Nq + params.Nk + params.Nv;
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_blk = params.K >> 5u;
    let row_meta = params.extra0;
    let x_base = m * (params.K >> 2u);

    let max_r = Ntot - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;
    if (n_base < Ntot && m < params.M) {
        let w0 = r0 * n_blk; let s0 = r0 * row_meta;
        let w1 = r1 * n_blk; let s1 = r1 * row_meta;
        let w2 = r2 * n_blk; let s2 = r2 * row_meta;
        let w3 = r3 * n_blk; let s3 = r3 * row_meta;
        var b = lx;
        while (b < n_blk) {
            let b_u = n_blk + (b >> 1u); let b_hi = (b & 1u) != 0u;
            let xb = x_base + b * 8u;
            let x0 = x[xb + 0u]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u]; let x6 = x[xb + 6u]; let x7 = x[xb + 7u];
            let xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            let xsum16 = 16.0 * (xs.x + xs.y + xs.z + xs.w);

            let sp0 = unpack_f16x2_ieee(w_meta[s0 + b_u]);
            acc0 = fma(select(sp0.x, sp0.y, b_hi), dot_q5_blk(w_qs[w0 + b], w_meta[s0 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), acc0);
            let sp1 = unpack_f16x2_ieee(w_meta[s1 + b_u]);
            acc1 = fma(select(sp1.x, sp1.y, b_hi), dot_q5_blk(w_qs[w1 + b], w_meta[s1 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), acc1);
            let sp2 = unpack_f16x2_ieee(w_meta[s2 + b_u]);
            acc2 = fma(select(sp2.x, sp2.y, b_hi), dot_q5_blk(w_qs[w2 + b], w_meta[s2 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), acc2);
            let sp3 = unpack_f16x2_ieee(w_meta[s3 + b_u]);
            acc3 = fma(select(sp3.x, sp3.y, b_hi), dot_q5_blk(w_qs[w3 + b], w_meta[s3 + b], x0, x1, x2, x3, x4, x5, x6, x7, xsum16), acc3);
            b = b + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < Ntot && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (n_out < params.Nq) {
                yq[m * params.Nq + n_out] = sum;
            } else if (n_out < params.Nq + params.Nk) {
                yk[m * params.Nk + (n_out - params.Nq)] = sum;
            } else {
                yv[m * params.Nv + (n_out - params.Nq - params.Nk)] = sum;
            }
        }
    }
}
)wgsl";

// Native Path-C Q5_K Vectorized Multi-Row GEMV (176 B = 11 x vec4<u32>, zero unaligned reads!)
// Layout per super-block: v[0]=[d,dmin,scales[12]], v[1..2]=qh[32], v[3..10]=qs[128]
// Storage bindings: 5 (<= 8), shared memory: 1,056 B
inline constexpr const char* kGemvQ5_KVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5k_unpack4(q_w: u32, qh_w: u32, nib_sh: u32, hb_sh: u32) -> vec4<f32> {
    let q0 = ((q_w >> nib_sh) & 0xFu)         | (((qh_w >> hb_sh) & 1u) << 4u);
    let q1 = ((q_w >> (8u + nib_sh)) & 0xFu)  | (((qh_w >> (8u + hb_sh)) & 1u) << 4u);
    let q2 = ((q_w >> (16u + nib_sh)) & 0xFu) | (((qh_w >> (16u + hb_sh)) & 1u) << 4u);
    let q3 = ((q_w >> (24u + nib_sh)) & 0xFu) | (((qh_w >> (24u + hb_sh)) & 1u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) {
        let sh = j * 8u;
        return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u));
    }
    let jj = j - 4u;
    let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu;
    let b = (s0 >> sh) & 0xFFu;
    let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u;
            let rem8 = c & 7u;
            let g = rem8 >> 1u;
            let half = rem8 & 1u;
            let sub0 = 2u * g;
            let sub1 = sub0 + 1u;
            let xb_lo = x_base + sb * 64u + sub0 * 8u + half * 4u;
            let xb_hi = xb_lo + 8u;
            let xl0 = x[xb_lo + 0u]; let xl1 = x[xb_lo + 1u]; let xl2 = x[xb_lo + 2u]; let xl3 = x[xb_lo + 3u];
            let xh0 = x[xb_hi + 0u]; let xh1 = x[xb_hi + 1u]; let xh2 = x[xb_hi + 2u]; let xh3 = x[xb_hi + 3u];
            let slv = (xl0 + xl1) + (xl2 + xl3);
            let shv = (xh0 + xh1) + (xh2 + xh3);
            let xsum_lo = slv.x + slv.y + slv.z + slv.w;
            let xsum_hi = shv.x + shv.y + shv.z + shv.w;

            {
                let base_v4 = (r0 * n_sb + sb) * 11u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(sub0, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(sub1, v0.y, v0.z, v0.w);
                let qh = w_v4[base_v4 + 1u + half];
                let q  = w_v4[base_v4 + 3u + rem8];
                let dlo = dot(q5k_unpack4(q.x, qh.x, 0u, sub0), xl0) + dot(q5k_unpack4(q.y, qh.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(q.z, qh.z, 0u, sub0), xl2) + dot(q5k_unpack4(q.w, qh.w, 0u, sub0), xl3);
                let dhi = dot(q5k_unpack4(q.x, qh.x, 4u, sub1), xh0) + dot(q5k_unpack4(q.y, qh.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(q.z, qh.z, 4u, sub1), xh2) + dot(q5k_unpack4(q.w, qh.w, 4u, sub1), xh3);
                acc0 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc0))));
            }
            {
                let base_v4 = (r1 * n_sb + sb) * 11u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(sub0, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(sub1, v0.y, v0.z, v0.w);
                let qh = w_v4[base_v4 + 1u + half];
                let q  = w_v4[base_v4 + 3u + rem8];
                let dlo = dot(q5k_unpack4(q.x, qh.x, 0u, sub0), xl0) + dot(q5k_unpack4(q.y, qh.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(q.z, qh.z, 0u, sub0), xl2) + dot(q5k_unpack4(q.w, qh.w, 0u, sub0), xl3);
                let dhi = dot(q5k_unpack4(q.x, qh.x, 4u, sub1), xh0) + dot(q5k_unpack4(q.y, qh.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(q.z, qh.z, 4u, sub1), xh2) + dot(q5k_unpack4(q.w, qh.w, 4u, sub1), xh3);
                acc1 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc1))));
            }
            {
                let base_v4 = (r2 * n_sb + sb) * 11u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(sub0, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(sub1, v0.y, v0.z, v0.w);
                let qh = w_v4[base_v4 + 1u + half];
                let q  = w_v4[base_v4 + 3u + rem8];
                let dlo = dot(q5k_unpack4(q.x, qh.x, 0u, sub0), xl0) + dot(q5k_unpack4(q.y, qh.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(q.z, qh.z, 0u, sub0), xl2) + dot(q5k_unpack4(q.w, qh.w, 0u, sub0), xl3);
                let dhi = dot(q5k_unpack4(q.x, qh.x, 4u, sub1), xh0) + dot(q5k_unpack4(q.y, qh.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(q.z, qh.z, 4u, sub1), xh2) + dot(q5k_unpack4(q.w, qh.w, 4u, sub1), xh3);
                acc2 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc2))));
            }
            {
                let base_v4 = (r3 * n_sb + sb) * 11u;
                let v0 = w_v4[base_v4];
                let dm = unpack_f16x2_ieee(v0.x);
                let sm0 = get_sm_k4(sub0, v0.y, v0.z, v0.w);
                let sm1 = get_sm_k4(sub1, v0.y, v0.z, v0.w);
                let qh = w_v4[base_v4 + 1u + half];
                let q  = w_v4[base_v4 + 3u + rem8];
                let dlo = dot(q5k_unpack4(q.x, qh.x, 0u, sub0), xl0) + dot(q5k_unpack4(q.y, qh.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(q.z, qh.z, 0u, sub0), xl2) + dot(q5k_unpack4(q.w, qh.w, 0u, sub0), xl3);
                let dhi = dot(q5k_unpack4(q.x, qh.x, 4u, sub1), xh0) + dot(q5k_unpack4(q.y, qh.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(q.z, qh.z, 4u, sub1), xh2) + dot(q5k_unpack4(q.w, qh.w, 4u, sub1), xh3);
                acc3 = fma(dm.x * sm0.x, dlo, fma(-dm.y * sm0.y, xsum_lo, fma(dm.x * sm1.x, dhi, fma(-dm.y * sm1.y, xsum_hi, acc3))));
            }
            c = c + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb + i] + smem[sb + i + 1u] + smem[sb + i + 2u] + smem[sb + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Native Path-C Q5_K Tiled 32x64x32 Cooperative-Dequant GEMM (11 x vec4<u32>/super-block)
// Storage bindings: 5 (<= 8), shared memory: 12,288 B
inline constexpr const char* kGemmQ5_KTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5k_unpack4(q_w: u32, qh_w: u32, nib_sh: u32, hb_sh: u32) -> vec4<f32> {
    let q0 = ((q_w >> nib_sh) & 0xFu)         | (((qh_w >> hb_sh) & 1u) << 4u);
    let q1 = ((q_w >> (8u + nib_sh)) & 0xFu)  | (((qh_w >> (8u + hb_sh)) & 1u) << 4u);
    let q2 = ((q_w >> (16u + nib_sh)) & 0xFu) | (((qh_w >> (16u + hb_sh)) & 1u) << 4u);
    let q3 = ((q_w >> (24u + nib_sh)) & 0xFu) | (((qh_w >> (24u + hb_sh)) & 1u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) {
        let sh = j * 8u;
        return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u));
    }
    let jj = j - 4u;
    let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu; let b = (s0 >> sh) & 0xFFu; let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }

        if (gn < params.N) {
            let sb = t >> 3u;
            let sub_idx = t & 7u;
            let g = sub_idx >> 1u;
            let nib_sh = select(0u, 4u, (sub_idx & 1u) != 0u);
            let sb_v4 = (gn * n_sb + sb) * 11u;
            let v0 = w_v4[sb_v4];
            let dm = unpack_f16x2_ieee(v0.x);
            let sm = get_sm_k4(sub_idx, v0.y, v0.z, v0.w);
            let d_eff = vec4<f32>(dm.x * sm.x);
            let m_eff = vec4<f32>(-dm.y * sm.y);
            let qh = w_v4[sb_v4 + 1u + b_half];
            let q  = w_v4[sb_v4 + 3u + g * 2u + b_half];
            store_b4(k_off_b + 0u,  b_row, fma(q5k_unpack4(q.x, qh.x, nib_sh, sub_idx), d_eff, m_eff));
            store_b4(k_off_b + 4u,  b_row, fma(q5k_unpack4(q.y, qh.y, nib_sh, sub_idx), d_eff, m_eff));
            store_b4(k_off_b + 8u,  b_row, fma(q5k_unpack4(q.z, qh.z, nib_sh, sub_idx), d_eff, m_eff));
            store_b4(k_off_b + 12u, b_row, fma(q5k_unpack4(q.w, qh.w, nib_sh, sub_idx), d_eff, m_eff));
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }

        workgroupBarrier();
    }

    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Native Path-C Q5_K Fused Gate+Up GEMV (Storage bindings: 4 <= 8, smem: 1,056 B)
inline constexpr const char* kFusedGateUpGemvQ5_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_v4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5k_unpack4(q_w: u32, qh_w: u32, nib_sh: u32, hb_sh: u32) -> vec4<f32> {
    let q0 = ((q_w >> nib_sh) & 0xFu)         | (((qh_w >> hb_sh) & 1u) << 4u);
    let q1 = ((q_w >> (8u + nib_sh)) & 0xFu)  | (((qh_w >> (8u + hb_sh)) & 1u) << 4u);
    let q2 = ((q_w >> (16u + nib_sh)) & 0xFu) | (((qh_w >> (16u + hb_sh)) & 1u) << 4u);
    let q3 = ((q_w >> (24u + nib_sh)) & 0xFu) | (((qh_w >> (24u + hb_sh)) & 1u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) { let sh = j * 8u; return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u)); }
    let jj = j - 4u; let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu; let b = (s0 >> sh) & 0xFFu; let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z;
    let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);

    var g0: f32 = 0.0; var u0: f32 = 0.0;
    var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let rem8 = c & 7u; let g = rem8 >> 1u; let half = rem8 & 1u;
            let sub0 = 2u * g; let sub1 = sub0 + 1u;
            let xb_lo = x_base + sb * 64u + sub0 * 8u + half * 4u;
            let xb_hi = xb_lo + 8u;
            let xl0 = x[xb_lo + 0u]; let xl1 = x[xb_lo + 1u]; let xl2 = x[xb_lo + 2u]; let xl3 = x[xb_lo + 3u];
            let xh0 = x[xb_hi + 0u]; let xh1 = x[xb_hi + 1u]; let xh2 = x[xb_hi + 2u]; let xh3 = x[xb_hi + 3u];
            let slv = (xl0 + xl1) + (xl2 + xl3); let shv = (xh0 + xh1) + (xh2 + xh3);
            let xsum_lo = slv.x + slv.y + slv.z + slv.w;
            let xsum_hi = shv.x + shv.y + shv.z + shv.w;

            {
                let b0 = (r0 * n_sb + sb) * 11u;
                let vg = wg_v4[b0]; let dmg = unpack_f16x2_ieee(vg.x);
                let sm0g = get_sm_k4(sub0, vg.y, vg.z, vg.w); let sm1g = get_sm_k4(sub1, vg.y, vg.z, vg.w);
                let qhg = wg_v4[b0 + 1u + half]; let qg = wg_v4[b0 + 3u + rem8];
                let dlo = dot(q5k_unpack4(qg.x, qhg.x, 0u, sub0), xl0) + dot(q5k_unpack4(qg.y, qhg.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(qg.z, qhg.z, 0u, sub0), xl2) + dot(q5k_unpack4(qg.w, qhg.w, 0u, sub0), xl3);
                let dhi = dot(q5k_unpack4(qg.x, qhg.x, 4u, sub1), xh0) + dot(q5k_unpack4(qg.y, qhg.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(qg.z, qhg.z, 4u, sub1), xh2) + dot(q5k_unpack4(qg.w, qhg.w, 4u, sub1), xh3);
                g0 = fma(dmg.x * sm0g.x, dlo, fma(-dmg.y * sm0g.y, xsum_lo, fma(dmg.x * sm1g.x, dhi, fma(-dmg.y * sm1g.y, xsum_hi, g0))));

                let vu = wu_v4[b0]; let dmu = unpack_f16x2_ieee(vu.x);
                let sm0u = get_sm_k4(sub0, vu.y, vu.z, vu.w); let sm1u = get_sm_k4(sub1, vu.y, vu.z, vu.w);
                let qhu = wu_v4[b0 + 1u + half]; let qu = wu_v4[b0 + 3u + rem8];
                let ulo = dot(q5k_unpack4(qu.x, qhu.x, 0u, sub0), xl0) + dot(q5k_unpack4(qu.y, qhu.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(qu.z, qhu.z, 0u, sub0), xl2) + dot(q5k_unpack4(qu.w, qhu.w, 0u, sub0), xl3);
                let uhi = dot(q5k_unpack4(qu.x, qhu.x, 4u, sub1), xh0) + dot(q5k_unpack4(qu.y, qhu.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(qu.z, qhu.z, 4u, sub1), xh2) + dot(q5k_unpack4(qu.w, qhu.w, 4u, sub1), xh3);
                u0 = fma(dmu.x * sm0u.x, ulo, fma(-dmu.y * sm0u.y, xsum_lo, fma(dmu.x * sm1u.x, uhi, fma(-dmu.y * sm1u.y, xsum_hi, u0))));
            }
            {
                let b1 = (r1 * n_sb + sb) * 11u;
                let vg = wg_v4[b1]; let dmg = unpack_f16x2_ieee(vg.x);
                let sm0g = get_sm_k4(sub0, vg.y, vg.z, vg.w); let sm1g = get_sm_k4(sub1, vg.y, vg.z, vg.w);
                let qhg = wg_v4[b1 + 1u + half]; let qg = wg_v4[b1 + 3u + rem8];
                let dlo = dot(q5k_unpack4(qg.x, qhg.x, 0u, sub0), xl0) + dot(q5k_unpack4(qg.y, qhg.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(qg.z, qhg.z, 0u, sub0), xl2) + dot(q5k_unpack4(qg.w, qhg.w, 0u, sub0), xl3);
                let dhi = dot(q5k_unpack4(qg.x, qhg.x, 4u, sub1), xh0) + dot(q5k_unpack4(qg.y, qhg.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(qg.z, qhg.z, 4u, sub1), xh2) + dot(q5k_unpack4(qg.w, qhg.w, 4u, sub1), xh3);
                g1 = fma(dmg.x * sm0g.x, dlo, fma(-dmg.y * sm0g.y, xsum_lo, fma(dmg.x * sm1g.x, dhi, fma(-dmg.y * sm1g.y, xsum_hi, g1))));

                let vu = wu_v4[b1]; let dmu = unpack_f16x2_ieee(vu.x);
                let sm0u = get_sm_k4(sub0, vu.y, vu.z, vu.w); let sm1u = get_sm_k4(sub1, vu.y, vu.z, vu.w);
                let qhu = wu_v4[b1 + 1u + half]; let qu = wu_v4[b1 + 3u + rem8];
                let ulo = dot(q5k_unpack4(qu.x, qhu.x, 0u, sub0), xl0) + dot(q5k_unpack4(qu.y, qhu.y, 0u, sub0), xl1)
                        + dot(q5k_unpack4(qu.z, qhu.z, 0u, sub0), xl2) + dot(q5k_unpack4(qu.w, qhu.w, 0u, sub0), xl3);
                let uhi = dot(q5k_unpack4(qu.x, qhu.x, 4u, sub1), xh0) + dot(q5k_unpack4(qu.y, qhu.y, 4u, sub1), xh1)
                        + dot(q5k_unpack4(qu.z, qhu.z, 4u, sub1), xh2) + dot(q5k_unpack4(qu.w, qhu.w, 4u, sub1), xh3);
                u1 = fma(dmu.x * sm0u.x, ulo, fma(-dmu.y * sm0u.y, xsum_lo, fma(dmu.x * sm1u.x, uhi, fma(-dmu.y * sm1u.y, xsum_hi, u1))));
            }
            c = c + 32u;
        }
    }

    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Native Path-C Q5_K Fused Gate+Up Tiled 32x32x32 GEMM (Storage bindings: 4 <= 8, smem: 12,288 B)
inline constexpr const char* kFusedGateUpGemmQ5_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wu_v4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn unpack_f16x2_ieee(u: u32) -> vec2<f32> {
    let h = vec2<u32>(u & 0xFFFFu, u >> 16u);
    let s = (h & vec2<u32>(0x8000u)) << vec2<u32>(16u);
    let e = (h >> vec2<u32>(10u)) & vec2<u32>(0x1Fu);
    let m = h & vec2<u32>(0x3FFu);
    let ne = select(e + vec2<u32>(112u), vec2<u32>(255u), e == vec2<u32>(31u));
    let nf = bitcast<vec2<f32>>(s | (ne << vec2<u32>(23u)) | (m << vec2<u32>(13u)));
    let sf = bitcast<vec2<f32>>(s | bitcast<vec2<u32>>(vec2<f32>(m) * bitcast<f32>(0x33800000u)));
    return select(nf, sf, e == vec2<u32>(0u));
}

fn q5k_unpack4(q_w: u32, qh_w: u32, nib_sh: u32, hb_sh: u32) -> vec4<f32> {
    let q0 = ((q_w >> nib_sh) & 0xFu)         | (((qh_w >> hb_sh) & 1u) << 4u);
    let q1 = ((q_w >> (8u + nib_sh)) & 0xFu)  | (((qh_w >> (8u + hb_sh)) & 1u) << 4u);
    let q2 = ((q_w >> (16u + nib_sh)) & 0xFu) | (((qh_w >> (16u + hb_sh)) & 1u) << 4u);
    let q3 = ((q_w >> (24u + nib_sh)) & 0xFu) | (((qh_w >> (24u + hb_sh)) & 1u) << 4u);
    return vec4<f32>(f32(q0), f32(q1), f32(q2), f32(q3));
}
fn get_sm_k4(j: u32, s0: u32, s1: u32, s2: u32) -> vec2<f32> {
    if (j < 4u) { let sh = j * 8u; return vec2<f32>(f32((s0 >> sh) & 63u), f32((s1 >> sh) & 63u)); }
    let jj = j - 4u; let sh = jj * 8u;
    let a = (s2 >> sh) & 0xFFu; let b = (s0 >> sh) & 0xFFu; let c = (s1 >> sh) & 0xFFu;
    return vec2<f32>(f32((a & 0xFu) | ((b >> 6u) << 4u)), f32((a >> 4u) | ((c >> 6u) << 4u)));
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let sb = t >> 3u; let sub_idx = t & 7u; let g = sub_idx >> 1u;
        let nib_sh = select(0u, 4u, (sub_idx & 1u) != 0u);
        if (!is_up) {
            if (gn < params.N) {
                let sb_v4 = (gn * n_sb + sb) * 11u;
                let v0 = wg_v4[sb_v4]; let dm = unpack_f16x2_ieee(v0.x);
                let sm = get_sm_k4(sub_idx, v0.y, v0.z, v0.w);
                let de = vec4<f32>(dm.x * sm.x); let me = vec4<f32>(-dm.y * sm.y);
                let qh = wg_v4[sb_v4 + 1u + b_half];
                let q  = wg_v4[sb_v4 + 3u + g * 2u + b_half];
                store_bg4(k_off_b + 0u,  b_row, fma(q5k_unpack4(q.x, qh.x, nib_sh, sub_idx), de, me));
                store_bg4(k_off_b + 4u,  b_row, fma(q5k_unpack4(q.y, qh.y, nib_sh, sub_idx), de, me));
                store_bg4(k_off_b + 8u,  b_row, fma(q5k_unpack4(q.z, qh.z, nib_sh, sub_idx), de, me));
                store_bg4(k_off_b + 12u, b_row, fma(q5k_unpack4(q.w, qh.w, nib_sh, sub_idx), de, me));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sb_v4 = (gn * n_sb + sb) * 11u;
                let v0 = wu_v4[sb_v4]; let dm = unpack_f16x2_ieee(v0.x);
                let sm = get_sm_k4(sub_idx, v0.y, v0.z, v0.w);
                let de = vec4<f32>(dm.x * sm.x); let me = vec4<f32>(-dm.y * sm.y);
                let qh = wu_v4[sb_v4 + 1u + b_half];
                let q  = wu_v4[sb_v4 + 3u + g * 2u + b_half];
                store_bu4(k_off_b + 0u,  b_row, fma(q5k_unpack4(q.x, qh.x, nib_sh, sub_idx), de, me));
                store_bu4(k_off_b + 4u,  b_row, fma(q5k_unpack4(q.y, qh.y, nib_sh, sub_idx), de, me));
                store_bu4(k_off_b + 8u,  b_row, fma(q5k_unpack4(q.z, qh.z, nib_sh, sub_idx), de, me));
                store_bu4(k_off_b + 12u, b_row, fma(q5k_unpack4(q.w, qh.w, nib_sh, sub_idx), de, me));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l;
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// ============================================================================
// Native Split-Quant WGSL Kernels for Q2_K, Q3_K, IQ4_NL, IQ4_XS
// (Mobile-safe: pure IEEE-754 f16_to_f32_ieee / unpack_f16x2_ieee immune to
//  Adreno/Mali FTZ, zero bitcast<i32>, zero >=32u shift UB, <=6 storage bindings,
//  <=12 KiB shared memory, full 64 MiB row-sharding support!)
// ============================================================================

// Split Q2_K Embedding: w_qs [N * n_sb * 20 u32 (80 B: scales[16]+qs[64])], w_scales [N * n_sb u32 (packed f16 d,dmin)]
inline constexpr const char* kEmbeddingQ2_KSplit = R"wgsl(
struct Params {
    L: u32, D: u32, vocab_size: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        let v = f32(m) * 5.9604644775390625e-8;
        return select(v, -v, s != 0u);
    }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> {
    return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_sb = params.D >> 8u;
    let sb = c >> 8u;
    let rem = c & 255u;
    let half128 = rem >> 7u;
    let rem128 = rem & 127u;
    let j = rem128 >> 5u;
    let sub16 = (rem128 >> 4u) & 1u;
    let l = rem & 15u;
    let sub = half128 * 8u + j * 2u + sub16;
    let sb_u32 = (tok * n_sb + sb) * 20u;
    let sc_word = w_qs[sb_u32 + (sub >> 2u)];
    let sc_byte = (sc_word >> ((sub & 3u) * 8u)) & 0xFFu;
    let q_byte_idx = half128 * 32u + sub16 * 16u + l;
    let q_word = w_qs[sb_u32 + 4u + (q_byte_idx >> 2u)];
    let q_byte = (q_word >> ((q_byte_idx & 3u) * 8u)) & 0xFFu;
    let qv = (q_byte >> (j * 2u)) & 3u;
    let dm = unpack_f16x2_ieee(w_scales[tok * params.extra0 + sb]);
    out_buf[t * params.D + c] = dm.x * f32(sc_byte & 0xFu) * f32(qv) - dm.y * f32(sc_byte >> 4u);
}
)wgsl";

// Split Q2_K Multi-Row Vectorized GEMV (80 B = 5 x vec4<u32>/super-block + 1 u32 dm)
inline constexpr const char* kGemvQ2_KVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        let v = f32(m) * 5.9604644775390625e-8;
        return select(v, -v, s != 0u);
    }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> {
    return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u));
}
fn q2k_unpack4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((w >> sh) & 3u),
        f32((w >> (8u + sh)) & 3u),
        f32((w >> (16u + sh)) & 3u),
        f32((w >> (24u + sh)) & 3u)
    );
}
fn q2k_sc_byte(v0: vec4<u32>, sub: u32) -> u32 {
    let wi = sub >> 2u;
    let w = select(select(v0.x, v0.y, wi == 1u), select(v0.z, v0.w, wi == 3u), wi >= 2u);
    return (w >> ((sub & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z;
    let lx = lid.x;
    let ly = lid.y;
    let n_sb = params.K >> 8u;
    let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);

    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u;
            let c8 = c & 7u;
            let half128 = c8 >> 2u;
            let j = c8 & 3u;
            let sh = j * 2u;
            let sub0 = c8 * 2u;
            let sub1 = sub0 + 1u;
            let xb = x_base + c * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            let slv = (xl0 + xl1) + (xl2 + xl3);
            let shv = (xh0 + xh1) + (xh2 + xh3);
            let xsum_lo = slv.x + slv.y + slv.z + slv.w;
            let xsum_hi = shv.x + shv.y + shv.z + shv.w;
            let q_off = 1u + half128 * 2u;

            {
                let bv = (r0 * n_sb + sb) * 5u;
                let v0 = w_qs[bv];
                let dm = unpack_f16x2_ieee(w_scales[r0 * params.extra0 + sb]);
                let sc0 = q2k_sc_byte(v0, sub0); let sc1 = q2k_sc_byte(v0, sub1);
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q2k_unpack4(ql.x, sh), xl0) + dot(q2k_unpack4(ql.y, sh), xl1)
                        + dot(q2k_unpack4(ql.z, sh), xl2) + dot(q2k_unpack4(ql.w, sh), xl3);
                let dhi = dot(q2k_unpack4(qh.x, sh), xh0) + dot(q2k_unpack4(qh.y, sh), xh1)
                        + dot(q2k_unpack4(qh.z, sh), xh2) + dot(q2k_unpack4(qh.w, sh), xh3);
                acc0 = fma(dm.x * f32(sc0 & 0xFu), dlo, fma(-dm.y * f32(sc0 >> 4u), xsum_lo,
                       fma(dm.x * f32(sc1 & 0xFu), dhi, fma(-dm.y * f32(sc1 >> 4u), xsum_hi, acc0))));
            }
            {
                let bv = (r1 * n_sb + sb) * 5u;
                let v0 = w_qs[bv];
                let dm = unpack_f16x2_ieee(w_scales[r1 * params.extra0 + sb]);
                let sc0 = q2k_sc_byte(v0, sub0); let sc1 = q2k_sc_byte(v0, sub1);
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q2k_unpack4(ql.x, sh), xl0) + dot(q2k_unpack4(ql.y, sh), xl1)
                        + dot(q2k_unpack4(ql.z, sh), xl2) + dot(q2k_unpack4(ql.w, sh), xl3);
                let dhi = dot(q2k_unpack4(qh.x, sh), xh0) + dot(q2k_unpack4(qh.y, sh), xh1)
                        + dot(q2k_unpack4(qh.z, sh), xh2) + dot(q2k_unpack4(qh.w, sh), xh3);
                acc1 = fma(dm.x * f32(sc0 & 0xFu), dlo, fma(-dm.y * f32(sc0 >> 4u), xsum_lo,
                       fma(dm.x * f32(sc1 & 0xFu), dhi, fma(-dm.y * f32(sc1 >> 4u), xsum_hi, acc1))));
            }
            {
                let bv = (r2 * n_sb + sb) * 5u;
                let v0 = w_qs[bv];
                let dm = unpack_f16x2_ieee(w_scales[r2 * params.extra0 + sb]);
                let sc0 = q2k_sc_byte(v0, sub0); let sc1 = q2k_sc_byte(v0, sub1);
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q2k_unpack4(ql.x, sh), xl0) + dot(q2k_unpack4(ql.y, sh), xl1)
                        + dot(q2k_unpack4(ql.z, sh), xl2) + dot(q2k_unpack4(ql.w, sh), xl3);
                let dhi = dot(q2k_unpack4(qh.x, sh), xh0) + dot(q2k_unpack4(qh.y, sh), xh1)
                        + dot(q2k_unpack4(qh.z, sh), xh2) + dot(q2k_unpack4(qh.w, sh), xh3);
                acc2 = fma(dm.x * f32(sc0 & 0xFu), dlo, fma(-dm.y * f32(sc0 >> 4u), xsum_lo,
                       fma(dm.x * f32(sc1 & 0xFu), dhi, fma(-dm.y * f32(sc1 >> 4u), xsum_hi, acc2))));
            }
            {
                let bv = (r3 * n_sb + sb) * 5u;
                let v0 = w_qs[bv];
                let dm = unpack_f16x2_ieee(w_scales[r3 * params.extra0 + sb]);
                let sc0 = q2k_sc_byte(v0, sub0); let sc1 = q2k_sc_byte(v0, sub1);
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q2k_unpack4(ql.x, sh), xl0) + dot(q2k_unpack4(ql.y, sh), xl1)
                        + dot(q2k_unpack4(ql.z, sh), xl2) + dot(q2k_unpack4(ql.w, sh), xl3);
                let dhi = dot(q2k_unpack4(qh.x, sh), xh0) + dot(q2k_unpack4(qh.y, sh), xh1)
                        + dot(q2k_unpack4(qh.z, sh), xh2) + dot(q2k_unpack4(qh.w, sh), xh3);
                acc3 = fma(dm.x * f32(sc0 & 0xFu), dlo, fma(-dm.y * f32(sc0 >> 4u), xsum_lo,
                       fma(dm.x * f32(sc1 & 0xFu), dhi, fma(-dm.y * f32(sc1 >> 4u), xsum_hi, acc3))));
            }
            c = c + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0;
    smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2;
    smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb_r = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb_r + i] + smem[sb_r + i + 1u] + smem[sb_r + i + 2u] + smem[sb_r + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split Q2_K Tiled 32x64x32 Cooperative-Dequant GEMM
inline constexpr const char* kGemmQ2_KTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        let v = f32(m) * 5.9604644775390625e-8;
        return select(v, -v, s != 0u);
    }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> {
    return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u));
}
fn q2k_unpack4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((w >> sh) & 3u),
        f32((w >> (8u + sh)) & 3u),
        f32((w >> (16u + sh)) & 3u),
        f32((w >> (24u + sh)) & 3u)
    );
}
fn q2k_sc_byte(v0: vec4<u32>, sub: u32) -> u32 {
    let wi = sub >> 2u;
    let w = select(select(v0.x, v0.y, wi == 1u), select(v0.z, v0.w, wi == 3u), wi >= 2u);
    return (w >> ((sub & 3u) * 8u)) & 0xFFu;
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row;
    let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u;
    let n_tiles = params.K >> 5u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (gn < params.N) {
            let sb = t >> 3u; let c8 = t & 7u;
            let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
            let sub = c8 * 2u + b_half;
            let bv = (gn * n_sb + sb) * 5u;
            let v0 = w_qs[bv];
            let dm = unpack_f16x2_ieee(w_scales[gn * params.extra0 + sb]);
            let sc = q2k_sc_byte(v0, sub);
            let de = vec4<f32>(dm.x * f32(sc & 0xFu));
            let me = vec4<f32>(-dm.y * f32(sc >> 4u));
            let q = w_qs[bv + 1u + half128 * 2u + b_half];
            store_b4(k_off_b + 0u,  b_row, fma(q2k_unpack4(q.x, sh), de, me));
            store_b4(k_off_b + 4u,  b_row, fma(q2k_unpack4(q.y, sh), de, me));
            store_b4(k_off_b + 8u,  b_row, fma(q2k_unpack4(q.z, sh), de, me));
            store_b4(k_off_b + 12u, b_row, fma(q2k_unpack4(q.w, sh), de, me));
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split Q2_K Fused Gate+Up GEMV
inline constexpr const char* kFusedGateUpGemvQ2_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn q2k_unpack4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(f32((w >> sh) & 3u), f32((w >> (8u + sh)) & 3u), f32((w >> (16u + sh)) & 3u), f32((w >> (24u + sh)) & 3u));
}
fn q2k_sc_byte(v0: vec4<u32>, sub: u32) -> u32 {
    let wi = sub >> 2u;
    let w = select(select(v0.x, v0.y, wi == 1u), select(v0.z, v0.w, wi == 3u), wi >= 2u);
    return (w >> ((sub & 3u) * 8u)) & 0xFFu;
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u; let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);
    var g0: f32 = 0.0; var u0: f32 = 0.0; var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let c8 = c & 7u; let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
            let sub0 = c8 * 2u; let sub1 = sub0 + 1u; let q_off = 1u + half128 * 2u;
            let xb = x_base + c * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            let slv = (xl0 + xl1) + (xl2 + xl3); let shv = (xh0 + xh1) + (xh2 + xh3);
            let xsum_lo = slv.x + slv.y + slv.z + slv.w; let xsum_hi = shv.x + shv.y + shv.z + shv.w;
            {
                let bv = (r0 * n_sb + sb) * 5u;
                let vg = wg_qs[bv]; let dmg = unpack_f16x2_ieee(wg_sc[r0 * params.extra0 + sb]);
                let sc0 = q2k_sc_byte(vg, sub0); let sc1 = q2k_sc_byte(vg, sub1);
                let ql = wg_qs[bv + q_off]; let qh = wg_qs[bv + q_off + 1u];
                let dlo = dot(q2k_unpack4(ql.x, sh), xl0) + dot(q2k_unpack4(ql.y, sh), xl1) + dot(q2k_unpack4(ql.z, sh), xl2) + dot(q2k_unpack4(ql.w, sh), xl3);
                let dhi = dot(q2k_unpack4(qh.x, sh), xh0) + dot(q2k_unpack4(qh.y, sh), xh1) + dot(q2k_unpack4(qh.z, sh), xh2) + dot(q2k_unpack4(qh.w, sh), xh3);
                g0 = fma(dmg.x * f32(sc0 & 0xFu), dlo, fma(-dmg.y * f32(sc0 >> 4u), xsum_lo, fma(dmg.x * f32(sc1 & 0xFu), dhi, fma(-dmg.y * f32(sc1 >> 4u), xsum_hi, g0))));

                let vu = wu_qs[bv]; let dmu = unpack_f16x2_ieee(wu_sc[r0 * params.extra0 + sb]);
                let uc0 = q2k_sc_byte(vu, sub0); let uc1 = q2k_sc_byte(vu, sub1);
                let uql = wu_qs[bv + q_off]; let uqh = wu_qs[bv + q_off + 1u];
                let ulo = dot(q2k_unpack4(uql.x, sh), xl0) + dot(q2k_unpack4(uql.y, sh), xl1) + dot(q2k_unpack4(uql.z, sh), xl2) + dot(q2k_unpack4(uql.w, sh), xl3);
                let uhi = dot(q2k_unpack4(uqh.x, sh), xh0) + dot(q2k_unpack4(uqh.y, sh), xh1) + dot(q2k_unpack4(uqh.z, sh), xh2) + dot(q2k_unpack4(uqh.w, sh), xh3);
                u0 = fma(dmu.x * f32(uc0 & 0xFu), ulo, fma(-dmu.y * f32(uc0 >> 4u), xsum_lo, fma(dmu.x * f32(uc1 & 0xFu), uhi, fma(-dmu.y * f32(uc1 >> 4u), xsum_hi, u0))));
            }
            {
                let bv = (r1 * n_sb + sb) * 5u;
                let vg = wg_qs[bv]; let dmg = unpack_f16x2_ieee(wg_sc[r1 * params.extra0 + sb]);
                let sc0 = q2k_sc_byte(vg, sub0); let sc1 = q2k_sc_byte(vg, sub1);
                let ql = wg_qs[bv + q_off]; let qh = wg_qs[bv + q_off + 1u];
                let dlo = dot(q2k_unpack4(ql.x, sh), xl0) + dot(q2k_unpack4(ql.y, sh), xl1) + dot(q2k_unpack4(ql.z, sh), xl2) + dot(q2k_unpack4(ql.w, sh), xl3);
                let dhi = dot(q2k_unpack4(qh.x, sh), xh0) + dot(q2k_unpack4(qh.y, sh), xh1) + dot(q2k_unpack4(qh.z, sh), xh2) + dot(q2k_unpack4(qh.w, sh), xh3);
                g1 = fma(dmg.x * f32(sc0 & 0xFu), dlo, fma(-dmg.y * f32(sc0 >> 4u), xsum_lo, fma(dmg.x * f32(sc1 & 0xFu), dhi, fma(-dmg.y * f32(sc1 >> 4u), xsum_hi, g1))));

                let vu = wu_qs[bv]; let dmu = unpack_f16x2_ieee(wu_sc[r1 * params.extra0 + sb]);
                let uc0 = q2k_sc_byte(vu, sub0); let uc1 = q2k_sc_byte(vu, sub1);
                let uql = wu_qs[bv + q_off]; let uqh = wu_qs[bv + q_off + 1u];
                let ulo = dot(q2k_unpack4(uql.x, sh), xl0) + dot(q2k_unpack4(uql.y, sh), xl1) + dot(q2k_unpack4(uql.z, sh), xl2) + dot(q2k_unpack4(uql.w, sh), xl3);
                let uhi = dot(q2k_unpack4(uqh.x, sh), xh0) + dot(q2k_unpack4(uqh.y, sh), xh1) + dot(q2k_unpack4(uqh.z, sh), xh2) + dot(q2k_unpack4(uqh.w, sh), xh3);
                u1 = fma(dmu.x * f32(uc0 & 0xFu), ulo, fma(-dmu.y * f32(uc0 >> 4u), xsum_lo, fma(dmu.x * f32(uc1 & 0xFu), uhi, fma(-dmu.y * f32(uc1 >> 4u), xsum_hi, u1))));
            }
            c = c + 32u;
        }
    }
    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();
    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split Q2_K Fused Gate+Up Tiled 32x32x32 GEMM
inline constexpr const char* kFusedGateUpGemmQ2_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn q2k_unpack4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(f32((w >> sh) & 3u), f32((w >> (8u + sh)) & 3u), f32((w >> (16u + sh)) & 3u), f32((w >> (24u + sh)) & 3u));
}
fn q2k_sc_byte(v0: vec4<u32>, sub: u32) -> u32 {
    let wi = sub >> 2u;
    let w = select(select(v0.x, v0.y, wi == 1u), select(v0.z, v0.w, wi == 3u), wi >= 2u);
    return (w >> ((sub & 3u) * 8u)) & 0xFFu;
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u; let n_tiles = params.K >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let sb = t >> 3u; let c8 = t & 7u; let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
        let sub = c8 * 2u + b_half;
        if (!is_up) {
            if (gn < params.N) {
                let bv = (gn * n_sb + sb) * 5u;
                let v0 = wg_qs[bv]; let dm = unpack_f16x2_ieee(wg_sc[gn * params.extra0 + sb]);
                let sc = q2k_sc_byte(v0, sub);
                let de = vec4<f32>(dm.x * f32(sc & 0xFu)); let me = vec4<f32>(-dm.y * f32(sc >> 4u));
                let q = wg_qs[bv + 1u + half128 * 2u + b_half];
                store_bg4(k_off_b + 0u,  b_row, fma(q2k_unpack4(q.x, sh), de, me));
                store_bg4(k_off_b + 4u,  b_row, fma(q2k_unpack4(q.y, sh), de, me));
                store_bg4(k_off_b + 8u,  b_row, fma(q2k_unpack4(q.z, sh), de, me));
                store_bg4(k_off_b + 12u, b_row, fma(q2k_unpack4(q.w, sh), de, me));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let bv = (gn * n_sb + sb) * 5u;
                let v0 = wu_qs[bv]; let dm = unpack_f16x2_ieee(wu_sc[gn * params.extra0 + sb]);
                let sc = q2k_sc_byte(v0, sub);
                let de = vec4<f32>(dm.x * f32(sc & 0xFu)); let me = vec4<f32>(-dm.y * f32(sc >> 4u));
                let q = wu_qs[bv + 1u + half128 * 2u + b_half];
                store_bu4(k_off_b + 0u,  b_row, fma(q2k_unpack4(q.x, sh), de, me));
                store_bu4(k_off_b + 4u,  b_row, fma(q2k_unpack4(q.y, sh), de, me));
                store_bu4(k_off_b + 8u,  b_row, fma(q2k_unpack4(q.z, sh), de, me));
                store_bu4(k_off_b + 12u, b_row, fma(q2k_unpack4(q.w, sh), de, me));
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l; let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split Q3_K Embedding: w_qs [N * n_sb * 24 u32 (96 B: hmask[32]+qs[64])], w_scales [N * n_sb * 4 u32 (scales[12]+d16)]
inline constexpr const char* kEmbeddingQ3_KSplit = R"wgsl(
struct Params {
    L: u32, D: u32, vocab_size: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn q3k_scale(sub: u32, m0: u32, m1: u32, m2: u32, d_all: f32) -> f32 {
    let km1: u32 = 0x03030303u;
    let km2: u32 = 0x0f0f0f0fu;
    let a0 = (m0 & km2) | ((m2 & km1) << 4u);
    let a1 = (m1 & km2) | (((m2 >> 2u) & km1) << 4u);
    let a2 = ((m0 >> 4u) & km2) | (((m2 >> 4u) & km1) << 4u);
    let a3 = ((m1 >> 4u) & km2) | (((m2 >> 6u) & km1) << 4u);
    let wi = sub >> 2u;
    let aw = select(select(a0, a1, wi == 1u), select(a2, a3, wi == 3u), wi >= 2u);
    let sc = (aw >> ((sub & 3u) * 8u)) & 0xFFu;
    return d_all * (f32(sc) - 32.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y; let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_sb = params.D >> 8u;
    let sb = c >> 8u;
    let rem = c & 255u;
    let half128 = rem >> 7u;
    let rem128 = rem & 127u;
    let j = rem128 >> 5u;
    let sub16 = (rem128 >> 4u) & 1u;
    let l = rem & 15u;
    let sub = half128 * 8u + j * 2u + sub16;
    let hm_bit = half128 * 4u + j;
    let sb_u32 = (tok * n_sb + sb) * 24u;
    let hm_idx = sub16 * 16u + l;
    let hm_word = w_qs[sb_u32 + (hm_idx >> 2u)];
    let hm_byte = (hm_word >> ((hm_idx & 3u) * 8u)) & 0xFFu;
    let hb = (hm_byte >> hm_bit) & 1u;
    let q_idx = half128 * 32u + sub16 * 16u + l;
    let q_word = w_qs[sb_u32 + 8u + (q_idx >> 2u)];
    let q_byte = (q_word >> ((q_idx & 3u) * 8u)) & 0xFFu;
    let qv = f32((q_byte >> (j * 2u)) & 3u) - select(4.0, 0.0, hb != 0u);
    let mb = tok * params.extra0 + sb * 4u;
    let dl = q3k_scale(sub, w_scales[mb], w_scales[mb + 1u], w_scales[mb + 2u], f16_to_f32_ieee(w_scales[mb + 3u] & 0xFFFFu));
    out_buf[t * params.D + c] = dl * qv;
}
)wgsl";

// Split Q3_K Multi-Row Vectorized GEMV (96 B = 6 x vec4<u32>/super-block + 4 u32 meta)
inline constexpr const char* kGemvQ3_KVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn q3k_unpack4(q_w: u32, hm_w: u32, sh: u32, hm_bit: u32) -> vec4<f32> {
    let v0 = f32((q_w >> sh) & 3u)         - select(4.0, 0.0, ((hm_w >> hm_bit) & 1u) != 0u);
    let v1 = f32((q_w >> (8u + sh)) & 3u)  - select(4.0, 0.0, ((hm_w >> (8u + hm_bit)) & 1u) != 0u);
    let v2 = f32((q_w >> (16u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (16u + hm_bit)) & 1u) != 0u);
    let v3 = f32((q_w >> (24u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (24u + hm_bit)) & 1u) != 0u);
    return vec4<f32>(v0, v1, v2, v3);
}
fn q3k_scales_pair(c8: u32, m0: u32, m1: u32, m2: u32, d_all: f32) -> vec2<f32> {
    let km1: u32 = 0x03030303u; let km2: u32 = 0x0f0f0f0fu;
    let a0 = (m0 & km2) | ((m2 & km1) << 4u);
    let a1 = (m1 & km2) | (((m2 >> 2u) & km1) << 4u);
    let a2 = ((m0 >> 4u) & km2) | (((m2 >> 4u) & km1) << 4u);
    let a3 = ((m1 >> 4u) & km2) | (((m2 >> 6u) & km1) << 4u);
    let sub0 = c8 * 2u;
    let wi = sub0 >> 2u;
    let aw = select(select(a0, a1, wi == 1u), select(a2, a3, wi == 3u), wi >= 2u);
    let bsh = (sub0 & 3u) * 8u;
    let s0 = (aw >> bsh) & 0xFFu;
    let s1 = (aw >> (bsh + 8u)) & 0xFFu;
    return vec2<f32>(d_all * (f32(s0) - 32.0), d_all * (f32(s1) - 32.0));
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u; let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);
    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let c8 = c & 7u;
            let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
            let q_off = 2u + half128 * 2u;
            let xb = x_base + c * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];

            {
                let bv = (r0 * n_sb + sb) * 6u;
                let mb = r0 * params.extra0 + sb * 4u;
                let dl = q3k_scales_pair(c8, w_scales[mb], w_scales[mb + 1u], w_scales[mb + 2u], f16_to_f32_ieee(w_scales[mb + 3u] & 0xFFFFu));
                let hl = w_qs[bv + 0u]; let hh = w_qs[bv + 1u];
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q3k_unpack4(ql.x, hl.x, sh, c8), xl0) + dot(q3k_unpack4(ql.y, hl.y, sh, c8), xl1)
                        + dot(q3k_unpack4(ql.z, hl.z, sh, c8), xl2) + dot(q3k_unpack4(ql.w, hl.w, sh, c8), xl3);
                let dhi = dot(q3k_unpack4(qh.x, hh.x, sh, c8), xh0) + dot(q3k_unpack4(qh.y, hh.y, sh, c8), xh1)
                        + dot(q3k_unpack4(qh.z, hh.z, sh, c8), xh2) + dot(q3k_unpack4(qh.w, hh.w, sh, c8), xh3);
                acc0 = fma(dl.x, dlo, fma(dl.y, dhi, acc0));
            }
            {
                let bv = (r1 * n_sb + sb) * 6u;
                let mb = r1 * params.extra0 + sb * 4u;
                let dl = q3k_scales_pair(c8, w_scales[mb], w_scales[mb + 1u], w_scales[mb + 2u], f16_to_f32_ieee(w_scales[mb + 3u] & 0xFFFFu));
                let hl = w_qs[bv + 0u]; let hh = w_qs[bv + 1u];
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q3k_unpack4(ql.x, hl.x, sh, c8), xl0) + dot(q3k_unpack4(ql.y, hl.y, sh, c8), xl1)
                        + dot(q3k_unpack4(ql.z, hl.z, sh, c8), xl2) + dot(q3k_unpack4(ql.w, hl.w, sh, c8), xl3);
                let dhi = dot(q3k_unpack4(qh.x, hh.x, sh, c8), xh0) + dot(q3k_unpack4(qh.y, hh.y, sh, c8), xh1)
                        + dot(q3k_unpack4(qh.z, hh.z, sh, c8), xh2) + dot(q3k_unpack4(qh.w, hh.w, sh, c8), xh3);
                acc1 = fma(dl.x, dlo, fma(dl.y, dhi, acc1));
            }
            {
                let bv = (r2 * n_sb + sb) * 6u;
                let mb = r2 * params.extra0 + sb * 4u;
                let dl = q3k_scales_pair(c8, w_scales[mb], w_scales[mb + 1u], w_scales[mb + 2u], f16_to_f32_ieee(w_scales[mb + 3u] & 0xFFFFu));
                let hl = w_qs[bv + 0u]; let hh = w_qs[bv + 1u];
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q3k_unpack4(ql.x, hl.x, sh, c8), xl0) + dot(q3k_unpack4(ql.y, hl.y, sh, c8), xl1)
                        + dot(q3k_unpack4(ql.z, hl.z, sh, c8), xl2) + dot(q3k_unpack4(ql.w, hl.w, sh, c8), xl3);
                let dhi = dot(q3k_unpack4(qh.x, hh.x, sh, c8), xh0) + dot(q3k_unpack4(qh.y, hh.y, sh, c8), xh1)
                        + dot(q3k_unpack4(qh.z, hh.z, sh, c8), xh2) + dot(q3k_unpack4(qh.w, hh.w, sh, c8), xh3);
                acc2 = fma(dl.x, dlo, fma(dl.y, dhi, acc2));
            }
            {
                let bv = (r3 * n_sb + sb) * 6u;
                let mb = r3 * params.extra0 + sb * 4u;
                let dl = q3k_scales_pair(c8, w_scales[mb], w_scales[mb + 1u], w_scales[mb + 2u], f16_to_f32_ieee(w_scales[mb + 3u] & 0xFFFFu));
                let hl = w_qs[bv + 0u]; let hh = w_qs[bv + 1u];
                let ql = w_qs[bv + q_off]; let qh = w_qs[bv + q_off + 1u];
                let dlo = dot(q3k_unpack4(ql.x, hl.x, sh, c8), xl0) + dot(q3k_unpack4(ql.y, hl.y, sh, c8), xl1)
                        + dot(q3k_unpack4(ql.z, hl.z, sh, c8), xl2) + dot(q3k_unpack4(ql.w, hl.w, sh, c8), xl3);
                let dhi = dot(q3k_unpack4(qh.x, hh.x, sh, c8), xh0) + dot(q3k_unpack4(qh.y, hh.y, sh, c8), xh1)
                        + dot(q3k_unpack4(qh.z, hh.z, sh, c8), xh2) + dot(q3k_unpack4(qh.w, hh.w, sh, c8), xh3);
                acc3 = fma(dl.x, dlo, fma(dl.y, dhi, acc3));
            }
            c = c + 32u;
        }
    }

    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();

    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb_r = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb_r + i] + smem[sb_r + i + 1u] + smem[sb_r + i + 2u] + smem[sb_r + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split Q3_K Tiled 32x64x32 Cooperative-Dequant GEMM
inline constexpr const char* kGemmQ3_KTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn q3k_unpack4(q_w: u32, hm_w: u32, sh: u32, hm_bit: u32) -> vec4<f32> {
    let v0 = f32((q_w >> sh) & 3u)         - select(4.0, 0.0, ((hm_w >> hm_bit) & 1u) != 0u);
    let v1 = f32((q_w >> (8u + sh)) & 3u)  - select(4.0, 0.0, ((hm_w >> (8u + hm_bit)) & 1u) != 0u);
    let v2 = f32((q_w >> (16u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (16u + hm_bit)) & 1u) != 0u);
    let v3 = f32((q_w >> (24u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (24u + hm_bit)) & 1u) != 0u);
    return vec4<f32>(v0, v1, v2, v3);
}
fn q3k_scale(sub: u32, m0: u32, m1: u32, m2: u32, d_all: f32) -> f32 {
    let km1: u32 = 0x03030303u; let km2: u32 = 0x0f0f0f0fu;
    let a0 = (m0 & km2) | ((m2 & km1) << 4u);
    let a1 = (m1 & km2) | (((m2 >> 2u) & km1) << 4u);
    let a2 = ((m0 >> 4u) & km2) | (((m2 >> 4u) & km1) << 4u);
    let a3 = ((m1 >> 4u) & km2) | (((m2 >> 6u) & km1) << 4u);
    let wi = sub >> 2u;
    let aw = select(select(a0, a1, wi == 1u), select(a2, a3, wi == 3u), wi >= 2u);
    let sc = (aw >> ((sub & 3u) * 8u)) & 0xFFu;
    return d_all * (f32(sc) - 32.0);
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u; let n_tiles = params.K >> 5u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (gn < params.N) {
            let sb = t >> 3u; let c8 = t & 7u;
            let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
            let sub = c8 * 2u + b_half;
            let bv = (gn * n_sb + sb) * 6u;
            let mb = gn * params.extra0 + sb * 4u;
            let dl = q3k_scale(sub, w_scales[mb], w_scales[mb + 1u], w_scales[mb + 2u], f16_to_f32_ieee(w_scales[mb + 3u] & 0xFFFFu));
            let hm = w_qs[bv + b_half];
            let q  = w_qs[bv + 2u + half128 * 2u + b_half];
            store_b4(k_off_b + 0u,  b_row, q3k_unpack4(q.x, hm.x, sh, c8) * dl);
            store_b4(k_off_b + 4u,  b_row, q3k_unpack4(q.y, hm.y, sh, c8) * dl);
            store_b4(k_off_b + 8u,  b_row, q3k_unpack4(q.z, hm.z, sh, c8) * dl);
            store_b4(k_off_b + 12u, b_row, q3k_unpack4(q.w, hm.w, sh, c8) * dl);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split Q3_K Fused Gate+Up GEMV
inline constexpr const char* kFusedGateUpGemvQ3_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn q3k_unpack4(q_w: u32, hm_w: u32, sh: u32, hm_bit: u32) -> vec4<f32> {
    let v0 = f32((q_w >> sh) & 3u)         - select(4.0, 0.0, ((hm_w >> hm_bit) & 1u) != 0u);
    let v1 = f32((q_w >> (8u + sh)) & 3u)  - select(4.0, 0.0, ((hm_w >> (8u + hm_bit)) & 1u) != 0u);
    let v2 = f32((q_w >> (16u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (16u + hm_bit)) & 1u) != 0u);
    let v3 = f32((q_w >> (24u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (24u + hm_bit)) & 1u) != 0u);
    return vec4<f32>(v0, v1, v2, v3);
}
fn q3k_scales_pair(c8: u32, m0: u32, m1: u32, m2: u32, d_all: f32) -> vec2<f32> {
    let km1: u32 = 0x03030303u; let km2: u32 = 0x0f0f0f0fu;
    let a0 = (m0 & km2) | ((m2 & km1) << 4u);
    let a1 = (m1 & km2) | (((m2 >> 2u) & km1) << 4u);
    let a2 = ((m0 >> 4u) & km2) | (((m2 >> 4u) & km1) << 4u);
    let a3 = ((m1 >> 4u) & km2) | (((m2 >> 6u) & km1) << 4u);
    let sub0 = c8 * 2u; let wi = sub0 >> 2u;
    let aw = select(select(a0, a1, wi == 1u), select(a2, a3, wi == 3u), wi >= 2u);
    let bsh = (sub0 & 3u) * 8u;
    return vec2<f32>(d_all * (f32((aw >> bsh) & 0xFFu) - 32.0), d_all * (f32((aw >> (bsh + 8u)) & 0xFFu) - 32.0));
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u; let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);
    var g0: f32 = 0.0; var u0: f32 = 0.0; var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let c8 = c & 7u; let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
            let q_off = 2u + half128 * 2u;
            let xb = x_base + c * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            {
                let bv = (r0 * n_sb + sb) * 6u; let mb = r0 * params.extra0 + sb * 4u;
                let dlg = q3k_scales_pair(c8, wg_sc[mb], wg_sc[mb + 1u], wg_sc[mb + 2u], f16_to_f32_ieee(wg_sc[mb + 3u] & 0xFFFFu));
                let hl = wg_qs[bv]; let hh = wg_qs[bv + 1u]; let ql = wg_qs[bv + q_off]; let qh = wg_qs[bv + q_off + 1u];
                let dlo = dot(q3k_unpack4(ql.x, hl.x, sh, c8), xl0) + dot(q3k_unpack4(ql.y, hl.y, sh, c8), xl1) + dot(q3k_unpack4(ql.z, hl.z, sh, c8), xl2) + dot(q3k_unpack4(ql.w, hl.w, sh, c8), xl3);
                let dhi = dot(q3k_unpack4(qh.x, hh.x, sh, c8), xh0) + dot(q3k_unpack4(qh.y, hh.y, sh, c8), xh1) + dot(q3k_unpack4(qh.z, hh.z, sh, c8), xh2) + dot(q3k_unpack4(qh.w, hh.w, sh, c8), xh3);
                g0 = fma(dlg.x, dlo, fma(dlg.y, dhi, g0));

                let dlu = q3k_scales_pair(c8, wu_sc[mb], wu_sc[mb + 1u], wu_sc[mb + 2u], f16_to_f32_ieee(wu_sc[mb + 3u] & 0xFFFFu));
                let uhl = wu_qs[bv]; let uhh = wu_qs[bv + 1u]; let uql = wu_qs[bv + q_off]; let uqh = wu_qs[bv + q_off + 1u];
                let ulo = dot(q3k_unpack4(uql.x, uhl.x, sh, c8), xl0) + dot(q3k_unpack4(uql.y, uhl.y, sh, c8), xl1) + dot(q3k_unpack4(uql.z, uhl.z, sh, c8), xl2) + dot(q3k_unpack4(uql.w, uhl.w, sh, c8), xl3);
                let uhi = dot(q3k_unpack4(uqh.x, uhh.x, sh, c8), xh0) + dot(q3k_unpack4(uqh.y, uhh.y, sh, c8), xh1) + dot(q3k_unpack4(uqh.z, uhh.z, sh, c8), xh2) + dot(q3k_unpack4(uqh.w, uhh.w, sh, c8), xh3);
                u0 = fma(dlu.x, ulo, fma(dlu.y, uhi, u0));
            }
            {
                let bv = (r1 * n_sb + sb) * 6u; let mb = r1 * params.extra0 + sb * 4u;
                let dlg = q3k_scales_pair(c8, wg_sc[mb], wg_sc[mb + 1u], wg_sc[mb + 2u], f16_to_f32_ieee(wg_sc[mb + 3u] & 0xFFFFu));
                let hl = wg_qs[bv]; let hh = wg_qs[bv + 1u]; let ql = wg_qs[bv + q_off]; let qh = wg_qs[bv + q_off + 1u];
                let dlo = dot(q3k_unpack4(ql.x, hl.x, sh, c8), xl0) + dot(q3k_unpack4(ql.y, hl.y, sh, c8), xl1) + dot(q3k_unpack4(ql.z, hl.z, sh, c8), xl2) + dot(q3k_unpack4(ql.w, hl.w, sh, c8), xl3);
                let dhi = dot(q3k_unpack4(qh.x, hh.x, sh, c8), xh0) + dot(q3k_unpack4(qh.y, hh.y, sh, c8), xh1) + dot(q3k_unpack4(qh.z, hh.z, sh, c8), xh2) + dot(q3k_unpack4(qh.w, hh.w, sh, c8), xh3);
                g1 = fma(dlg.x, dlo, fma(dlg.y, dhi, g1));

                let dlu = q3k_scales_pair(c8, wu_sc[mb], wu_sc[mb + 1u], wu_sc[mb + 2u], f16_to_f32_ieee(wu_sc[mb + 3u] & 0xFFFFu));
                let uhl = wu_qs[bv]; let uhh = wu_qs[bv + 1u]; let uql = wu_qs[bv + q_off]; let uqh = wu_qs[bv + q_off + 1u];
                let ulo = dot(q3k_unpack4(uql.x, uhl.x, sh, c8), xl0) + dot(q3k_unpack4(uql.y, uhl.y, sh, c8), xl1) + dot(q3k_unpack4(uql.z, uhl.z, sh, c8), xl2) + dot(q3k_unpack4(uql.w, uhl.w, sh, c8), xl3);
                let uhi = dot(q3k_unpack4(uqh.x, uhh.x, sh, c8), xh0) + dot(q3k_unpack4(uqh.y, uhh.y, sh, c8), xh1) + dot(q3k_unpack4(uqh.z, uhh.z, sh, c8), xh2) + dot(q3k_unpack4(uqh.w, uhh.w, sh, c8), xh3);
                u1 = fma(dlu.x, ulo, fma(dlu.y, uhi, u1));
            }
            c = c + 32u;
        }
    }
    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();
    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split Q3_K Fused Gate+Up Tiled 32x32x32 GEMM
inline constexpr const char* kFusedGateUpGemmQ3_K = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn q3k_unpack4(q_w: u32, hm_w: u32, sh: u32, hm_bit: u32) -> vec4<f32> {
    let v0 = f32((q_w >> sh) & 3u)         - select(4.0, 0.0, ((hm_w >> hm_bit) & 1u) != 0u);
    let v1 = f32((q_w >> (8u + sh)) & 3u)  - select(4.0, 0.0, ((hm_w >> (8u + hm_bit)) & 1u) != 0u);
    let v2 = f32((q_w >> (16u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (16u + hm_bit)) & 1u) != 0u);
    let v3 = f32((q_w >> (24u + sh)) & 3u) - select(4.0, 0.0, ((hm_w >> (24u + hm_bit)) & 1u) != 0u);
    return vec4<f32>(v0, v1, v2, v3);
}
fn q3k_scale(sub: u32, m0: u32, m1: u32, m2: u32, d_all: f32) -> f32 {
    let km1: u32 = 0x03030303u; let km2: u32 = 0x0f0f0f0fu;
    let a0 = (m0 & km2) | ((m2 & km1) << 4u);
    let a1 = (m1 & km2) | (((m2 >> 2u) & km1) << 4u);
    let a2 = ((m0 >> 4u) & km2) | (((m2 >> 4u) & km1) << 4u);
    let a3 = ((m1 >> 4u) & km2) | (((m2 >> 6u) & km1) << 4u);
    let wi = sub >> 2u;
    let aw = select(select(a0, a1, wi == 1u), select(a2, a3, wi == 3u), wi >= 2u);
    return d_all * (f32((aw >> ((sub & 3u) * 8u)) & 0xFFu) - 32.0);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u;
    let n_sb = params.K >> 8u; let n_tiles = params.K >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let sb = t >> 3u; let c8 = t & 7u; let half128 = c8 >> 2u; let sh = (c8 & 3u) * 2u;
        let sub = c8 * 2u + b_half;
        if (!is_up) {
            if (gn < params.N) {
                let bv = (gn * n_sb + sb) * 6u; let mb = gn * params.extra0 + sb * 4u;
                let dl = q3k_scale(sub, wg_sc[mb], wg_sc[mb + 1u], wg_sc[mb + 2u], f16_to_f32_ieee(wg_sc[mb + 3u] & 0xFFFFu));
                let hm = wg_qs[bv + b_half]; let q = wg_qs[bv + 2u + half128 * 2u + b_half];
                store_bg4(k_off_b + 0u,  b_row, q3k_unpack4(q.x, hm.x, sh, c8) * dl);
                store_bg4(k_off_b + 4u,  b_row, q3k_unpack4(q.y, hm.y, sh, c8) * dl);
                store_bg4(k_off_b + 8u,  b_row, q3k_unpack4(q.z, hm.z, sh, c8) * dl);
                store_bg4(k_off_b + 12u, b_row, q3k_unpack4(q.w, hm.w, sh, c8) * dl);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let bv = (gn * n_sb + sb) * 6u; let mb = gn * params.extra0 + sb * 4u;
                let dl = q3k_scale(sub, wu_sc[mb], wu_sc[mb + 1u], wu_sc[mb + 2u], f16_to_f32_ieee(wu_sc[mb + 3u] & 0xFFFFu));
                let hm = wu_qs[bv + b_half]; let q = wu_qs[bv + 2u + half128 * 2u + b_half];
                store_bu4(k_off_b + 0u,  b_row, q3k_unpack4(q.x, hm.x, sh, c8) * dl);
                store_bu4(k_off_b + 4u,  b_row, q3k_unpack4(q.y, hm.y, sh, c8) * dl);
                store_bu4(k_off_b + 8u,  b_row, q3k_unpack4(q.z, hm.z, sh, c8) * dl);
                store_bu4(k_off_b + 12u, b_row, q3k_unpack4(q.w, hm.w, sh, c8) * dl);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l; let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split IQ4_NL Embedding: w_qs [N * (D/32) * 4 u32], w_scales [N * row_sc_u32 u32 (packed f16 d pairs)]
inline constexpr const char* kEmbeddingIQ4_NLSplit = R"wgsl(
struct Params {
    L: u32, D: u32, vocab_size: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y; let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_blk = params.D >> 5u;
    let b = c >> 5u; let l = c & 31u;
    let sc_pair = unpack_f16x2_ieee(w_scales[tok * params.extra0 + (b >> 1u)]);
    let d = select(sc_pair.x, sc_pair.y, (b & 1u) != 0u);
    let blk_u32 = (tok * n_blk + b) * 4u;
    let byte_idx = l & 15u;
    let word = w_qs[blk_u32 + (byte_idx >> 2u)];
    let byte_v = (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
    let q = select(byte_v >> 4u, byte_v & 0xFu, l < 16u);
    out_buf[t * params.D + c] = d * iq4_val(q);
}
)wgsl";

// Split IQ4_NL Multi-Row Vectorized GEMV (16 B = 1 x vec4<u32>/block + packed f16 d pairs)
inline constexpr const char* kGemvIQ4_NLVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_lo4(w: u32) -> vec4<f32> {
    return vec4<f32>(iq4_val(w & 0xFu), iq4_val((w >> 8u) & 0xFu), iq4_val((w >> 16u) & 0xFu), iq4_val((w >> 24u) & 0xFu));
}
fn iq4_hi4(w: u32) -> vec4<f32> {
    return vec4<f32>(iq4_val((w >> 4u) & 0xFu), iq4_val((w >> 12u) & 0xFu), iq4_val((w >> 20u) & 0xFu), iq4_val((w >> 28u) & 0xFu));
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_blk = params.K >> 5u;
    let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);
    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var b = lx;
        while (b < n_blk) {
            let xb = x_base + b * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            let sb_idx = b >> 1u; let odd = (b & 1u) != 0u;
            {
                let sc = unpack_f16x2_ieee(w_scales[r0 * params.extra0 + sb_idx]);
                let d = select(sc.x, sc.y, odd);
                let q = w_qs[r0 * n_blk + b];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc0 = fma(d, s, acc0);
            }
            {
                let sc = unpack_f16x2_ieee(w_scales[r1 * params.extra0 + sb_idx]);
                let d = select(sc.x, sc.y, odd);
                let q = w_qs[r1 * n_blk + b];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc1 = fma(d, s, acc1);
            }
            {
                let sc = unpack_f16x2_ieee(w_scales[r2 * params.extra0 + sb_idx]);
                let d = select(sc.x, sc.y, odd);
                let q = w_qs[r2 * n_blk + b];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc2 = fma(d, s, acc2);
            }
            {
                let sc = unpack_f16x2_ieee(w_scales[r3 * params.extra0 + sb_idx]);
                let d = select(sc.x, sc.y, odd);
                let q = w_qs[r3 * n_blk + b];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc3 = fma(d, s, acc3);
            }
            b = b + 32u;
        }
    }
    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();
    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb_r = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb_r + i] + smem[sb_r + i + 1u] + smem[sb_r + i + 2u] + smem[sb_r + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split IQ4_NL Tiled 32x64x32 Cooperative-Dequant GEMM
inline constexpr const char* kGemmIQ4_NLTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_nib4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(iq4_val((w >> sh) & 0xFu), iq4_val((w >> (8u + sh)) & 0xFu),
                     iq4_val((w >> (16u + sh)) & 0xFu), iq4_val((w >> (24u + sh)) & 0xFu));
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u; let nib_sh = select(0u, 4u, b_half != 0u);
    let n_tiles = params.K >> 5u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (gn < params.N) {
            let sc = unpack_f16x2_ieee(w_scales[gn * params.extra0 + (t >> 1u)]);
            let d = select(sc.x, sc.y, (t & 1u) != 0u);
            let q = w_qs[gn * n_tiles + t];
            store_b4(k_off_b + 0u,  b_row, iq4_nib4(q.x, nib_sh) * d);
            store_b4(k_off_b + 4u,  b_row, iq4_nib4(q.y, nib_sh) * d);
            store_b4(k_off_b + 8u,  b_row, iq4_nib4(q.z, nib_sh) * d);
            store_b4(k_off_b + 12u, b_row, iq4_nib4(q.w, nib_sh) * d);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split IQ4_NL Fused Gate+Up GEMV
inline constexpr const char* kFusedGateUpGemvIQ4_NL = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_lo4(w: u32) -> vec4<f32> { return vec4<f32>(iq4_val(w & 0xFu), iq4_val((w >> 8u) & 0xFu), iq4_val((w >> 16u) & 0xFu), iq4_val((w >> 24u) & 0xFu)); }
fn iq4_hi4(w: u32) -> vec4<f32> { return vec4<f32>(iq4_val((w >> 4u) & 0xFu), iq4_val((w >> 12u) & 0xFu), iq4_val((w >> 20u) & 0xFu), iq4_val((w >> 28u) & 0xFu)); }
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_blk = params.K >> 5u; let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);
    var g0: f32 = 0.0; var u0: f32 = 0.0; var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var b = lx;
        while (b < n_blk) {
            let xb = x_base + b * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            let sb_idx = b >> 1u; let odd = (b & 1u) != 0u;
            {
                let dg = unpack_f16x2_ieee(wg_sc[r0 * params.extra0 + sb_idx]); let qg = wg_qs[r0 * n_blk + b];
                let sg = dot(iq4_lo4(qg.x), xl0) + dot(iq4_lo4(qg.y), xl1) + dot(iq4_lo4(qg.z), xl2) + dot(iq4_lo4(qg.w), xl3)
                       + dot(iq4_hi4(qg.x), xh0) + dot(iq4_hi4(qg.y), xh1) + dot(iq4_hi4(qg.z), xh2) + dot(iq4_hi4(qg.w), xh3);
                g0 = fma(select(dg.x, dg.y, odd), sg, g0);
                let du = unpack_f16x2_ieee(wu_sc[r0 * params.extra0 + sb_idx]); let qu = wu_qs[r0 * n_blk + b];
                let su = dot(iq4_lo4(qu.x), xl0) + dot(iq4_lo4(qu.y), xl1) + dot(iq4_lo4(qu.z), xl2) + dot(iq4_lo4(qu.w), xl3)
                       + dot(iq4_hi4(qu.x), xh0) + dot(iq4_hi4(qu.y), xh1) + dot(iq4_hi4(qu.z), xh2) + dot(iq4_hi4(qu.w), xh3);
                u0 = fma(select(du.x, du.y, odd), su, u0);
            }
            {
                let dg = unpack_f16x2_ieee(wg_sc[r1 * params.extra0 + sb_idx]); let qg = wg_qs[r1 * n_blk + b];
                let sg = dot(iq4_lo4(qg.x), xl0) + dot(iq4_lo4(qg.y), xl1) + dot(iq4_lo4(qg.z), xl2) + dot(iq4_lo4(qg.w), xl3)
                       + dot(iq4_hi4(qg.x), xh0) + dot(iq4_hi4(qg.y), xh1) + dot(iq4_hi4(qg.z), xh2) + dot(iq4_hi4(qg.w), xh3);
                g1 = fma(select(dg.x, dg.y, odd), sg, g1);
                let du = unpack_f16x2_ieee(wu_sc[r1 * params.extra0 + sb_idx]); let qu = wu_qs[r1 * n_blk + b];
                let su = dot(iq4_lo4(qu.x), xl0) + dot(iq4_lo4(qu.y), xl1) + dot(iq4_lo4(qu.z), xl2) + dot(iq4_lo4(qu.w), xl3)
                       + dot(iq4_hi4(qu.x), xh0) + dot(iq4_hi4(qu.y), xh1) + dot(iq4_hi4(qu.z), xh2) + dot(iq4_hi4(qu.w), xh3);
                u1 = fma(select(du.x, du.y, odd), su, u1);
            }
            b = b + 32u;
        }
    }
    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();
    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split IQ4_NL Fused Gate+Up Tiled 32x32x32 GEMM
inline constexpr const char* kFusedGateUpGemmIQ4_NL = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn unpack_f16x2_ieee(w: u32) -> vec2<f32> { return vec2<f32>(f16_to_f32_ieee(w & 0xFFFFu), f16_to_f32_ieee(w >> 16u)); }
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_nib4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(iq4_val((w >> sh) & 0xFu), iq4_val((w >> (8u + sh)) & 0xFu),
                     iq4_val((w >> (16u + sh)) & 0xFu), iq4_val((w >> (24u + sh)) & 0xFu));
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u; let nib_sh = select(0u, 4u, b_half != 0u);
    let n_tiles = params.K >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (!is_up) {
            if (gn < params.N) {
                let sc = unpack_f16x2_ieee(wg_sc[gn * params.extra0 + (t >> 1u)]);
                let d = select(sc.x, sc.y, (t & 1u) != 0u);
                let q = wg_qs[gn * n_tiles + t];
                store_bg4(k_off_b + 0u,  b_row, iq4_nib4(q.x, nib_sh) * d);
                store_bg4(k_off_b + 4u,  b_row, iq4_nib4(q.y, nib_sh) * d);
                store_bg4(k_off_b + 8u,  b_row, iq4_nib4(q.z, nib_sh) * d);
                store_bg4(k_off_b + 12u, b_row, iq4_nib4(q.w, nib_sh) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let sc = unpack_f16x2_ieee(wu_sc[gn * params.extra0 + (t >> 1u)]);
                let d = select(sc.x, sc.y, (t & 1u) != 0u);
                let q = wu_qs[gn * n_tiles + t];
                store_bu4(k_off_b + 0u,  b_row, iq4_nib4(q.x, nib_sh) * d);
                store_bu4(k_off_b + 4u,  b_row, iq4_nib4(q.y, nib_sh) * d);
                store_bu4(k_off_b + 8u,  b_row, iq4_nib4(q.z, nib_sh) * d);
                store_bu4(k_off_b + 12u, b_row, iq4_nib4(q.w, nib_sh) * d);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l; let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// Split IQ4_XS Embedding: w_qs [N * n_sb * 32 u32 (128 B)], w_scales [N * n_sb * 2 u32 (d|scales_h, scales_l)]
inline constexpr const char* kEmbeddingIQ4_XSSplit = R"wgsl(
struct Params {
    L: u32, D: u32, vocab_size: u32, extra0: u32,
    extra1: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_qs: array<u32>;
@group(0) @binding(2) var<storage, read> w_scales: array<u32>;
@group(0) @binding(3) var<storage, read> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y; let c = gid.x;
    if (t >= params.L || c >= params.D) { return; }
    let raw_tok = tokens[t];
    let clamped_tok = clamp(raw_tok, 0, max(0, i32(params.vocab_size) - 1));
    var tok: u32 = u32(clamped_tok);
    if (params.pad1 > 0u) {
        if (clamped_tok < i32(params.pad0) || clamped_tok >= i32(params.pad0 + params.pad1)) { return; }
        tok = u32(clamped_tok) - params.pad0;
    }
    let n_sb = params.D >> 8u;
    let sb = c >> 8u; let rem = c & 255u;
    let ib = rem >> 5u; let l = rem & 31u;
    let mb = tok * params.extra0 + sb * 2u;
    let m0 = w_scales[mb]; let m1 = w_scales[mb + 1u];
    let d = f16_to_f32_ieee(m0 & 0xFFFFu);
    let sh = m0 >> 16u;
    let ls = ((m1 >> (ib * 4u)) & 0xFu) | (((sh >> (ib * 2u)) & 3u) << 4u);
    let dl = d * (f32(ls) - 32.0);
    let blk_u32 = ((tok * n_sb + sb) * 8u + ib) * 4u;
    let byte_idx = l & 15u;
    let word = w_qs[blk_u32 + (byte_idx >> 2u)];
    let byte_v = (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
    let q = select(byte_v >> 4u, byte_v & 0xFu, l < 16u);
    out_buf[t * params.D + c] = dl * iq4_val(q);
}
)wgsl";

// Split IQ4_XS Multi-Row Vectorized GEMV (128 B = 8 x vec4<u32>/super-block + 2 u32 meta)
inline constexpr const char* kGemvIQ4_XSVec4 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_lo4(w: u32) -> vec4<f32> { return vec4<f32>(iq4_val(w & 0xFu), iq4_val((w >> 8u) & 0xFu), iq4_val((w >> 16u) & 0xFu), iq4_val((w >> 24u) & 0xFu)); }
fn iq4_hi4(w: u32) -> vec4<f32> { return vec4<f32>(iq4_val((w >> 4u) & 0xFu), iq4_val((w >> 12u) & 0xFu), iq4_val((w >> 20u) & 0xFu), iq4_val((w >> 28u) & 0xFu)); }
fn iq4xs_dl(m0: u32, m1: u32, ib: u32) -> f32 {
    let d = f16_to_f32_ieee(m0 & 0xFFFFu);
    let sh = m0 >> 16u;
    let ls = ((m1 >> (ib * 4u)) & 0xFu) | (((sh >> (ib * 2u)) & 3u) << 4u);
    return d * (f32(ls) - 32.0);
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 8u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u; let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 4u + 0u, max_r);
    let r1 = min(n_base + ly * 4u + 1u, max_r);
    let r2 = min(n_base + ly * 4u + 2u, max_r);
    let r3 = min(n_base + ly * 4u + 3u, max_r);
    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let ib = c & 7u;
            let xb = x_base + c * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            {
                let mb = r0 * params.extra0 + sb * 2u;
                let dl = iq4xs_dl(w_scales[mb], w_scales[mb + 1u], ib);
                let q = w_qs[(r0 * n_sb + sb) * 8u + ib];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc0 = fma(dl, s, acc0);
            }
            {
                let mb = r1 * params.extra0 + sb * 2u;
                let dl = iq4xs_dl(w_scales[mb], w_scales[mb + 1u], ib);
                let q = w_qs[(r1 * n_sb + sb) * 8u + ib];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc1 = fma(dl, s, acc1);
            }
            {
                let mb = r2 * params.extra0 + sb * 2u;
                let dl = iq4xs_dl(w_scales[mb], w_scales[mb + 1u], ib);
                let q = w_qs[(r2 * n_sb + sb) * 8u + ib];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc2 = fma(dl, s, acc2);
            }
            {
                let mb = r3 * params.extra0 + sb * 2u;
                let dl = iq4xs_dl(w_scales[mb], w_scales[mb + 1u], ib);
                let q = w_qs[(r3 * n_sb + sb) * 8u + ib];
                let s = dot(iq4_lo4(q.x), xl0) + dot(iq4_lo4(q.y), xl1) + dot(iq4_lo4(q.z), xl2) + dot(iq4_lo4(q.w), xl3)
                      + dot(iq4_hi4(q.x), xh0) + dot(iq4_hi4(q.y), xh1) + dot(iq4_hi4(q.z), xh2) + dot(iq4_hi4(q.w), xh3);
                acc3 = fma(dl, s, acc3);
            }
            c = c + 32u;
        }
    }
    let rb = ly * 4u;
    smem[(rb + 0u) * 33u + lx] = acc0; smem[(rb + 1u) * 33u + lx] = acc1;
    smem[(rb + 2u) * 33u + lx] = acc2; smem[(rb + 3u) * 33u + lx] = acc3;
    workgroupBarrier();
    let tid = ly * 32u + lx;
    if (tid < 8u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sb_r = tid * 33u;
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                sum = sum + smem[sb_r + i] + smem[sb_r + i + 1u] + smem[sb_r + i + 2u] + smem[sb_r + i + 3u];
            }
            if (params.has_bias != 0u) { sum = sum + bias[n_out]; }
            if (params.has_residual != 0u) { sum = sum + residual[m * params.N + n_out]; }
            y[m * params.N + n_out] = sum;
        }
    }
}
)wgsl";

// Split IQ4_XS Tiled 32x64x32 Cooperative-Dequant GEMM
inline constexpr const char* kGemmIQ4_XSTiled32x64 = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, has_bias: u32,
    has_residual: u32, grid_x: u32, extra0: u32, extra1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_scales: array<u32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 2048>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_nib4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(iq4_val((w >> sh) & 0xFu), iq4_val((w >> (8u + sh)) & 0xFu),
                     iq4_val((w >> (16u + sh)) & 0xFu), iq4_val((w >> (24u + sh)) & 0xFu));
}
fn iq4xs_dl(m0: u32, m1: u32, ib: u32) -> f32 {
    let d = f16_to_f32_ieee(m0 & 0xFFFFu);
    let sh = m0 >> 16u;
    let ls = ((m1 >> (ib * 4u)) & 0xFu) | (((sh >> (ib * 2u)) & 3u) << 4u);
    return d * (f32(ls) - 32.0);
}
fn store_b4(k0: u32, col: u32, v: vec4<f32>) {
    tileB[(k0 + 0u) * 64u + col] = v.x; tileB[(k0 + 1u) * 64u + col] = v.y;
    tileB[(k0 + 2u) * 64u + col] = v.z; tileB[(k0 + 3u) * 64u + col] = v.w;
}
fn write_row4(row: u32, cn0: u32, v: vec4<f32>) {
    let base = row * params.N + cn0;
    if (cn0 + 3u < params.N) {
        if (params.has_residual != 0u) {
            y[base + 0u] = v.x + residual[base + 0u]; y[base + 1u] = v.y + residual[base + 1u];
            y[base + 2u] = v.z + residual[base + 2u]; y[base + 3u] = v.w + residual[base + 3u];
        } else {
            y[base + 0u] = v.x; y[base + 1u] = v.y; y[base + 2u] = v.z; y[base + 3u] = v.w;
        }
    } else {
        if (cn0 + 0u < params.N) { var r0 = v.x; if (params.has_residual != 0u) { r0 = r0 + residual[base + 0u]; } y[base + 0u] = r0; }
        if (cn0 + 1u < params.N) { var r1 = v.y; if (params.has_residual != 0u) { r1 = r1 + residual[base + 1u]; } y[base + 1u] = r1; }
        if (cn0 + 2u < params.N) { var r2 = v.z; if (params.has_residual != 0u) { r2 = r2 + residual[base + 2u]; } y[base + 2u] = r2; }
    }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let b_row = tid >> 1u; let b_half = tid & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 64u + b_row;
    let k_off_b = b_half * 16u; let nib_sh = select(0u, 4u, b_half != 0u);
    let n_sb = params.K >> 8u; let n_tiles = params.K >> 5u;

    var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0); var acc3 = vec4<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 4u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        if (gn < params.N) {
            let sb = t >> 3u; let ib = t & 7u;
            let mb = gn * params.extra0 + sb * 2u;
            let dl = iq4xs_dl(w_scales[mb], w_scales[mb + 1u], ib);
            let q = w_qs[(gn * n_sb + sb) * 8u + ib];
            store_b4(k_off_b + 0u,  b_row, iq4_nib4(q.x, nib_sh) * dl);
            store_b4(k_off_b + 4u,  b_row, iq4_nib4(q.y, nib_sh) * dl);
            store_b4(k_off_b + 8u,  b_row, iq4_nib4(q.z, nib_sh) * dl);
            store_b4(k_off_b + 12u, b_row, iq4_nib4(q.w, nib_sh) * dl);
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileB[(k_off_b + i) * 64u + b_row] = 0.0; }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 64u + cn0_l;
            let bv = vec4<f32>(tileB[bo], tileB[bo + 1u], tileB[bo + 2u], tileB[bo + 3u]);
            acc0 = fma(vec4<f32>(tileA[(rm0_l + 0u) * 32u + k]), bv, acc0);
            acc1 = fma(vec4<f32>(tileA[(rm0_l + 1u) * 32u + k]), bv, acc1);
            acc2 = fma(vec4<f32>(tileA[(rm0_l + 2u) * 32u + k]), bv, acc2);
            acc3 = fma(vec4<f32>(tileA[(rm0_l + 3u) * 32u + k]), bv, acc3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 64u + cn0_l;
    var bvec = vec4<f32>(0.0);
    if (params.has_bias != 0u) {
        if (cn0 + 0u < params.N) { bvec.x = bias[cn0 + 0u]; }
        if (cn0 + 1u < params.N) { bvec.y = bias[cn0 + 1u]; }
        if (cn0 + 2u < params.N) { bvec.z = bias[cn0 + 2u]; }
        if (cn0 + 3u < params.N) { bvec.w = bias[cn0 + 3u]; }
    }
    let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_row4(rm0 + 0u, cn0, acc0 + bvec); }
    if (rm0 + 1u < params.M) { write_row4(rm0 + 1u, cn0, acc1 + bvec); }
    if (rm0 + 2u < params.M) { write_row4(rm0 + 2u, cn0, acc2 + bvec); }
    if (rm0 + 3u < params.M) { write_row4(rm0 + 3u, cn0, acc3 + bvec); }
}
)wgsl";

// Split IQ4_XS Fused Gate+Up GEMV
inline constexpr const char* kFusedGateUpGemvIQ4_XS = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> smem: array<f32, 264>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_lo4(w: u32) -> vec4<f32> { return vec4<f32>(iq4_val(w & 0xFu), iq4_val((w >> 8u) & 0xFu), iq4_val((w >> 16u) & 0xFu), iq4_val((w >> 24u) & 0xFu)); }
fn iq4_hi4(w: u32) -> vec4<f32> { return vec4<f32>(iq4_val((w >> 4u) & 0xFu), iq4_val((w >> 12u) & 0xFu), iq4_val((w >> 20u) & 0xFu), iq4_val((w >> 28u) & 0xFu)); }
fn iq4xs_dl(m0: u32, m1: u32, ib: u32) -> f32 {
    let d = f16_to_f32_ieee(m0 & 0xFFFFu);
    let sh = m0 >> 16u;
    let ls = ((m1 >> (ib * 4u)) & 0xFu) | (((sh >> (ib * 2u)) & 3u) << 4u);
    return d * (f32(ls) - 32.0);
}
fn glu_act(g: f32, u: f32, mode: u32) -> f32 {
    if (mode == 0u) { return (g / (1.0 + exp(-clamp(g, -80.0, 80.0)))) * u; }
    let c = 0.7978845608 * (g + 0.044715 * g * g * g);
    return (0.5 * g * (1.0 + tanh(clamp(c, -15.0, 15.0)))) * u;
}

@compute @workgroup_size(32, 2)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_n = wg.y * params.grid_x + wg.x;
    let n_base = wg_n * 4u;
    let m = wg.z; let lx = lid.x; let ly = lid.y;
    let n_sb = params.K >> 8u; let n_chunks = n_sb * 8u;
    let x_base = m * (params.K >> 2u);
    let max_r = params.N - 1u;
    let r0 = min(n_base + ly * 2u + 0u, max_r);
    let r1 = min(n_base + ly * 2u + 1u, max_r);
    var g0: f32 = 0.0; var u0: f32 = 0.0; var g1: f32 = 0.0; var u1: f32 = 0.0;

    if (n_base < params.N && m < params.M) {
        var c = lx;
        while (c < n_chunks) {
            let sb = c >> 3u; let ib = c & 7u;
            let xb = x_base + c * 8u;
            let xl0 = x[xb + 0u]; let xl1 = x[xb + 1u]; let xl2 = x[xb + 2u]; let xl3 = x[xb + 3u];
            let xh0 = x[xb + 4u]; let xh1 = x[xb + 5u]; let xh2 = x[xb + 6u]; let xh3 = x[xb + 7u];
            {
                let mb = r0 * params.extra0 + sb * 2u;
                let dlg = iq4xs_dl(wg_sc[mb], wg_sc[mb + 1u], ib); let qg = wg_qs[(r0 * n_sb + sb) * 8u + ib];
                let sg = dot(iq4_lo4(qg.x), xl0) + dot(iq4_lo4(qg.y), xl1) + dot(iq4_lo4(qg.z), xl2) + dot(iq4_lo4(qg.w), xl3)
                       + dot(iq4_hi4(qg.x), xh0) + dot(iq4_hi4(qg.y), xh1) + dot(iq4_hi4(qg.z), xh2) + dot(iq4_hi4(qg.w), xh3);
                g0 = fma(dlg, sg, g0);
                let dlu = iq4xs_dl(wu_sc[mb], wu_sc[mb + 1u], ib); let qu = wu_qs[(r0 * n_sb + sb) * 8u + ib];
                let su = dot(iq4_lo4(qu.x), xl0) + dot(iq4_lo4(qu.y), xl1) + dot(iq4_lo4(qu.z), xl2) + dot(iq4_lo4(qu.w), xl3)
                       + dot(iq4_hi4(qu.x), xh0) + dot(iq4_hi4(qu.y), xh1) + dot(iq4_hi4(qu.z), xh2) + dot(iq4_hi4(qu.w), xh3);
                u0 = fma(dlu, su, u0);
            }
            {
                let mb = r1 * params.extra0 + sb * 2u;
                let dlg = iq4xs_dl(wg_sc[mb], wg_sc[mb + 1u], ib); let qg = wg_qs[(r1 * n_sb + sb) * 8u + ib];
                let sg = dot(iq4_lo4(qg.x), xl0) + dot(iq4_lo4(qg.y), xl1) + dot(iq4_lo4(qg.z), xl2) + dot(iq4_lo4(qg.w), xl3)
                       + dot(iq4_hi4(qg.x), xh0) + dot(iq4_hi4(qg.y), xh1) + dot(iq4_hi4(qg.z), xh2) + dot(iq4_hi4(qg.w), xh3);
                g1 = fma(dlg, sg, g1);
                let dlu = iq4xs_dl(wu_sc[mb], wu_sc[mb + 1u], ib); let qu = wu_qs[(r1 * n_sb + sb) * 8u + ib];
                let su = dot(iq4_lo4(qu.x), xl0) + dot(iq4_lo4(qu.y), xl1) + dot(iq4_lo4(qu.z), xl2) + dot(iq4_lo4(qu.w), xl3)
                       + dot(iq4_hi4(qu.x), xh0) + dot(iq4_hi4(qu.y), xh1) + dot(iq4_hi4(qu.z), xh2) + dot(iq4_hi4(qu.w), xh3);
                u1 = fma(dlu, su, u1);
            }
            c = c + 32u;
        }
    }
    let rb = ly * 2u;
    smem[(rb + 0u) * 33u + lx] = g0; smem[(rb + 1u) * 33u + lx] = g1;
    smem[(rb + 4u) * 33u + lx] = u0; smem[(rb + 5u) * 33u + lx] = u1;
    workgroupBarrier();
    let tid = ly * 32u + lx;
    if (tid < 4u) {
        let n_out = n_base + tid;
        if (n_out < params.N && m < params.M) {
            let sg = tid * 33u; let su = (tid + 4u) * 33u;
            var gv: f32 = 0.0; var uv: f32 = 0.0;
            for (var i: u32 = 0u; i < 32u; i = i + 4u) {
                gv = gv + smem[sg + i] + smem[sg + i + 1u] + smem[sg + i + 2u] + smem[sg + i + 3u];
                uv = uv + smem[su + i] + smem[su + i + 1u] + smem[su + i + 2u] + smem[su + i + 3u];
            }
            y[m * params.N + n_out] = glu_act(gv, uv, params.act_mode);
        }
    }
}
)wgsl";

// Split IQ4_XS Fused Gate+Up Tiled 32x32x32 GEMM
inline constexpr const char* kFusedGateUpGemmIQ4_XS = R"wgsl(
struct Params {
    M: u32, N: u32, K: u32, act_mode: u32,
    grid_x: u32, extra0: u32, extra1: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wg_qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wg_sc: array<u32>;
@group(0) @binding(4) var<storage, read> wu_qs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> wu_sc: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileBg: array<f32, 1024>;
var<workgroup> tileBu: array<f32, 1024>;

fn f16_to_f32_ieee(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1Fu; let m = h & 0x03FFu;
    if (e == 0u) { let v = f32(m) * 5.9604644775390625e-8; return select(v, -v, s != 0u); }
    if (e == 31u) { return bitcast<f32>(s | 0x7F800000u | (m << 13u)); }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn iq4_val(q: u32) -> f32 {
    let lo = q & 3u; let hi = (q >> 2u) & 3u;
    let v0 = select(select(-127.0, -104.0, lo == 1u), select(-83.0, -65.0, lo == 3u), lo >= 2u);
    let v1 = select(select( -49.0,  -35.0, lo == 1u), select(-22.0, -10.0, lo == 3u), lo >= 2u);
    let v2 = select(select(   1.0,   13.0, lo == 1u), select( 25.0,  38.0, lo == 3u), lo >= 2u);
    let v3 = select(select(  53.0,   69.0, lo == 1u), select( 89.0, 113.0, lo == 3u), lo >= 2u);
    return select(select(v0, v1, hi == 1u), select(v2, v3, hi == 3u), hi >= 2u);
}
fn iq4_nib4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(iq4_val((w >> sh) & 0xFu), iq4_val((w >> (8u + sh)) & 0xFu),
                     iq4_val((w >> (16u + sh)) & 0xFu), iq4_val((w >> (24u + sh)) & 0xFu));
}
fn iq4xs_dl(m0: u32, m1: u32, ib: u32) -> f32 {
    let d = f16_to_f32_ieee(m0 & 0xFFFFu);
    let sh = m0 >> 16u;
    let ls = ((m1 >> (ib * 4u)) & 0xFu) | (((sh >> (ib * 2u)) & 3u) << 4u);
    return d * (f32(ls) - 32.0);
}
fn store_bg4(k0: u32, col: u32, v: vec4<f32>) {
    tileBg[(k0 + 0u) * 32u + col] = v.x; tileBg[(k0 + 1u) * 32u + col] = v.y;
    tileBg[(k0 + 2u) * 32u + col] = v.z; tileBg[(k0 + 3u) * 32u + col] = v.w;
}
fn store_bu4(k0: u32, col: u32, v: vec4<f32>) {
    tileBu[(k0 + 0u) * 32u + col] = v.x; tileBu[(k0 + 1u) * 32u + col] = v.y;
    tileBu[(k0 + 2u) * 32u + col] = v.z; tileBu[(k0 + 3u) * 32u + col] = v.w;
}
fn glu_act2(g: vec2<f32>, u: vec2<f32>, mode: u32) -> vec2<f32> {
    if (mode == 0u) { return (g / (vec2<f32>(1.0) + exp(-clamp(g, vec2<f32>(-80.0), vec2<f32>(80.0))))) * u; }
    let c = vec2<f32>(0.7978845608) * (g + vec2<f32>(0.044715) * g * g * g);
    return (vec2<f32>(0.5) * g * (vec2<f32>(1.0) + tanh(clamp(c, vec2<f32>(-15.0), vec2<f32>(15.0))))) * u;
}
fn write_gu2(row: u32, cn0: u32, g: vec2<f32>, u: vec2<f32>) {
    let v = glu_act2(g, u, params.act_mode);
    let base = row * params.N + cn0;
    if (cn0 + 0u < params.N) { y[base + 0u] = v.x; }
    if (cn0 + 1u < params.N) { y[base + 1u] = v.y; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let a_row = tid >> 2u; let a_k0 = (tid & 3u) * 8u;
    let is_up = tid >= 64u;
    let t2 = select(tid, tid - 64u, is_up);
    let b_row = t2 >> 1u; let b_half = t2 & 1u;
    let gm = wg.y * 32u + a_row; let gn = wg.x * 32u + b_row;
    let k_off_b = b_half * 16u; let nib_sh = select(0u, 4u, b_half != 0u);
    let n_sb = params.K >> 8u; let n_tiles = params.K >> 5u;

    var g0 = vec2<f32>(0.0); var g1 = vec2<f32>(0.0); var g2 = vec2<f32>(0.0); var g3 = vec2<f32>(0.0);
    var u0 = vec2<f32>(0.0); var u1 = vec2<f32>(0.0); var u2 = vec2<f32>(0.0); var u3 = vec2<f32>(0.0);
    let rm0_l = lid.y * 4u; let cn0_l = lid.x * 2u;

    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let ta_base = a_row * 32u + a_k0;
        if (gm < params.M) {
            let xb = gm * params.K + t * 32u + a_k0;
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = x[xb + i]; }
        } else {
            for (var i: u32 = 0u; i < 8u; i = i + 1u) { tileA[ta_base + i] = 0.0; }
        }
        let sb = t >> 3u; let ib = t & 7u;
        if (!is_up) {
            if (gn < params.N) {
                let mb = gn * params.extra0 + sb * 2u;
                let dl = iq4xs_dl(wg_sc[mb], wg_sc[mb + 1u], ib);
                let q = wg_qs[(gn * n_sb + sb) * 8u + ib];
                store_bg4(k_off_b + 0u,  b_row, iq4_nib4(q.x, nib_sh) * dl);
                store_bg4(k_off_b + 4u,  b_row, iq4_nib4(q.y, nib_sh) * dl);
                store_bg4(k_off_b + 8u,  b_row, iq4_nib4(q.z, nib_sh) * dl);
                store_bg4(k_off_b + 12u, b_row, iq4_nib4(q.w, nib_sh) * dl);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBg[(k_off_b + i) * 32u + b_row] = 0.0; } }
        } else {
            if (gn < params.N) {
                let mb = gn * params.extra0 + sb * 2u;
                let dl = iq4xs_dl(wu_sc[mb], wu_sc[mb + 1u], ib);
                let q = wu_qs[(gn * n_sb + sb) * 8u + ib];
                store_bu4(k_off_b + 0u,  b_row, iq4_nib4(q.x, nib_sh) * dl);
                store_bu4(k_off_b + 4u,  b_row, iq4_nib4(q.y, nib_sh) * dl);
                store_bu4(k_off_b + 8u,  b_row, iq4_nib4(q.z, nib_sh) * dl);
                store_bu4(k_off_b + 12u, b_row, iq4_nib4(q.w, nib_sh) * dl);
            } else { for (var i: u32 = 0u; i < 16u; i = i + 1u) { tileBu[(k_off_b + i) * 32u + b_row] = 0.0; } }
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            let bo = k * 32u + cn0_l;
            let bg = vec2<f32>(tileBg[bo], tileBg[bo + 1u]);
            let bu = vec2<f32>(tileBu[bo], tileBu[bo + 1u]);
            let a0 = vec2<f32>(tileA[(rm0_l + 0u) * 32u + k]);
            let a1 = vec2<f32>(tileA[(rm0_l + 1u) * 32u + k]);
            let a2 = vec2<f32>(tileA[(rm0_l + 2u) * 32u + k]);
            let a3 = vec2<f32>(tileA[(rm0_l + 3u) * 32u + k]);
            g0 = fma(a0, bg, g0); u0 = fma(a0, bu, u0);
            g1 = fma(a1, bg, g1); u1 = fma(a1, bu, u1);
            g2 = fma(a2, bg, g2); u2 = fma(a2, bu, u2);
            g3 = fma(a3, bg, g3); u3 = fma(a3, bu, u3);
        }
        workgroupBarrier();
    }
    let cn0 = wg.x * 32u + cn0_l; let rm0 = wg.y * 32u + rm0_l;
    if (rm0 + 0u < params.M) { write_gu2(rm0 + 0u, cn0, g0, u0); }
    if (rm0 + 1u < params.M) { write_gu2(rm0 + 1u, cn0, g1, u1); }
    if (rm0 + 2u < params.M) { write_gu2(rm0 + 2u, cn0, g2, u2); }
    if (rm0 + 3u < params.M) { write_gu2(rm0 + 3u, cn0, g3, u3); }
}
)wgsl";

// ----------------------------------------------------------------------------
// 11. STAGE 2 VIDEO / AUDIO PRIMITIVE SHADERS (CONV3D, D2S3D, CT1D, SNAKE, ROPE, ADALN)
// ----------------------------------------------------------------------------

inline constexpr const char* kConv3D = R"wgsl(
struct Params {
    N: u32, T_in: u32, H_in: u32, W_in: u32,
    C_in: u32, T_out: u32, H_out: u32, W_out: u32,
    C_out: u32, kT: u32, kH: u32, kW: u32,
    st: u32, sh: u32, sw: u32, dil: u32,
    pt: u32, ph: u32, pw: u32, pad_mode: u32,
    groups: u32, w_cin: u32, has_bias: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

fn reflect_idx(idx_in: i32, sz: i32) -> i32 {
    if (sz <= 1) { return 0; }
    var v = idx_in;
    loop {
        if (v >= 0 && v < sz) { break; }
        if (v < 0) { v = -v; }
        if (v >= sz) { v = 2 * (sz - 1) - v; }
    }
    return v;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.N * params.T_out * params.H_out * params.W_out * params.C_out;
    let stride = num_wg.x * 256u;
    let cin_g = max(1u, params.C_in / max(1u, params.groups));
    let cout_g = max(1u, params.C_out / max(1u, params.groups));
    var idx = gid.x;
    while (idx < total) {
        let oc = idx % params.C_out;
        let t0 = idx / params.C_out;
        let ow = t0 % params.W_out;
        let t1 = t0 / params.W_out;
        let oh = t1 % params.H_out;
        let t2 = t1 / params.H_out;
        let ot = t2 % params.T_out;
        let n  = t2 / params.T_out;

        let g = oc / cout_g;
        let ic0 = g * cin_g;
        var acc = select(0.0, b[oc], params.has_bias != 0u);

        let pt_l = select(i32(params.pt), i32((params.kT - 1u) * params.dil),
                          params.pad_mode == 2u || params.pad_mode == 3u);
        let ph_l = select(i32(params.ph), 0, params.pad_mode == 3u);
        let pw_l = select(i32(params.pw), 0, params.pad_mode == 3u);

        for (var kt: u32 = 0u; kt < params.kT; kt = kt + 1u) {
            var it = i32(ot * params.st + kt * params.dil) - pt_l;
            if (params.pad_mode == 1u) {
                it = clamp(it, 0, i32(params.T_in) - 1);
            } else if (it < 0 || it >= i32(params.T_in)) {
                continue;
            }
            for (var kh: u32 = 0u; kh < params.kH; kh = kh + 1u) {
                var ih = i32(oh * params.sh + kh * params.dil) - ph_l;
                if (params.pad_mode == 2u || params.pad_mode == 3u) {
                    ih = reflect_idx(ih, i32(params.H_in));
                } else if (ih < 0 || ih >= i32(params.H_in)) {
                    continue;
                }
                for (var kw: u32 = 0u; kw < params.kW; kw = kw + 1u) {
                    var iw = i32(ow * params.sw + kw * params.dil) - pw_l;
                    if (params.pad_mode == 2u || params.pad_mode == 3u) {
                        iw = reflect_idx(iw, i32(params.W_in));
                    } else if (iw < 0 || iw >= i32(params.W_in)) {
                        continue;
                    }
                    let x_base = (((n * params.T_in + u32(it)) * params.H_in + u32(ih)) * params.W_in + u32(iw)) * params.C_in + ic0;
                    let w_base = (((oc * params.kT + kt) * params.kH + kh) * params.kW + kw) * params.w_cin;
                    for (var ic: u32 = 0u; ic < cin_g; ic = ic + 1u) {
                        acc = fma(x[x_base + ic], w[w_base + ic], acc);
                    }
                }
            }
        }
        y[idx] = acc;
        idx = idx + stride;
    }
}
)wgsl";

inline constexpr const char* kDepthToSpace3D = R"wgsl(
struct Params {
    N: u32, T: u32, H: u32, W: u32,
    C_in: u32, C_out: u32, up_t: u32, up_h: u32,
    up_w: u32, drop_t: u32, mode: u32, T_out: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let H_out = params.H * params.up_h;
    let W_out = params.W * params.up_w;
    let total = params.N * params.T_out * H_out * W_out * params.C_out;
    let stride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let oc = idx % params.C_out;
        let t0 = idx / params.C_out;
        let ow = t0 % W_out;
        let t1 = t0 / W_out;
        let oh = t1 % H_out;
        let t2 = t1 / H_out;
        let ot = t2 % params.T_out;
        let n  = t2 / params.T_out;

        let t_full = ot + params.drop_t;
        let it = t_full / params.up_t;
        let dt = t_full - it * params.up_t;
        let ih = oh / params.up_h;
        let dh = oh - ih * params.up_h;
        let iw = ow / params.up_w;
        let dw = ow - iw * params.up_w;

        var ic: u32 = 0u;
        if (params.mode == 1u) {
            ic = ((oc * params.up_t + dt) * params.up_w + dw) * params.up_h + dh;
        } else if (params.mode == 2u) {
            ic = ((dt * params.up_h + dh) * params.up_w + dw) * params.C_out + oc;
        } else {
            ic = ((oc * params.up_t + dt) * params.up_h + dh) * params.up_w + dw;
        }
        let x_idx = (((n * params.T + it) * params.H + ih) * params.W + iw) * params.C_in + ic;
        y[idx] = x[x_idx];
        idx = idx + stride;
    }
}
)wgsl";

inline constexpr const char* kConvTranspose1D = R"wgsl(
struct Params {
    B: u32, L_in: u32, C_in: u32, L_out: u32,
    C_out: u32, K: u32, stride: u32, pad: u32,
    dil: u32, groups: u32, w_cin: u32, has_bias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.B * params.L_out * params.C_out;
    let gstride = num_wg.x * 256u;
    let cin_g = max(1u, params.C_in / max(1u, params.groups));
    let cout_g = max(1u, params.C_out / max(1u, params.groups));
    var idx = gid.x;
    while (idx < total) {
        let oc = idx % params.C_out;
        let t0 = idx / params.C_out;
        let ol = t0 % params.L_out;
        let bi = t0 / params.L_out;
        let g  = oc / cout_g;
        let ic0 = g * cin_g;
        var acc = select(0.0, b[oc], params.has_bias != 0u);
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            let num = i32(ol + params.pad) - i32(k * params.dil);
            if (num < 0) { continue; }
            if ((u32(num) % params.stride) != 0u) { continue; }
            let il = u32(num) / params.stride;
            if (il >= params.L_in) { continue; }
            let xb = (bi * params.L_in + il) * params.C_in + ic0;
            let wb = (oc * params.K + k) * params.w_cin;
            for (var ic: u32 = 0u; ic < cin_g; ic = ic + 1u) {
                acc = fma(x[xb + ic], w[wb + ic], acc);
            }
        }
        y[idx] = acc;
        idx = idx + gstride;
    }
}
)wgsl";

inline constexpr const char* kSnakeBetaCore = R"wgsl(
struct Params {
    total_rows: u32,
    C: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> alpha: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.total_rows * params.C;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let c = i % params.C;
        let v = x[i];
        let a = exp(alpha[c]);
        let b = exp(beta[c]) + 1.0e-9;
        let s = sin(a * v);
        y[i] = v + (s * s) / b;
        i = i + stride;
    }
}
)wgsl";

inline constexpr const char* kSnakeUpDown1D = R"wgsl(
struct Params {
    B: u32, L_in: u32, C: u32, L_out: u32,
    K: u32, mode: u32, pad_l: u32, trim: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> filt: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.B * params.L_out * params.C;
    let gstride = num_wg.x * 256u;
    var idx = gid.x;
    while (idx < total) {
        let c  = idx % params.C;
        let t0 = idx / params.C;
        let ol = t0 % params.L_out;
        let bi = t0 / params.L_out;
        var acc: f32 = 0.0;
        if (params.mode == 0u) {
            // UpSample1d(ratio=2): replicate pad (pad_l, pad_l), conv_transpose1d(stride=2)*2, trim leading `trim`
            let raw_o = ol + params.trim;
            let lp = params.L_in + 2u * params.pad_l;
            for (var k: u32 = 0u; k < params.K; k = k + 1u) {
                let num = i32(raw_o) - i32(k);
                if (num < 0 || (u32(num) & 1u) != 0u) { continue; }
                let ip = u32(num) >> 1u;
                if (ip >= lp) { continue; }
                let il = clamp(i32(ip) - i32(params.pad_l), 0, i32(params.L_in) - 1);
                acc = fma(x[(bi * params.L_in + u32(il)) * params.C + c], filt[k], acc);
            }
            acc = acc * 2.0;
        } else {
            // DownSample1d(ratio=2): replicate pad (pad_l, pad_l+1), conv1d(stride=2)
            for (var k: u32 = 0u; k < params.K; k = k + 1u) {
                let il = clamp(i32(ol * 2u + k) - i32(params.pad_l), 0, i32(params.L_in) - 1);
                acc = fma(x[(bi * params.L_in + u32(il)) * params.C + c], filt[k], acc);
            }
        }
        y[idx] = acc;
        idx = idx + gstride;
    }
}
)wgsl";

inline constexpr const char* kApplyRope = R"wgsl(
struct Params {
    S: u32, H: u32, hd: u32, half_rot: u32,
    cos_cols: u32, per_head: u32, interleaved: u32, cos_rows: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> cos_t: array<f32>;
@group(0) @binding(3) var<storage, read> sin_t: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let D = params.H * params.hd;
    let total = params.S * D;
    let stride = num_wg.x * 256u;
    let rot_dim = params.half_rot * 2u;
    var idx = gid.x;
    while (idx < total) {
        let col = idx % D;
        let s   = idx / D;
        let h   = col / params.hd;
        let e   = col - h * params.hd;
        if (e >= rot_dim) {
            y[idx] = x[idx];
        } else {
            let cs = s % max(1u, params.cos_rows);
            let cbase = cs * params.cos_cols + select(0u, h * params.half_rot, params.per_head != 0u);
            if (params.interleaved != 0u) {
                let d  = e >> 1u;
                let cv = cos_t[cbase + d];
                let sv = sin_t[cbase + d];
                let b0 = s * D + h * params.hd + d * 2u;
                let x0 = x[b0];
                let x1 = x[b0 + 1u];
                y[idx] = select(x1 * cv + x0 * sv, x0 * cv - x1 * sv, (e & 1u) == 0u);
            } else {
                let is_hi = e >= params.half_rot;
                let d  = select(e, e - params.half_rot, is_hi);
                let cv = cos_t[cbase + d];
                let sv = sin_t[cbase + d];
                let b0 = s * D + h * params.hd;
                let x0 = x[b0 + d];
                let x1 = x[b0 + params.half_rot + d];
                y[idx] = select(x0 * cv - x1 * sv, x1 * cv + x0 * sv, is_hi);
            }
        }
        idx = idx + stride;
    }
}
)wgsl";

inline constexpr const char* kAdaLnModulate = R"wgsl(
struct Params {
    L: u32, D: u32, mod_rows: u32, mod_cols: u32,
    idx_rows: u32, has_mod: u32, has_idx: u32, has_sst: u32,
    sc_off: u32, sh_off: i32, sst_rows: u32, pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> mod_t: array<f32>;
@group(0) @binding(3) var<storage, read> idx_t: array<f32>;
@group(0) @binding(4) var<storage, read> sst_t: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
    let total = params.L * params.D;
    let stride = num_wg.x * 256u;
    var i = gid.x;
    while (i < total) {
        let d = i % params.D;
        let r = i / params.D;
        var mr: u32 = 0u;
        if (params.has_mod != 0u && params.mod_rows > 1u) {
            if (params.has_idx != 0u && params.idx_rows > 0u) {
                let ir = select(min(r, params.idx_rows - 1u), 0u, params.idx_rows == 1u);
                let iv = i32(round(idx_t[ir]));
                mr = u32(clamp(iv, 0, i32(params.mod_rows) - 1));
            } else {
                mr = r % params.mod_rows;
            }
        }
        var sc: f32 = 0.0;
        if (params.has_mod != 0u) {
            let off_c = select(0u, params.sc_off * params.D, params.mod_cols >= (params.sc_off + 1u) * params.D);
            sc = sc + mod_t[mr * params.mod_cols + off_c + d];
        }
        if (params.has_sst != 0u && params.sc_off < params.sst_rows) {
            sc = sc + sst_t[params.sc_off * params.D + d];
        }
        let xv = x[i];
        if (params.sh_off == -2) {
            y[i] = xv * sc;
        } else if (params.sh_off == -1) {
            y[i] = xv * (1.0 + sc);
        } else {
            let sh_u = u32(params.sh_off);
            var sh: f32 = 0.0;
            if (params.has_mod != 0u) {
                let off_c = select(0u, sh_u * params.D, params.mod_cols >= (sh_u + 1u) * params.D);
                sh = sh + mod_t[mr * params.mod_cols + off_c + d];
            }
            if (params.has_sst != 0u && sh_u < params.sst_rows) {
                sh = sh + sst_t[sh_u * params.D + d];
            }
            y[i] = xv * (1.0 + sc) + sh;
        }
        i = i + stride;
    }
}
)wgsl";

} // namespace llmoo::wgpu_shaders
