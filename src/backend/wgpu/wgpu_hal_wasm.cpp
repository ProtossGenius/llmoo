#ifdef __EMSCRIPTEN__

#include "wgpu_hal.hpp"

#include <emscripten.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::wgpu_hal {

namespace {

inline size_t align_up(size_t v, size_t a) noexcept {
    if (a <= 1) return v;
    return ((v + a - 1) / a) * a;
}

// ============================================================================
// Direct Browser WebGPU bridge (EM_ASYNC_JS / EM_JS driving navigator.gpu)
// Works cleanly on Web Workers / Main Thread with -sASYNCIFY, zero C-header drift.
// ============================================================================

EM_ASYNC_JS(int, llmoo_wgpu_init_js, (uint32_t* out_limits_u32, char* out_name, int name_cap), {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
        return 0;
    }
    try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) return 0;

        const lim = adapter.limits;
        const fullReqLimits = {
            maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
            maxBufferSize: lim.maxBufferSize,
            maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
            maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
            maxComputeWorkgroupSizeX: lim.maxComputeWorkgroupSizeX,
            maxComputeWorkgroupSizeY: lim.maxComputeWorkgroupSizeY,
            maxComputeWorkgroupSizeZ: lim.maxComputeWorkgroupSizeZ,
            maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
            maxStorageBuffersPerShaderStage: lim.maxStorageBuffersPerShaderStage,
            maxUniformBufferBindingSize: lim.maxUniformBufferBindingSize,
        };

        const pickLimits = (keys) => {
            const out = {};
            for (let i = 0; i < keys.length; ++i) {
                const k = keys[i];
                if (lim && typeof lim[k] === 'number' && lim[k] > 0) {
                    out[k] = lim[k];
                }
            }
            return out;
        };

        // Harden requestDevice with stepwise per-limit fallbacks before bare requestDevice()
        const limitCandidates = [
            fullReqLimits,
            pickLimits(['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxStorageBuffersPerShaderStage']),
            pickLimits(['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize']),
            pickLimits(['maxBufferSize', 'maxStorageBufferBindingSize']),
            pickLimits(['maxStorageBufferBindingSize']),
            pickLimits(['maxBufferSize']),
            pickLimits(['maxComputeWorkgroupStorageSize']),
            pickLimits(['maxStorageBuffersPerShaderStage']),
            null,
        ];

        let device = null;
        for (let ci = 0; ci < limitCandidates.length; ++ci) {
            const cand = limitCandidates[ci];
            try {
                if (cand && Object.keys(cand).length > 0) {
                    device = await adapter.requestDevice({ requiredLimits: cand });
                } else {
                    device = await adapter.requestDevice();
                }
                if (device) break;
            } catch (_e) {
                device = null;
            }
        }
        if (!device) return 0;

        const state = {
            adapter: adapter,
            device: device,
            queue: device.queue,
            buffers: new Map(),
            pipelines: new Map(), // id -> { pipe, layout0 }
            bgCache: new Map(),   // key -> { bg, bufIds } (bounded <= 16384)
            nextBufId: 1,
            nextPipeId: 1,
            uniformArena: null,
            uniformArenaSize: 0,
            stagingBuf: null,
            stagingBufSize: 0,
            hasError: false,
            encodeAndSubmit: null,
        };

        state.encodeAndSubmit = (uPtr, uSize, sPtr, sWords, rbBufId, rbOff, rbAlignedSize) => {
            const up = uPtr >>> 0;
            const us = uSize >>> 0;
            const sw = sWords >>> 0;
            const rbId = rbBufId >>> 0;
            const rbOffset = rbOff >>> 0;
            const rbSize = rbAlignedSize >>> 0;

            if (us > 0) {
                if (!state.uniformArena || state.uniformArenaSize < us) {
                    state.bgCache.clear();
                    if (state.uniformArena) state.uniformArena.destroy();
                    const allocSz = Math.max(1024 * 1024, Math.max(us, state.uniformArenaSize * 2));
                    state.uniformArena = state.device.createBuffer({
                        label: 'llmoo_uniform_arena',
                        size: allocSz,
                        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                    });
                    state.uniformArenaSize = allocSz;
                }
                state.queue.writeBuffer(state.uniformArena, 0, HEAPU8.subarray(up, up + us));
            }

            const encoder = state.device.createCommandEncoder({ label: 'llmoo_batch_enc' });
            let pass = null;
            const endPass = () => {
                if (pass) {
                    pass.end();
                    pass = null;
                }
            };

            const base = sPtr >>> 2;
            let p = 0;
            while (p < sw) {
                const kind = HEAPU32[base + p++] >>> 0;
                if (kind === 1) {
                    const pipeId = HEAPU32[base + p++] >>> 0;
                    const uOff   = HEAPU32[base + p++] >>> 0;
                    const uSz    = HEAPU32[base + p++] >>> 0;
                    const gx     = HEAPU32[base + p++] >>> 0;
                    const gy     = HEAPU32[base + p++] >>> 0;
                    const gz     = HEAPU32[base + p++] >>> 0;
                    const nBind  = HEAPU32[base + p++] >>> 0;
                    const pEntry = state.pipelines.get(pipeId);
                    let ok = Boolean(pEntry);
                    let key = pipeId + ':' + uOff + ':' + uSz;
                    const bindStart = p;
                    for (let i = 0; i < nBind; ++i) {
                        const bid  = HEAPU32[base + p++] >>> 0;
                        const boff = HEAPU32[base + p++] >>> 0;
                        const bsz  = HEAPU32[base + p++] >>> 0;
                        key += ',' + bid + ':' + boff + ':' + bsz;
                    }
                    if (!ok) continue;

                    let cached = state.bgCache.get(key);
                    let bg = cached ? cached.bg : null;
                    if (!bg) {
                        const entries = [];
                        const bufIds = [];
                        if (uSz > 0) {
                            entries.push({
                                binding: 0,
                                resource: { buffer: state.uniformArena, offset: uOff, size: uSz },
                            });
                        }
                        let bp = bindStart;
                        for (let i = 0; i < nBind; ++i) {
                            const bid  = HEAPU32[base + bp++] >>> 0;
                            const boff = HEAPU32[base + bp++] >>> 0;
                            const bsz  = HEAPU32[base + bp++] >>> 0;
                            const b    = state.buffers.get(bid);
                            if (!b) { ok = false; break; }
                            bufIds.push(bid);
                            entries.push({
                                binding: i + 1,
                                resource: {
                                    buffer: b.gpuBuf,
                                    offset: boff,
                                    size: bsz > 0 ? bsz : (b.size - boff),
                                },
                            });
                        }
                        if (!ok) continue;
                        bg = state.device.createBindGroup({
                            layout: pEntry.layout0,
                            entries: entries,
                        });
                        if (state.bgCache.size < 16384) {
                            state.bgCache.set(key, { bg: bg, bufIds: bufIds });
                        }
                    }
                    if (!pass) pass = encoder.beginComputePass();
                    pass.setPipeline(pEntry.pipe);
                    pass.setBindGroup(0, bg);
                    pass.dispatchWorkgroups(gx, gy, gz);
                } else if (kind === 2) {
                    endPass();
                    const srcId  = HEAPU32[base + p++] >>> 0;
                    const srcOff = HEAPU32[base + p++] >>> 0;
                    const dstId  = HEAPU32[base + p++] >>> 0;
                    const dstOff = HEAPU32[base + p++] >>> 0;
                    const nbytes = HEAPU32[base + p++] >>> 0;
                    const sb = state.buffers.get(srcId);
                    const db = state.buffers.get(dstId);
                    if (sb && db && nbytes > 0) {
                        encoder.copyBufferToBuffer(sb.gpuBuf, srcOff, db.gpuBuf, dstOff, nbytes);
                    }
                } else if (kind === 3) {
                    endPass();
                    const dstId  = HEAPU32[base + p++] >>> 0;
                    const dstOff = HEAPU32[base + p++] >>> 0;
                    const nbytes = HEAPU32[base + p++] >>> 0;
                    const db = state.buffers.get(dstId);
                    if (db && nbytes > 0) {
                        encoder.clearBuffer(db.gpuBuf, dstOff, nbytes);
                    }
                } else {
                    break;
                }
            }
            endPass();

            if (rbId > 0 && rbSize > 0) {
                const rbSrc = state.buffers.get(rbId);
                if (!rbSrc) return 0;
                if (!state.stagingBuf || state.stagingBufSize < rbSize) {
                    if (state.stagingBuf) state.stagingBuf.destroy();
                    const allocSz = Math.max(256 * 1024, Math.max(rbSize, state.stagingBufSize * 2));
                    state.stagingBuf = state.device.createBuffer({
                        label: 'llmoo_staging_read',
                        size: allocSz,
                        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                    });
                    state.stagingBufSize = allocSz;
                }
                encoder.copyBufferToBuffer(rbSrc.gpuBuf, rbOffset, state.stagingBuf, 0, rbSize);
            }

            state.queue.submit([encoder.finish()]);
            return state.hasError ? 0 : 1;
        };

        device.onuncapturederror = (ev) => {
            state.hasError = true;
            if (typeof console !== 'undefined') {
                console.error('[llmoo/wgpu-wasm] Uncaptured GPU error:', ev.error ? ev.error.message : ev);
            }
        };

        globalThis.__llmooWgpu = state;

        // Pack 14 uint32 limit fields (u64 split into lo/hi u32 for portability without WASM_BIGINT)
        const dl = device.limits;
        const base = out_limits_u32 >>> 2;
        const writeU64 = (idx, val) => {
            const v = Number(val || 0);
            HEAPU32[base + idx]     = (v >>> 0);
            HEAPU32[base + idx + 1] = Math.floor(v / 4294967296) >>> 0;
        };
        writeU64(0, dl.maxStorageBufferBindingSize);
        writeU64(2, dl.maxBufferSize);
        HEAPU32[base + 4]  = dl.minUniformBufferOffsetAlignment >>> 0;
        HEAPU32[base + 5]  = dl.minStorageBufferOffsetAlignment >>> 0;
        HEAPU32[base + 6]  = dl.maxComputeWorkgroupSizeX >>> 0;
        HEAPU32[base + 7]  = dl.maxComputeWorkgroupSizeY >>> 0;
        HEAPU32[base + 8]  = dl.maxComputeWorkgroupSizeZ >>> 0;
        HEAPU32[base + 9]  = dl.maxComputeInvocationsPerWorkgroup >>> 0;
        HEAPU32[base + 10] = dl.maxComputeWorkgroupsPerDimension >>> 0;
        HEAPU32[base + 11] = dl.maxStorageBuffersPerShaderStage >>> 0;
        writeU64(12, dl.maxUniformBufferBindingSize);

        let devLabel = 'WebGPU';
        try {
            const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
            if (info) {
                const desc = info.description || info.device || info.architecture || info.vendor || 'Browser';
                devLabel = 'WGPU(' + desc + ',Browser)';
            }
        } catch (_e2) {}
        stringToUTF8(devLabel, out_name >>> 0, name_cap >>> 0);
        return 1;
    } catch (err) {
        if (typeof console !== 'undefined') {
            console.error('[llmoo/wgpu-wasm] init failed:', err);
        }
        return 0;
    }
});

EM_JS(void, llmoo_wgpu_cleanup_js, (), {
    const st = globalThis.__llmooWgpu;
    if (!st) return;
    if (st.bgCache) st.bgCache.clear();
    if (st.stagingBuf) st.stagingBuf.destroy();
    if (st.uniformArena) st.uniformArena.destroy();
    for (const b of st.buffers.values()) b.gpuBuf.destroy();
    st.buffers.clear();
    st.pipelines.clear();
    if (st.device) st.device.destroy();
    globalThis.__llmooWgpu = null;
});

EM_JS(int, llmoo_wgpu_has_error_js, (), {
    const st = globalThis.__llmooWgpu;
    return (st && st.hasError) ? 1 : 0;
});

EM_JS(void, llmoo_wgpu_clear_error_js, (), {
    const st = globalThis.__llmooWgpu;
    if (st) st.hasError = false;
});

EM_JS(uint32_t, llmoo_wgpu_create_buffer_js, (uint32_t size_lo, uint32_t size_hi, uint32_t usage_bits, const char* label_ptr), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device) return 0;
    const size = (size_lo >>> 0) + (size_hi >>> 0) * 4294967296;
    const ub = usage_bits >>> 0;
    let usage = 0;
    if (ub & 1)  usage |= GPUBufferUsage.STORAGE;
    if (ub & 2)  usage |= GPUBufferUsage.UNIFORM;
    if (ub & 4)  usage |= GPUBufferUsage.COPY_SRC;
    if (ub & 8)  usage |= GPUBufferUsage.COPY_DST;
    if (ub & 16) usage |= GPUBufferUsage.MAP_READ;
    const desc = { size: size, usage: usage };
    const lp = label_ptr >>> 0;
    if (lp) desc.label = UTF8ToString(lp);
    const gpuBuf = st.device.createBuffer(desc);
    const id = st.nextBufId++;
    st.buffers.set(id, { gpuBuf: gpuBuf, size: size });
    return id;
});

EM_JS(void, llmoo_wgpu_destroy_buffer_js, (uint32_t id), {
    const st = globalThis.__llmooWgpu;
    if (!st) return;
    const uid = id >>> 0;
    if (st.bgCache && st.bgCache.size > 0) {
        for (const [k, v] of st.bgCache) {
            if (v.bufIds.indexOf(uid) !== -1) {
                st.bgCache.delete(k);
            }
        }
    }
    const b = st.buffers.get(uid);
    if (b) {
        b.gpuBuf.destroy();
        st.buffers.delete(uid);
    }
});

EM_JS(int, llmoo_wgpu_write_buffer_js, (uint32_t id, uint32_t dst_off, const uint8_t* ptr, uint32_t size), {
    const st = globalThis.__llmooWgpu;
    if (!st) return 0;
    const b = st.buffers.get(id >>> 0);
    if (!b) return 0;
    const p = ptr >>> 0;
    const sz = size >>> 0;
    st.queue.writeBuffer(b.gpuBuf, dst_off >>> 0, HEAPU8.subarray(p, p + sz));
    return 1;
});

EM_JS(uint32_t, llmoo_wgpu_create_pipeline_js, (const char* key_ptr, const char* wgsl_ptr, const char* entry_ptr), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device) return 0;
    const kp = key_ptr >>> 0;
    const wp = wgsl_ptr >>> 0;
    const ep = entry_ptr >>> 0;
    const label = kp ? UTF8ToString(kp) : "";
    const code  = UTF8ToString(wp);
    const entry = ep ? UTF8ToString(ep) : "main";
    const mod   = st.device.createShaderModule({ label: label, code: code });
    const pipe  = st.device.createComputePipeline({
        label: label,
        layout: 'auto',
        compute: { module: mod, entryPoint: entry },
    });
    const id = st.nextPipeId++;
    st.pipelines.set(id, { pipe: pipe, layout0: pipe.getBindGroupLayout(0) });
    return id;
});

// Compact flat command stream encoding:
//   CmdKind 1 (Dispatch): [1, pipe_id, u_off, u_size, gx, gy, gz, n_bindings, (buf_id, off, size)...]
//   CmdKind 2 (Copy):     [2, src_id, src_off, dst_id, dst_off, nbytes]
//   CmdKind 3 (Clear):    [3, dst_id, dst_off, nbytes]
EM_JS(int, llmoo_wgpu_submit_batch_js, (const uint8_t* uniform_ptr, uint32_t uniform_size,
                                        const uint32_t* stream_ptr, uint32_t stream_words), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device || !st.encodeAndSubmit) return 0;
    return st.encodeAndSubmit(uniform_ptr >>> 0, uniform_size >>> 0, stream_ptr >>> 0, stream_words >>> 0, 0, 0, 0);
});

EM_ASYNC_JS(int, llmoo_wgpu_wait_idle_js, (), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.queue) return 0;
    await st.queue.onSubmittedWorkDone();
    return st.hasError ? 0 : 1;
});

// Fused batch-compute + trailing readback copy in ONE GPUCommandEncoder + ONE queue.submit()!
EM_ASYNC_JS(int, llmoo_wgpu_read_buffer_js, (const uint8_t* uniform_ptr, uint32_t uniform_size,
                                             const uint32_t* stream_ptr, uint32_t stream_words,
                                             uint32_t id, uint32_t src_off, uint8_t* dst_ptr,
                                             uint32_t size, uint32_t aligned_size), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device || !st.encodeAndSubmit) return 0;
    const uid = id >>> 0;
    const off = src_off >>> 0;
    const dp  = dst_ptr >>> 0;
    const sz  = size >>> 0;
    const asz = aligned_size >>> 0;
    const ok = st.encodeAndSubmit(uniform_ptr >>> 0, uniform_size >>> 0,
                                  stream_ptr >>> 0, stream_words >>> 0,
                                  uid, off, asz);
    if (!ok || !st.stagingBuf) return 0;

    await st.stagingBuf.mapAsync(GPUMapMode.READ, 0, asz);
    const mapped = new Uint8Array(st.stagingBuf.getMappedRange(0, asz));
    HEAPU8.set(mapped.subarray(0, sz), dp);
    st.stagingBuf.unmap();
    return st.hasError ? 0 : 1;
});

} // namespace

struct WgpuHal::Impl {
    bool         ready    = false;
    std::string  dev_name = "WGPU(Browser)";
    DeviceLimits dev_limits;
    BufferHandle dummy_buf{};

    std::unordered_map<std::string, uint32_t> pipeline_cache;
    std::unordered_map<uint32_t, size_t>      buffer_sizes;

    std::vector<uint8_t>  uniform_slab;
    std::vector<uint32_t> cmd_stream;
    size_t                pending_count = 0;

    ~Impl() {
        if (ready) {
            llmoo_wgpu_cleanup_js();
            ready = false;
        }
    }

    bool flush_pending(bool wait) {
        if (!ready) return false;
        if (pending_count > 0) {
            const size_t u_sz = align_up(uniform_slab.size(), 4);
            uniform_slab.resize(u_sz, 0);
            int ok = llmoo_wgpu_submit_batch_js(
                uniform_slab.empty() ? nullptr : uniform_slab.data(),
                static_cast<uint32_t>(u_sz),
                cmd_stream.data(),
                static_cast<uint32_t>(cmd_stream.size()));
            uniform_slab.clear();
            cmd_stream.clear();
            pending_count = 0;
            if (!ok) return false;
        }
        if (wait) {
            return llmoo_wgpu_wait_idle_js() != 0;
        }
        return llmoo_wgpu_has_error_js() == 0;
    }
};

WgpuHal::WgpuHal() : impl_(std::make_unique<Impl>()) {}
WgpuHal::~WgpuHal() = default;

bool WgpuHal::init() {
    if (impl_->ready) return true;
    uint32_t lim_u32[14] = {};
    char     name_buf[256] = {};
    if (!llmoo_wgpu_init_js(lim_u32, name_buf, static_cast<int>(sizeof(name_buf)))) {
        std::fprintf(stderr, "[llmoo/wgpu-wasm] Failed to initialize navigator.gpu\n");
        return false;
    }
    auto rd64 = [&](int idx) -> uint64_t {
        return static_cast<uint64_t>(lim_u32[idx]) | (static_cast<uint64_t>(lim_u32[idx + 1]) << 32);
    };
    impl_->dev_limits.max_storage_buffer_binding_size       = rd64(0);
    impl_->dev_limits.max_buffer_size                       = rd64(2);
    impl_->dev_limits.min_uniform_buffer_offset_alignment   = std::max<uint32_t>(256u, lim_u32[4]);
    impl_->dev_limits.min_storage_buffer_offset_alignment   = std::max<uint32_t>(256u, lim_u32[5]);
    impl_->dev_limits.max_compute_workgroup_size_x          = lim_u32[6];
    impl_->dev_limits.max_compute_workgroup_size_y          = lim_u32[7];
    impl_->dev_limits.max_compute_workgroup_size_z          = lim_u32[8];
    impl_->dev_limits.max_compute_invocations_per_workgroup = lim_u32[9];
    impl_->dev_limits.max_compute_workgroups_per_dimension  = lim_u32[10];
    impl_->dev_limits.max_storage_buffers_per_shader_stage  = lim_u32[11];
    impl_->dev_limits.max_uniform_buffer_binding_size       = rd64(12);
    impl_->dev_name = name_buf[0] ? std::string(name_buf) : std::string("WGPU(Browser)");
    impl_->ready    = true;

    impl_->dummy_buf = create_buffer(256, BUF_DEFAULT, "llmoo_dummy_zero");
    std::vector<uint8_t> zeros(256, 0);
    write_buffer(impl_->dummy_buf, zeros.data(), zeros.size(), 0);
    return impl_->dummy_buf.valid();
}

bool WgpuHal::is_ready() const noexcept { return impl_->ready; }
std::string WgpuHal::device_name() const { return impl_->dev_name; }
const DeviceLimits& WgpuHal::limits() const noexcept { return impl_->dev_limits; }
bool WgpuHal::has_error() const noexcept { return impl_->ready && llmoo_wgpu_has_error_js() != 0; }
void WgpuHal::clear_error() noexcept { if (impl_->ready) llmoo_wgpu_clear_error_js(); }
BufferHandle WgpuHal::dummy_buffer() const noexcept { return impl_->dummy_buf; }

BufferHandle WgpuHal::create_buffer(size_t size, uint32_t usage, const char* label) {
    if (!impl_->ready) return {};
    const size_t alloc_sz = std::max<size_t>(16, align_up(size, 4));
    const uint64_t sz64   = static_cast<uint64_t>(alloc_sz);
    const uint32_t id     = llmoo_wgpu_create_buffer_js(
        static_cast<uint32_t>(sz64 & 0xFFFFFFFFULL),
        static_cast<uint32_t>(sz64 >> 32),
        usage,
        label);
    if (id == 0) return {};
    impl_->buffer_sizes[id] = alloc_sz;
    return BufferHandle{id, alloc_sz};
}

void WgpuHal::destroy_buffer(BufferHandle& buf) {
    if (!buf.valid()) return;
    if (impl_->pending_count > 0) {
        impl_->flush_pending(false);
    }
    llmoo_wgpu_destroy_buffer_js(buf.id);
    impl_->buffer_sizes.erase(buf.id);
    buf = {};
}

bool WgpuHal::write_buffer(BufferHandle buf, const void* data, size_t size, size_t dst_offset) {
    if (!impl_->ready || !buf.valid() || (!data && size > 0)) return false;
    if (size == 0) return true;
    if (impl_->pending_count > 0) {
        if (!impl_->flush_pending(false)) return false;
    }
    const size_t aligned = align_up(size, 4);
    if (aligned == size) {
        return llmoo_wgpu_write_buffer_js(buf.id, static_cast<uint32_t>(dst_offset),
                                          static_cast<const uint8_t*>(data),
                                          static_cast<uint32_t>(size)) != 0;
    }
    std::vector<uint8_t> tmp(aligned, 0);
    std::memcpy(tmp.data(), data, size);
    return llmoo_wgpu_write_buffer_js(buf.id, static_cast<uint32_t>(dst_offset),
                                      tmp.data(), static_cast<uint32_t>(aligned)) != 0;
}

bool WgpuHal::read_buffer(BufferHandle buf, void* dst, size_t size, size_t src_offset) {
    if (!impl_->ready || !buf.valid() || (!dst && size > 0)) return false;
    if (size == 0) return true;
    const size_t aligned = align_up(size, 4);

    // Fuse any pending compute dispatches + trailing copy-to-staging into 1 GPUCommandEncoder + 1 queue.submit()
    size_t u_sz = 0;
    const uint8_t*  u_ptr = nullptr;
    const uint32_t* s_ptr = nullptr;
    uint32_t        s_w   = 0;
    if (impl_->pending_count > 0) {
        u_sz = align_up(impl_->uniform_slab.size(), 4);
        impl_->uniform_slab.resize(u_sz, 0);
        u_ptr = impl_->uniform_slab.empty() ? nullptr : impl_->uniform_slab.data();
        s_ptr = impl_->cmd_stream.empty() ? nullptr : impl_->cmd_stream.data();
        s_w   = static_cast<uint32_t>(impl_->cmd_stream.size());
    }
    const int ok = llmoo_wgpu_read_buffer_js(
        u_ptr, static_cast<uint32_t>(u_sz),
        s_ptr, s_w,
        buf.id, static_cast<uint32_t>(src_offset),
        static_cast<uint8_t*>(dst),
        static_cast<uint32_t>(size),
        static_cast<uint32_t>(aligned));
    impl_->uniform_slab.clear();
    impl_->cmd_stream.clear();
    impl_->pending_count = 0;
    return ok != 0;
}

void WgpuHal::copy_buffer(BufferHandle src, size_t src_offset, BufferHandle dst, size_t dst_offset, size_t size) {
    if (!impl_->ready || !src.valid() || !dst.valid() || size == 0) return;
    impl_->cmd_stream.push_back(2u);
    impl_->cmd_stream.push_back(src.id);
    impl_->cmd_stream.push_back(static_cast<uint32_t>(src_offset));
    impl_->cmd_stream.push_back(dst.id);
    impl_->cmd_stream.push_back(static_cast<uint32_t>(dst_offset));
    impl_->cmd_stream.push_back(static_cast<uint32_t>(align_up(size, 4)));
    impl_->pending_count += 1;
}

void WgpuHal::clear_buffer(BufferHandle buf, size_t offset, size_t size) {
    if (!impl_->ready || !buf.valid()) return;
    auto it = impl_->buffer_sizes.find(buf.id);
    if (it == impl_->buffer_sizes.end()) return;
    const size_t nbytes = (size > 0) ? align_up(size, 4) : (it->second - offset);
    if (nbytes == 0) return;
    impl_->cmd_stream.push_back(3u);
    impl_->cmd_stream.push_back(buf.id);
    impl_->cmd_stream.push_back(static_cast<uint32_t>(offset));
    impl_->cmd_stream.push_back(static_cast<uint32_t>(nbytes));
    impl_->pending_count += 1;
}

PipelineHandle WgpuHal::get_or_create_pipeline(const std::string& key,
                                               const char*        wgsl_src,
                                               const char*        entry_point) {
    if (!impl_->ready || !wgsl_src) return {};
    auto it = impl_->pipeline_cache.find(key);
    if (it != impl_->pipeline_cache.end()) {
        return PipelineHandle{it->second};
    }
    const uint32_t id = llmoo_wgpu_create_pipeline_js(key.c_str(), wgsl_src, entry_point ? entry_point : "main");
    if (id == 0) return {};
    impl_->pipeline_cache[key] = id;
    return PipelineHandle{id};
}

void WgpuHal::dispatch(PipelineHandle                    pipeline,
                       const std::vector<BufferBinding>& storage_bindings,
                       const void*                       uniform_data,
                       size_t                            uniform_size,
                       uint32_t                          gx,
                       uint32_t                          gy,
                       uint32_t                          gz) {
    if (!impl_->ready || !pipeline.valid() || gx == 0 || gy == 0 || gz == 0) return;
    if (impl_->pending_count >= 4096 || impl_->uniform_slab.size() >= (8u * 1024u * 1024u)) {
        impl_->flush_pending(false);
    }

    size_t u_off  = 0;
    size_t u_size = 0;
    if (uniform_data && uniform_size > 0) {
        const size_t align = impl_->dev_limits.min_uniform_buffer_offset_alignment;
        u_off  = align_up(impl_->uniform_slab.size(), align);
        u_size = align_up(uniform_size, 16);
        impl_->uniform_slab.resize(u_off + u_size, 0);
        std::memcpy(impl_->uniform_slab.data() + u_off, uniform_data, uniform_size);
    }

    impl_->cmd_stream.push_back(1u);
    impl_->cmd_stream.push_back(pipeline.id);
    impl_->cmd_stream.push_back(static_cast<uint32_t>(u_off));
    impl_->cmd_stream.push_back(static_cast<uint32_t>(u_size));
    impl_->cmd_stream.push_back(gx);
    impl_->cmd_stream.push_back(gy);
    impl_->cmd_stream.push_back(gz);
    impl_->cmd_stream.push_back(static_cast<uint32_t>(storage_bindings.size()));
    for (const auto& bb : storage_bindings) {
        impl_->cmd_stream.push_back(bb.buf.id);
        impl_->cmd_stream.push_back(static_cast<uint32_t>(bb.offset));
        impl_->cmd_stream.push_back(static_cast<uint32_t>(bb.size));
    }
    impl_->pending_count += 1;
}

bool WgpuHal::submit(bool wait) {
    return impl_->flush_pending(wait);
}

} // namespace llmoo::wgpu_hal

#endif // __EMSCRIPTEN__
