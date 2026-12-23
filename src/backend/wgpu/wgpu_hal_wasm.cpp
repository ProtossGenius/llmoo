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
        const reqLimits = {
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

        let device = null;
        try {
            device = await adapter.requestDevice({ requiredLimits: reqLimits });
        } catch (_e) {
            device = await adapter.requestDevice();
        }
        if (!device) return 0;

        const state = {
            adapter: adapter,
            device: device,
            queue: device.queue,
            buffers: new Map(),
            pipelines: new Map(),
            nextBufId: 1,
            nextPipeId: 1,
            uniformArena: null,
            uniformArenaSize: 0,
            stagingBuf: null,
            stagingBufSize: 0,
            hasError: false,
        };

        device.onuncapturederror = (ev) => {
            state.hasError = true;
            if (typeof console !== 'undefined') {
                console.error('[llmoo/wgpu-wasm] Uncaptured GPU error:', ev.error ? ev.error.message : ev);
            }
        };

        globalThis.__llmooWgpu = state;

        // Pack 12 uint32 limit fields (u64 split into lo/hi u32 for portability without WASM_BIGINT)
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
        stringToUTF8(devLabel, out_name, name_cap);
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
    const size = size_lo + size_hi * 4294967296;
    let usage = 0;
    if (usage_bits & 1)  usage |= GPUBufferUsage.STORAGE;
    if (usage_bits & 2)  usage |= GPUBufferUsage.UNIFORM;
    if (usage_bits & 4)  usage |= GPUBufferUsage.COPY_SRC;
    if (usage_bits & 8)  usage |= GPUBufferUsage.COPY_DST;
    if (usage_bits & 16) usage |= GPUBufferUsage.MAP_READ;
    const desc = { size: size, usage: usage };
    if (label_ptr) desc.label = UTF8ToString(label_ptr);
    const gpuBuf = st.device.createBuffer(desc);
    const id = st.nextBufId++;
    st.buffers.set(id, { gpuBuf: gpuBuf, size: size });
    return id;
});

EM_JS(void, llmoo_wgpu_destroy_buffer_js, (uint32_t id), {
    const st = globalThis.__llmooWgpu;
    if (!st) return;
    const b = st.buffers.get(id);
    if (b) {
        b.gpuBuf.destroy();
        st.buffers.delete(id);
    }
});

EM_JS(int, llmoo_wgpu_write_buffer_js, (uint32_t id, uint32_t dst_off, const uint8_t* ptr, uint32_t size), {
    const st = globalThis.__llmooWgpu;
    if (!st) return 0;
    const b = st.buffers.get(id);
    if (!b) return 0;
    st.queue.writeBuffer(b.gpuBuf, dst_off, HEAPU8.subarray(ptr, ptr + size));
    return 1;
});

EM_JS(uint32_t, llmoo_wgpu_create_pipeline_js, (const char* key_ptr, const char* wgsl_ptr, const char* entry_ptr), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device) return 0;
    const label = key_ptr ? UTF8ToString(key_ptr) : "";
    const code  = UTF8ToString(wgsl_ptr);
    const entry = entry_ptr ? UTF8ToString(entry_ptr) : "main";
    const mod   = st.device.createShaderModule({ label: label, code: code });
    const pipe  = st.device.createComputePipeline({
        label: label,
        layout: 'auto',
        compute: { module: mod, entryPoint: entry },
    });
    const id = st.nextPipeId++;
    st.pipelines.set(id, pipe);
    return id;
});

// Compact flat command stream encoding:
//   CmdKind 1 (Dispatch): [1, pipe_id, u_off, u_size, gx, gy, gz, n_bindings, (buf_id, off, size)...]
//   CmdKind 2 (Copy):     [2, src_id, src_off, dst_id, dst_off, nbytes]
//   CmdKind 3 (Clear):    [3, dst_id, dst_off, nbytes]
EM_JS(int, llmoo_wgpu_submit_batch_js, (const uint8_t* uniform_ptr, uint32_t uniform_size,
                                        const uint32_t* stream_ptr, uint32_t stream_words), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device) return 0;

    if (uniform_size > 0) {
        if (!st.uniformArena || st.uniformArenaSize < uniform_size) {
            if (st.uniformArena) st.uniformArena.destroy();
            const allocSz = Math.max(1024 * 1024, Math.max(uniform_size, st.uniformArenaSize * 2));
            st.uniformArena = st.device.createBuffer({
                label: 'llmoo_uniform_arena',
                size: allocSz,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            st.uniformArenaSize = allocSz;
        }
        st.queue.writeBuffer(st.uniformArena, 0, HEAPU8.subarray(uniform_ptr, uniform_ptr + uniform_size));
    }

    const encoder = st.device.createCommandEncoder({ label: 'llmoo_batch_enc' });
    let pass = null;
    const endPass = () => {
        if (pass) {
            pass.end();
            pass = null;
        }
    };

    const base = stream_ptr >>> 2;
    let p = 0;
    while (p < stream_words) {
        const kind = HEAPU32[base + p++];
        if (kind === 1) {
            const pipeId   = HEAPU32[base + p++];
            const uOff     = HEAPU32[base + p++];
            const uSize    = HEAPU32[base + p++];
            const gx       = HEAPU32[base + p++];
            const gy       = HEAPU32[base + p++];
            const gz       = HEAPU32[base + p++];
            const nBind    = HEAPU32[base + p++];
            const pipe     = st.pipelines.get(pipeId);
            const entries  = [];
            if (uSize > 0) {
                entries.push({
                    binding: 0,
                    resource: { buffer: st.uniformArena, offset: uOff, size: uSize },
                });
            }
            let ok = Boolean(pipe);
            for (let i = 0; i < nBind; ++i) {
                const bid  = HEAPU32[base + p++];
                const boff = HEAPU32[base + p++];
                const bsz  = HEAPU32[base + p++];
                const b    = st.buffers.get(bid);
                if (!b) { ok = false; continue; }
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
            const bg = st.device.createBindGroup({
                layout: pipe.getBindGroupLayout(0),
                entries: entries,
            });
            if (!pass) pass = encoder.beginComputePass();
            pass.setPipeline(pipe);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(gx, gy, gz);
        } else if (kind === 2) {
            endPass();
            const srcId  = HEAPU32[base + p++];
            const srcOff = HEAPU32[base + p++];
            const dstId  = HEAPU32[base + p++];
            const dstOff = HEAPU32[base + p++];
            const nbytes = HEAPU32[base + p++];
            const sb = st.buffers.get(srcId);
            const db = st.buffers.get(dstId);
            if (sb && db && nbytes > 0) {
                encoder.copyBufferToBuffer(sb.gpuBuf, srcOff, db.gpuBuf, dstOff, nbytes);
            }
        } else if (kind === 3) {
            endPass();
            const dstId  = HEAPU32[base + p++];
            const dstOff = HEAPU32[base + p++];
            const nbytes = HEAPU32[base + p++];
            const db = st.buffers.get(dstId);
            if (db && nbytes > 0) {
                encoder.clearBuffer(db.gpuBuf, dstOff, nbytes);
            }
        } else {
            break;
        }
    }
    endPass();
    st.queue.submit([encoder.finish()]);
    return st.hasError ? 0 : 1;
});

EM_ASYNC_JS(int, llmoo_wgpu_wait_idle_js, (), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.queue) return 0;
    await st.queue.onSubmittedWorkDone();
    return st.hasError ? 0 : 1;
});

EM_ASYNC_JS(int, llmoo_wgpu_read_buffer_js, (uint32_t id, uint32_t src_off, uint8_t* dst_ptr,
                                             uint32_t size, uint32_t aligned_size), {
    const st = globalThis.__llmooWgpu;
    if (!st || !st.device) return 0;
    const b = st.buffers.get(id);
    if (!b) return 0;

    if (!st.stagingBuf || st.stagingBufSize < aligned_size) {
        if (st.stagingBuf) st.stagingBuf.destroy();
        const allocSz = Math.max(256 * 1024, Math.max(aligned_size, st.stagingBufSize * 2));
        st.stagingBuf = st.device.createBuffer({
            label: 'llmoo_staging_read',
            size: allocSz,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        st.stagingBufSize = allocSz;
    }

    const enc = st.device.createCommandEncoder();
    enc.copyBufferToBuffer(b.gpuBuf, src_off, st.stagingBuf, 0, aligned_size);
    st.queue.submit([enc.finish()]);

    await st.stagingBuf.mapAsync(GPUMapMode.READ, 0, aligned_size);
    const mapped = new Uint8Array(st.stagingBuf.getMappedRange(0, aligned_size));
    HEAPU8.set(mapped.subarray(0, size), dst_ptr);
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
    if (!impl_->flush_pending(false)) return false;
    const size_t aligned = align_up(size, 4);
    return llmoo_wgpu_read_buffer_js(buf.id, static_cast<uint32_t>(src_offset),
                                     static_cast<uint8_t*>(dst),
                                     static_cast<uint32_t>(size),
                                     static_cast<uint32_t>(aligned)) != 0;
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
