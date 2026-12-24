#ifndef __EMSCRIPTEN__

#include "wgpu_hal.hpp"

#if __has_include(<webgpu/webgpu.h>)
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#elif __has_include(<webgpu.h>)
#include <webgpu.h>
#include <wgpu.h>
#else
#error "wgpu-native headers (webgpu.h / wgpu.h) not found"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::wgpu_hal {

namespace {

inline WGPUStringView make_sv(const char* s) noexcept {
    if (!s) return WGPUStringView{nullptr, 0};
    return WGPUStringView{s, std::strlen(s)};
}

inline std::string sv_to_str(WGPUStringView sv) {
    if (!sv.data || sv.length == 0) return {};
    if (sv.length == WGPU_STRLEN) return std::string(sv.data);
    return std::string(sv.data, sv.length);
}

inline size_t align_up(size_t v, size_t a) noexcept {
    if (a <= 1) return v;
    return ((v + a - 1) / a) * a;
}

inline WGPUBufferUsage to_wgpu_usage(uint32_t u) noexcept {
    WGPUBufferUsage out = WGPUBufferUsage_None;
    if (u & BUF_STORAGE)  out |= WGPUBufferUsage_Storage;
    if (u & BUF_UNIFORM)  out |= WGPUBufferUsage_Uniform;
    if (u & BUF_COPY_SRC) out |= WGPUBufferUsage_CopySrc;
    if (u & BUF_COPY_DST) out |= WGPUBufferUsage_CopyDst;
    if (u & BUF_MAP_READ) out |= WGPUBufferUsage_MapRead;
    return out;
}

inline const char* backend_type_name(WGPUBackendType bt) noexcept {
    switch (bt) {
        case WGPUBackendType_Metal:    return "Metal";
        case WGPUBackendType_Vulkan:   return "Vulkan";
        case WGPUBackendType_D3D12:    return "D3D12";
        case WGPUBackendType_D3D11:    return "D3D11";
        case WGPUBackendType_OpenGL:   return "OpenGL";
        case WGPUBackendType_OpenGLES: return "OpenGLES";
        case WGPUBackendType_WebGPU:   return "WebGPU";
        default:                       return "Unknown";
    }
}

struct NativeBuffer {
    WGPUBuffer handle = nullptr;
    size_t     size   = 0;
    uint32_t   usage  = 0;
};

struct NativePipeline {
    WGPUShaderModule    module   = nullptr;
    WGPUComputePipeline pipeline = nullptr;
    WGPUBindGroupLayout layout0  = nullptr;
};

enum class CmdKind : uint8_t {
    Dispatch,
    Copy,
    Clear,
};

struct PendingCmd {
    CmdKind kind = CmdKind::Dispatch;

    // Dispatch (inline storage for <= 8 bindings eliminates per-dispatch heap allocations)
    uint32_t                   pipeline_id = 0;
    BufferBinding              inline_bindings[8]{};
    uint8_t                    n_inline_bindings = 0;
    std::vector<BufferBinding> extra_bindings;
    size_t                     u_off       = 0;
    size_t                     u_size      = 0;
    uint32_t                   gx          = 1;
    uint32_t                   gy          = 1;
    uint32_t                   gz          = 1;

    // Copy / Clear
    uint32_t src_id   = 0;
    size_t   src_off  = 0;
    uint32_t dst_id   = 0;
    size_t   dst_off  = 0;
    size_t   nbytes   = 0;
};

struct BindGroupKey {
    uint32_t pipeline_id = 0;
    uint32_t u_off       = 0;
    uint32_t u_size      = 0;
    uint8_t  n_bindings  = 0;
    struct Slot {
        uint32_t buf_id = 0;
        uint64_t offset = 0;
        uint64_t size   = 0;
        bool operator==(const Slot& o) const noexcept {
            return buf_id == o.buf_id && offset == o.offset && size == o.size;
        }
    };
    Slot slots[8]{};

    bool operator==(const BindGroupKey& o) const noexcept {
        if (pipeline_id != o.pipeline_id || u_off != o.u_off ||
            u_size != o.u_size || n_bindings != o.n_bindings) {
            return false;
        }
        for (uint8_t i = 0; i < n_bindings; ++i) {
            if (!(slots[i] == o.slots[i])) return false;
        }
        return true;
    }
};

struct BindGroupKeyHash {
    size_t operator()(const BindGroupKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix((static_cast<uint64_t>(k.pipeline_id) << 32) | k.u_off);
        mix((static_cast<uint64_t>(k.u_size) << 8) | k.n_bindings);
        for (uint8_t i = 0; i < k.n_bindings; ++i) {
            mix(k.slots[i].buf_id);
            mix(k.slots[i].offset ^ (k.slots[i].size << 1));
        }
        return static_cast<size_t>(h);
    }
};

struct TrailingReadback {
    WGPUBuffer src    = nullptr;
    size_t     offset = 0;
    size_t     nbytes = 0;
};

} // namespace

struct WgpuHal::Impl {
    static constexpr size_t kMaxBgCacheEntries = 16384;

    WGPUInstance instance = nullptr;
    WGPUAdapter  adapter  = nullptr;
    WGPUDevice   device   = nullptr;
    WGPUQueue    queue    = nullptr;

    std::string       dev_name = "WGPU(uninitialized)";
    DeviceLimits      dev_limits;
    std::atomic<bool> error_flag{false};
    bool              ready = false;

    uint32_t                                     next_buf_id  = 1;
    uint32_t                                     next_pipe_id = 1;
    std::unordered_map<uint32_t, NativeBuffer>   buffers;
    std::unordered_map<uint32_t, NativePipeline> pipelines;
    std::unordered_map<std::string, uint32_t>    pipeline_cache;

    // Zero-overhead WGPUBindGroup cache keyed by (pipeline, uniform slice, storage buffer slices)
    std::unordered_map<BindGroupKey, WGPUBindGroup, BindGroupKeyHash> bg_cache;

    BufferHandle dummy_buf{};

    // Dynamic uniform staging slab + GPU uniform arena
    std::vector<uint8_t> uniform_slab;
    WGPUBuffer           uniform_arena      = nullptr;
    size_t               uniform_arena_size = 0;

    // Reusable MAP_READ staging buffer
    WGPUBuffer staging_buf      = nullptr;
    size_t     staging_buf_size = 0;

    // Batched command list
    std::vector<PendingCmd> pending_cmds;

    ~Impl() {
        cleanup();
    }

    void clear_bg_cache() {
        for (auto& [_, bg] : bg_cache) {
            if (bg) wgpuBindGroupRelease(bg);
        }
        bg_cache.clear();
    }

    void invalidate_bg_cache_for_buffer(uint32_t buf_id) {
        if (bg_cache.empty()) return;
        for (auto it = bg_cache.begin(); it != bg_cache.end(); ) {
            bool uses = false;
            for (uint8_t i = 0; i < it->first.n_bindings; ++i) {
                if (it->first.slots[i].buf_id == buf_id) {
                    uses = true;
                    break;
                }
            }
            if (uses) {
                if (it->second) wgpuBindGroupRelease(it->second);
                it = bg_cache.erase(it);
            } else {
                ++it;
            }
        }
    }

    void cleanup() {
        pending_cmds.clear();
        uniform_slab.clear();
        clear_bg_cache();

        if (staging_buf) {
            wgpuBufferDestroy(staging_buf);
            wgpuBufferRelease(staging_buf);
            staging_buf      = nullptr;
            staging_buf_size = 0;
        }
        if (uniform_arena) {
            wgpuBufferDestroy(uniform_arena);
            wgpuBufferRelease(uniform_arena);
            uniform_arena      = nullptr;
            uniform_arena_size = 0;
        }
        for (auto& [_, nb] : buffers) {
            if (nb.handle) {
                wgpuBufferDestroy(nb.handle);
                wgpuBufferRelease(nb.handle);
            }
        }
        buffers.clear();
        dummy_buf = {};

        for (auto& [_, np] : pipelines) {
            if (np.layout0)  wgpuBindGroupLayoutRelease(np.layout0);
            if (np.pipeline) wgpuComputePipelineRelease(np.pipeline);
            if (np.module)   wgpuShaderModuleRelease(np.module);
        }
        pipelines.clear();
        pipeline_cache.clear();

        if (queue)    { wgpuQueueRelease(queue);       queue    = nullptr; }
        if (device)   { wgpuDeviceRelease(device);     device   = nullptr; }
        if (adapter)  { wgpuAdapterRelease(adapter);   adapter  = nullptr; }
        if (instance) { wgpuInstanceRelease(instance); instance = nullptr; }
        ready = false;
    }

    bool ensure_uniform_arena(size_t needed) {
        if (needed == 0) needed = 256;
        if (uniform_arena && uniform_arena_size >= needed) return true;
        size_t alloc_sz = std::max<size_t>(1024 * 1024, align_up(needed, 4096));
        if (uniform_arena_size > 0) {
            alloc_sz = std::max(alloc_sz, uniform_arena_size * 2);
        }
        // Invalidate cached bind groups referencing the old uniform_arena handle
        clear_bg_cache();
        if (uniform_arena) {
            wgpuBufferDestroy(uniform_arena);
            wgpuBufferRelease(uniform_arena);
            uniform_arena      = nullptr;
            uniform_arena_size = 0;
        }
        WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
        desc.label = make_sv("llmoo_uniform_arena");
        desc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
        desc.size  = alloc_sz;
        uniform_arena = wgpuDeviceCreateBuffer(device, &desc);
        if (!uniform_arena) return false;
        uniform_arena_size = alloc_sz;
        return true;
    }

    bool ensure_staging(size_t needed) {
        if (needed == 0) needed = 256;
        if (staging_buf && staging_buf_size >= needed) return true;
        size_t alloc_sz = std::max<size_t>(256 * 1024, align_up(needed, 4096));
        if (staging_buf_size > 0) {
            alloc_sz = std::max(alloc_sz, staging_buf_size * 2);
        }
        if (staging_buf) {
            wgpuBufferDestroy(staging_buf);
            wgpuBufferRelease(staging_buf);
            staging_buf      = nullptr;
            staging_buf_size = 0;
        }
        WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
        desc.label = make_sv("llmoo_staging_read");
        desc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        desc.size  = alloc_sz;
        staging_buf = wgpuDeviceCreateBuffer(device, &desc);
        if (!staging_buf) return false;
        staging_buf_size = alloc_sz;
        return true;
    }

    bool flush_pending(bool wait, const TrailingReadback* readback = nullptr) {
        if (!ready) return false;
        if (pending_cmds.empty() && !readback) {
            if (wait) {
                wgpuDevicePoll(device, WGPU_TRUE, nullptr);
            }
            return !error_flag.load(std::memory_order_relaxed);
        }

        if (!uniform_slab.empty()) {
            const size_t upload_sz = align_up(uniform_slab.size(), 4);
            uniform_slab.resize(upload_sz, 0);
            if (!ensure_uniform_arena(upload_sz)) return false;
            wgpuQueueWriteBuffer(queue, uniform_arena, 0, uniform_slab.data(), upload_sz);
        }

        WGPUCommandEncoderDescriptor enc_desc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
        enc_desc.label = make_sv("llmoo_batch_enc");
        WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, &enc_desc);
        if (!encoder) return false;

        WGPUComputePassEncoder pass = nullptr;
        std::vector<WGPUBindGroup> temp_bgs;

        auto end_pass = [&]() {
            if (pass) {
                wgpuComputePassEncoderEnd(pass);
                wgpuComputePassEncoderRelease(pass);
                pass = nullptr;
            }
        };

        for (const auto& cmd : pending_cmds) {
            if (cmd.kind == CmdKind::Copy) {
                end_pass();
                auto sit = buffers.find(cmd.src_id);
                auto dit = buffers.find(cmd.dst_id);
                if (sit != buffers.end() && dit != buffers.end() && cmd.nbytes > 0) {
                    wgpuCommandEncoderCopyBufferToBuffer(
                        encoder, sit->second.handle, cmd.src_off,
                        dit->second.handle, cmd.dst_off, cmd.nbytes);
                }
            } else if (cmd.kind == CmdKind::Clear) {
                end_pass();
                auto dit = buffers.find(cmd.dst_id);
                if (dit != buffers.end() && cmd.nbytes > 0) {
                    wgpuCommandEncoderClearBuffer(encoder, dit->second.handle, cmd.dst_off, cmd.nbytes);
                }
            } else {
                auto pit = pipelines.find(cmd.pipeline_id);
                if (pit == pipelines.end()) continue;
                const NativePipeline& np = pit->second;

                WGPUBindGroup bg = nullptr;
                if (cmd.extra_bindings.empty()) {
                    // Fast zero-allocation cached path (<= 8 storage bindings)
                    BindGroupKey key;
                    key.pipeline_id = cmd.pipeline_id;
                    key.u_off       = static_cast<uint32_t>(cmd.u_off);
                    key.u_size      = static_cast<uint32_t>(cmd.u_size);
                    key.n_bindings  = cmd.n_inline_bindings;

                    bool valid_bindings = true;
                    WGPUBindGroupEntry stack_entries[9];
                    size_t entry_count = 0;

                    for (uint8_t i = 0; i < cmd.n_inline_bindings; ++i) {
                        const auto& bb = cmd.inline_bindings[i];
                        key.slots[i] = BindGroupKey::Slot{bb.buf.id, bb.offset, bb.size};
                    }

                    auto cit = bg_cache.find(key);
                    if (cit != bg_cache.end()) {
                        bg = cit->second;
                    } else {
                        if (cmd.u_size > 0) {
                            WGPUBindGroupEntry ue = WGPU_BIND_GROUP_ENTRY_INIT;
                            ue.binding = 0;
                            ue.buffer  = uniform_arena;
                            ue.offset  = cmd.u_off;
                            ue.size    = cmd.u_size;
                            stack_entries[entry_count++] = ue;
                        }
                        for (uint8_t i = 0; i < cmd.n_inline_bindings; ++i) {
                            const auto& bb = cmd.inline_bindings[i];
                            auto bit = buffers.find(bb.buf.id);
                            if (bit == buffers.end()) {
                                valid_bindings = false;
                                break;
                            }
                            WGPUBindGroupEntry se = WGPU_BIND_GROUP_ENTRY_INIT;
                            se.binding = static_cast<uint32_t>(i + 1);
                            se.buffer  = bit->second.handle;
                            se.offset  = bb.offset;
                            se.size    = (bb.size > 0) ? bb.size : (bit->second.size - bb.offset);
                            stack_entries[entry_count++] = se;
                        }
                        if (!valid_bindings) continue;

                        WGPUBindGroupDescriptor bg_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
                        bg_desc.layout     = np.layout0;
                        bg_desc.entryCount = entry_count;
                        bg_desc.entries    = stack_entries;
                        bg = wgpuDeviceCreateBindGroup(device, &bg_desc);
                        if (!bg) continue;
                        if (bg_cache.size() >= kMaxBgCacheEntries) {
                            // Bound memory footprint on workloads with rapidly varying offsets
                            temp_bgs.push_back(bg);
                        } else {
                            bg_cache.emplace(key, bg);
                        }
                    }
                } else {
                    std::vector<WGPUBindGroupEntry> entries;
                    entries.reserve(1 + cmd.extra_bindings.size());
                    if (cmd.u_size > 0) {
                        WGPUBindGroupEntry ue = WGPU_BIND_GROUP_ENTRY_INIT;
                        ue.binding = 0;
                        ue.buffer  = uniform_arena;
                        ue.offset  = cmd.u_off;
                        ue.size    = cmd.u_size;
                        entries.push_back(ue);
                    }
                    bool valid_bindings = true;
                    for (size_t i = 0; i < cmd.extra_bindings.size(); ++i) {
                        const auto& bb = cmd.extra_bindings[i];
                        auto bit = buffers.find(bb.buf.id);
                        if (bit == buffers.end()) {
                            valid_bindings = false;
                            break;
                        }
                        WGPUBindGroupEntry se = WGPU_BIND_GROUP_ENTRY_INIT;
                        se.binding = static_cast<uint32_t>(i + 1);
                        se.buffer  = bit->second.handle;
                        se.offset  = bb.offset;
                        se.size    = (bb.size > 0) ? bb.size : (bit->second.size - bb.offset);
                        entries.push_back(se);
                    }
                    if (!valid_bindings) continue;
                    WGPUBindGroupDescriptor bg_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
                    bg_desc.layout     = np.layout0;
                    bg_desc.entryCount = entries.size();
                    bg_desc.entries    = entries.data();
                    bg = wgpuDeviceCreateBindGroup(device, &bg_desc);
                    if (!bg) continue;
                    temp_bgs.push_back(bg);
                }

                if (!pass) {
                    WGPUComputePassDescriptor cp_desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
                    pass = wgpuCommandEncoderBeginComputePass(encoder, &cp_desc);
                }
                wgpuComputePassEncoderSetPipeline(pass, np.pipeline);
                wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
                wgpuComputePassEncoderDispatchWorkgroups(pass, cmd.gx, cmd.gy, cmd.gz);
            }
        }

        end_pass();

        // Fuse trailing readback copy into the SAME command buffer (eliminates extra wgpuQueueSubmit per token!)
        if (readback && readback->src && readback->nbytes > 0) {
            wgpuCommandEncoderCopyBufferToBuffer(
                encoder, readback->src, readback->offset, staging_buf, 0, readback->nbytes);
        }

        WGPUCommandBufferDescriptor cb_desc = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
        WGPUCommandBuffer cmd_buf = wgpuCommandEncoderFinish(encoder, &cb_desc);
        wgpuCommandEncoderRelease(encoder);

        if (cmd_buf) {
            wgpuQueueSubmit(queue, 1, &cmd_buf);
            wgpuCommandBufferRelease(cmd_buf);
        }

        for (WGPUBindGroup bg : temp_bgs) {
            wgpuBindGroupRelease(bg);
        }

        pending_cmds.clear();
        uniform_slab.clear();

        if (wait) {
            wgpuDevicePoll(device, WGPU_TRUE, nullptr);
        }
        return !error_flag.load(std::memory_order_relaxed);
    }
};

WgpuHal::WgpuHal() : impl_(std::make_unique<Impl>()) {}
WgpuHal::~WgpuHal() = default;

bool WgpuHal::init() {
    if (impl_->ready) return true;

    wgpuSetLogLevel(WGPULogLevel_Warn);

    WGPUInstanceDescriptor inst_desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    impl_->instance = wgpuCreateInstance(&inst_desc);
    if (!impl_->instance) {
        std::fprintf(stderr, "[llmoo/wgpu] Failed to create WGPUInstance\n");
        return false;
    }

    // Request high-performance GPU adapter (Metal on macOS, Vulkan on Linux/Windows)
    struct AdapterReq {
        WGPUAdapter adapter = nullptr;
        bool        done    = false;
    } areq;

    WGPURequestAdapterOptions aopts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    aopts.powerPreference = WGPUPowerPreference_HighPerformance;

    WGPURequestAdapterCallbackInfo acb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    acb.mode      = WGPUCallbackMode_AllowSpontaneous;
    acb.userdata1 = &areq;
    acb.callback  = [](WGPURequestAdapterStatus status, WGPUAdapter adapter,
                       WGPUStringView message, void* ud1, void*) {
        auto* r = static_cast<AdapterReq*>(ud1);
        if (status == WGPURequestAdapterStatus_Success && adapter) {
            r->adapter = adapter;
        } else {
            std::string msg = sv_to_str(message);
            std::fprintf(stderr, "[llmoo/wgpu] Adapter request failed: %s\n", msg.c_str());
        }
        r->done = true;
    };

    wgpuInstanceRequestAdapter(impl_->instance, &aopts, acb);
    if (!areq.done) {
        wgpuInstanceProcessEvents(impl_->instance);
    }
    if (!areq.adapter) {
        impl_->cleanup();
        return false;
    }
    impl_->adapter = areq.adapter;

    // Query adapter info
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(impl_->adapter, &info) == WGPUStatus_Success) {
        std::string dev_str = sv_to_str(info.device);
        if (dev_str.empty()) dev_str = sv_to_str(info.description);
        if (dev_str.empty()) dev_str = "GPU";
        impl_->dev_name = "WGPU(" + dev_str + "," + backend_type_name(info.backendType) + ")";
        wgpuAdapterInfoFreeMembers(info);
    } else {
        impl_->dev_name = "WGPU";
    }

    // Query adapter limits and request maximum storage buffer & compute limits
    WGPULimits adapter_limits = WGPU_LIMITS_INIT;
    WGPULimits req_limits     = WGPU_LIMITS_INIT;
    bool       have_limits    = (wgpuAdapterGetLimits(impl_->adapter, &adapter_limits) == WGPUStatus_Success);
    if (have_limits) {
        req_limits.maxStorageBufferBindingSize       = adapter_limits.maxStorageBufferBindingSize;
        req_limits.maxBufferSize                     = adapter_limits.maxBufferSize;
        req_limits.maxComputeWorkgroupStorageSize    = adapter_limits.maxComputeWorkgroupStorageSize;
        req_limits.maxComputeInvocationsPerWorkgroup = adapter_limits.maxComputeInvocationsPerWorkgroup;
        req_limits.maxComputeWorkgroupSizeX          = adapter_limits.maxComputeWorkgroupSizeX;
        req_limits.maxComputeWorkgroupSizeY          = adapter_limits.maxComputeWorkgroupSizeY;
        req_limits.maxComputeWorkgroupSizeZ          = adapter_limits.maxComputeWorkgroupSizeZ;
        req_limits.maxComputeWorkgroupsPerDimension  = adapter_limits.maxComputeWorkgroupsPerDimension;
        req_limits.maxStorageBuffersPerShaderStage   = adapter_limits.maxStorageBuffersPerShaderStage;
        req_limits.maxUniformBufferBindingSize       = adapter_limits.maxUniformBufferBindingSize;
        req_limits.minUniformBufferOffsetAlignment   = adapter_limits.minUniformBufferOffsetAlignment;
        req_limits.minStorageBufferOffsetAlignment   = adapter_limits.minStorageBufferOffsetAlignment;
    }

    struct DeviceReq {
        WGPUDevice device = nullptr;
        bool       done   = false;
    } dreq;

    WGPUDeviceDescriptor ddesc = WGPU_DEVICE_DESCRIPTOR_INIT;
    ddesc.label          = make_sv("llmoo_wgpu_device");
    ddesc.requiredLimits = have_limits ? &req_limits : nullptr;

    ddesc.deviceLostCallbackInfo.mode      = WGPUCallbackMode_AllowSpontaneous;
    ddesc.deviceLostCallbackInfo.userdata1 = impl_.get();
    ddesc.deviceLostCallbackInfo.callback  = [](WGPUDevice const*, WGPUDeviceLostReason reason,
                                                WGPUStringView message, void* ud1, void*) {
        if (reason != WGPUDeviceLostReason_Destroyed) {
            std::string msg = sv_to_str(message);
            std::fprintf(stderr, "[llmoo/wgpu] Device lost (%d): %s\n", static_cast<int>(reason), msg.c_str());
            if (ud1) static_cast<Impl*>(ud1)->error_flag.store(true, std::memory_order_relaxed);
        }
    };

    ddesc.uncapturedErrorCallbackInfo.userdata1 = impl_.get();
    ddesc.uncapturedErrorCallbackInfo.callback  = [](WGPUDevice const*, WGPUErrorType type,
                                                     WGPUStringView message, void* ud1, void*) {
        std::string msg = sv_to_str(message);
        std::fprintf(stderr, "[llmoo/wgpu] Uncaptured GPU error (%d): %s\n", static_cast<int>(type), msg.c_str());
        if (ud1) static_cast<Impl*>(ud1)->error_flag.store(true, std::memory_order_relaxed);
    };

    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode      = WGPUCallbackMode_AllowSpontaneous;
    dcb.userdata1 = &dreq;
    dcb.callback  = [](WGPURequestDeviceStatus status, WGPUDevice device,
                       WGPUStringView message, void* ud1, void*) {
        auto* r = static_cast<DeviceReq*>(ud1);
        if (status == WGPURequestDeviceStatus_Success && device) {
            r->device = device;
        } else {
            std::string msg = sv_to_str(message);
            std::fprintf(stderr, "[llmoo/wgpu] Device request failed: %s\n", msg.c_str());
        }
        r->done = true;
    };

    wgpuAdapterRequestDevice(impl_->adapter, &ddesc, dcb);
    if (!dreq.done) {
        wgpuInstanceProcessEvents(impl_->instance);
    }
    if (!dreq.device) {
        impl_->cleanup();
        return false;
    }
    impl_->device = dreq.device;
    impl_->queue  = wgpuDeviceGetQueue(impl_->device);

    WGPULimits actual = WGPU_LIMITS_INIT;
    if (wgpuDeviceGetLimits(impl_->device, &actual) == WGPUStatus_Success) {
        impl_->dev_limits.max_storage_buffer_binding_size       = actual.maxStorageBufferBindingSize;
        impl_->dev_limits.max_buffer_size                       = actual.maxBufferSize;
        impl_->dev_limits.min_uniform_buffer_offset_alignment   = std::max<uint32_t>(256u, actual.minUniformBufferOffsetAlignment);
        impl_->dev_limits.min_storage_buffer_offset_alignment   = std::max<uint32_t>(256u, actual.minStorageBufferOffsetAlignment);
        impl_->dev_limits.max_compute_workgroup_size_x          = actual.maxComputeWorkgroupSizeX;
        impl_->dev_limits.max_compute_workgroup_size_y          = actual.maxComputeWorkgroupSizeY;
        impl_->dev_limits.max_compute_workgroup_size_z          = actual.maxComputeWorkgroupSizeZ;
        impl_->dev_limits.max_compute_invocations_per_workgroup = actual.maxComputeInvocationsPerWorkgroup;
        impl_->dev_limits.max_compute_workgroups_per_dimension  = actual.maxComputeWorkgroupsPerDimension;
        impl_->dev_limits.max_storage_buffers_per_shader_stage  = actual.maxStorageBuffersPerShaderStage;
        impl_->dev_limits.max_uniform_buffer_binding_size       = actual.maxUniformBufferBindingSize;
    }

    impl_->ready = true;
    impl_->dummy_buf = create_buffer(256, BUF_DEFAULT, "llmoo_dummy_zero");
    std::vector<uint8_t> zeros(256, 0);
    write_buffer(impl_->dummy_buf, zeros.data(), zeros.size(), 0);
    return impl_->dummy_buf.valid();
}

bool WgpuHal::is_ready() const noexcept { return impl_->ready; }
std::string WgpuHal::device_name() const { return impl_->dev_name; }
const DeviceLimits& WgpuHal::limits() const noexcept { return impl_->dev_limits; }
bool WgpuHal::has_error() const noexcept { return impl_->error_flag.load(std::memory_order_relaxed); }
void WgpuHal::clear_error() noexcept { impl_->error_flag.store(false, std::memory_order_relaxed); }
BufferHandle WgpuHal::dummy_buffer() const noexcept { return impl_->dummy_buf; }

BufferHandle WgpuHal::create_buffer(size_t size, uint32_t usage, const char* label) {
    if (!impl_->ready) return {};
    const size_t alloc_sz = std::max<size_t>(16, align_up(size, 4));
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.label = make_sv(label);
    desc.usage = to_wgpu_usage(usage);
    desc.size  = alloc_sz;
    WGPUBuffer raw = wgpuDeviceCreateBuffer(impl_->device, &desc);
    if (!raw) return {};

    const uint32_t id = impl_->next_buf_id++;
    impl_->buffers[id] = NativeBuffer{raw, alloc_sz, usage};
    return BufferHandle{id, alloc_sz};
}

void WgpuHal::destroy_buffer(BufferHandle& buf) {
    if (!buf.valid()) return;
    if (!impl_->pending_cmds.empty()) {
        impl_->flush_pending(false);
    }
    impl_->invalidate_bg_cache_for_buffer(buf.id);
    auto it = impl_->buffers.find(buf.id);
    if (it != impl_->buffers.end()) {
        if (it->second.handle) {
            wgpuBufferDestroy(it->second.handle);
            wgpuBufferRelease(it->second.handle);
        }
        impl_->buffers.erase(it);
    }
    buf = {};
}

bool WgpuHal::write_buffer(BufferHandle buf, const void* data, size_t size, size_t dst_offset) {
    if (!impl_->ready || !buf.valid() || (!data && size > 0)) return false;
    if (size == 0) return true;

    // Preserve GPU execution order when writing to buffers while dispatches are queued
    if (!impl_->pending_cmds.empty()) {
        if (!impl_->flush_pending(false)) return false;
    }

    auto it = impl_->buffers.find(buf.id);
    if (it == impl_->buffers.end()) return false;

    const size_t aligned = align_up(size, 4);
    if (dst_offset + aligned > it->second.size) return false;

    if (aligned == size) {
        wgpuQueueWriteBuffer(impl_->queue, it->second.handle, dst_offset, data, size);
    } else {
        std::vector<uint8_t> tmp(aligned, 0);
        std::memcpy(tmp.data(), data, size);
        wgpuQueueWriteBuffer(impl_->queue, it->second.handle, dst_offset, tmp.data(), aligned);
    }
    return true;
}

bool WgpuHal::read_buffer(BufferHandle buf, void* dst, size_t size, size_t src_offset) {
    if (!impl_->ready || !buf.valid() || (!dst && size > 0)) return false;
    if (size == 0) return true;

    auto it = impl_->buffers.find(buf.id);
    if (it == impl_->buffers.end()) return false;

    const size_t copy_sz = align_up(size, 4);
    if (src_offset + copy_sz > it->second.size) return false;
    if (!impl_->ensure_staging(copy_sz)) return false;

    // Fuse pending compute dispatches + trailing copy-to-staging into a SINGLE GPU command buffer!
    TrailingReadback rb{it->second.handle, src_offset, copy_sz};
    if (!impl_->flush_pending(false, &rb)) return false;

    struct MapState {
        bool ok   = false;
        bool done = false;
    } ms;

    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode      = WGPUCallbackMode_AllowSpontaneous;
    mcb.userdata1 = &ms;
    mcb.callback  = [](WGPUMapAsyncStatus status, WGPUStringView message, void* ud1, void*) {
        auto* s = static_cast<MapState*>(ud1);
        s->ok   = (status == WGPUMapAsyncStatus_Success);
        if (!s->ok) {
            std::string msg = sv_to_str(message);
            std::fprintf(stderr, "[llmoo/wgpu] Buffer mapAsync failed: %s\n", msg.c_str());
        }
        s->done = true;
    };

    wgpuBufferMapAsync(impl_->staging_buf, WGPUMapMode_Read, 0, copy_sz, mcb);
    while (!ms.done) {
        wgpuDevicePoll(impl_->device, WGPU_TRUE, nullptr);
    }
    if (!ms.ok) return false;

    const void* mapped = wgpuBufferGetConstMappedRange(impl_->staging_buf, 0, copy_sz);
    if (!mapped) {
        wgpuBufferUnmap(impl_->staging_buf);
        return false;
    }
    std::memcpy(dst, mapped, size);
    wgpuBufferUnmap(impl_->staging_buf);
    return !impl_->error_flag.load(std::memory_order_relaxed);
}

void WgpuHal::copy_buffer(BufferHandle src, size_t src_offset, BufferHandle dst, size_t dst_offset, size_t size) {
    if (!impl_->ready || !src.valid() || !dst.valid() || size == 0) return;
    PendingCmd cmd;
    cmd.kind    = CmdKind::Copy;
    cmd.src_id  = src.id;
    cmd.src_off = src_offset;
    cmd.dst_id  = dst.id;
    cmd.dst_off = dst_offset;
    cmd.nbytes  = align_up(size, 4);
    impl_->pending_cmds.push_back(std::move(cmd));
}

void WgpuHal::clear_buffer(BufferHandle buf, size_t offset, size_t size) {
    if (!impl_->ready || !buf.valid()) return;
    auto it = impl_->buffers.find(buf.id);
    if (it == impl_->buffers.end()) return;
    const size_t nbytes = (size > 0) ? align_up(size, 4) : (it->second.size - offset);
    if (nbytes == 0) return;
    PendingCmd cmd;
    cmd.kind    = CmdKind::Clear;
    cmd.dst_id  = buf.id;
    cmd.dst_off = offset;
    cmd.nbytes  = nbytes;
    impl_->pending_cmds.push_back(std::move(cmd));
}

PipelineHandle WgpuHal::get_or_create_pipeline(const std::string& key,
                                               const char*        wgsl_src,
                                               const char*        entry_point) {
    if (!impl_->ready || !wgsl_src) return {};
    auto it = impl_->pipeline_cache.find(key);
    if (it != impl_->pipeline_cache.end()) {
        return PipelineHandle{it->second};
    }

    WGPUShaderSourceWGSL wgsl_desc = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl_desc.code = make_sv(wgsl_src);

    WGPUShaderModuleDescriptor sm_desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    sm_desc.nextInChain = &wgsl_desc.chain;
    sm_desc.label       = make_sv(key.c_str());

    WGPUShaderModule mod = wgpuDeviceCreateShaderModule(impl_->device, &sm_desc);
    if (!mod) {
        std::fprintf(stderr, "[llmoo/wgpu] Failed to create shader module '%s'\n", key.c_str());
        return {};
    }

    WGPUComputePipelineDescriptor cp_desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    cp_desc.label              = make_sv(key.c_str());
    cp_desc.layout             = nullptr; // auto layout
    cp_desc.compute.module     = mod;
    cp_desc.compute.entryPoint = make_sv(entry_point ? entry_point : "main");

    WGPUComputePipeline pipe = wgpuDeviceCreateComputePipeline(impl_->device, &cp_desc);
    if (!pipe) {
        std::fprintf(stderr, "[llmoo/wgpu] Failed to create compute pipeline '%s'\n", key.c_str());
        wgpuShaderModuleRelease(mod);
        return {};
    }

    WGPUBindGroupLayout bgl0 = wgpuComputePipelineGetBindGroupLayout(pipe, 0);
    const uint32_t id = impl_->next_pipe_id++;
    impl_->pipelines[id]      = NativePipeline{mod, pipe, bgl0};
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

    // Auto-flush if command batch or uniform slab gets very large
    if (impl_->pending_cmds.size() >= 4096 || impl_->uniform_slab.size() >= (8u * 1024u * 1024u)) {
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

    PendingCmd cmd;
    cmd.kind        = CmdKind::Dispatch;
    cmd.pipeline_id = pipeline.id;
    if (storage_bindings.size() <= 8u) {
        cmd.n_inline_bindings = static_cast<uint8_t>(storage_bindings.size());
        for (size_t i = 0; i < storage_bindings.size(); ++i) {
            cmd.inline_bindings[i] = storage_bindings[i];
        }
    } else {
        cmd.extra_bindings = storage_bindings;
    }
    cmd.u_off       = u_off;
    cmd.u_size      = u_size;
    cmd.gx          = gx;
    cmd.gy          = gy;
    cmd.gz          = gz;
    impl_->pending_cmds.push_back(std::move(cmd));
}

bool WgpuHal::submit(bool wait) {
    return impl_->flush_pending(wait);
}

} // namespace llmoo::wgpu_hal

#endif // !__EMSCRIPTEN__
