#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llmoo::wgpu_hal {

enum BufferUsage : uint32_t {
    BUF_NONE     = 0u,
    BUF_STORAGE  = 1u << 0,
    BUF_UNIFORM  = 1u << 1,
    BUF_COPY_SRC = 1u << 2,
    BUF_COPY_DST = 1u << 3,
    BUF_MAP_READ = 1u << 4,

    BUF_DEFAULT  = BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
};

struct BufferHandle {
    uint32_t id   = 0;
    size_t   size = 0;

    constexpr bool valid() const noexcept { return id != 0; }
    constexpr bool operator==(const BufferHandle& o) const noexcept { return id == o.id; }
    constexpr bool operator!=(const BufferHandle& o) const noexcept { return id != o.id; }
};

struct PipelineHandle {
    uint32_t id = 0;

    constexpr bool valid() const noexcept { return id != 0; }
};

struct BufferBinding {
    BufferHandle buf;
    size_t       offset = 0;
    size_t       size   = 0; // 0 => full remaining buffer from offset
};

struct DeviceLimits {
    uint64_t max_storage_buffer_binding_size       = 128ULL * 1024ULL * 1024ULL;
    uint64_t max_buffer_size                       = 256ULL * 1024ULL * 1024ULL;
    uint32_t min_uniform_buffer_offset_alignment   = 256u;
    uint32_t min_storage_buffer_offset_alignment   = 256u;
    uint32_t max_compute_workgroup_size_x          = 256u;
    uint32_t max_compute_workgroup_size_y          = 256u;
    uint32_t max_compute_workgroup_size_z          = 64u;
    uint32_t max_compute_invocations_per_workgroup = 256u;
    uint32_t max_compute_workgroups_per_dimension  = 65535u;
    uint32_t max_storage_buffers_per_shader_stage  = 8u;
    uint64_t max_uniform_buffer_binding_size       = 65536ULL;
};

// Cross-platform WebGPU Hardware Abstraction Layer.
// Implemented by:
// - wgpu_hal_native.cpp (Native Metal / Vulkan / DX12 via wgpu-native)
// - wgpu_hal_wasm.cpp   (Browser WebGPU via Emscripten + navigator.gpu)
class WgpuHal {
public:
    WgpuHal();
    ~WgpuHal();

    WgpuHal(const WgpuHal&)            = delete;
    WgpuHal& operator=(const WgpuHal&) = delete;

    bool init();
    bool is_ready() const noexcept;

    std::string         device_name() const;
    const DeviceLimits& limits() const noexcept;
    bool                has_error() const noexcept;
    void                clear_error() noexcept;

    // GPU Buffer lifecycle (all sizes padded to >= 16 bytes, multiple of 4 bytes)
    BufferHandle create_buffer(size_t size, uint32_t usage = BUF_DEFAULT, const char* label = nullptr);
    void         destroy_buffer(BufferHandle& buf);

    // Host <-> Device transfers
    bool write_buffer(BufferHandle buf, const void* data, size_t size, size_t dst_offset = 0);
    bool read_buffer(BufferHandle buf, void* dst, size_t size, size_t src_offset = 0);

    // Device-to-device copy / zero clear (batched directly in current command queue)
    void copy_buffer(BufferHandle src, size_t src_offset, BufferHandle dst, size_t dst_offset, size_t size);
    void clear_buffer(BufferHandle buf, size_t offset = 0, size_t size = 0);

    // WGSL compute pipeline cache (deduplicated by `key`)
    PipelineHandle get_or_create_pipeline(const std::string& key,
                                          const char*        wgsl_src,
                                          const char*        entry_point = "main");

    // Batched compute dispatch:
    // - @group(0) @binding(0) is bound to the uniform slice copied from `uniform_data[0..uniform_size)`
    // - @group(0) @binding(1..K) are bound to `storage_bindings[0..K-1]`
    void dispatch(PipelineHandle                    pipeline,
                  const std::vector<BufferBinding>& storage_bindings,
                  const void*                       uniform_data,
                  size_t                            uniform_size,
                  uint32_t                          gx,
                  uint32_t                          gy = 1,
                  uint32_t                          gz = 1);

    // Convenience overload taking BufferHandle list directly (binds full buffer at offset 0)
    void dispatch(PipelineHandle                   pipeline,
                  const std::vector<BufferHandle>& storage_buffers,
                  const void*                      uniform_data,
                  size_t                           uniform_size,
                  uint32_t                         gx,
                  uint32_t                         gy = 1,
                  uint32_t                         gz = 1) {
        std::vector<BufferBinding> bindings;
        bindings.reserve(storage_buffers.size());
        for (const auto& b : storage_buffers) {
            bindings.push_back(BufferBinding{b, 0, 0});
        }
        dispatch(pipeline, bindings, uniform_data, uniform_size, gx, gy, gz);
    }

    // Flush batched dispatches/copies/clears into a single GPU command submission.
    // If wait == true, blocks until GPU execution completes.
    bool submit(bool wait = false);
    bool submit_and_wait() { return submit(true); }

    // Reusable 256-byte zeroed storage buffer for optional WGSL bindings (e.g. absent bias/freqs)
    BufferHandle dummy_buffer() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llmoo::wgpu_hal
