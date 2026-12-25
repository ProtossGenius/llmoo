#include "plugin_bridge_common.hpp"
#include <cuda_runtime.h>

namespace {

struct CudaPluginTraits {
    static constexpr const char* kPluginId        = "cuda";
    static constexpr const char* kDisplayName     = "CUDA (NVIDIA GPU)";
    static constexpr int32_t     kPriority        = 100;
    static constexpr bool        kIsUnifiedMemory = false;

    static bool probe_available() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    static std::unique_ptr<llmoo::Backend> create_instance() {
        return llmoo::create_backend();
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<CudaPluginTraits>::get_vtable();
}
