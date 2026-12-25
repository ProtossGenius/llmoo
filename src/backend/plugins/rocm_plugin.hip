#include "plugin_bridge_common.hpp"
#include <hip/hip_runtime.h>

namespace {

struct RocmPluginTraits {
    static constexpr const char* kPluginId        = "rocm";
    static constexpr const char* kDisplayName     = "ROCm (AMD HIP GPU)";
    static constexpr int32_t     kPriority        = 95;
    static constexpr bool        kIsUnifiedMemory = false;

    static bool probe_available() {
        int count = 0;
        return hipGetDeviceCount(&count) == hipSuccess && count > 0;
    }

    static std::unique_ptr<llmoo::Backend> create_instance() {
        return llmoo::create_backend();
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<RocmPluginTraits>::get_vtable();
}
