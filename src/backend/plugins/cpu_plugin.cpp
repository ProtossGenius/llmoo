#include "plugin_bridge_common.hpp"

namespace {

struct CpuPluginTraits {
    static constexpr const char* kPluginId        = "cpu";
    static constexpr const char* kDisplayName     = "CPU (Reference/SIMD)";
    static constexpr int32_t     kPriority        = 10;
    static constexpr bool        kIsUnifiedMemory = false;

    static bool probe_available() {
        return true;
    }

    static std::unique_ptr<llmoo::Backend> create_instance() {
        return llmoo::create_cpu_backend();
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<CpuPluginTraits>::get_vtable();
}
