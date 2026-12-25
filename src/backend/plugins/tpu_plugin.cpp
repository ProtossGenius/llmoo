#include "plugin_bridge_common.hpp"
#include "../tpu/tpu_backend.hpp"

#include <cstdlib>
#include <filesystem>

namespace {

bool has_hardware_tpu_runtime() {
    if (const char* p = std::getenv("LLMOO_PJRT_PLUGIN_PATH"); p && p[0] != '\0') {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) return true;
    }
    std::error_code ec;
    if (std::filesystem::exists("/dev/accel0", ec) ||
        std::filesystem::exists("/dev/vfio/0", ec)) {
        for (const char* lib : {"/lib/libtpu.so", "/usr/lib/libtpu.so", "/usr/local/lib/libtpu.so"}) {
            if (std::filesystem::exists(lib, ec)) return true;
        }
    }
    return false;
}

struct TpuPluginTraits {
    static constexpr const char* kPluginId        = "tpu";
    static constexpr const char* kDisplayName     = "Google Cloud TPU (PJRT)";
    static constexpr int32_t     kPriority        = 95;
    static constexpr bool        kIsUnifiedMemory = false;

    static bool probe_available() {
        return has_hardware_tpu_runtime();
    }

    static std::unique_ptr<llmoo::Backend> create_instance() {
        return std::make_unique<llmoo::TpuBackend>();
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<TpuPluginTraits>::get_vtable();
}
