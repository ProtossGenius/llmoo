#include "plugin_bridge_common.hpp"
#include <mlx/mlx.h>

namespace {

struct MlxPluginTraits {
    static constexpr const char* kPluginId    = "mlx";
    static constexpr const char* kDisplayName = "MLX (Apple Metal)";
    static constexpr int32_t     kPriority    = 100;
#if defined(__APPLE__) && defined(__aarch64__)
    static constexpr bool kIsUnifiedMemory    = true;
#else
    static constexpr bool kIsUnifiedMemory    = false;
#endif

    static bool probe_available() {
        return mlx::core::metal::is_available();
    }

    static std::unique_ptr<llmoo::Backend> create_instance() {
        return llmoo::create_backend();
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<MlxPluginTraits>::get_vtable();
}
