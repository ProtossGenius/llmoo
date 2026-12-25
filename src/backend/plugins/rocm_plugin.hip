#include "plugin_bridge_common.hpp"
#include <hip/hip_runtime.h>

namespace llmoo {
bool rocm_backend_load_parsed_views(Backend&                               backend,
                                    const ModelConfig&                     cfg,
                                    const VocabData&                       vocab,
                                    const llmoo_c_tensor_view_t*           tensors,
                                    size_t                                 n_tensors,
                                    const std::unordered_set<std::string>& allow_set,
                                    ModelConfig&                           out_cfg,
                                    VocabData&                             out_vocab,
                                    TensorShapeMap&                        out_shapes);
} // namespace llmoo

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

    static bool load_parsed_views(llmoo::Backend&                        backend,
                                  const llmoo::ModelConfig&              cfg,
                                  const llmoo::VocabData&                vocab,
                                  const llmoo_c_tensor_view_t*           tensors,
                                  size_t                                 n_tensors,
                                  const std::unordered_set<std::string>& allow_set,
                                  llmoo::ModelConfig&                    out_cfg,
                                  llmoo::VocabData&                      out_vocab,
                                  llmoo::TensorShapeMap&                 out_shapes) {
        return llmoo::rocm_backend_load_parsed_views(
            backend, cfg, vocab, tensors, n_tensors, allow_set, out_cfg, out_vocab, out_shapes);
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<RocmPluginTraits>::get_vtable();
}
