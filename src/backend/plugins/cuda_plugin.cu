#include "plugin_bridge_common.hpp"
#include <cuda_runtime.h>

namespace llmoo {
bool cuda_backend_load_parsed_views(Backend&                               backend,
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

    static bool load_parsed_views(llmoo::Backend&                        backend,
                                  const llmoo::ModelConfig&              cfg,
                                  const llmoo::VocabData&                vocab,
                                  const llmoo_c_tensor_view_t*           tensors,
                                  size_t                                 n_tensors,
                                  const std::unordered_set<std::string>& allow_set,
                                  llmoo::ModelConfig&                    out_cfg,
                                  llmoo::VocabData&                      out_vocab,
                                  llmoo::TensorShapeMap&                 out_shapes) {
        return llmoo::cuda_backend_load_parsed_views(
            backend, cfg, vocab, tensors, n_tensors, allow_set, out_cfg, out_vocab, out_shapes);
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<CudaPluginTraits>::get_vtable();
}
