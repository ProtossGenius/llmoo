#include "plugin_bridge_common.hpp"
#include "../wgpu/wgpu_backend.hpp"

#include <algorithm>
#include <mutex>

namespace {

struct WgpuPluginTraits {
    static constexpr const char* kPluginId    = "wgpu";
    static constexpr const char* kDisplayName = "WebGPU (wgpu-native)";
    static constexpr int32_t     kPriority    = 80;
#if defined(__APPLE__) && defined(__aarch64__)
    static constexpr bool kIsUnifiedMemory    = true;
#else
    static constexpr bool kIsUnifiedMemory    = false;
#endif

    static bool probe_available() {
        static std::mutex s_mu;
        static bool       s_probed = false;
        static bool       s_ready  = false;
        std::lock_guard<std::mutex> lk(s_mu);
        if (!s_probed) {
            llmoo::wgpu_hal::WgpuHal hal;
            s_ready  = hal.init();
            s_probed = true;
        }
        return s_ready;
    }

    static std::unique_ptr<llmoo::Backend> create_instance() {
        return std::make_unique<llmoo::WgpuBackend>();
    }

    // Zero-whole-model-copy fast path for non-MLX-affine ParsedModel tensor views
    static bool load_parsed_views(llmoo::Backend&                        backend,
                                  const llmoo::ModelConfig&              cfg,
                                  const llmoo::VocabData&                vocab,
                                  const llmoo_c_tensor_view_t*           tensors,
                                  size_t                                 n_tensors,
                                  const std::unordered_set<std::string>& allow_set,
                                  llmoo::ModelConfig&                    out_cfg,
                                  llmoo::VocabData&                      out_vocab,
                                  llmoo::TensorShapeMap&                 out_shapes) {
        auto* wgpu = dynamic_cast<llmoo::WgpuBackend*>(&backend);
        if (!wgpu) return false;

        std::vector<llmoo::WgpuRawTensorDesc> descs;
        descs.reserve(n_tensors);
        for (size_t i = 0; i < n_tensors; ++i) {
            const auto& tv = tensors[i];
            if (!tv.name) continue;
            if (!allow_set.empty() && allow_set.find(tv.name) == allow_set.end()) continue;
            // Fall back to standard ParsedModel path when MLX affine or FP8 sidecars are attached
            if (tv.mlx_affine_enabled != 0 || tv.fp8_quant_enabled != 0) return false;
            llmoo::WgpuRawTensorDesc d;
            d.name   = tv.name;
            const int nd = std::clamp(static_cast<int>(tv.n_dims), 0, 4);
            d.dims.assign(tv.dims, tv.dims + nd);
            d.dtype  = static_cast<llmoo::DType>(tv.dtype);
            d.data   = tv.data;
            d.nbytes = tv.byte_size;
            descs.push_back(std::move(d));
        }

        if (!wgpu->load_raw_tensors(cfg, descs, out_shapes)) return false;
        out_cfg   = cfg;
        out_vocab = vocab;
        return true;
    }
};

} // namespace

extern "C" LLMOO_PLUGIN_EXPORT const llmoo_backend_plugin_v1* llmoo_backend_plugin_entry(void) {
    return llmoo::plugin_bridge::PluginVtableBuilder<WgpuPluginTraits>::get_vtable();
}
