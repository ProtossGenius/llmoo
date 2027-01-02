#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/media/codec_plugin_abi.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace llmoo {

// ============================================================================
// Codec Plugin Registry & Host Compute API
// ============================================================================

struct CodecPluginInfo {
    std::string                  plugin_id;
    std::string                  display_name;
    int32_t                      role      = 0;
    int32_t                      modality  = 0;
    std::vector<std::string>     bound_archs;
    int32_t                      priority  = LLMOO_CODEC_PRIORITY_STATIC_DEFAULT;
    bool                         is_static = true;
    std::string                  library_path;
    const llmoo_codec_plugin_v1* vtable    = nullptr;
};

struct CodecTensor {
    std::string          name;
    std::vector<int64_t> dims;
    DType                dtype = DType::F32;
    std::vector<uint8_t> bytes;

    size_t f32_count() const noexcept { return bytes.size() / sizeof(float); }
    const float* f32_data() const noexcept {
        return bytes.empty() ? nullptr : reinterpret_cast<const float*>(bytes.data());
    }
    std::vector<float> to_f32_vec() const {
        std::vector<float> out(f32_count());
        if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
        return out;
    }
};

// RAII C++ wrapper over a C99 codec plugin handle
class CodecInstance {
public:
    CodecInstance(CodecPluginInfo                info,
                  llmoo_codec_handle_t*          handle,
                  const llmoo_codec_host_api_v1* host_api);
    ~CodecInstance();

    CodecInstance(const CodecInstance&)            = delete;
    CodecInstance& operator=(const CodecInstance&) = delete;

    const CodecPluginInfo& info() const noexcept { return info_; }
    const std::string&     plugin_id() const noexcept { return info_.plugin_id; }
    bool                   is_static() const noexcept { return info_.is_static; }

    bool load_weights(const std::string&                        model_path,
                      const std::vector<llmoo_c_tensor_view_t>& tensors = {},
                      std::string*                              out_err = nullptr);

    bool process(const std::vector<llmoo_c_tensor_view_t>& inputs,
                 const std::string&                        params_json,
                 std::vector<CodecTensor>&                 outputs,
                 std::string*                              out_err = nullptr);

private:
    CodecPluginInfo                info_;
    llmoo_codec_handle_t*          handle_   = nullptr;
    const llmoo_codec_host_api_v1* host_api_ = nullptr;
};

// Built-in static codec plugin registration (called automatically on first lookup)
void register_static_codec_plugin(const llmoo_codec_plugin_v1* vtable,
                                  const std::string&           source_tag = "<static>");
void register_builtin_static_codec_plugins();

// Dynamic codec plugin discovery & lifecycle
void add_codec_plugin_search_dir(const std::string& path);
std::vector<std::string> get_codec_plugin_search_dirs();

// Unload/clear dynamically discovered & explicitly loaded codec plugins so resolution
// falls back cleanly to built-in static defaults and re-scans $LLMOO_CODEC_PATH on next call.
void reset_codec_plugin_cache();

// Load a single dynamic codec shared library (.so/.dylib/.dll) by explicit file path.
bool load_codec_plugin_from_path(const std::string& so_path,
                                 CodecPluginInfo*   out_info = nullptr,
                                 std::string*       out_err  = nullptr);

// List all registered static + discovered dynamic codec plugins (sorted by priority desc).
std::vector<CodecPluginInfo> list_codec_plugins();

// Resolve the best codec plugin for (arch, role, modality), optionally overridden by
// explicit_id_or_path (a plugin_id or filesystem path to a .so/.dylib).
bool resolve_codec_for_arch(const std::string& arch,
                            int32_t            role,
                            int32_t            modality,
                            const std::string& explicit_id_or_path,
                            CodecPluginInfo&   out_info,
                            std::string*       out_err = nullptr);

// Instantiate a CodecInstance from a resolved CodecPluginInfo.
std::unique_ptr<CodecInstance> create_codec_instance(const CodecPluginInfo& info,
                                                     const std::string&     options_json   = "",
                                                     Backend*               active_backend = nullptr,
                                                     std::string*           out_err        = nullptr);

// Host compute API (backed by ROCm hipBLAS / Apple Accelerate / multi-threaded SIMD CPU)
const llmoo_codec_host_api_v1* get_default_codec_host_api(Backend* active_backend = nullptr);

bool codec_host_matmul_f32(const float* A,
                           const float* B,
                           const float* bias,
                           int32_t      M,
                           int32_t      N,
                           int32_t      K,
                           bool         b_transposed,
                           float*       C,
                           Backend*     active_backend = nullptr);

// High-throughput 3D 3x3x3 convolution accelerator (ROCm 27-tap hipblasSgemmStridedBatched
// with persistent pinned staging + VRAM weight cache; falls back to frame-wise BLAS/SIMD).
// x_pad layout: [T + 2, H + 2, W + 2, C_in] + 2 guard rows (caller applies reflect/causal pad).
// w_taps layout: [27, C_out, C_in] indexed by tap = (dt * 3 + dy) * 3 + dx.
// y_out layout: [T, H, W, C_out].
bool codec_host_gpu_available();
bool codec_host_conv3d_3x3x3_f32(const float* x_pad,
                                 int          T,
                                 int          H,
                                 int          W,
                                 int          C_in,
                                 int          C_out,
                                 const float* w_taps_27_co_ci,
                                 uint64_t     weight_owner_id,
                                 uint64_t     weight_cache_key,
                                 const float* bias,
                                 float*       y_out);
void codec_host_release_gpu_weights(uint64_t weight_owner_id);

// GPU-resident 99-tensor LTX-Video VAE graph descriptor & runner (zero intermediate PCIe traffic)
struct LtxVaeConvDesc {
    const float* w_taps    = nullptr; // 3x3x3: [27, c_out, c_in]; 1x1x1: [c_out, c_in]
    const float* bias      = nullptr; // [c_out]
    int          c_in      = 0;
    int          c_out     = 0;
    int          k         = 3;       // 3 or 1
    uint64_t     cache_key = 0;
};

struct LtxVaeNormDesc {
    const float* weight    = nullptr;
    const float* bias      = nullptr;
    int          dim       = 0;
    uint64_t     cache_key = 0;
};

struct LtxVaeGpuGraph {
    uint64_t       owner_id = 0;
    LtxVaeConvDesc conv_in;
    LtxVaeConvDesc up0_c1[4], up0_c2[4];
    LtxVaeConvDesc up1_c1[3], up1_c2[3];
    LtxVaeConvDesc up2_conv;
    LtxVaeConvDesc up3_c1[3], up3_c2[3];
    LtxVaeConvDesc up4_c1, up4_c2, up4_sc;
    LtxVaeNormDesc up4_norm3;
    LtxVaeConvDesc up5_conv;
    LtxVaeConvDesc up6_c1[3], up6_c2[3];
    LtxVaeConvDesc up7_c1, up7_c2, up7_sc;
    LtxVaeNormDesc up7_norm3;
    LtxVaeConvDesc up8_conv;
    LtxVaeConvDesc up9_c1[4], up9_c2[4];
    LtxVaeConvDesc conv_out;
};

bool codec_host_run_ltx_vae_gpu(const LtxVaeGpuGraph& graph,
                                const float*          z_unnorm,
                                int                   t_lat,
                                int                   h_lat,
                                int                   w_lat,
                                int                   c_lat,
                                float*                out_rgb_f32);

// Resolve a C++ codec imported via `importcpp "<spec>";` in an executable .oom file.
// Supports built-in generic codecs ("tokenizer", "video_muxer", "image_codec", "audio_codec"),
// dynamic .dylib/.so/.dll plugins, and on-demand JIT-compiled .cpp/.c source codecs.
bool resolve_importcpp_codec(const std::string& spec,
                             const std::string& base_dir,
                             CodecPluginInfo&   out_info,
                             std::string*       out_err = nullptr);

// Built-in generic model-agnostic C++ codec plugins (callable via `importcpp`)
constexpr int32_t kCodecDTypeBytes = 100; // Raw binary/UTF-8 byte buffer (disjoint from llmoo::DType)
const llmoo_codec_plugin_v1* builtin_generic_tokenizer_codec_plugin();
const llmoo_codec_plugin_v1* builtin_generic_video_muxer_codec_plugin();
const llmoo_codec_plugin_v1* builtin_generic_image_codec_plugin();
const llmoo_codec_plugin_v1* builtin_generic_audio_codec_plugin();

// Built-in static plugin vtable getters (implemented in video_pipeline.cpp & outetts_pipeline.cpp)
const llmoo_codec_plugin_v1* builtin_ltx_t5_encoder_codec_plugin();
const llmoo_codec_plugin_v1* builtin_ltx_vae_decoder_codec_plugin();
const llmoo_codec_plugin_v1* builtin_wan_t5_encoder_codec_plugin();
const llmoo_codec_plugin_v1* builtin_wan_vae_decoder_codec_plugin();
const llmoo_codec_plugin_v1* builtin_outetts_text_encoder_codec_plugin();
const llmoo_codec_plugin_v1* builtin_outetts_vocoder_decoder_codec_plugin();

} // namespace llmoo
