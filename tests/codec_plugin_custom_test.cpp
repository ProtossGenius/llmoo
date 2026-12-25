/*
 * Standalone test dynamic codec plugin (.so / .dylib) for verifying the pure C99
 * llmoo_codec_plugin_v1 ABI across DSO boundaries.
 *
 * Intentionally does NOT link against libllmoo core — only includes codec_plugin_abi.hpp
 * and executes heavy matmul via the host-supplied `host_api->matmul_f32` callback!
 */

#include "llmoo/media/codec_plugin_abi.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct CustomTestCodecState {
    float scale       = 1.0f;
    int   load_calls  = 0;
    int   proc_calls  = 0;
    bool  loaded_flag = false;
};

llmoo_codec_handle_t* custom_create(const char* /*options_json*/,
                                    size_t /*options_len*/,
                                    const llmoo_codec_host_api_v1* host_api) {
    auto* st = new CustomTestCodecState();
    if (host_api && host_api->log_msg) {
        host_api->log_msg(host_api->host_ctx, LLMOO_CODEC_LOG_DEBUG,
                          "custom_ltx_vae_override created");
    }
    return reinterpret_cast<llmoo_codec_handle_t*>(st);
}

void custom_destroy(llmoo_codec_handle_t* h) {
    delete reinterpret_cast<CustomTestCodecState*>(h);
}

int32_t custom_load_weights(llmoo_codec_handle_t*        h,
                            const char*                  model_path,
                            const llmoo_c_tensor_view_t* tensors,
                            size_t                       n_tensors,
                            llmoo_c_bytes_sink_fn        /*err_sink*/,
                            void*                        /*err_ctx*/) {
    auto* st = reinterpret_cast<CustomTestCodecState*>(h);
    if (!st) return 0;
    ++st->load_calls;
    if ((model_path && model_path[0] != '\0') || (tensors && n_tensors > 0)) {
        st->loaded_flag = true;
    }
    return 1;
}

int32_t custom_process(llmoo_codec_handle_t*          h,
                       const llmoo_c_tensor_view_t*   inputs,
                       size_t                         n_inputs,
                       const char*                    /*params_json*/,
                       size_t                         /*params_len*/,
                       const llmoo_codec_host_api_v1* host_api,
                       llmoo_codec_tensor_sink_fn     out_sink,
                       void*                          out_ctx,
                       llmoo_c_bytes_sink_fn          err_sink,
                       void*                          err_ctx) {
    auto* st = reinterpret_cast<CustomTestCodecState*>(h);
    if (!st || !host_api || !host_api->matmul_f32 || !out_sink) {
        const char* msg = "Missing handle, host_api->matmul_f32, or out_sink";
        if (err_sink) err_sink(err_ctx, msg, std::strlen(msg));
        return 0;
    }
    ++st->proc_calls;

    // Mode A: Matmul verification when 2+ inputs (A [M,K], B [N,K], optional bias [N]) are passed
    if (n_inputs >= 2 && inputs[0].n_dims == 2 && inputs[1].n_dims == 2) {
        const int32_t M = static_cast<int32_t>(inputs[0].dims[0]);
        const int32_t K = static_cast<int32_t>(inputs[0].dims[1]);
        const int32_t N = static_cast<int32_t>(inputs[1].dims[0]);
        if (inputs[1].dims[1] != K || M <= 0 || N <= 0 || K <= 0) {
            const char* msg = "Shape mismatch for cross-DSO matmul_f32 test";
            if (err_sink) err_sink(err_ctx, msg, std::strlen(msg));
            return 0;
        }
        const float* A    = reinterpret_cast<const float*>(inputs[0].data);
        const float* B    = reinterpret_cast<const float*>(inputs[1].data);
        const float* bias = (n_inputs >= 3 && inputs[2].data)
                                ? reinterpret_cast<const float*>(inputs[2].data)
                                : nullptr;

        std::vector<float> C(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
        const int32_t ok = host_api->matmul_f32(
            host_api->host_ctx, A, B, bias, M, N, K, /*b_transposed=*/1, C.data());
        if (ok == 0) {
            const char* msg = "host_api->matmul_f32 returned error";
            if (err_sink) err_sink(err_ctx, msg, std::strlen(msg));
            return 0;
        }
        const int64_t dims[2] = {M, N};
        return out_sink(out_ctx, "matmul_out", dims, 2, /*DType::F32=*/0,
                        C.data(), C.size() * sizeof(float));
    }

    // Mode B: Simple custom video latent decoder (uses host_api->matmul_f32 to map latent -> RGB)
    if (n_inputs >= 1 && inputs[0].n_dims == 4 && inputs[0].data) {
        const int32_t T = static_cast<int32_t>(inputs[0].dims[0]);
        const int32_t H = static_cast<int32_t>(inputs[0].dims[1]);
        const int32_t W = static_cast<int32_t>(inputs[0].dims[2]);
        const int32_t C = static_cast<int32_t>(inputs[0].dims[3]);
        const int32_t M = T * H * W;
        std::vector<float> W_rgb(static_cast<size_t>(3) * static_cast<size_t>(C), 0.0f);
        for (int c = 0; c < C; ++c) {
            W_rgb[static_cast<size_t>(c % 3) * static_cast<size_t>(C) + static_cast<size_t>(c)] =
                1.0f / static_cast<float>(std::max(1, C / 3));
        }
        const float bias_rgb[3] = {0.1f, 0.2f, 0.3f};
        std::vector<float> rgb_f(static_cast<size_t>(M) * 3u, 0.0f);
        if (host_api->matmul_f32(host_api->host_ctx,
                                 reinterpret_cast<const float*>(inputs[0].data),
                                 W_rgb.data(), bias_rgb, M, 3, C, /*b_transposed=*/1,
                                 rgb_f.data()) == 0) {
            return 0;
        }
        std::vector<uint8_t> rgb_u8(rgb_f.size());
        for (size_t i = 0; i < rgb_f.size(); ++i) {
            float v = (rgb_f[i] + 1.0f) * 0.5f;
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            rgb_u8[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
        }
        const int64_t dims[4] = {T, H, W, 3};
        return out_sink(out_ctx, "frames_rgb", dims, 4, /*DType::U8=*/13,
                        rgb_u8.data(), rgb_u8.size());
    }

    const char* msg = "Unsupported input layout for custom_ltx_vae_override";
    if (err_sink) err_sink(err_ctx, msg, std::strlen(msg));
    return 0;
}

} // namespace

extern "C" {

LLMOO_CODEC_PLUGIN_EXPORT const llmoo_codec_plugin_v1* llmoo_codec_plugin_entry(void) {
    static const llmoo_codec_plugin_v1 kPlugin = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_plugin_v1),
        "custom_ltx_vae_override",
        "Custom Dynamic Test LTX-Video VAE Override Plugin",
        LLMOO_CODEC_ROLE_DECODER,
        LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE,
        "ltx_video,ltxv,ltx",
        LLMOO_CODEC_PRIORITY_DYNAMIC_DEFAULT,
        &custom_create,
        &custom_destroy,
        &custom_load_weights,
        &custom_process,
    };
    return &kPlugin;
}

} // extern "C"
