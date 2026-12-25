#include "llmoo/backend/plugin_loader.hpp"
#include "plugins/plugin_bridge_common.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
#include <mach-o/dyld.h>
#endif

namespace llmoo {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
    return s.substr(b, e - b);
}

std::string expand_tilde(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() == 1 || p[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home && home[0] != '\0') return std::string(home) + p.substr(1);
    }
    return p;
}

std::string get_executable_dir() {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::error_code ec;
            auto canon = std::filesystem::weakly_canonical(buf.c_str(), ec);
            if (!ec) return canon.parent_path().string();
            return std::filesystem::path(buf.c_str()).parent_path().string();
        }
    }
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(buf, ec);
        if (!ec) return canon.parent_path().string();
        return std::filesystem::path(buf).parent_path().string();
    }
#endif
    return {};
}

bool starts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool is_plugin_filename(const std::string& fname) {
    if (!starts_with(fname, "libllmoo_backend_")) return false;
#if defined(__APPLE__)
    return ends_with(fname, ".dylib") || ends_with(fname, ".so");
#elif defined(_WIN32)
    return ends_with(fname, ".dll");
#else
    return ends_with(fname, ".so");
#endif
}

// Sink callbacks bridging C99 callbacks cleanly into C++ containers
int32_t bytes_sink_to_string(void* ctx, const void* data, size_t nbytes) {
    auto* out = static_cast<std::string*>(ctx);
    if (!out) return 0;
    if (data && nbytes > 0) {
        out->assign(static_cast<const char*>(data), nbytes);
    } else {
        out->clear();
    }
    return 1;
}

int32_t float_sink_to_vec(void* ctx, const float* data, size_t count) {
    auto* out = static_cast<std::vector<float>*>(ctx);
    if (!out) return 0;
    if (data && count > 0) out->assign(data, data + count);
    else                   out->clear();
    return 1;
}

int32_t i32_sink_to_vec(void* ctx, const int32_t* data, size_t count) {
    auto* out = static_cast<std::vector<int32_t>*>(ctx);
    if (!out) return 0;
    if (data && count > 0) out->assign(data, data + count);
    else                   out->clear();
    return 1;
}

int32_t slot_sink_to_map(void* ctx, const char* name, const float* data, size_t count) {
    auto* out = static_cast<std::unordered_map<std::string, std::vector<float>>*>(ctx);
    if (!out || !name) return 0;
    std::vector<float> vals;
    if (data && count > 0) vals.assign(data, data + count);
    (*out)[std::string(name)] = std::move(vals);
    return 1;
}

int32_t export_tensor_sink_to_vec(void*          ctx,
                                  const char*    name,
                                  const int64_t* dims,
                                  int32_t        n_dims,
                                  const float*   data,
                                  size_t         n_floats) {
    auto* out = static_cast<std::vector<io::ExportTensorF32>*>(ctx);
    if (!out || !name) return 0;
    io::ExportTensorF32 t;
    t.name = name;
    if (dims && n_dims > 0) t.dims.assign(dims, dims + n_dims);
    if (data && n_floats > 0) t.data.assign(data, data + n_floats);
    out->push_back(std::move(t));
    return 1;
}

int32_t token_cb_trampoline(void* ctx, int32_t token_id) {
    const auto* fn = static_cast<const std::function<bool(int32_t)>*>(ctx);
    if (!fn || !(*fn)) return 1;
    return (*fn)(token_id) ? 1 : 0;
}

int32_t pread_trampoline(void* ctx, size_t offset, uint8_t* dst, size_t nbytes) {
    const auto* fn = static_cast<const io::PreadFn*>(ctx);
    if (!fn || !(*fn)) return 0;
    return (*fn)(offset, dst, nbytes) ? 1 : 0;
}

// ============================================================================
// PluginBackendAdapter: Transparent Backend proxy over pure C99 vtable
// ============================================================================
class PluginBackendAdapter final : public Backend {
public:
    PluginBackendAdapter(const llmoo_backend_plugin_v1* vtable, llmoo_backend_handle_t* handle)
        : vtable_(vtable), handle_(handle) {
        if (vtable_ && handle_ && vtable_->name) {
            const char* n = vtable_->name(handle_);
            cached_name_ = n ? std::string(n) : (vtable_->plugin_id ? std::string(vtable_->plugin_id) : "PLUGIN");
        } else if (vtable_ && vtable_->plugin_id) {
            cached_name_ = vtable_->plugin_id;
        } else {
            cached_name_ = "PLUGIN";
        }
        if (vtable_ && handle_ && vtable_->is_unified_memory_c) {
            cached_unified_ = vtable_->is_unified_memory_c(handle_) != 0;
        } else if (vtable_) {
            cached_unified_ = vtable_->is_unified_memory != 0;
        }
    }

    ~PluginBackendAdapter() override {
        if (vtable_ && handle_ && vtable_->destroy) {
            vtable_->destroy(handle_);
        }
        handle_ = nullptr;
    }

    PluginBackendAdapter(const PluginBackendAdapter&)            = delete;
    PluginBackendAdapter& operator=(const PluginBackendAdapter&) = delete;

    const char* name() const override {
        return cached_name_.c_str();
    }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name = cached_name_;
        if (!vtable_ || !handle_ || !vtable_->target_capabilities_json) return caps;
        std::string json;
        if (vtable_->target_capabilities_json(handle_, &bytes_sink_to_string, &json) != 0 && !json.empty()) {
            try {
                caps = plugin_codec::from_json_target_caps(nlohmann::json::parse(json));
            } catch (...) {
            }
        }
        return caps;
    }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name = cached_name_;
        if (!vtable_ || !handle_ || !vtable_->hardware_spec_json) return hw;
        std::string json;
        if (vtable_->hardware_spec_json(handle_, &bytes_sink_to_string, &json) != 0 && !json.empty()) {
            try {
                hw = plugin_codec::from_json_hw_spec(nlohmann::json::parse(json));
            } catch (...) {
            }
        }
        return hw;
    }

    bool is_unified_memory() const noexcept override {
        return cached_unified_;
    }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        if (!vtable_ || !handle_ || !vtable_->load_gguf_c || !gguf_path) return false;
        std::string cfg_s, vocab_s, shapes_s;
        if (!vtable_->load_gguf_c(handle_, gguf_path, max_ctx,
                                  &bytes_sink_to_string, &cfg_s,
                                  &bytes_sink_to_string, &vocab_s,
                                  &bytes_sink_to_string, &shapes_s)) {
            return false;
        }
        out_cfg           = plugin_codec::deserialize_model_config(cfg_s.data(), cfg_s.size());
        out_vocab         = plugin_codec::deserialize_vocab(vocab_s.data(), vocab_s.size());
        out_weight_shapes = plugin_codec::deserialize_tensor_shapes(shapes_s.data(), shapes_s.size());
        return true;
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        static const std::vector<std::string> kEmptyFilter;
        return load_parsed_model_filtered(parsed, kEmptyFilter, 0, out_cfg, out_vocab, out_weight_shapes);
    }

    using Backend::load_parsed_model_filtered;

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx,
                                    ModelConfig&                    out_cfg,
                                    VocabData&                      out_vocab,
                                    TensorShapeMap&                 out_weight_shapes) override {
        if (!vtable_ || !handle_ || !vtable_->load_parsed_model_c) return false;

        std::unordered_set<std::string> allow_set;
        std::vector<const char*>        allow_ptrs;
        if (!allowed_weights.empty()) {
            allow_set.reserve(allowed_weights.size() * 2u);
            allow_ptrs.reserve(allowed_weights.size());
            for (const auto& w : allowed_weights) {
                allow_set.insert(w);
                allow_ptrs.push_back(w.c_str());
            }
        }

        // Zero-copy C99 tensor views pointing directly into parsed.tensors[i].bytes.data()
        std::vector<llmoo_c_tensor_view_t> views;
        views.reserve(allowed_weights.empty() ? parsed.tensors.size() : std::min(parsed.tensors.size(), allowed_weights.size()));
        for (const auto& t : parsed.tensors) {
            if (!allow_set.empty() && allow_set.find(t.name) == allow_set.end()) continue;
            llmoo_c_tensor_view_t v{};
            v.name      = t.name.c_str();
            v.data      = t.bytes.empty() ? nullptr : t.bytes.data();
            v.byte_size = t.bytes.size();
            v.n_dims    = static_cast<int32_t>(std::min<size_t>(t.dims.size(), 4u));
            for (int i = 0; i < v.n_dims; ++i) v.dims[i] = t.dims[static_cast<size_t>(i)];
            v.dtype = static_cast<int32_t>(t.dtype);
            if (t.mlx_affine.enabled) {
                v.mlx_affine_enabled = 1;
                v.mlx_bits           = t.mlx_affine.bits;
                v.mlx_group_size     = t.mlx_affine.group_size;
                v.mlx_scale_dtype    = static_cast<int32_t>(t.mlx_affine.scale_dtype);
                v.mlx_scales_data    = t.mlx_affine.scales.empty() ? nullptr : t.mlx_affine.scales.data();
                v.mlx_scales_bytes   = t.mlx_affine.scales.size();
                v.mlx_biases_data    = t.mlx_affine.biases.empty() ? nullptr : t.mlx_affine.biases.data();
                v.mlx_biases_bytes   = t.mlx_affine.biases.size();
            }
            if (t.fp8_quant.enabled) {
                v.fp8_quant_enabled    = 1;
                v.fp8_is_e5m2          = t.fp8_quant.is_e5m2 ? 1 : 0;
                v.fp8_scale_rows       = t.fp8_quant.scale_rows;
                v.fp8_scale_cols       = t.fp8_quant.scale_cols;
                v.fp8_blk_r            = t.fp8_quant.blk_r;
                v.fp8_blk_c            = t.fp8_quant.blk_c;
                v.fp8_scales_f16_data  = t.fp8_quant.scale_f16.empty() ? nullptr : t.fp8_quant.scale_f16.data();
                v.fp8_scales_f16_count = t.fp8_quant.scale_f16.size();
            }
            views.push_back(v);
        }

        const std::string cfg_in   = plugin_codec::serialize_model_config(parsed.cfg);
        const std::string vocab_in = plugin_codec::serialize_vocab(parsed.vocab);
        std::string cfg_s, vocab_s, shapes_s;

        if (!vtable_->load_parsed_model_c(handle_,
                                          static_cast<int32_t>(parsed.format),
                                          cfg_in.data(), cfg_in.size(),
                                          vocab_in.data(), vocab_in.size(),
                                          views.empty() ? nullptr : views.data(), views.size(),
                                          allow_ptrs.empty() ? nullptr : allow_ptrs.data(), allow_ptrs.size(),
                                          max_ctx,
                                          &bytes_sink_to_string, &cfg_s,
                                          &bytes_sink_to_string, &vocab_s,
                                          &bytes_sink_to_string, &shapes_s)) {
            return false;
        }
        out_cfg           = plugin_codec::deserialize_model_config(cfg_s.data(), cfg_s.size());
        out_vocab         = plugin_codec::deserialize_vocab(vocab_s.data(), vocab_s.size());
        out_weight_shapes = plugin_codec::deserialize_tensor_shapes(shapes_s.data(), shapes_s.size());
        return true;
    }

    bool load_pread_streaming(const io::PreadFn& pread,
                              size_t             total_size,
                              int                max_ctx,
                              ModelConfig&       out_cfg,
                              VocabData&         out_vocab,
                              TensorShapeMap&    out_weight_shapes,
                              const uint8_t*     tok_data  = nullptr,
                              size_t             tok_size  = 0,
                              const std::string& hint_path = "") override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->load_pread_streaming_c) {
            return Backend::load_pread_streaming(pread, total_size, max_ctx,
                                                 out_cfg, out_vocab, out_weight_shapes,
                                                 tok_data, tok_size, hint_path);
        }
        std::string cfg_s, vocab_s, shapes_s;
        if (!vtable_->load_pread_streaming_c(handle_,
                                             &pread_trampoline, const_cast<io::PreadFn*>(&pread),
                                             total_size, max_ctx,
                                             tok_data, tok_size,
                                             hint_path.empty() ? "" : hint_path.c_str(),
                                             &bytes_sink_to_string, &cfg_s,
                                             &bytes_sink_to_string, &vocab_s,
                                             &bytes_sink_to_string, &shapes_s)) {
            return false;
        }
        out_cfg           = plugin_codec::deserialize_model_config(cfg_s.data(), cfg_s.size());
        out_vocab         = plugin_codec::deserialize_vocab(vocab_s.data(), vocab_s.size());
        out_weight_shapes = plugin_codec::deserialize_tensor_shapes(shapes_s.data(), shapes_s.size());
        return true;
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        if (!vtable_ || !handle_ || !vtable_->init_empty_c) return false;
        const std::string cfg_s    = plugin_codec::serialize_model_config(cfg);
        const std::string params_s = plugin_codec::serialize_param_specs(params);
        std::string shapes_s;
        if (!vtable_->init_empty_c(handle_,
                                   cfg_s.data(), cfg_s.size(),
                                   params_s.data(), params_s.size(),
                                   seed,
                                   &bytes_sink_to_string, &shapes_s)) {
            return false;
        }
        out_weight_shapes = plugin_codec::deserialize_tensor_shapes(shapes_s.data(), shapes_s.size());
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        if (!vtable_ || !handle_ || !vtable_->init_caches_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        return vtable_->init_caches_c(handle_, key,
                                      json_buf.empty() ? nullptr : json_buf.data(),
                                      json_buf.size()) != 0;
    }

    void reset_caches() override {
        if (vtable_ && handle_ && vtable_->reset_caches_c) vtable_->reset_caches_c(handle_);
    }

    void truncate_caches(int n_past) override {
        if (vtable_ && handle_ && vtable_->truncate_caches_c) vtable_->truncate_caches_c(handle_, n_past);
    }

    bool supports_prefix_truncate() const override {
        if (!vtable_ || !handle_ || !vtable_->supports_prefix_truncate_c) return true;
        return vtable_->supports_prefix_truncate_c(handle_) != 0;
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (!vtable_ || !handle_ || !vtable_->execute_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        return vtable_->execute_c(handle_, key,
                                  json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                                  tokens.empty() ? nullptr : tokens.data(), tokens.size(),
                                  n_past,
                                  &float_sink_to_vec, &out_logits) != 0;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->execute_greedy_c) {
            return Backend::execute_greedy(compiled, tokens, n_past, out_next_token);
        }
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        return vtable_->execute_greedy_c(handle_, key,
                                         json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                                         tokens.empty() ? nullptr : tokens.data(), tokens.size(),
                                         n_past, &out_next_token) != 0;
    }

    bool decode_greedy_steps(const CompiledIR&     compiled,
                             int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             int                   eos_id,
                             int                   bos_id,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens) override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->decode_greedy_steps_c) {
            return Backend::decode_greedy_steps(compiled, first_token, n_past, n_steps,
                                                eos_id, bos_id, stop_on_eos, out_tokens);
        }
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        return vtable_->decode_greedy_steps_c(handle_, key,
                                              json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                                              first_token, n_past, n_steps,
                                              eos_id, bos_id, stop_on_eos ? 1 : 0,
                                              &i32_sink_to_vec, &out_tokens) != 0;
    }

    bool decode_greedy_steps_stream(const CompiledIR&                   compiled,
                                    int32_t                             first_token,
                                    int                                 n_past,
                                    int                                 n_steps,
                                    int                                 eos_id,
                                    int                                 bos_id,
                                    bool                                stop_on_eos,
                                    const std::function<bool(int32_t)>& on_token) override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->decode_greedy_steps_stream_c) {
            return Backend::decode_greedy_steps_stream(compiled, first_token, n_past, n_steps,
                                                       eos_id, bos_id, stop_on_eos, on_token);
        }
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        return vtable_->decode_greedy_steps_stream_c(
                   handle_, key,
                   json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                   first_token, n_past, n_steps,
                   eos_id, bos_id, stop_on_eos ? 1 : 0,
                   on_token ? &token_cb_trampoline : nullptr,
                   on_token ? const_cast<std::function<bool(int32_t)>*>(&on_token) : nullptr) != 0;
    }

    bool verify_draft_tokens(const CompiledIR&           compiled,
                             int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits = nullptr) override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->verify_draft_tokens_c) {
            return Backend::verify_draft_tokens(compiled, anchor_token, draft_tokens, n_past,
                                                out_accepted, out_next_token, out_next_logits);
        }
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        int32_t acc = 0;
        if (!vtable_->verify_draft_tokens_c(
                handle_, key,
                json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                anchor_token,
                draft_tokens.empty() ? nullptr : draft_tokens.data(), draft_tokens.size(),
                n_past, &acc, &out_next_token,
                out_next_logits ? &float_sink_to_vec : nullptr, out_next_logits)) {
            return false;
        }
        out_accepted = static_cast<int>(acc);
        return true;
    }

    bool execute_subgraph(const CompiledIR&                                          compiled,
                          int                                                        op_begin,
                          int                                                        op_end,
                          const std::vector<int32_t>&                                tokens,
                          int                                                        n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->execute_subgraph_c) {
            return Backend::execute_subgraph(compiled, op_begin, op_end, tokens, n_past, in_slots, out_slots);
        }
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        std::vector<llmoo_c_slot_view_t> in_views;
        in_views.reserve(in_slots.size());
        for (const auto& kv : in_slots) {
            llmoo_c_slot_view_t sv{};
            sv.name  = kv.first.c_str();
            sv.data  = kv.second.empty() ? nullptr : kv.second.data();
            sv.count = kv.second.size();
            in_views.push_back(sv);
        }
        out_slots.clear();
        return vtable_->execute_subgraph_c(
                   handle_, key,
                   json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                   op_begin, op_end,
                   tokens.empty() ? nullptr : tokens.data(), tokens.size(),
                   n_past,
                   in_views.empty() ? nullptr : in_views.data(), in_views.size(),
                   &slot_sink_to_map, &out_slots) != 0;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        if (!vtable_ || !handle_ || !vtable_->forward_batch_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        return vtable_->forward_batch_c(
                   handle_, key,
                   json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                   inputs.empty() ? nullptr : inputs.data(), inputs.size(),
                   batch_size, &float_sink_to_vec, &out_logits) != 0;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        if (!vtable_ || !handle_ || !vtable_->train_step_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        const std::string tcfg_s = plugin_codec::serialize_train_config(train_cfg);
        llmoo_c_train_metrics_t cm{};
        if (!vtable_->train_step_c(
                handle_, key,
                json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                inputs.empty() ? nullptr : inputs.data(), inputs.size(),
                labels.empty() ? nullptr : labels.data(), labels.size(),
                batch_size, tcfg_s.data(), tcfg_s.size(), &cm)) {
            return false;
        }
        out_metrics.loss     = cm.loss;
        out_metrics.accuracy = cm.accuracy;
        out_metrics.correct  = cm.correct;
        out_metrics.total    = cm.total;
        return true;
    }

    bool train_step_tokens(const CompiledIR&           compiled,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f) override {
        if (!vtable_ || !handle_ || !vtable_->train_step_tokens_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        const std::string tcfg_s = plugin_codec::serialize_train_config(train_cfg);
        llmoo_c_train_metrics_t cm{};
        if (!vtable_->train_step_tokens_c(
                handle_, key,
                json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                tokens.empty() ? nullptr : tokens.data(), tokens.size(),
                targets.empty() ? nullptr : targets.data(), targets.size(),
                tcfg_s.data(), tcfg_s.size(), max_grad_norm, &cm)) {
            return false;
        }
        out_metrics.loss     = cm.loss;
        out_metrics.accuracy = cm.accuracy;
        out_metrics.correct  = cm.correct;
        out_metrics.total    = cm.total;
        return true;
    }

    bool train_step_mse(const CompiledIR&         compiled,
                        const std::vector<float>& inputs,
                        const std::vector<float>& targets,
                        int                       batch_size,
                        const TrainConfig&        train_cfg,
                        TrainMetrics&             out_metrics,
                        float                     max_grad_norm = 0.0f) override {
        if (!vtable_ || !handle_ || !vtable_->train_step_mse_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);
        const std::string tcfg_s = plugin_codec::serialize_train_config(train_cfg);
        llmoo_c_train_metrics_t cm{};
        if (!vtable_->train_step_mse_c(
                handle_, key,
                json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                inputs.empty() ? nullptr : inputs.data(), inputs.size(),
                targets.empty() ? nullptr : targets.data(), targets.size(),
                batch_size, tcfg_s.data(), tcfg_s.size(), max_grad_norm, &cm)) {
            return false;
        }
        out_metrics.loss     = cm.loss;
        out_metrics.accuracy = cm.accuracy;
        out_metrics.correct  = cm.correct;
        out_metrics.total    = cm.total;
        return true;
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        if (!vtable_ || !handle_ || !vtable_->save_gguf_c || !gguf_path) return false;
        const std::string cfg_s = plugin_codec::serialize_model_config(cfg);
        return vtable_->save_gguf_c(handle_, gguf_path, cfg_s.data(), cfg_s.size()) != 0;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (!vtable_ || !handle_ || !vtable_->export_weights_f32_c) return false;
        out_tensors.clear();
        return vtable_->export_weights_f32_c(handle_, &export_tensor_sink_to_vec, &out_tensors) != 0;
    }

    void set_profiling_enabled(bool enabled) override {
        if (vtable_ && handle_ && vtable_->set_profiling_c) {
            vtable_->set_profiling_c(handle_, enabled ? 1 : 0);
        }
    }

    std::vector<OpTelemetryEntry> take_step_telemetry() override {
        if (!vtable_ || !handle_ || !vtable_->take_telemetry_json_c) return {};
        std::string json;
        if (!vtable_->take_telemetry_json_c(handle_, &bytes_sink_to_string, &json)) return {};
        return plugin_codec::deserialize_telemetry(json.data(), json.size());
    }

    void set_runtime_schedule_json(const std::string& json) override {
        if (vtable_ && handle_ && vtable_->set_runtime_schedule_json_c) {
            vtable_->set_runtime_schedule_json_c(handle_, json.data(), json.size());
        }
    }

    void set_mtp_config(bool enabled, int n_drafts) override {
        if (vtable_ && handle_ && vtable_->set_mtp_config_c) {
            vtable_->set_mtp_config_c(handle_, enabled ? 1 : 0, n_drafts);
        }
    }

    bool has_mtp() const noexcept override {
        if (!vtable_ || !handle_ || !vtable_->has_mtp_c) return false;
        return vtable_->has_mtp_c(handle_) != 0;
    }

    MtpStats mtp_stats() const noexcept override {
        MtpStats st{};
        if (!vtable_ || !handle_ || !vtable_->mtp_stats_c) return st;
        llmoo_c_mtp_stats_t cst{};
        vtable_->mtp_stats_c(handle_, &cst);
        st.total_rounds   = cst.total_rounds;
        st.total_drafts   = cst.total_drafts;
        st.total_accepted = cst.total_accepted;
        st.total_emitted  = cst.total_emitted;
        return st;
    }

    void reset_mtp_stats() noexcept override {
        if (vtable_ && handle_ && vtable_->reset_mtp_stats_c) vtable_->reset_mtp_stats_c(handle_);
    }

    void release_unused_cache() override {
        if (vtable_ && handle_ && vtable_->release_unused_cache_c) vtable_->release_unused_cache_c(handle_);
    }

    bool save_prefix_state(const std::string& path, const std::vector<int32_t>& tokens) override {
        if (!vtable_ || !handle_ || !vtable_->save_prefix_state_c) return false;
        return vtable_->save_prefix_state_c(handle_, path.c_str(),
                                            tokens.empty() ? nullptr : tokens.data(), tokens.size()) != 0;
    }

    bool load_prefix_state(const std::string& path, std::vector<int32_t>& out_tokens) override {
        if (!vtable_ || !handle_ || !vtable_->load_prefix_state_c) return false;
        return vtable_->load_prefix_state_c(handle_, path.c_str(), &i32_sink_to_vec, &out_tokens) != 0;
    }

    bool execute_shared_prefix_batch(const CompiledIR&                        base_compiled,
                                     const CompiledSharedPrefixIR&            sp_compiled,
                                     const std::vector<int32_t>&              prefix_tokens,
                                     const std::vector<std::vector<int32_t>>& suffixes,
                                     int                                      max_new_tokens,
                                     int                                      eos_id,
                                     int                                      bos_id,
                                     const std::vector<int>&                  eos_ids,
                                     SharedPrefixResult&                      out_result) override {
        if (!vtable_ || !handle_) return false;
        if (!vtable_->execute_shared_prefix_c) {
            return Backend::execute_shared_prefix_batch(base_compiled, sp_compiled, prefix_tokens, suffixes,
                                                        max_new_tokens, eos_id, bos_id, eos_ids, out_result);
        }
        std::string base_json, sp_json;
        const uint64_t base_key = prepare_compiled_ir(base_compiled, base_json);
        const uint64_t sp_key   = prepare_shared_prefix_ir(sp_compiled, sp_json);

        std::vector<int32_t> suf_flat;
        std::vector<int32_t> suf_offs;
        suf_offs.reserve(suffixes.size() + 1u);
        suf_offs.push_back(0);
        for (const auto& s : suffixes) {
            suf_flat.insert(suf_flat.end(), s.begin(), s.end());
            suf_offs.push_back(static_cast<int32_t>(suf_flat.size()));
        }

        std::vector<int32_t> eos32;
        eos32.reserve(eos_ids.size());
        for (int e : eos_ids) eos32.push_back(static_cast<int32_t>(e));

        std::string res_json;
        if (!vtable_->execute_shared_prefix_c(
                handle_,
                base_key, base_json.empty() ? nullptr : base_json.data(), base_json.size(),
                sp_key, sp_json.empty() ? nullptr : sp_json.data(), sp_json.size(),
                prefix_tokens.empty() ? nullptr : prefix_tokens.data(), prefix_tokens.size(),
                suf_flat.empty() ? nullptr : suf_flat.data(),
                suf_offs.data(), suffixes.size(),
                max_new_tokens, eos_id, bos_id,
                eos32.empty() ? nullptr : eos32.data(), eos32.size(),
                &bytes_sink_to_string, &res_json)) {
            return false;
        }
        out_result = plugin_codec::deserialize_shared_prefix_result(res_json.data(), res_json.size());
        return true;
    }

    bool execute_ragged_paged(const CompiledIR&          compiled,
                              const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) override {
        if (!vtable_ || !handle_ || !vtable_->execute_ragged_paged_c) return false;
        std::string json_buf;
        const uint64_t key = prepare_compiled_ir(compiled, json_buf);

        const size_t n_seqs = env.cu_seqlens.size() > 0 ? (env.cu_seqlens.size() - 1u) : 0u;
        std::vector<int32_t> pt_flat;
        std::vector<int32_t> pt_offs;
        pt_offs.reserve(n_seqs + 1u);
        pt_offs.push_back(0);
        for (size_t b = 0; b < n_seqs; ++b) {
            if (b < env.page_tables.size()) {
                for (int p : env.page_tables[b]) pt_flat.push_back(static_cast<int32_t>(p));
            }
            pt_offs.push_back(static_cast<int32_t>(pt_flat.size()));
        }

        llmoo_c_ragged_envelope_t env_c{};
        env_c.tokens_flat        = env.tokens_flat.empty() ? nullptr : env.tokens_flat.data();
        env_c.n_tokens           = env.tokens_flat.size();
        env_c.pos_ids            = env.pos_ids.empty() ? nullptr : env.pos_ids.data();
        env_c.seq_ids            = env.seq_ids.empty() ? nullptr : env.seq_ids.data();
        env_c.cu_seqlens         = env.cu_seqlens.empty() ? nullptr : env.cu_seqlens.data();
        env_c.context_lens       = env.context_lens.empty() ? nullptr : env.context_lens.data();
        env_c.n_seqs             = n_seqs;
        env_c.page_tables_flat   = pt_flat.empty() ? nullptr : pt_flat.data();
        env_c.page_table_offsets = pt_offs.data();
        env_c.state_slots        = env.state_slots.empty() ? nullptr : env.state_slots.data();
        env_c.n_state_slots      = env.state_slots.size();

        std::vector<std::vector<float*>>   paged_ptrs_storage;
        std::vector<llmoo_c_paged_bank_view_t> paged_views;
        paged_ptrs_storage.reserve(pool.paged_banks().size());
        paged_views.reserve(pool.paged_banks().size());
        for (const auto& kv : pool.paged_banks()) {
            const auto& pb = kv.second;
            std::vector<float*> ptrs;
            ptrs.reserve(pb.layers.size());
            size_t lelems = 0;
            for (const auto& lv : pb.layers) {
                ptrs.push_back(const_cast<float*>(lv.data()));
                lelems = lv.size();
            }
            paged_ptrs_storage.push_back(std::move(ptrs));
            llmoo_c_paged_bank_view_t pv{};
            pv.name        = pb.name.c_str();
            pv.kind        = static_cast<int32_t>(pb.kind);
            pv.n_layers    = pb.n_layers;
            pv.feature_dim = pb.feature_dim;
            pv.page_size   = pb.page_size;
            pv.num_pages   = pb.num_pages;
            pv.window      = pb.window;
            pv.layer_ptrs  = paged_ptrs_storage.back().data();
            pv.layer_elems = lelems;
            paged_views.push_back(pv);
        }

        std::vector<std::vector<float*>>  slot_ptrs_storage;
        std::vector<llmoo_c_slot_bank_view_t> slot_views;
        slot_ptrs_storage.reserve(pool.slot_banks().size());
        slot_views.reserve(pool.slot_banks().size());
        for (const auto& kv : pool.slot_banks()) {
            const auto& sb = kv.second;
            std::vector<float*> ptrs;
            ptrs.reserve(sb.layers.size());
            size_t lelems = 0;
            for (const auto& lv : sb.layers) {
                ptrs.push_back(const_cast<float*>(lv.data()));
                lelems = lv.size();
            }
            slot_ptrs_storage.push_back(std::move(ptrs));
            llmoo_c_slot_bank_view_t sv{};
            sv.name                = sb.name.c_str();
            sv.n_layers            = sb.n_layers;
            sv.feature_dim         = sb.feature_dim;
            sv.state_len           = sb.state_len;
            sv.max_concurrent_seqs = sb.max_concurrent_seqs;
            sv.layer_ptrs          = slot_ptrs_storage.back().data();
            sv.layer_elems         = lelems;
            slot_views.push_back(sv);
        }

        llmoo_c_paged_pool_view_t pool_view{};
        pool_view.pool_id             = pool.pool_id();
        pool_view.reset_generation    = pool.reset_generation();
        pool_view.num_pages           = pool.num_pages();
        pool_view.page_size           = pool.page_size();
        pool_view.max_concurrent_seqs = pool.max_concurrent_seqs();
        pool_view.paged_banks         = paged_views.empty() ? nullptr : paged_views.data();
        pool_view.n_paged_banks       = paged_views.size();
        pool_view.slot_banks          = slot_views.empty() ? nullptr : slot_views.data();
        pool_view.n_slot_banks        = slot_views.size();

        return vtable_->execute_ragged_paged_c(
                   handle_, key,
                   json_buf.empty() ? nullptr : json_buf.data(), json_buf.size(),
                   &env_c, &pool_view,
                   &float_sink_to_vec, &out_seq_last_logits) != 0;
    }

private:
    // Keep at most 32 host-side sent keys (strictly <= plugin's 64-entry cache) so any cached key
    // is guaranteed resident inside the plugin and hot decode calls avoid JSON serialization.
    uint64_t prepare_compiled_ir(const CompiledIR& compiled, std::string& out_json) {
        const uint64_t key = plugin_codec::hash_compiled_ir(compiled);
        std::lock_guard<std::mutex> lk(ir_mu_);
        if (sent_ir_keys_.find(key) != sent_ir_keys_.end()) {
            out_json.clear();
            return key;
        }
        out_json = plugin_codec::serialize_compiled_ir(compiled);
        constexpr size_t kHostMaxKeys = 32u;
        while (sent_ir_order_.size() >= kHostMaxKeys) {
            sent_ir_keys_.erase(sent_ir_order_.front());
            sent_ir_order_.pop_front();
        }
        sent_ir_keys_.insert(key);
        sent_ir_order_.push_back(key);
        return key;
    }

    uint64_t prepare_shared_prefix_ir(const CompiledSharedPrefixIR& sp, std::string& out_json) {
        const uint64_t key = plugin_codec::hash_shared_prefix_ir(sp);
        std::lock_guard<std::mutex> lk(ir_mu_);
        if (sent_sp_keys_.find(key) != sent_sp_keys_.end()) {
            out_json.clear();
            return key;
        }
        out_json = plugin_codec::serialize_shared_prefix_ir(sp);
        constexpr size_t kHostMaxKeys = 16u;
        while (sent_sp_order_.size() >= kHostMaxKeys) {
            sent_sp_keys_.erase(sent_sp_order_.front());
            sent_sp_order_.pop_front();
        }
        sent_sp_keys_.insert(key);
        sent_sp_order_.push_back(key);
        return key;
    }

    const llmoo_backend_plugin_v1* vtable_         = nullptr;
    llmoo_backend_handle_t*        handle_         = nullptr;
    std::string                    cached_name_;
    bool                           cached_unified_ = false;
    mutable std::mutex             ir_mu_;
    std::unordered_set<uint64_t>   sent_ir_keys_;
    std::deque<uint64_t>           sent_ir_order_;
    std::unordered_set<uint64_t>   sent_sp_keys_;
    std::deque<uint64_t>           sent_sp_order_;
};

// ============================================================================
// Plugin Registry (Dynamic dlopen discovery + Static EMSCRIPTEN registration)
// ============================================================================
struct LoadedPluginRecord {
    BackendPluginInfo              info;
    const llmoo_backend_plugin_v1* vtable         = nullptr;
    void*                          dl_handle      = nullptr;
    bool                           avail_probed   = false;
    bool                           hw_spec_probed = false;
};

struct PluginRegistryState {
    std::mutex                                          mu;
    bool                                                discovered = false;
    std::string                                         last_env_plugin_path;
    std::vector<std::string>                            extra_search_dirs;
    std::vector<std::pair<const llmoo_backend_plugin_v1*, std::string>> static_plugins;
    std::vector<LoadedPluginRecord>                     records;
    std::unordered_map<std::string, void*>              opened_dso_cache; // path -> dlopen handle (kept resident)
};

PluginRegistryState& registry() {
    static PluginRegistryState s;
    return s;
}

bool validate_vtable(const llmoo_backend_plugin_v1* vt) {
    if (!vt) return false;
    if (vt->abi_version != LLMOO_PLUGIN_ABI_VERSION) return false;
    if (vt->struct_size < sizeof(llmoo_backend_plugin_v1)) return false;
    if (!vt->plugin_id || vt->plugin_id[0] == '\0') return false;
    if (!vt->create || !vt->destroy) return false;
    return true;
}

BackendPluginInfo build_plugin_info_lightweight(const llmoo_backend_plugin_v1* vt, const std::string& lib_path) {
    BackendPluginInfo info;
    info.id                  = to_lower_ascii(vt->plugin_id ? std::string(vt->plugin_id) : std::string());
    info.display_name        = vt->display_name ? std::string(vt->display_name) : info.id;
    info.library_path        = lib_path;
    info.priority            = vt->priority;
    info.is_unified_memory   = vt->is_unified_memory != 0;
    info.available           = false;
    info.hw_spec.device_name = info.display_name;
    return info;
}

bool probe_record_available_locked(LoadedPluginRecord& rec) {
    if (!rec.avail_probed) {
        rec.info.available = (rec.vtable && rec.vtable->probe_available)
                                 ? (rec.vtable->probe_available() != 0)
                                 : true;
        rec.avail_probed = true;
    }
    return rec.info.available;
}

void probe_record_hw_spec_locked(LoadedPluginRecord& rec) {
    probe_record_available_locked(rec);
    if (rec.hw_spec_probed) return;
    if (rec.vtable && rec.vtable->probe_hardware_spec_json) {
        std::string hw_json;
        if (rec.vtable->probe_hardware_spec_json(&bytes_sink_to_string, &hw_json) != 0 && !hw_json.empty()) {
            try {
                rec.info.hw_spec = plugin_codec::from_json_hw_spec(nlohmann::json::parse(hw_json));
            } catch (...) {
            }
        }
    }
    rec.hw_spec_probed = true;
}

std::vector<std::string> collect_search_paths_locked(const PluginRegistryState& st) {
    std::vector<std::string> dirs;
    auto push_unique = [&](const std::string& raw) {
        std::string p = expand_tilde(trim_ascii(raw));
        if (p.empty()) return;
        for (const auto& existing : dirs) {
            if (existing == p) return;
        }
        dirs.push_back(std::move(p));
    };

    // 1. $LLMOO_PLUGIN_PATH (colon-separated directories or explicit plugin files)
    if (const char* env_p = std::getenv("LLMOO_PLUGIN_PATH")) {
        std::string raw(env_p);
        size_t start = 0;
        while (start <= raw.size()) {
            const size_t pos  = raw.find(':', start);
            const std::string item = (pos == std::string::npos) ? raw.substr(start) : raw.substr(start, pos - start);
            push_unique(item);
            if (pos == std::string::npos) break;
            start = pos + 1u;
        }
    }

    // 2. Programmatically added search directories
    for (const auto& d : st.extra_search_dirs) push_unique(d);

    // 3. <exe_dir>, <exe_dir>/plugins, <exe_dir>/lib
    const std::string exe_dir = get_executable_dir();
    if (!exe_dir.empty()) {
        push_unique(exe_dir);
        push_unique((std::filesystem::path(exe_dir) / "plugins").string());
        push_unique((std::filesystem::path(exe_dir) / "lib").string());
    }

    // 4. ~/.llmoo/lib
    push_unique("~/.llmoo/lib");
    return dirs;
}

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
const llmoo_backend_plugin_v1* open_plugin_file_locked(PluginRegistryState& st,
                                                       const std::string&   lib_path,
                                                       void*&               out_dl) {
    out_dl = nullptr;
    std::error_code ec;
    const std::string canon = std::filesystem::weakly_canonical(lib_path, ec).string();
    const std::string key   = canon.empty() ? lib_path : canon;

    void* handle = nullptr;
    auto it = st.opened_dso_cache.find(key);
    if (it != st.opened_dso_cache.end()) {
        handle = it->second;
    } else {
        handle = ::dlopen(key.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            return nullptr;
        }
        st.opened_dso_cache[key] = handle;
    }

    void* sym = ::dlsym(handle, LLMOO_PLUGIN_ENTRY_SYMBOL);
    if (!sym) return nullptr;
    auto entry = reinterpret_cast<llmoo_backend_plugin_entry_fn>(sym);
    const llmoo_backend_plugin_v1* vt = entry();
    if (!validate_vtable(vt)) return nullptr;
    out_dl = handle;
    return vt;
}
#endif

void ensure_discovered_locked(PluginRegistryState& st) {
    const char* env_p = std::getenv("LLMOO_PLUGIN_PATH");
    const std::string cur_env_path = env_p ? std::string(env_p) : std::string();
    if (st.discovered && cur_env_path == st.last_env_plugin_path) return;
    st.last_env_plugin_path = cur_env_path;
    st.records.clear();
    std::unordered_set<std::string> seen_ids;

    // 1. Register statically registered plugins first (EMSCRIPTEN / host-embedded)
    for (const auto& item : st.static_plugins) {
        const llmoo_backend_plugin_v1* vt = item.first;
        if (!validate_vtable(vt)) continue;
        const std::string id = to_lower_ascii(vt->plugin_id);
        if (seen_ids.find(id) != seen_ids.end()) continue;
        seen_ids.insert(id);
        LoadedPluginRecord rec;
        rec.info      = build_plugin_info_lightweight(vt, item.second);
        rec.vtable    = vt;
        rec.dl_handle = nullptr;
        st.records.push_back(std::move(rec));
    }

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
    // 2. Dynamic discovery across search paths
    const auto search_paths = collect_search_paths_locked(st);
    for (const auto& entry_path : search_paths) {
        std::error_code ec;
        if (!std::filesystem::exists(entry_path, ec)) continue;
        std::vector<std::string> candidates;
        if (std::filesystem::is_regular_file(entry_path, ec)) {
            candidates.push_back(entry_path);
        } else if (std::filesystem::is_directory(entry_path, ec)) {
            for (const auto& de : std::filesystem::directory_iterator(entry_path, ec)) {
                if (ec) break;
                if (!de.is_regular_file(ec) && !de.is_symlink(ec)) continue;
                const std::string fname = de.path().filename().string();
                if (is_plugin_filename(fname)) {
                    candidates.push_back(de.path().string());
                }
            }
            std::sort(candidates.begin(), candidates.end());
        }

        for (const auto& cand : candidates) {
            void* dl = nullptr;
            const llmoo_backend_plugin_v1* vt = open_plugin_file_locked(st, cand, dl);
            if (!vt) continue;
            const std::string id = to_lower_ascii(vt->plugin_id);
            if (seen_ids.find(id) != seen_ids.end()) continue;
            seen_ids.insert(id);
            LoadedPluginRecord rec;
            rec.info      = build_plugin_info_lightweight(vt, cand);
            rec.vtable    = vt;
            rec.dl_handle = dl;
            st.records.push_back(std::move(rec));
        }
    }
#endif

    std::sort(st.records.begin(), st.records.end(),
              [](const LoadedPluginRecord& a, const LoadedPluginRecord& b) {
                  if (a.info.priority != b.info.priority) return a.info.priority > b.info.priority;
                  return a.info.id < b.info.id;
              });
    st.discovered = true;
}

} // namespace

// ============================================================================
// Public Plugin Loader API
// ============================================================================
void register_static_backend_plugin(const llmoo_backend_plugin_v1* vtable,
                                    const std::string&             library_path) {
    if (!validate_vtable(vtable)) return;
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    st.static_plugins.emplace_back(vtable, library_path);
    st.discovered = false;
}

void add_backend_plugin_search_dir(const std::string& path) {
    if (path.empty()) return;
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    st.extra_search_dirs.push_back(path);
    st.discovered = false;
}

void reset_backend_plugin_cache() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    st.discovered = false;
    st.records.clear();
}

std::vector<std::string> get_backend_plugin_search_dirs() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    return collect_search_paths_locked(st);
}

std::unique_ptr<Backend> create_backend_from_plugin_vtable(const llmoo_backend_plugin_v1* vtable,
                                                           const std::string&             options_json) {
    if (!validate_vtable(vtable)) return nullptr;
    llmoo_backend_handle_t* h = vtable->create(
        options_json.empty() ? nullptr : options_json.data(),
        options_json.size());
    if (!h) return nullptr;
    return std::make_unique<PluginBackendAdapter>(vtable, h);
}

std::unique_ptr<Backend> load_backend_plugin_from_path(const std::string& library_path,
                                                       const std::string& options_json) {
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
    auto& st = registry();
    const llmoo_backend_plugin_v1* vt = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        void* dl = nullptr;
        vt = open_plugin_file_locked(st, library_path, dl);
    }
    return create_backend_from_plugin_vtable(vt, options_json);
#else
    (void)library_path;
    (void)options_json;
    return nullptr;
#endif
}

std::vector<BackendPluginInfo> list_backend_plugins() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_discovered_locked(st);
    std::vector<BackendPluginInfo> out;
    out.reserve(st.records.size());
    for (auto& rec : st.records) {
        probe_record_hw_spec_locked(rec);
        out.push_back(rec.info);
    }
    return out;
}

#if !defined(__EMSCRIPTEN__)

std::unique_ptr<Backend> create_backend(const std::string& preferred_backend,
                                        const std::string& options_json) {
    std::string want = to_lower_ascii(trim_ascii(preferred_backend));
    if (want.empty() || want == "auto") {
        if (const char* env = std::getenv("LLMOO_BACKEND")) {
            std::string env_s = to_lower_ascii(trim_ascii(env));
            if (!env_s.empty() && env_s != "auto") {
                want = std::move(env_s);
            }
        }
    }
#ifdef LLMOO_DEFAULT_BACKEND
    if (want.empty() || want == "auto") {
        std::string def_s = to_lower_ascii(trim_ascii(LLMOO_DEFAULT_BACKEND));
        if (!def_s.empty() && def_s != "auto") {
            want = std::move(def_s);
        }
    }
#endif

    // Snapshot candidate vtables while holding the registry lock, without probing hw_spec
    // or initializing unrelated GPU backends!
    std::vector<const llmoo_backend_plugin_v1*> candidates;
    {
        auto& st = registry();
        std::lock_guard<std::mutex> lk(st.mu);
        ensure_discovered_locked(st);

        if (!want.empty() && want != "auto") {
            for (const auto& rec : st.records) {
                if (rec.info.id == want) {
                    candidates.push_back(rec.vtable);
                    break;
                }
            }
        } else {
            // Probe availability strictly in descending priority order; collect available ones.
            // Stop probing lower-priority plugins once we find an available candidate?
            // Keep all candidates in priority order and probe lazily in the loop below so
            // picking MLX (100) NEVER even initializes WGPU (80)!
            for (const auto& rec : st.records) {
                candidates.push_back(rec.vtable);
            }
        }
    }

    if (!want.empty() && want != "auto") {
        for (const auto* vt : candidates) {
            auto b = create_backend_from_plugin_vtable(vt, options_json);
            if (b) return b;
        }
    } else {
        // First pass: probe availability in priority order, create on first available
        for (const auto* vt : candidates) {
            const bool avail = vt->probe_available ? (vt->probe_available() != 0) : true;
            if (!avail) continue;
            auto b = create_backend_from_plugin_vtable(vt, options_json);
            if (b) return b;
        }
        // Last-resort fallback if every plugin reported unavailable
        for (const auto* vt : candidates) {
            auto b = create_backend_from_plugin_vtable(vt, options_json);
            if (b) return b;
        }
    }

    if (!want.empty() && want != "auto") {
        std::fprintf(stderr,
                     "[llmoo/plugin] Requested backend '%s' not found or failed to initialize "
                     "(set LLMOO_PLUGIN_PATH or check libllmoo_backend_%s.*).\n",
                     want.c_str(), want.c_str());
    } else {
        std::fprintf(stderr,
                     "[llmoo/plugin] No backend plugin found in search path "
                     "(set LLMOO_PLUGIN_PATH or place libllmoo_backend_* next to executable).\n");
    }
    return nullptr;
}

std::unique_ptr<Backend> create_backend() {
    return create_backend("", "");
}

std::unique_ptr<Backend> create_cpu_backend() {
    return create_backend("cpu", "");
}

#else // __EMSCRIPTEN__

std::unique_ptr<Backend> create_backend(const std::string& preferred_backend,
                                        const std::string& options_json) {
    const std::string want = to_lower_ascii(trim_ascii(preferred_backend));
    if (want == "cpu") return create_cpu_backend();

    // Check any statically registered plugin first
    {
        auto& st = registry();
        std::lock_guard<std::mutex> lk(st.mu);
        ensure_discovered_locked(st);
        for (auto& rec : st.records) {
            if (want.empty() || want == "auto" || rec.info.id == want) {
                if (probe_record_available_locked(rec) || rec.info.id == want) {
                    return create_backend_from_plugin_vtable(rec.vtable, options_json);
                }
            }
        }
    }
    return create_backend();
}

#endif

} // namespace llmoo
