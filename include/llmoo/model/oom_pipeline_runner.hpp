#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/media/codec_registry.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

// ============================================================================
// Executable `.oom` Pipeline Runtime Data Model
// ============================================================================

struct PipelineTensor {
    std::vector<int64_t> dims;
    DType                dtype = DType::F32;
    std::vector<float>   f32;
    std::vector<int32_t> i32;
    std::vector<uint8_t> bytes;

    size_t numel() const noexcept {
        if (dims.empty()) {
            if (dtype == DType::I32) return i32.size();
            if (dtype == DType::F32) return f32.size();
            return bytes.size();
        }
        size_t n = 1;
        for (int64_t d : dims) {
            if (d <= 0) return 0;
            n *= static_cast<size_t>(d);
        }
        return n;
    }

    static PipelineTensor make_f32(std::vector<int64_t> shape, std::vector<float> data) {
        PipelineTensor t;
        t.dims  = std::move(shape);
        t.dtype = DType::F32;
        t.f32   = std::move(data);
        return t;
    }

    static PipelineTensor make_i32(std::vector<int64_t> shape, std::vector<int32_t> data) {
        PipelineTensor t;
        t.dims  = std::move(shape);
        t.dtype = DType::I32;
        t.i32   = std::move(data);
        return t;
    }

    static PipelineTensor make_bytes(std::vector<uint8_t> data) {
        PipelineTensor t;
        t.dims  = {static_cast<int64_t>(data.size())};
        t.dtype = DType::UNKNOWN;
        t.bytes = std::move(data);
        return t;
    }
};

struct PipelineValue {
    enum class Kind : uint8_t {
        Null = 0,
        Int,
        Float,
        Bool,
        String,
        Bytes,
        Tensor,
        List,
        Tuple,
        Dict,
        WeightsHandle,
        ModuleHandle,
        CodecHandle,
        RequestHandle,
        StateHandle,
        ConfigHandle,
        ResponseObj,
    };

    Kind                                           kind      = Kind::Null;
    int64_t                                        int_val   = 0;
    double                                         float_val = 0.0;
    bool                                           bool_val  = false;
    std::string                                    str_val;
    std::vector<uint8_t>                           bytes_val;
    PipelineTensor                                 tensor_val;
    std::vector<PipelineValue>                     list_val;
    std::unordered_map<std::string, PipelineValue> dict_val;
    std::string                                    handle_name;

    static PipelineValue make_null() { return PipelineValue{}; }
    static PipelineValue make_int(int64_t v) { PipelineValue x; x.kind = Kind::Int; x.int_val = v; return x; }
    static PipelineValue make_float(double v) { PipelineValue x; x.kind = Kind::Float; x.float_val = v; return x; }
    static PipelineValue make_bool(bool v) { PipelineValue x; x.kind = Kind::Bool; x.bool_val = v; return x; }
    static PipelineValue make_string(std::string v) { PipelineValue x; x.kind = Kind::String; x.str_val = std::move(v); return x; }
    static PipelineValue make_bytes(std::vector<uint8_t> v) { PipelineValue x; x.kind = Kind::Bytes; x.bytes_val = std::move(v); return x; }
    static PipelineValue make_tensor(PipelineTensor t) { PipelineValue x; x.kind = Kind::Tensor; x.tensor_val = std::move(t); return x; }
    static PipelineValue make_list(std::vector<PipelineValue> v) { PipelineValue x; x.kind = Kind::List; x.list_val = std::move(v); return x; }
    static PipelineValue make_tuple(std::vector<PipelineValue> v) { PipelineValue x; x.kind = Kind::Tuple; x.list_val = std::move(v); return x; }
    static PipelineValue make_dict(std::unordered_map<std::string, PipelineValue> m) { PipelineValue x; x.kind = Kind::Dict; x.dict_val = std::move(m); return x; }

    bool is_numeric() const noexcept { return kind == Kind::Int || kind == Kind::Float || kind == Kind::Bool; }
    double as_double() const noexcept {
        if (kind == Kind::Float) return float_val;
        if (kind == Kind::Int)   return static_cast<double>(int_val);
        if (kind == Kind::Bool)  return bool_val ? 1.0 : 0.0;
        return 0.0;
    }
    int64_t as_int() const noexcept {
        if (kind == Kind::Int)   return int_val;
        if (kind == Kind::Float) return static_cast<int64_t>(float_val);
        if (kind == Kind::Bool)  return bool_val ? 1 : 0;
        return 0;
    }
    bool as_bool() const noexcept {
        if (kind == Kind::Bool)   return bool_val;
        if (kind == Kind::Int)    return int_val != 0;
        if (kind == Kind::Float)  return float_val != 0.0;
        if (kind == Kind::String) return !str_val.empty();
        if (kind == Kind::Bytes)  return !bytes_val.empty();
        if (kind == Kind::Tensor) return tensor_val.numel() > 0;
        if (kind == Kind::List || kind == Kind::Tuple) return !list_val.empty();
        if (kind == Kind::Dict)   return !dict_val.empty();
        return false;
    }
};

struct PipelineRequest {
    nlohmann::json                                 params = nlohmann::json::object();
    std::unordered_map<std::string, PipelineValue> state;
    std::unordered_map<std::string, PipelineTensor> tensors;
};

struct PipelineResponse {
    std::vector<uint8_t>                           video_mp4;
    std::vector<uint8_t>                           tail_png;
    std::vector<uint8_t>                           audio_wav;
    std::vector<uint8_t>                           image_png;
    std::string                                    text;
    std::string                                    content_type;
    int                                            width  = 0;
    int                                            height = 0;
    int                                            frames = 0;
    float                                          fps    = 0.0f;
    nlohmann::json                                 timings  = nlohmann::json::object();
    nlohmann::json                                 metadata = nlohmann::json::object();
    std::unordered_map<std::string, PipelineValue> outgoing_state;
    std::unordered_map<std::string, PipelineValue> extra_fields;
};

// ============================================================================
// Executable `.oom` Multi-File Pipeline Runner
// ============================================================================
// Orchestrates multiple Normal `.oom` computation-graph modules, shared or
// on-demand checkpoint weight handles (with LoRA support & explicit unload),
// and C++ codec operators imported via `importcpp "..."`.
class OomPipelineRunner {
public:
    OomPipelineRunner() = default;
    ~OomPipelineRunner();

    OomPipelineRunner(const OomPipelineRunner&)            = delete;
    OomPipelineRunner& operator=(const OomPipelineRunner&) = delete;

    bool init_from_file(const std::string& oom_path,
                        const std::string& bundle_root_dir   = "",
                        const std::string& preferred_backend = "",
                        const ModelConfig& overrides_cfg     = {},
                        std::string*       out_err           = nullptr);

    bool init_from_source(const std::string& source,
                          const std::string& base_dir,
                          const std::string& bundle_root_dir   = "",
                          const std::string& preferred_backend = "",
                          const ModelConfig& overrides_cfg     = {},
                          std::string*       out_err           = nullptr);

    bool run(const PipelineRequest& req,
             PipelineResponse&      out_resp,
             std::string*           out_err = nullptr);

    void release();

    bool is_initialized() const noexcept { return initialized_; }
    const std::string& pipeline_name() const noexcept { return pipeline_name_; }
    const std::string& service_kind() const noexcept { return service_kind_; }
    const std::string& endpoint() const noexcept { return endpoint_; }
    const std::string& bundle_root() const noexcept { return bundle_root_; }
    const std::string& source_path() const noexcept { return source_path_; }
    const std::string& backend_name() const noexcept { return active_backend_name_; }
    nlohmann::json service_defaults() const;

    std::vector<std::string> resolved_weight_paths() const;
    bool is_weight_loaded(const std::string& handle_name) const;
    const oom::OomModule& ast() const noexcept { return mod_; }

    // Generic bundle discovery:
    //  1. `<bundle_dir>/model.oom` or `<bundle_dir>/main.oom` (when executable)
    //  2. Executable `.oom` pipelines in `$LLMOO_ARCH` whose `@bundle(match=[...])` globs match
    //  3. Embedded built-in pipelines in `ArchRegistry::instance().list_pipelines()`
    static bool match_bundle_pipeline(const std::string& bundle_dir,
                                      PipelineEntry&     out_entry,
                                      std::string*       out_oom_disk_path = nullptr);

    // Resolve either a bundle directory OR a checkpoint file inside a matching bundle directory.
    static bool resolve_bundle_for_path(const std::string& model_arg,
                                        std::string&       out_bundle_dir,
                                        PipelineEntry&     out_entry,
                                        std::string*       out_oom_disk_path = nullptr);

    // Check if an explicit `.oom` file on disk is an executable pipeline `.oom`.
    static bool is_executable_oom_file(const std::string& oom_path,
                                       PipelineEntry*     out_entry = nullptr);

private:
    struct WeightSlot {
        std::string              name;
        std::string              pattern;
        std::string              resolved_path;
        std::string              cfg_key;
        std::string              lora_pattern;
        std::string              resolved_lora_path;
        float                    lora_strength = 1.0f;
        bool                     is_optional   = false;
        bool                     on_demand     = false;
        int                      max_ctx       = 0;
        std::unique_ptr<Backend> backend;
        ModelConfig              cfg;
        VocabData                vocab;
        TensorShapeMap           shapes;
        bool                     loaded        = false;
    };

    struct ModuleSlot {
        std::string                 name;
        std::string                 import_alias;
        std::string                 import_path;
        std::string                 sub_source;
        std::string                 sub_base_dir;
        oom::OomModule              sub_ast;
        std::string                 weights_handle;
        bool                        slice_last_token = false;
        ModelConfig                 cfg_overrides;
        CompiledIR                  compiled;
        bool                        compiled_ready   = false;
        std::vector<std::string>    param_names;
        std::vector<DType>          param_dtypes;
        int                         num_outputs      = 1;
    };

    struct CodecSlot {
        std::string                    alias;
        std::string                    spec;
        CodecPluginInfo                info;
        std::unique_ptr<CodecInstance> instance;
    };

    bool ensure_weights_loaded(WeightSlot& ws, std::string* out_err);
    bool unload_weights(const std::string& name);
    bool ensure_module_compiled(ModuleSlot& ms, std::string* out_err);
    bool resolve_glob_in_root(const std::string& pattern, std::string& out_path) const;

    mutable std::mutex                                 run_mu_;
    bool                                               initialized_ = false;
    std::string                                        source_;
    std::string                                        source_path_;
    std::string                                        base_dir_;
    std::string                                        bundle_root_;
    std::string                                        preferred_backend_;
    std::string                                        active_backend_name_;
    ModelConfig                                        overrides_cfg_;
    oom::OomModule                                     mod_;
    std::string                                        pipeline_name_;
    std::string                                        service_kind_;
    std::string                                        endpoint_;
    std::unordered_map<std::string, WeightSlot>        weights_;
    std::vector<std::string>                           weights_order_;
    std::unordered_map<std::string, ModuleSlot>        modules_;
    std::unordered_map<std::string, CodecSlot>         codecs_;
    std::unordered_map<std::string, const oom::HelperFn*> helpers_;
    std::unordered_map<std::string, PipelineValue>     memo_cache_;
    std::vector<std::string>                           memo_order_;
};

} // namespace llmoo
