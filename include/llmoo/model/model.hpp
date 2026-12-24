#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/string.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/ir/shared_prefix.hpp"
#include "llmoo/model/tokenizer.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace llmoo {

#define LLMOO_HAS_PREAD_INIT 1

// Process-wide server auto-proxy control (transparently reuses a running llmoo_server daemon).
// On Emscripten WASM these are lightweight no-ops and local execution is always used.
void        set_in_server_process(bool in_server) noexcept;
bool        is_in_server_process() noexcept;
void        set_disable_server_proxy(bool disable) noexcept;
bool        is_server_proxy_disabled() noexcept;
void        set_thread_disable_server_proxy(bool disable) noexcept;
void        set_server_proxy_url(const std::string& url);
std::string get_server_proxy_url();

struct GenerateOptions {
    float                    temperature    = 0.0f;
    float                    top_p          = 1.0f;
    int                      max_new_tokens = 256;
    std::vector<std::string> stop_sequences;
    uint64_t                 seed           = 0;
};

struct GenerateStats {
    int         prompt_tokens     = 0;
    int         completion_tokens = 0;
    double      prefill_ms        = 0.0;
    double      decode_ms         = 0.0;
    std::string finish_reason     = "stop"; // "stop" | "length"
};

using TokenStreamCallback = std::function<bool(const std::string& delta, int32_t token_id)>;

struct SharedPrefixOutput {
    std::vector<std::string>          texts;
    std::vector<std::vector<int32_t>> token_ids;
    std::vector<std::string>          finish_reasons;
    Backend::SharedPrefixResult       stats;
    CompiledSharedPrefixIR            compiled_sp;
};

class Model {
public:
    Model();
    explicit Model(std::unique_ptr<Backend> custom_backend);
    ~Model();

    void set_backend(std::unique_ptr<Backend> custom_backend);
    const std::string& last_error() const noexcept { return last_error_; }

    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;

    // 1. 加载已有 GGUF/Safetensors/Llama2C/LlmooNative 模型（推理/评估路径）；若 custom_ir.ops 为空则优先加载 <model_dir>/model.oom 或内置 .oom 架构脚本
    bool init(const char* gguf_path, int max_ctx = 512, const ModelIR& custom_ir = {});

    // 1b. 使用外部 .oom 模型描述脚本初始化已有权重模型（热覆盖内置架构定义）
    bool init_from_oom(const char* model_path, const char* oom_path, int max_ctx = 512);

    // 1c. 从纯内存缓冲区加载任意支持格式模型（GGUF/Safetensors/Llama2C/LlmooNative），零 POSIX 文件 I/O（兼容 Browser WASM）
    bool init_from_memory(const uint8_t*     data,
                          size_t             size,
                          const std::string& oom_source = "",
                          int                max_ctx    = 512,
                          const uint8_t*     tok_data   = nullptr,
                          size_t             tok_size   = 0,
                          const std::string& hint_path  = "");

    // 1d. 零重复拷贝流式 pread 加载（支持浏览器 File.slice / VFS 零全文件缓冲直接流式上传 GPU）
    bool init_from_pread(const io::PreadFn& pread,
                         size_t             total_size,
                         const std::string& oom_source = "",
                         int                max_ctx    = 512,
                         const uint8_t*     tok_data   = nullptr,
                         size_t             tok_size   = 0,
                         const std::string& hint_path  = "");

    // 2. 训练/持久化模型生命周期初始化：
    //    - model_path 已存在：按 backup_policy 备份，加载权重与配置并写回 cfg；
    //    - model_path 不存在：依据 cfg 与 spec 随机初始化权重并新建模型文件；
    //    - 两种路径均严格校验 cfg、spec 与架构 IR 的完整性与维度一致性，缺项或冲突即报错。
    bool init(ModelConfig&       cfg,
              const ModelSpec&   spec,
              const std::string& model_path,
              BackupPolicy       backup_policy = {},
              uint64_t           seed          = 42,
              const ModelIR&     custom_ir     = {});

    // 3. 纯内存创建空模型（不落盘，便于轻量单测与实验）
    bool init_empty(const ModelConfig& cfg,
                    const ModelSpec&   spec,
                    uint64_t           seed      = 42,
                    const ModelIR&     custom_ir = {});

    // 3b. 直接基于 .oom 的 `fn arch` 权重声明创建空模型（无需另写 ModelSpec）
    bool init_empty(const ModelConfig& cfg,
                    uint64_t           seed     = 42,
                    const std::string& oom_path = "");

    // 4. 保存当前模型权重、词表与动态配置到任意支持格式文件或内存
    bool save(const char* path, io::ModelFileFormat fmt = io::ModelFileFormat::Auto) const;
    bool save_to_memory(io::ModelFileFormat   fmt,
                        std::vector<uint8_t>& out_bytes,
                        std::string*          out_err = nullptr) const;
    bool save_gguf(const char* gguf_path) const;

    void set_generation_params(float temperature, int max_new_tokens);
    void set_mtp_enabled(bool enabled, int n_drafts = 0);
    void set_kv_cache_dir(const std::string& dir);
    const std::string& kv_cache_dir() const noexcept { return kv_cache_dir_; }
    void release_unused_cache();

    // Transparent llmoo_server remote-proxy inspection
    bool        is_remote_proxied() const noexcept;
    bool        remote_reused() const noexcept;
    std::string remote_session_id() const;
    std::string remote_model_id() const;

#ifdef LLMOO_HAS_SERVING_SCHEDULE
    bool has_serving_schedule() const noexcept {
        return compiled_.serving_schedule.enabled && compiled_.serving_schedule.ragged_batch;
    }
    bool execute_ragged_paged(const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) {
        if (!backend_) return false;
        return backend_->execute_ragged_paged(compiled_, env, pool, out_seq_last_logits);
    }
#endif

    const ModelConfig&    config() const noexcept { return cfg_; }
    const CompiledIR&     compiled_ir() const noexcept { return compiled_; }
    const TensorShapeMap& weight_shapes() const noexcept { return weight_shapes_; }
    HardwareSpec          hardware_spec() const { return backend_ ? backend_->hardware_spec() : HardwareSpec{}; }
    ModelTrafficStats     compute_roofline(int prefill_len = 512, int decode_ctx = 64) const {
        return compute_physical_wall(compiled_, cfg_, weight_shapes_, hardware_spec(), prefill_len, decode_ctx);
    }
    const char*        backend_name() const noexcept;
    bool               has_mtp() const noexcept;
    Backend::MtpStats  mtp_stats() const noexcept { return backend_ ? backend_->mtp_stats() : Backend::MtpStats{}; }
    void               reset_mtp_stats() noexcept { if (backend_) backend_->reset_mtp_stats(); }

    // 词表编解码（支持英文、数字、标点与 UTF-8 中文）
    const ByteBpeTokenizer& tokenizer() const noexcept { return tokenizer_; }
    std::vector<int32_t> encode(const String& text) const;
    String               decode_token(int32_t token_id) const;
    int                  vocab_size() const noexcept;
    bool                 is_stop_token(int32_t token_id) const noexcept;
    std::vector<std::string> llm_end_flags() const;

    // 清空/回滚持久化缓存
    void reset_caches();
    void reset_kv() { reset_caches(); } // 兼容别名
    void truncate_caches(int n_past);
    bool supports_prefix_truncate() const noexcept { return !backend_ || backend_->supports_prefix_truncate(); }

    // LLM 推理前向与结构化编辑加速兼容接口
    bool forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits);
    bool forward_tokens_greedy(const std::vector<int32_t>& tokens, int n_past, int32_t& out_next_token);
    bool decode_greedy_steps(int32_t first_token, int n_past, int n_steps, bool stop_on_eos, std::vector<int32_t>& out_tokens);
    bool prefill_fast_forward(const std::vector<int32_t>& forced_tokens, int n_past, std::vector<float>& out_logits);
    bool verify_draft_tokens(int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits = nullptr);
    void generate(const String& prompt, String& output, std::vector<int32_t>* out_tokens = nullptr);
    GenerateStats generate_stream(const String&              prompt,
                                  const GenerateOptions&     opts,
                                  const TokenStreamCallback& on_token);

    // 同头多请求（Shared-Prefix Multi-Request）IR 编译与批量推理
    bool compile_shared_prefix(int                     batch_size,
                               int                     prefix_len,
                               int                     suffix_capacity,
                               CompiledSharedPrefixIR& out_compiled,
                               std::string*            out_error = nullptr) const;
    bool generate_shared_prefix(const String&              prefix,
                                const std::vector<String>& suffixes,
                                const GenerateOptions&     opts,
                                SharedPrefixOutput&        out_output);

    // 连续特征前向（分类/回归模型）
    bool forward_batch(const std::vector<float>& inputs, int batch_size, std::vector<float>& out_logits);
    int32_t predict_class(const std::vector<float>& single_input);

    // 训练与评估
    bool train_step(const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics);

    bool train_step_tokens(const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f);

    bool train_step_mse(const std::vector<float>& inputs,
                        const std::vector<float>& targets,
                        int                       batch_size,
                        const TrainConfig&        train_cfg,
                        TrainMetrics&             out_metrics,
                        float                     max_grad_norm = 0.0f);

    bool evaluate(const DatasetView& dataset, int batch_size, TrainMetrics& out_metrics);

    bool train(const DatasetView& train_data,
               const TrainConfig& train_cfg,
               const DatasetView* val_data = nullptr,
               EpochCallback      on_epoch = nullptr);

private:
    struct RemoteProxyState;
    std::unique_ptr<Backend>          backend_;
    std::unique_ptr<RemoteProxyState> remote_;
    bool                     force_local_backend_ = false;
    std::string              last_error_;
    ModelConfig              cfg_;
    VocabData                vocab_;
    ByteBpeTokenizer         tokenizer_;
    TensorShapeMap           weight_shapes_;
    CompiledIR               compiled_;
    float                    temperature_    = 0.0f;
    int                      max_new_tokens_ = 64;
    bool                     mtp_enabled_    = false;
    int                      mtp_n_drafts_   = 0;
    std::string              model_path_;
    BackupPolicy             backup_policy_  = {};
    std::string              kv_cache_dir_;
    bool                     kv_cache_scanned_ = false;
    struct KvCacheEntry {
        std::vector<int32_t> tokens;
        std::string          path;
        uint64_t             last_used = 0;
    };
    std::vector<KvCacheEntry> kv_cache_entries_;
    uint64_t                  kv_cache_tick_ = 0;

    void    ensure_local_backend();
    void    apply_ir_llm_end_flags(const ModelIR& ir);
    bool    try_init_remote(const char* model_path, const char* oom_path, int max_ctx);
    int32_t sample_greedy(const std::vector<float>& logits) const;
    bool    save_no_backup(const char* path, io::ModelFileFormat fmt) const;
};

// 顶层流式推理接口: String("prompt") >> model >> output;
struct GeneratePipe {
    const String& prompt;
    Model&        model;
};

inline GeneratePipe operator>>(const String& prompt, Model& model) {
    return GeneratePipe{prompt, model};
}

inline String& operator>>(const GeneratePipe& pipe, String& output) {
    pipe.model.generate(pipe.prompt, output);
    return output;
}

} // namespace llmoo
