// FILE_PATH: /home/fakename/workspace/llmoo/src/model/model.cpp
#include "llmoo/model/model.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/registry.hpp"
#if !defined(__EMSCRIPTEN__)
#include "llmoo/ir/kernel_tuner.hpp"
#endif
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
#include "llmoo/server/remote_client.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_map>

namespace llmoo {

namespace {

// Pass 7（编译期底层算子选择）：依据本机实测调优缓存为执行计划写入 kernel_choices；
// 后端未声明 kernel_catalog、LLMOO_AUTOTUNE=0 或缓存缺失且不可调优时为 no-op（沿用后端默认启发式）。
void apply_model_kernel_selection(Backend& backend, CompiledIR& compiled) {
#if !defined(__EMSCRIPTEN__)
    (void)apply_kernel_selection(backend, compiled);
#else
    (void)backend;
    (void)compiled;
#endif
}

std::atomic<bool> g_in_server_process{false};
std::atomic<bool> g_disable_server_proxy{false};
thread_local bool tl_disable_server_proxy = false;
std::mutex        g_proxy_url_mu;
std::string       g_proxy_url_override;

#ifndef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
// Standalone Wave-1 fallback: strip `#` line comments & `#!` shebangs outside strings and `/* ... */`
// so `.oom` scripts with `#!llmoo` / `#` comments compile cleanly before sibling `oom-cli-shebang` merges.
std::string strip_hash_comments_compat(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str     = false;
    bool in_block   = false;
    bool in_line_sl = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c    = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_line_sl) {
            out.push_back(c);
            if (c == '\n') in_line_sl = false;
            continue;
        }
        if (in_block) {
            out.push_back(c);
            if (c == '*' && next == '/') {
                out.push_back('/');
                ++i;
                in_block = false;
            }
            continue;
        }
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(src[++i]);
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
        } else if (c == '/' && next == '/') {
            in_line_sl = true;
            out.push_back(c);
            out.push_back(next);
            ++i;
        } else if (c == '/' && next == '*') {
            in_block = true;
            out.push_back(c);
            out.push_back(next);
            ++i;
        } else if (c == '#') {
            // Convert '#' line comment (including '#!' shebang) to spaces up to '\n' to preserve line numbers
            while (i < src.size() && src[i] != '\n') {
                out.push_back(' ');
                ++i;
            }
            if (i < src.size() && src[i] == '\n') out.push_back('\n');
        } else {
            out.push_back(c);
        }
    }
    return out;
}
#endif

} // namespace

void set_in_server_process(bool in_server) noexcept {
    g_in_server_process.store(in_server, std::memory_order_relaxed);
}

bool is_in_server_process() noexcept {
    return g_in_server_process.load(std::memory_order_relaxed);
}

void set_disable_server_proxy(bool disable) noexcept {
    g_disable_server_proxy.store(disable, std::memory_order_relaxed);
}

void set_thread_disable_server_proxy(bool disable) noexcept {
    tl_disable_server_proxy = disable;
}

bool is_server_proxy_disabled() noexcept {
    if (tl_disable_server_proxy) return true;
    if (g_disable_server_proxy.load(std::memory_order_relaxed)) return true;
    if (const char* env = std::getenv("LLMOO_NO_SERVER_PROXY")) {
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0) {
            return true;
        }
    }
    return false;
}

void set_server_proxy_url(const std::string& url) {
    std::lock_guard<std::mutex> lk(g_proxy_url_mu);
    g_proxy_url_override = url;
}

std::string get_server_proxy_url() {
    std::lock_guard<std::mutex> lk(g_proxy_url_mu);
    return g_proxy_url_override;
}

struct Model::RemoteProxyState {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    RemoteModelClient client;
#endif
};

namespace {

std::string resolve_backup_path(const std::string&  base_path,
                                const BackupPolicy& policy,
                                int                 epoch,
                                const char*         tag,
                                io::ModelFileFormat fmt = io::ModelFileFormat::Auto) {
    std::filesystem::path bp(base_path);
    if (policy.filename_fn) {
        std::string custom = policy.filename_fn(epoch);
        if (!custom.empty()) {
            std::filesystem::path cp(custom);
            if (cp.is_absolute() || cp.has_parent_path()) {
                return cp.string();
            }
            if (!bp.parent_path().empty()) {
                return (bp.parent_path() / cp).string();
            }
            return cp.string();
        }
    }

    const std::string ext = (fmt != io::ModelFileFormat::Auto)
                                ? std::string(io::model_format_extension(fmt))
                                : (bp.has_extension() ? bp.extension().string() : std::string(".gguf"));
    const std::string stem = (bp.parent_path() / bp.stem()).string();
    if (tag && std::string(tag) == "best") {
        return stem + ".best" + ext;
    }
    if (tag && std::string(tag) == "latest") {
        return stem + ".latest" + ext;
    }
    if (tag && std::string(tag) == "epoch") {
        return stem + ".epoch" + std::to_string(epoch) + ext;
    }
    return base_path + ".bak";
}

bool load_path_into_backend(Backend&        backend,
                            const char*     path,
                            int             max_ctx,
                            ModelConfig&    out_cfg,
                            VocabData&      out_vocab,
                            TensorShapeMap& out_weight_shapes,
                            std::string*    out_err = nullptr) {
    if (!path || path[0] == '\0') {
        if (out_err) *out_err = "Model path is empty";
        return false;
    }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        if (backend.load_gguf(path, max_ctx, out_cfg, out_vocab, out_weight_shapes)) {
            return true;
        }
        io::ParsedModel parsed;
        std::string err;
        if (!io::load_model_file(path, max_ctx, parsed, &err)) {
            std::string msg = std::string("Failed to load model directory '") + path + "': " + err;
            std::fprintf(stderr, "[llmoo] %s\n", msg.c_str());
            if (out_err) *out_err = std::move(msg);
            return false;
        }
        if (!backend.load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes)) {
            std::string msg = std::string("Backend '") + backend.name() + "' failed to load parsed model directory '" + path + "'";
            std::fprintf(stderr, "[llmoo] %s\n", msg.c_str());
            if (out_err) *out_err = std::move(msg);
            return false;
        }
        return true;
    }

    bool tried_direct = false;
    if (std::filesystem::exists(path, ec)) {
        tried_direct = true;
        if (backend.load_gguf(path, max_ctx, out_cfg, out_vocab, out_weight_shapes)) {
            return true;
        }
    }

    io::ParsedModel parsed;
    std::string io_err;
    if (!io::load_model_file(path, max_ctx, parsed, &io_err)) {
        std::string msg = std::string("Failed to load model file '") + path + "': " + io_err;
        std::fprintf(stderr, "[llmoo] %s\n", msg.c_str());
        if (out_err) *out_err = std::move(msg);
        return false;
    }
    if (backend.load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes)) {
        return true;
    }
    if (!tried_direct && parsed.format == io::ModelFileFormat::GGUF) {
        if (backend.load_gguf(path, max_ctx, out_cfg, out_vocab, out_weight_shapes)) {
            return true;
        }
    }
    std::string msg = std::string("Backend '") + backend.name() + "' failed to load parsed " +
                      io::model_format_name(parsed.format) + " model '" + path + "'";
    std::fprintf(stderr, "[llmoo] %s\n", msg.c_str());
    if (out_err) *out_err = std::move(msg);
    return false;
}

bool apply_backup_policy(const std::string& path, const BackupPolicy& policy, std::string* out_err = nullptr) {
    if (!policy.enabled() || path.empty()) return true;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return true;

    std::string bak_path = resolve_backup_path(path, policy, 0, "bak");
    if (bak_path == path) {
        bak_path = path + ".bak";
    }
    std::filesystem::path bak_p(bak_path);
    if (bak_p.has_parent_path() && !bak_p.parent_path().empty()) {
        std::filesystem::create_directories(bak_p.parent_path(), ec);
    }

    std::filesystem::copy_file(path, bak_path, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        if (out_err) *out_err = "Failed to backup '" + path + "' to '" + bak_path + "': " + ec.message();
        return false;
    }
    return true;
}

bool resolve_model_spec(const ModelConfig&      cfg,
                        const ModelSpec&        spec,
                        std::vector<ParamSpec>& out_params,
                        std::string&            out_err) {
    out_params.clear();
    out_params.reserve(spec.size());
    std::unordered_map<std::string, bool> seen;
    for (const auto& desc : spec) {
        if (desc.name.empty()) {
            out_err = "ModelSpec contains a parameter with empty name";
            return false;
        }
        if (seen.count(desc.name)) {
            out_err = "Duplicate parameter in ModelSpec: '" + desc.name + "'";
            return false;
        }
        seen[desc.name] = true;
        if (desc.shape_keys.empty()) {
            out_err = "Parameter '" + desc.name + "' has empty shape_keys";
            return false;
        }
        std::vector<int64_t> resolved_shape;
        resolved_shape.reserve(desc.shape_keys.size());
        for (const auto& key : desc.shape_keys) {
            int64_t dim = 0;
            if (!cfg.try_get<int64_t>(key, dim) || dim <= 0) {
                out_err = "Missing or invalid config key '" + key +
                          "' required by parameter '" + desc.name + "'";
                return false;
            }
            resolved_shape.push_back(dim);
        }
        out_params.push_back(ParamSpec{
            desc.name,
            std::move(resolved_shape),
            desc.dtype,
            desc.init,
            desc.trainable,
        });
    }
    return true;
}

bool shapes_compatible(const std::vector<int64_t>& actual, const std::vector<int64_t>& expected) {
    if (expected.size() == 1) {
        if (actual.size() == 1) return actual[0] == expected[0];
        if (actual.size() == 2) return actual[0] == expected[0] && actual[1] == 1;
        return false;
    }
    if (actual.size() != expected.size()) return false;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) return false;
    }
    return true;
}

bool validate_ir_and_spec(const ModelIR&                ir,
                          const std::vector<ParamSpec>& params,
                          const TensorShapeMap*         loaded_shapes,
                          std::string&                  out_err) {
    std::unordered_map<std::string, const ParamSpec*> spec_map;
    spec_map.reserve(params.size());
    for (const auto& p : params) {
        spec_map[p.name] = &p;
    }

    auto require_param = [&](const std::string& pname, const char* role) -> bool {
        if (pname.empty()) return true;
        if (spec_map.find(pname) == spec_map.end()) {
            out_err = std::string("Architecture IR requires ") + role + " '" + pname +
                      "' which is missing from ModelSpec";
            return false;
        }
        return true;
    };

    for (const auto& node : ir.ops) {
        switch (node.op) {
            case OpType::EMBEDDING:
            case OpType::LINEAR:
            case OpType::RMS_NORM:
            case OpType::LAYER_NORM:
            case OpType::SCALE:
            case OpType::ROPE_NEOX:
                if (!require_param(node.weight, "weight")) return false;
                if (node.op == OpType::LINEAR || node.op == OpType::LAYER_NORM) {
                    if (!require_param(node.bias, "bias")) return false;
                }
                break;
            default:
                break;
        }
    }

    if (loaded_shapes) {
        for (const auto& p : params) {
            auto it = loaded_shapes->find(p.name);
            if (it == loaded_shapes->end()) {
                out_err = "Model file is missing parameter '" + p.name + "' declared in ModelSpec";
                return false;
            }
            if (!shapes_compatible(it->second.dims, p.shape)) {
                out_err = "Parameter '" + p.name + "' shape mismatch between model file and ModelConfig/ModelSpec";
                return false;
            }
        }
    }
    return true;
}

void append_unique_stop_flags(std::vector<std::string>& dst, const std::vector<std::string>& src) {
    for (const auto& s : src) {
        if (!s.empty() && std::find(dst.begin(), dst.end(), s) == dst.end()) {
            dst.push_back(s);
        }
    }
}

size_t find_earliest_stop_pos(const std::string& text, const std::vector<std::string>& stops) {
    size_t best_pos = std::string::npos;
    for (const auto& st : stops) {
        if (st.empty()) continue;
        const size_t pos = text.find(st);
        if (pos != std::string::npos && (best_pos == std::string::npos || pos < best_pos)) {
            best_pos = pos;
        }
    }
    return best_pos;
}

// Compute the exact minimum tail length in `buf` that is a proper prefix of any stop sequence in `stops`.
// Guarantees zero stop-flag leakage during streaming while adding zero latency to non-matching text.
size_t compute_stop_holdback(const std::string& buf, const std::vector<std::string>& stops) {
    size_t hold = 0;
    const size_t n = buf.size();
    for (const auto& st : stops) {
        if (st.size() <= 1) continue;
        const size_t max_k = std::min(n, st.size() - 1);
        for (size_t k = max_k; k > hold; --k) {
            if (buf.compare(n - k, k, st, 0, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

} // namespace

Model::Model() {
#if defined(__EMSCRIPTEN__) || !defined(LLMOO_HAS_SERVER_POOL)
    backend_ = create_backend();
#endif
}

Model::Model(std::unique_ptr<Backend> custom_backend) {
    set_backend(std::move(custom_backend));
}

Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

void Model::set_backend(std::unique_ptr<Backend> custom_backend) {
    remote_.reset();
    backend_             = std::move(custom_backend);
    force_local_backend_ = (backend_ != nullptr);
    if (backend_ && mtp_enabled_) {
        backend_->set_mtp_config(mtp_enabled_, mtp_n_drafts_);
    }
}

void Model::ensure_local_backend() {
    if (!backend_) {
        backend_ = create_backend();
        if (backend_ && mtp_enabled_) {
            backend_->set_mtp_config(mtp_enabled_, mtp_n_drafts_);
        }
    }
}

void Model::apply_ir_llm_end_flags(const ModelIR& ir) {
    std::vector<std::string> flags;
    if (!ir.llm_end_flags.empty()) {
        append_unique_stop_flags(flags, ir.llm_end_flags);
        cfg_.set("llm_end_flags", flags);
    } else {
        append_unique_stop_flags(flags, cfg_.get_str_vec("llm_end_flags"));
    }
    if (flags.empty()) return;

    const int n_vocab = cfg_.get_int("n_vocab", static_cast<int>(vocab_.tokens.size()));
    std::vector<int> eos_ids = cfg_.get_int_vec("eos_ids");
    const int base_eos = cfg_.get_int("eos_id", -1);
    if (base_eos >= 0 && (n_vocab <= 0 || base_eos < n_vocab) &&
        std::find(eos_ids.begin(), eos_ids.end(), base_eos) == eos_ids.end()) {
        eos_ids.push_back(base_eos);
    }

    bool added_any = false;
    for (const auto& s : flags) {
        int32_t matched_id = -1;

        // 1. Exact match in raw vocab_.tokens (e.g. "<end_of_turn>" -> 106 in Gemma 3, "<|im_end|>" -> 151645 in Qwen)
        for (size_t i = 0; i < vocab_.tokens.size(); ++i) {
            if (vocab_.tokens[i] == s) {
                matched_id = static_cast<int32_t>(i);
                break;
            }
        }

        // 2. Exact match in tokenizer special/vocab tables (covers tiktoken & HF tokenizer.json)
        if (matched_id < 0 && !tokenizer_.empty()) {
            matched_id = tokenizer_.find_exact_token_id(s);
        }

        // 3. Single-token exact roundtrip via tokenizer_.encode(s, false)
        if (matched_id < 0 && !tokenizer_.empty()) {
            const auto ids = tokenizer_.encode(String(s), /*add_bos=*/false);
            if (ids.size() == 1 && ids[0] >= 0) {
                const String rt = tokenizer_.decode_token(ids[0]);
                if (std::string(rt.c_str(), rt.size()) == s) {
                    matched_id = ids[0];
                }
            }
        }

        if (matched_id >= 0 && (n_vocab <= 0 || matched_id < n_vocab)) {
            if (std::find(eos_ids.begin(), eos_ids.end(), matched_id) == eos_ids.end()) {
                eos_ids.push_back(matched_id);
                added_any = true;
            }
        }
    }

    if (added_any || (!eos_ids.empty() && !cfg_.has("eos_ids"))) {
        cfg_.set("eos_ids", eos_ids);
    }
}

std::vector<std::string> Model::llm_end_flags() const {
    std::vector<std::string> out;
    append_unique_stop_flags(out, compiled_.ir.llm_end_flags);
    append_unique_stop_flags(out, cfg_.get_str_vec("llm_end_flags"));
    return out;
}

bool Model::try_init_remote(const char* model_path, const char* oom_path, int max_ctx) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (force_local_backend_) return false;
    if (!model_path || model_path[0] == '\0') return false;
    if (is_in_server_process() || is_server_proxy_disabled()) return false;
    const std::string srv_url = discover_running_server_url();
    if (srv_url.empty()) return false;

    auto state = std::make_unique<RemoteProxyState>();
    ModelConfig remote_cfg;
    std::string err;
    if (!state->client.acquire(srv_url,
                               model_path,
                               oom_path ? std::string(oom_path) : std::string(),
                               max_ctx,
                               mtp_enabled_,
                               mtp_n_drafts_,
                               remote_cfg,
                               &err)) {
        return false;
    }

    // Zero local GPU VRAM: drop any local backend and hold only the remote session handle
    backend_.reset();
    remote_        = std::move(state);
    cfg_           = std::move(remote_cfg);
    weight_shapes_.clear();
    vocab_         = VocabData{};
    model_path_    = model_path;
    backup_policy_ = BackupPolicy::none();
    return true;
#else
    (void)model_path;
    (void)oom_path;
    (void)max_ctx;
    return false;
#endif
}

void Model::release_unused_cache() {
    if (backend_) backend_->release_unused_cache();
}

bool Model::is_remote_proxied() const noexcept {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    return remote_ && remote_->client.is_connected();
#else
    return false;
#endif
}

bool Model::remote_reused() const noexcept {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    return remote_ && remote_->client.reused();
#else
    return false;
#endif
}

std::string Model::remote_session_id() const {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    return remote_ ? remote_->client.session_id() : std::string();
#else
    return {};
#endif
}

std::string Model::remote_model_id() const {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    return remote_ ? remote_->client.model_id() : std::string();
#else
    return {};
#endif
}

const char* Model::backend_name() const noexcept {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        return remote_->client.backend_name().c_str();
    }
#endif
    return backend_ ? backend_->name() : "NONE";
}

bool Model::has_mtp() const noexcept {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        return remote_->client.has_mtp();
    }
#endif
    return backend_ && backend_->has_mtp();
}

bool Model::init(const char* gguf_path, int max_ctx, const ModelIR& custom_ir) {
    last_error_.clear();
    remote_.reset();
    weight_shapes_.clear();
    cfg_.clear();
    vocab_         = VocabData{};
    model_path_    = gguf_path ? std::string(gguf_path) : std::string();
    backup_policy_ = BackupPolicy::none();

    if (custom_ir.ops.empty() && try_init_remote(gguf_path, nullptr, max_ctx)) {
        return true;
    }

    ensure_local_backend();
    if (!backend_) {
        last_error_ = "No active compute backend";
        return false;
    }
    if (!load_path_into_backend(*backend_, gguf_path, max_ctx, cfg_, vocab_, weight_shapes_, &last_error_)) {
        return false;
    }
    std::error_code tok_ec;
    if (gguf_path && std::filesystem::is_directory(gguf_path, tok_ec) &&
        (tokenizer_.load_tiktoken(gguf_path) || tokenizer_.load_hf_tokenizer_json(gguf_path))) {
        // 已直接加载目录内的 tiktoken.model 或 HuggingFace tokenizer.json
    } else if (vocab_.tokens.empty() && gguf_path &&
               !std::filesystem::path(gguf_path).parent_path().empty() &&
               tokenizer_.load_hf_tokenizer_json(std::filesystem::path(gguf_path).parent_path().string())) {
        // 已加载同目录 HuggingFace tokenizer.json
    } else {
        tokenizer_.init(vocab_);
    }

    ModelIR ir;
    if (!custom_ir.ops.empty()) {
        ir = custom_ir;
    } else {
        std::error_code ec;
        bool loaded_local_oom = false;
        if (gguf_path && std::filesystem::is_directory(gguf_path, ec)) {
            std::filesystem::path local_oom = std::filesystem::path(gguf_path) / "model.oom";
            if (std::filesystem::exists(local_oom, ec)) {
                std::string oom_err;
                if (!oom::compile_oom_file_to_ir(local_oom.string(), cfg_, weight_shapes_, ir, &oom_err)) {
                    last_error_ = "Failed to compile " + local_oom.string() + ": " + oom_err;
                    std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
                    return false;
                }
                loaded_local_oom = true;
            }
        }
        if (!loaded_local_oom && !ArchRegistry::instance().build(cfg_.arch, cfg_, weight_shapes_, ir)) {
            last_error_ = "Unregistered arch '" + cfg_.arch + "' and no custom IR provided";
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
    }

    apply_ir_llm_end_flags(ir);

    std::string err;
    const TargetCapabilities caps = backend_->capabilities();
    if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
        last_error_ = "IR compile failed: " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    apply_model_kernel_selection(*backend_, compiled_);
    if (!backend_->init_caches(compiled_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
        return false;
    }
    return true;
}

bool Model::init_from_oom(const char* model_path, const char* oom_path, int max_ctx) {
    last_error_.clear();
    if (!model_path || !oom_path) {
        last_error_ = "init_from_oom requires non-null model_path and oom_path";
        return false;
    }
    remote_.reset();
    weight_shapes_.clear();
    cfg_.clear();
    vocab_         = VocabData{};
    model_path_    = std::string(model_path);
    backup_policy_ = BackupPolicy::none();

    if (try_init_remote(model_path, oom_path, max_ctx)) {
        return true;
    }

    ensure_local_backend();
    if (!backend_) {
        last_error_ = "No active compute backend";
        return false;
    }
    // Extract `.oom`-schema-driven WeightLoadHints so Safetensors loading needs zero model-specific C++ heuristics
    {
        std::ifstream oifs(oom_path, std::ios::binary);
        if (oifs.is_open()) {
            std::ostringstream oss;
            oss << oifs.rdbuf();
            io::WeightLoadHints hints;
            const std::string base_dir = std::filesystem::path(oom_path).parent_path().string();
            if (oom::extract_weight_load_hints_from_source(oss.str(), base_dir, hints) && !hints.empty()) {
                nlohmann::json opt = {{"weight_load_hints", hints.to_json()}};
                backend_->set_runtime_schedule_json(opt.dump());
            }
        }
    }
    if (!load_path_into_backend(*backend_, model_path, max_ctx, cfg_, vocab_, weight_shapes_, &last_error_)) {
        return false;
    }
    std::error_code tok_ec;
    if (std::filesystem::is_directory(model_path, tok_ec) &&
        (tokenizer_.load_tiktoken(model_path) || tokenizer_.load_hf_tokenizer_json(model_path))) {
        // loaded tiktoken.model or HF tokenizer.json
    } else if (vocab_.tokens.empty() &&
               !std::filesystem::path(model_path).parent_path().empty() &&
               tokenizer_.load_hf_tokenizer_json(std::filesystem::path(model_path).parent_path().string())) {
        // loaded sibling HF tokenizer.json
    } else {
        tokenizer_.init(vocab_);
    }

    ModelIR ir;
    std::string err;
#ifdef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    if (!oom::compile_oom_file_to_ir(oom_path, cfg_, weight_shapes_, ir, &err)) {
        last_error_ = std::string("Failed to compile .oom script '") + oom_path + "': " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
#else
    {
        std::ifstream ifs(oom_path);
        if (!ifs.is_open()) {
            last_error_ = std::string("Failed to open .oom script '") + oom_path + "'";
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string cleaned = strip_hash_comments_compat(oss.str());
        const std::string base_dir = std::filesystem::path(oom_path).parent_path().string();
        if (!oom::compile_oom_to_ir(cleaned, cfg_, weight_shapes_, ir, &err, base_dir)) {
            last_error_ = std::string("Failed to compile .oom script '") + oom_path + "': " + err;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
    }
#endif

    apply_ir_llm_end_flags(ir);

    const TargetCapabilities caps = backend_->capabilities();
    if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
        last_error_ = "IR compile failed: " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    apply_model_kernel_selection(*backend_, compiled_);
    if (!backend_->init_caches(compiled_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
        return false;
    }
    return true;
}

bool Model::init_from_memory(const uint8_t*     data,
                             size_t             size,
                             const std::string& oom_source,
                             int                max_ctx,
                             const uint8_t*     tok_data,
                             size_t             tok_size,
                             const std::string& hint_path) {
    last_error_.clear();
    remote_.reset();
    ensure_local_backend();
    if (!backend_) {
        last_error_ = "No active compute backend";
        return false;
    }
    if (!data || size == 0) {
        last_error_ = "init_from_memory received empty model buffer";
        return false;
    }
    weight_shapes_.clear();
    cfg_.clear();
    vocab_ = VocabData{};
    model_path_.clear();
    backup_policy_ = BackupPolicy::none();

    io::ParsedModel parsed;
    std::string io_err;
    if (!io::load_model_memory(data, size, max_ctx, parsed, &io_err, tok_data, tok_size, hint_path)) {
        last_error_ = "init_from_memory parse failed: " + io_err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    if (!backend_->load_parsed_model(parsed, cfg_, vocab_, weight_shapes_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to load in-memory " +
                      io::model_format_name(parsed.format) + " model";
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    tokenizer_.init(vocab_);

    ModelIR ir;
    std::string err;
    if (!oom_source.empty()) {
        oom::OomCompileOptions copts;
        copts.apply_use     = true;
        copts.base_dir      = "arch";
        copts.source_name   = hint_path.empty() ? "<memory.oom>" : hint_path;
        copts.header_reader = [&](const std::string&, io::ParsedModel& out_meta, std::string*) -> bool {
            out_meta.format = parsed.format;
            out_meta.cfg    = parsed.cfg;
            out_meta.cfg.merge_from(cfg_, /*overwrite=*/true);
            out_meta.weight_shapes = !weight_shapes_.empty() ? weight_shapes_ : parsed.weight_shapes;
            out_meta.tensors.clear();
            if (!parsed.tensors.empty()) {
                out_meta.tensors.reserve(parsed.tensors.size());
                for (const auto& t : parsed.tensors) {
                    io::RawTensorData desc;
                    desc.name  = t.name;
                    desc.dims  = t.dims;
                    desc.dtype = t.dtype;
                    out_meta.tensors.push_back(std::move(desc));
                }
            } else {
                out_meta.tensors.reserve(out_meta.weight_shapes.size());
                for (const auto& [tname, tsh] : out_meta.weight_shapes) {
                    io::RawTensorData desc;
                    desc.name  = tname;
                    desc.dims  = tsh.dims;
                    desc.dtype = tsh.dtype;
                    out_meta.tensors.push_back(std::move(desc));
                }
            }
            return true;
        };
        if (!oom::compile_oom_to_ir_ex(oom_source, cfg_, weight_shapes_, ir, copts, &err)) {
            last_error_ = "init_from_memory .oom compile failed: " + err;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
    } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, weight_shapes_, ir)) {
        last_error_ = "Unregistered arch '" + cfg_.arch + "' in init_from_memory";
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    apply_ir_llm_end_flags(ir);

    const TargetCapabilities caps = backend_->capabilities();
    if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
        last_error_ = "IR compile failed (init_from_memory): " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    apply_model_kernel_selection(*backend_, compiled_);
    if (!backend_->init_caches(compiled_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
        return false;
    }
    return true;
}

bool Model::init_from_pread(const io::PreadFn& pread,
                            size_t             total_size,
                            const std::string& oom_source,
                            int                max_ctx,
                            const uint8_t*     tok_data,
                            size_t             tok_size,
                            const std::string& hint_path) {
    last_error_.clear();
    remote_.reset();
    ensure_local_backend();
    if (!backend_) {
        last_error_ = "No active compute backend";
        return false;
    }
    if (!pread || total_size == 0) {
        last_error_ = "init_from_pread received empty pread stream";
        return false;
    }
    weight_shapes_.clear();
    cfg_.clear();
    vocab_ = VocabData{};
    model_path_.clear();
    backup_policy_ = BackupPolicy::none();

    if (!backend_->load_pread_streaming(pread, total_size, max_ctx, cfg_, vocab_, weight_shapes_,
                                        tok_data, tok_size, hint_path)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to stream-load pread model";
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    tokenizer_.init(vocab_);

    ModelIR ir;
    std::string err;
    if (!oom_source.empty()) {
        oom::OomCompileOptions copts;
        copts.apply_use     = true;
        copts.base_dir      = "arch";
        copts.source_name   = hint_path.empty() ? "<pread.oom>" : hint_path;
        copts.header_reader = [&](const std::string&, io::ParsedModel& out_meta, std::string*) -> bool {
            out_meta.cfg           = cfg_;
            out_meta.weight_shapes = weight_shapes_;
            out_meta.tensors.clear();
            out_meta.tensors.reserve(weight_shapes_.size());
            for (const auto& [tname, tsh] : weight_shapes_) {
                io::RawTensorData desc;
                desc.name  = tname;
                desc.dims  = tsh.dims;
                desc.dtype = tsh.dtype;
                out_meta.tensors.push_back(std::move(desc));
            }
            return true;
        };
        if (!oom::compile_oom_to_ir_ex(oom_source, cfg_, weight_shapes_, ir, copts, &err)) {
            last_error_ = "init_from_pread .oom compile failed: " + err;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
    } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, weight_shapes_, ir)) {
        last_error_ = "Unregistered arch '" + cfg_.arch + "' in init_from_pread";
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    apply_ir_llm_end_flags(ir);

    const TargetCapabilities caps = backend_->capabilities();
    if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
        last_error_ = "IR compile failed (init_from_pread): " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    apply_model_kernel_selection(*backend_, compiled_);
    if (!backend_->init_caches(compiled_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
        return false;
    }
    return true;
}

bool Model::init(ModelConfig&       cfg,
                 const ModelSpec&   spec,
                 const std::string& model_path,
                 BackupPolicy       backup_policy,
                 uint64_t           seed,
                 const ModelIR&     custom_ir) {
    last_error_.clear();
    remote_.reset();
    ensure_local_backend();
    if (!backend_) {
        last_error_ = "No active compute backend";
        return false;
    }
    model_path_    = model_path;
    backup_policy_ = backup_policy;
    weight_shapes_.clear();

    std::error_code ec;
    const bool file_exists = !model_path.empty() && std::filesystem::exists(model_path, ec);

    if (file_exists) {
        // 1. 已有模型文件：按策略先备份，再从模型文件读取权重和配置到 cfg
        std::string bak_err;
        if (!apply_backup_policy(model_path, backup_policy, &bak_err)) {
            last_error_ = bak_err;
            std::fprintf(stderr, "[llmoo] %s\n", bak_err.c_str());
            return false;
        }

        ModelConfig loaded_cfg;
        const int max_ctx = cfg.get_int("n_ctx", 512);
        if (!load_path_into_backend(*backend_, model_path.c_str(), max_ctx, loaded_cfg, vocab_, weight_shapes_, &last_error_)) {
            if (last_error_.empty()) {
                last_error_ = "Failed to load existing model file: " + model_path;
            }
            std::fprintf(stderr, "[llmoo] Failed to load existing model file: %s\n", model_path.c_str());
            return false;
        }
        tokenizer_.init(vocab_);

        if (!cfg.arch.empty() && !loaded_cfg.arch.empty() && cfg.arch != loaded_cfg.arch) {
            last_error_ = "Arch mismatch: cfg.arch='" + cfg.arch + "' vs file arch='" + loaded_cfg.arch + "'";
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }

        // 将文件内读取到的配置回写至调用方的 cfg（文件配置优先）
        cfg.merge_from(loaded_cfg, /*overwrite=*/true);
        cfg_ = cfg;

        if (cfg_.arch.empty()) {
            last_error_ = "ModelConfig arch is empty after loading '" + model_path + "'";
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }

        // 2. 构建架构 IR
        ModelIR ir;
        if (!custom_ir.ops.empty()) {
            ir = custom_ir;
        } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, weight_shapes_, ir)) {
            last_error_ = "Unregistered arch '" + cfg_.arch + "'";
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }

        // 3. 校验 cfg + spec + IR + 文件权重是否缺项或维度不一致
        std::vector<ParamSpec> resolved_params;
        std::string err;
        if (!resolve_model_spec(cfg_, spec, resolved_params, err)) {
            last_error_ = "Config/Spec validation failed: " + err;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
        if (!validate_ir_and_spec(ir, resolved_params, &weight_shapes_, err)) {
            last_error_ = "IR/Spec/File validation failed: " + err;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }

        apply_ir_llm_end_flags(ir);
        cfg = cfg_;

        const TargetCapabilities caps = backend_->capabilities();
        if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
            last_error_ = "IR compile failed: " + err;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
        apply_model_kernel_selection(*backend_, compiled_);
        if (!backend_->init_caches(compiled_)) {
            last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
            return false;
        }
        return true;
    }

    // 路径不存在：必须使用 cfg 中的配置，缺项立即报错，并在初始化后新建模型文件
    if (cfg.arch.empty()) {
        last_error_ = "Cannot create new model: cfg.arch is empty";
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    cfg_ = cfg;

    std::vector<ParamSpec> resolved_params;
    std::string err;
    if (!resolve_model_spec(cfg_, spec, resolved_params, err)) {
        last_error_ = "Cannot create new model (missing config): " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    ModelIR ir;
    if (!custom_ir.ops.empty()) {
        ir = custom_ir;
    } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, ir)) {
        last_error_ = "Unregistered arch '" + cfg_.arch + "' for new model init";
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    if (!validate_ir_and_spec(ir, resolved_params, nullptr, err)) {
        last_error_ = "IR/Spec validation failed: " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    if (!backend_->init_empty(cfg_, resolved_params, seed, weight_shapes_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize empty parameters";
        return false;
    }

    apply_ir_llm_end_flags(ir);
    cfg = cfg_;

    const TargetCapabilities caps = backend_->capabilities();
    if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
        last_error_ = "IR compile failed (new model): " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }

    apply_model_kernel_selection(*backend_, compiled_);
    if (!backend_->init_caches(compiled_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
        return false;
    }

    if (!model_path.empty()) {
        std::filesystem::path p(model_path);
        if (p.has_parent_path() && !p.parent_path().empty()) {
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        if (!save_no_backup(model_path.c_str(), io::ModelFileFormat::Auto)) {
            last_error_ = "Failed to create new model file: " + model_path;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
    }
    return true;
}

bool Model::init_empty(const ModelConfig& cfg,
                       const ModelSpec&   spec,
                       uint64_t           seed,
                       const ModelIR&     custom_ir) {
    ModelConfig tmp = cfg;
    return init(tmp, spec, "", BackupPolicy::none(), seed, custom_ir);
}

bool Model::init_empty(const ModelConfig& cfg,
                       uint64_t           seed,
                       const std::string& oom_path) {
    last_error_.clear();
    remote_.reset();
    ensure_local_backend();
    if (!backend_) {
        last_error_ = "No active compute backend";
        return false;
    }
    cfg_ = cfg;
    model_path_.clear();
    backup_policy_ = BackupPolicy::none();
    weight_shapes_.clear();

    std::string src;
    std::string base_dir;
    if (!oom_path.empty()) {
        std::ifstream ifs(oom_path);
        if (!ifs.is_open()) {
            last_error_ = "Failed to open .oom file: " + oom_path;
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        src      = oss.str();
        base_dir = std::filesystem::path(oom_path).parent_path().string();
    } else {
        const std::string* reg_src = ArchRegistry::instance().get_oom_source(cfg_.arch);
        if (!reg_src) {
            last_error_ = "No .oom script registered for arch '" + cfg_.arch + "'";
            std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
            return false;
        }
        src = *reg_src;
    }

    std::vector<ParamSpec> resolved_params;
    std::string err;
    if (!oom::extract_oom_param_specs(src, cfg_, resolved_params, &err, base_dir)) {
        last_error_ = "Failed to extract ParamSpec from .oom: " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    if (!backend_->init_empty(cfg_, resolved_params, seed, weight_shapes_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize empty parameters";
        return false;
    }

    ModelIR ir;
    if (!oom::compile_oom_to_ir(src, cfg_, weight_shapes_, ir, &err, base_dir)) {
        last_error_ = "Failed to compile .oom to IR: " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    apply_ir_llm_end_flags(ir);
    const TargetCapabilities caps = backend_->capabilities();
    if (!compile_ir(ir, cfg_, weight_shapes_, caps, compiled_, &err)) {
        last_error_ = "IR compile failed: " + err;
        std::fprintf(stderr, "[llmoo] %s\n", last_error_.c_str());
        return false;
    }
    if (!backend_->init_caches(compiled_)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' failed to initialize caches";
        return false;
    }
    return true;
}

bool Model::save_to_memory(io::ModelFileFormat   fmt,
                           std::vector<uint8_t>& out_bytes,
                           std::string*          out_err) const {
    if (!backend_) {
        if (out_err) *out_err = "Model has no active backend";
        return false;
    }
    std::vector<io::ExportTensorF32> tensors;
    if (!backend_->export_weights_f32(tensors)) {
        if (out_err) *out_err = std::string("Backend '") + backend_->name() + "' failed to export F32 weights";
        return false;
    }
    return io::save_model_memory(fmt, cfg_, vocab_, tensors, out_bytes, out_err);
}

bool Model::save_no_backup(const char* path, io::ModelFileFormat fmt) const {
    if (!backend_ || !path || path[0] == '\0') return false;
    io::ModelFileFormat resolved = fmt;
    if (resolved == io::ModelFileFormat::Auto) {
        resolved = io::detect_model_format_from_path(path);
        if (resolved == io::ModelFileFormat::Auto) resolved = io::ModelFileFormat::GGUF;
    }
    std::vector<io::ExportTensorF32> tensors;
    if (backend_->export_weights_f32(tensors)) {
        std::string io_err;
        if (!io::save_model_file(path, resolved, cfg_, vocab_, tensors, &io_err)) {
            std::fprintf(stderr, "[llmoo] Failed to save %s model to '%s': %s\n",
                         io::model_format_name(resolved), path, io_err.c_str());
            return false;
        }
        return true;
    }
    if (resolved == io::ModelFileFormat::GGUF) {
        return backend_->save_gguf(path, cfg_);
    }
    std::fprintf(stderr, "[llmoo] Backend '%s' cannot export weights to format '%s'\n",
                 backend_->name(), io::model_format_name(resolved));
    return false;
}

bool Model::save(const char* path, io::ModelFileFormat fmt) const {
    if (!backend_ || !path) return false;
    std::string bak_err;
    if (!apply_backup_policy(path, backup_policy_, &bak_err)) {
        std::fprintf(stderr, "[llmoo] %s\n", bak_err.c_str());
        return false;
    }
    return save_no_backup(path, fmt);
}

bool Model::save_gguf(const char* gguf_path) const {
    return save(gguf_path, io::ModelFileFormat::GGUF);
}

void Model::set_generation_params(float temperature, int max_new_tokens) {
    temperature_    = temperature;
    max_new_tokens_ = max_new_tokens;
}

void Model::set_mtp_enabled(bool enabled, int n_drafts) {
    mtp_enabled_  = enabled;
    mtp_n_drafts_ = n_drafts;
    if (backend_) backend_->set_mtp_config(enabled, n_drafts);
}

std::vector<int32_t> Model::encode(const String& text) const {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        std::vector<int32_t> ids;
        (void)remote_->client.encode(text.c_str(), ids);
        return ids;
    }
#endif
    auto ids = tokenizer_.encode(text);
    const bool want_bos = cfg_.get_bool("tokenizer.ggml.add_bos_token", false) ||
                          (cfg_.get_int("tokenizer.ggml.add_bos_token", 0) != 0);
    if (want_bos) {
        const int bos_id = cfg_.get_int("bos_id", -1);
        if (bos_id >= 0 && !ids.empty() && ids.front() != bos_id) {
            ids.insert(ids.begin(), bos_id);
        }
    }
    return ids;
}

String Model::decode_token(int32_t token_id) const {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        std::string piece;
        if (remote_->client.decode_token(token_id, piece)) {
            return String(piece);
        }
        return String();
    }
#endif
    return tokenizer_.decode_token(token_id);
}

int Model::vocab_size() const noexcept {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected() && remote_->client.vocab_size() > 0) {
        return remote_->client.vocab_size();
    }
#endif
    int n_vocab = cfg_.get_int("n_vocab", 0);
    if (n_vocab > 0) return n_vocab;
    return static_cast<int>(vocab_.tokens.size());
}

bool Model::is_stop_token(int32_t token_id) const noexcept {
    const int eos_id = cfg_.get_int("eos_id", 151645);
    const int bos_id = cfg_.get_int("bos_id", 151643);
    if (token_id == eos_id || token_id == bos_id) return true;
    const auto eos_ids = cfg_.get_int_vec("eos_ids");
    return std::find(eos_ids.begin(), eos_ids.end(), token_id) != eos_ids.end();
}

void Model::reset_caches() {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        (void)remote_->client.reset_caches();
        return;
    }
#endif
    if (backend_) backend_->reset_caches();
}

void Model::set_kv_cache_dir(const std::string& dir) {
    kv_cache_dir_     = dir;
    kv_cache_scanned_ = false;
    kv_cache_entries_.clear();
}

void Model::truncate_caches(int n_past) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        (void)remote_->client.truncate_caches(n_past);
        return;
    }
#endif
    if (backend_) backend_->truncate_caches(n_past);
}

bool Model::forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        return remote_->client.forward_tokens(tokens, n_past, out_logits);
    }
#endif
    return backend_ && backend_->execute(compiled_, tokens, n_past, out_logits);
}

bool Model::prefill_fast_forward(const std::vector<int32_t>& forced_tokens,
                                 int                         n_past,
                                 std::vector<float>&         out_logits) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        if (forced_tokens.empty()) return false;
        return remote_->client.forward_tokens(forced_tokens, n_past, out_logits);
    }
#endif
    if (!backend_ || forced_tokens.empty()) return false;
    return backend_->execute(compiled_, forced_tokens, n_past, out_logits);
}

bool Model::verify_draft_tokens(int32_t                     anchor_token,
                                const std::vector<int32_t>& draft_tokens,
                                int                         n_past,
                                int&                        out_accepted,
                                int32_t&                    out_next_token,
                                std::vector<float>*         out_next_logits) {
    if (!backend_) return false;
    return backend_->verify_draft_tokens(compiled_, anchor_token, draft_tokens, n_past,
                                         out_accepted, out_next_token, out_next_logits);
}

bool Model::forward_tokens_greedy(const std::vector<int32_t>& tokens, int n_past, int32_t& out_next_token) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        return remote_->client.forward_tokens_greedy(tokens, n_past, out_next_token);
    }
#endif
    return backend_ && backend_->execute_greedy(compiled_, tokens, n_past, out_next_token);
}

bool Model::decode_greedy_steps(int32_t first_token, int n_past, int n_steps, bool stop_on_eos, std::vector<int32_t>& out_tokens) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        return remote_->client.decode_greedy_steps(first_token, n_past, n_steps, stop_on_eos, out_tokens);
    }
#endif
    if (!backend_) return false;
    const int eos_id = cfg_.get_int("eos_id", 151645);
    const int bos_id = cfg_.get_int("bos_id", 151643);
    return backend_->decode_greedy_steps(compiled_, first_token, n_past, n_steps, eos_id, bos_id, stop_on_eos, out_tokens);
}

int32_t Model::sample_greedy(const std::vector<float>& logits) const {
    int32_t best_id = 0;
    float   best_v  = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v  = logits[i];
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

void Model::generate(const String& prompt, String& output, std::vector<int32_t>* out_tokens) {
    output.clear();
    if (out_tokens) out_tokens->clear();
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        std::string txt;
        if (remote_->client.generate(prompt.c_str(), temperature_, max_new_tokens_, txt, out_tokens)) {
            output = String(txt);
        }
        return;
    }
#endif
    if (!backend_) return;
    backend_->reset_caches();

    std::vector<int32_t> prompt_ids = encode(prompt);
    if (prompt_ids.empty()) return;

    const int eos_id  = cfg_.get_int("eos_id", 151645);
    const int bos_id  = cfg_.get_int("bos_id", 151643);
    const int n_ctx   = cfg_.get_int("n_ctx", 512);
    const auto eos_ids = cfg_.get_int_vec("eos_ids");
    const auto stop_seqs = llm_end_flags();

    auto is_stop_id = [&](int32_t tid) {
        if (tid == eos_id || tid == bos_id) return true;
        return std::find(eos_ids.begin(), eos_ids.end(), tid) != eos_ids.end();
    };

    std::string accum;
    std::vector<size_t> tok_starts;
    bool stopped_by_seq = false;

    auto emit_tok = [&](int32_t tid) -> bool {
        const size_t start_off = accum.size();
        String piece = decode_token(tid);
        accum.append(piece.c_str(), piece.size());
        if (out_tokens) {
            out_tokens->push_back(tid);
            tok_starts.push_back(start_off);
        }
        if (!stop_seqs.empty()) {
            const size_t stop_pos = find_earliest_stop_pos(accum, stop_seqs);
            if (stop_pos != std::string::npos) {
                accum.resize(stop_pos);
                if (out_tokens) {
                    while (!tok_starts.empty() && tok_starts.back() >= stop_pos) {
                        tok_starts.pop_back();
                        out_tokens->pop_back();
                    }
                }
                stopped_by_seq = true;
                return false;
            }
        }
        return true;
    };

    int     n_past  = static_cast<int>(prompt_ids.size());
    int32_t next_id = 0;
    if (temperature_ <= 0.0f) {
        if (!backend_->execute_greedy(compiled_, prompt_ids, 0, next_id)) {
            std::fprintf(stderr, "[llmoo] Prefill failed\n");
            return;
        }
        if (max_new_tokens_ <= 0 || is_stop_id(next_id)) return;

        if (!emit_tok(next_id)) {
            output = String(accum);
            return;
        }

        const int remaining = std::min(max_new_tokens_ - 1, std::max(0, n_ctx - n_past));
        if (remaining > 0) {
            if (stop_seqs.empty()) {
                std::vector<int32_t> rest;
                if (backend_->decode_greedy_steps(compiled_, next_id, n_past, remaining,
                                                  eos_id, bos_id, /*stop_on_eos=*/true, rest)) {
                    for (int32_t tid : rest) {
                        if (is_stop_id(tid)) break;
                        if (!emit_tok(tid)) break;
                    }
                }
            } else {
                backend_->decode_greedy_steps_stream(
                    compiled_, next_id, n_past, remaining,
                    eos_id, bos_id, /*stop_on_eos=*/true,
                    [&](int32_t tid) -> bool {
                        if (is_stop_id(tid)) return false;
                        return emit_tok(tid);
                    });
            }
        }
        output = String(accum);
        return;
    }

    std::vector<float> logits;
    if (!backend_->execute(compiled_, prompt_ids, 0, logits)) {
        std::fprintf(stderr, "[llmoo] Prefill failed\n");
        return;
    }

    auto sample_temp = [&](const std::vector<float>& lg, std::mt19937_64& rng) -> int32_t {
        if (lg.empty()) return 0;
        const float inv_t = 1.0f / temperature_;
        float max_l = lg[0];
        for (float v : lg) if (v > max_l) max_l = v;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(256);
        double sum_all = 0.0;
        for (size_t i = 0; i < lg.size(); ++i) {
            float scaled = (lg[i] - max_l) * inv_t;
            if (scaled > -18.0f) {
                float p = std::exp(scaled);
                sum_all += p;
                cand.emplace_back(p, static_cast<int32_t>(i));
            }
        }
        if (cand.empty()) return sample_greedy(lg);
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cut_sum = 0.0;
        const double threshold = sum_all * 0.95;
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cut_sum += cand[keep].first;
            if (cut_sum >= threshold) { ++keep; break; }
        }
        cand.resize(std::max<size_t>(1, keep));
        std::uniform_real_distribution<double> dist(0.0, cut_sum);
        double r = dist(rng), acc = 0.0;
        for (const auto& [p, id] : cand) {
            acc += p;
            if (acc >= r) return id;
        }
        return cand.back().second;
    };

    std::mt19937_64 rng(std::random_device{}());
    next_id = sample_temp(logits, rng);

    for (int step = 0; step < max_new_tokens_; ++step) {
        if (is_stop_id(next_id)) break;
        if (!emit_tok(next_id)) break;

        if (n_past >= n_ctx) break;
        std::vector<int32_t> cur = {next_id};
        if (!backend_->execute(compiled_, cur, n_past, logits)) break;
        n_past += 1;
        next_id = sample_temp(logits, rng);
    }
    (void)stopped_by_seq;
    output = String(accum);
}

namespace {

// 返回字符串末尾不完整 UTF-8 序列的长度（0 表示完整）
size_t incomplete_utf8_tail(const std::string& s) {
    if (s.empty()) return 0;
    const size_t n = s.size();
    size_t i = n;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
        if (n - i >= 4) return 0;
    }
    if (i == 0) return 0;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0x00)      expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return 0;
    size_t have = n - (i - 1);
    return (have < expected) ? have : 0;
}

int32_t sample_logits_top_p(const std::vector<float>& logits,
                            float                     temperature,
                            float                     top_p,
                            std::mt19937_64&          rng) {
    if (logits.empty()) return 0;
    if (temperature <= 1e-6f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const float inv_t = 1.0f / temperature;
    float max_l = logits[0];
    for (float v : logits) if (v > max_l) max_l = v;

    // 先过滤高概率候选，避免每次全词表排序 (248K) 拖慢速度
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    double sum_all = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        float scaled = (logits[i] - max_l) * inv_t;
        if (scaled > -18.0f) {
            float p = std::exp(scaled);
            sum_all += p;
            cand.emplace_back(p, static_cast<int32_t>(i));
        }
    }
    if (cand.empty()) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (top_p > 0.0f && top_p < 1.0f && cand.size() > 1) {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        double cut_sum = 0.0;
        const double threshold = sum_all * static_cast<double>(top_p);
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cut_sum += cand[keep].first;
            if (cut_sum >= threshold) {
                ++keep;
                break;
            }
        }
        cand.resize(std::max<size_t>(1, keep));
        sum_all = cut_sum;
    }
    std::uniform_real_distribution<double> dist(0.0, sum_all);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto& [p, id] : cand) {
        acc += p;
        if (acc >= r) return id;
    }
    return cand.back().second;
}

} // namespace

GenerateStats Model::generate_stream(const String&              prompt,
                                     const GenerateOptions&     opts,
                                     const TokenStreamCallback& on_token) {
    GenerateStats stats;
    std::vector<std::string> effective_stops;
    append_unique_stop_flags(effective_stops, opts.stop_sequences);
    append_unique_stop_flags(effective_stops, llm_end_flags());

#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        GenerateOptions eff_opts = opts;
        eff_opts.stop_sequences  = effective_stops;
        (void)remote_->client.generate_stream(prompt.c_str(), eff_opts, on_token, stats);
        return stats;
    }
#endif
    if (!backend_) return stats;
    backend_->reset_caches();

    const int  n_ctx   = cfg_.get_int("n_ctx", 512);
    const int  eos_id  = cfg_.get_int("eos_id", 151645);
    const int  bos_id  = cfg_.get_int("bos_id", 151643);
    const auto eos_ids = cfg_.get_int_vec("eos_ids");

    std::vector<int32_t> prompt_ids = encode(prompt);
    if (prompt_ids.empty()) return stats;
    if (static_cast<int>(prompt_ids.size()) >= n_ctx) {
        prompt_ids.resize(static_cast<size_t>(std::max(1, n_ctx - 1)));
    }
    stats.prompt_tokens = static_cast<int>(prompt_ids.size());

    auto is_stop_id = [&](int32_t tid) {
        if (tid == eos_id || tid == bos_id) return true;
        return std::find(eos_ids.begin(), eos_ids.end(), tid) != eos_ids.end();
    };

    std::string pending;
    bool stopped_by_seq = false;
    bool aborted        = false;

    auto emit_piece = [&](int32_t tid) -> bool {
        stats.completion_tokens += 1;
        String piece = decode_token(tid);
        pending.append(piece.c_str(), piece.size());

        // 停止词匹配（取全部停止序列中最早命中位置，杜绝泄漏）
        const size_t best_pos = find_earliest_stop_pos(pending, effective_stops);
        if (best_pos != std::string::npos) {
            std::string head = pending.substr(0, best_pos);
            pending.clear();
            stopped_by_seq = true;
            if (!head.empty() && on_token) on_token(head, tid);
            return false;
        }

        // 仅保留尾部与任意停止序列前缀重叠的最小后缀 + 末尾不完整 UTF-8 字节
        const size_t hold_stop = compute_stop_holdback(pending, effective_stops);
        const size_t safe_len  = (pending.size() > hold_stop) ? (pending.size() - hold_stop) : 0;
        if (safe_len > 0) {
            std::string prefix = pending.substr(0, safe_len);
            size_t tail = incomplete_utf8_tail(prefix);
            size_t emit_n = (safe_len > tail) ? (safe_len - tail) : 0;
            if (emit_n > 0) {
                std::string chunk = pending.substr(0, emit_n);
                pending.erase(0, emit_n);
                if (on_token && !on_token(chunk, tid)) {
                    aborted = true;
                    return false;
                }
            }
        }
        return true;
    };

    auto flush_pending = [&]() {
        if (!pending.empty() && !aborted && on_token) {
            on_token(pending, -1);
        }
        pending.clear();
    };

    const int n_past  = static_cast<int>(prompt_ids.size());
    const int max_new = std::min(std::max(0, opts.max_new_tokens), std::max(0, n_ctx - n_past));
    if (max_new <= 0) {
        stats.finish_reason = "length";
        return stats;
    }

    auto load_best_prefix = [&]() -> int {
        int matched = 0;
        if (!kv_cache_dir_.empty() && prompt_ids.size() >= 64) {
            if (!kv_cache_scanned_) {
                kv_cache_scanned_ = true;
                std::error_code ec;
                std::filesystem::create_directories(kv_cache_dir_, ec);
                for (const auto& ent : std::filesystem::directory_iterator(kv_cache_dir_, ec)) {
                    if (!ent.is_regular_file()) continue;
                    if (ent.path().extension() != ".safetensors") continue;
                    std::string tok_path = ent.path().string() + ".tok";
                    std::ifstream ifs(tok_path, std::ios::binary);
                    if (!ifs) continue;
                    uint64_t n = 0;
                    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
                    if (!ifs || n < 64 || n > static_cast<uint64_t>(n_ctx)) continue;
                    KvCacheEntry e;
                    e.tokens.resize(static_cast<size_t>(n));
                    ifs.read(reinterpret_cast<char*>(e.tokens.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
                    if (!ifs) continue;
                    e.path = ent.path().string();
                    e.last_used = ++kv_cache_tick_;
                    kv_cache_entries_.push_back(std::move(e));
                }
            }
            size_t best_idx = kv_cache_entries_.size();
            size_t best_len = 0;
            for (size_t i = 0; i < kv_cache_entries_.size(); ++i) {
                const auto& ct = kv_cache_entries_[i].tokens;
                if (ct.size() < 64 || ct.size() >= prompt_ids.size()) continue;
                if (ct.size() <= best_len) continue;
                if (std::equal(ct.begin(), ct.end(), prompt_ids.begin())) {
                    best_len = ct.size();
                    best_idx = i;
                }
            }
            if (best_idx < kv_cache_entries_.size()) {
                std::vector<int32_t> loaded_toks;
                if (backend_->load_prefix_state(kv_cache_entries_[best_idx].path, loaded_toks) &&
                    loaded_toks.size() == best_len &&
                    std::equal(loaded_toks.begin(), loaded_toks.end(), prompt_ids.begin())) {
                    matched = static_cast<int>(best_len);
                    kv_cache_entries_[best_idx].last_used = ++kv_cache_tick_;
                    std::printf("[llmoo/kv] HIT prefix=%d/%zu tokens (delta=%zu)\n",
                                matched, prompt_ids.size(), prompt_ids.size() - best_len);
                    std::fflush(stdout);
                } else {
                    backend_->reset_caches();
                }
            }
        }
        return matched;
    };

    auto save_current_prefix = [&]() {
        if (!kv_cache_dir_.empty() && prompt_ids.size() >= 64) {
            bool already_cached = false;
            for (auto& e : kv_cache_entries_) {
                if (e.tokens == prompt_ids) {
                    e.last_used = ++kv_cache_tick_;
                    already_cached = true;
                    break;
                }
            }
            if (!already_cached) {
                uint64_t h = 14695981039346656037ULL;
                for (int32_t id : prompt_ids) {
                    h ^= static_cast<uint64_t>(static_cast<uint32_t>(id));
                    h *= 1099511628211ULL;
                }
                char fname[128];
                std::snprintf(fname, sizeof(fname), "kv_%zu_%016llx.safetensors",
                              prompt_ids.size(), static_cast<unsigned long long>(h));
                std::string full_path = (std::filesystem::path(kv_cache_dir_) / fname).string();
                if (backend_->save_prefix_state(full_path, prompt_ids)) {
                    std::ofstream ofs(full_path + ".tok", std::ios::binary | std::ios::trunc);
                    if (ofs) {
                        uint64_t n = prompt_ids.size();
                        ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
                        ofs.write(reinterpret_cast<const char*>(prompt_ids.data()),
                                  static_cast<std::streamsize>(n * sizeof(int32_t)));
                    }
                    kv_cache_entries_.push_back({prompt_ids, full_path, ++kv_cache_tick_});
                    size_t max_files = 6;
                    if (const char* env = std::getenv("LLMOO_KV_CACHE_MAX_FILES")) {
                        const int v = std::atoi(env);
                        if (v > 0) max_files = static_cast<size_t>(v);
                    }
                    while (kv_cache_entries_.size() > max_files) {
                        size_t ev = 0;
                        for (size_t i = 1; i < kv_cache_entries_.size(); ++i) {
                            if (kv_cache_entries_[i].last_used < kv_cache_entries_[ev].last_used) ev = i;
                        }
                        std::error_code ec;
                        std::filesystem::remove(kv_cache_entries_[ev].path, ec);
                        std::filesystem::remove(kv_cache_entries_[ev].path + ".tok", ec);
                        kv_cache_entries_.erase(kv_cache_entries_.begin() + static_cast<std::ptrdiff_t>(ev));
                    }
                }
            }
        }
    };

    if (opts.temperature <= 0.0f) {
        int32_t first_tok = 0;
        auto t0 = std::chrono::steady_clock::now();

        const int matched_prefix = load_best_prefix();
        int prefill_chunk = 512;
        if (const char* env_c = std::getenv("LLMOO_PREFILL_CHUNK")) {
            const int v = std::atoi(env_c);
            if (v >= 16 && v <= 2048) prefill_chunk = v;
        }
        bool ok_prefill = true;
        for (int off = matched_prefix; off < n_past; off += prefill_chunk) {
            const int end = std::min(n_past, off + prefill_chunk);
            std::vector<int32_t> chunk(prompt_ids.begin() + off, prompt_ids.begin() + end);
            if (!backend_->execute_greedy(compiled_, chunk, off, first_tok)) {
                ok_prefill = false;
                break;
            }
        }
        if (!ok_prefill) {
            backend_->release_unused_cache();
            return stats;
        }
        auto t1 = std::chrono::steady_clock::now();
        stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        save_current_prefix();

        if (is_stop_id(first_tok)) {
            stats.finish_reason = "stop";
            return stats;
        }

        bool stopped_by_eos = false;
        auto td0 = std::chrono::steady_clock::now();
        if (emit_piece(first_tok) && max_new > 1) {
            const int remaining = max_new - 1;
            backend_->decode_greedy_steps_stream(
                compiled_, first_tok, n_past, remaining,
                eos_id, bos_id, /*stop_on_eos=*/true,
                [&](int32_t tid) -> bool {
                    if (is_stop_id(tid)) {
                        stopped_by_eos = true;
                        return false;
                    }
                    return emit_piece(tid);
                });
        }
        auto td1 = std::chrono::steady_clock::now();
        stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        flush_pending();
        backend_->release_unused_cache();

        if (stopped_by_eos || stopped_by_seq || stats.completion_tokens < max_new) {
            stats.finish_reason = "stop";
        } else {
            stats.finish_reason = "length";
        }
        return stats;
    }

    // 温度 + top-p 采样流式生成（同样复用前缀 KV 缓存并按 512 token 分块 Prefill）
    std::mt19937_64 rng(opts.seed != 0 ? opts.seed : std::random_device{}());
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    const int matched_prefix = load_best_prefix();
    int prefill_chunk = 512;
    if (const char* env_c = std::getenv("LLMOO_PREFILL_CHUNK")) {
        const int v = std::atoi(env_c);
        if (v >= 16 && v <= 2048) prefill_chunk = v;
    }
    for (int off = matched_prefix; off < n_past; off += prefill_chunk) {
        const int end = std::min(n_past, off + prefill_chunk);
        std::vector<int32_t> chunk(prompt_ids.begin() + off, prompt_ids.begin() + end);
        if (!backend_->execute(compiled_, chunk, off, logits)) {
            backend_->release_unused_cache();
            return stats;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    save_current_prefix();

    int32_t next_id = sample_logits_top_p(logits, opts.temperature, opts.top_p, rng);
    bool stopped_by_eos = false;
    int cur_past = n_past;

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new; ++step) {
        if (is_stop_id(next_id)) {
            stopped_by_eos = true;
            break;
        }
        if (!emit_piece(next_id)) break;
        if (step + 1 >= max_new || cur_past >= n_ctx) break;
        std::vector<int32_t> one{next_id};
        if (!backend_->execute(compiled_, one, cur_past, logits)) break;
        cur_past += 1;
        next_id = sample_logits_top_p(logits, opts.temperature, opts.top_p, rng);
    }
    auto td1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    flush_pending();
    backend_->release_unused_cache();

    if (stopped_by_eos || stopped_by_seq || stats.completion_tokens < max_new) {
        stats.finish_reason = "stop";
    } else {
        stats.finish_reason = "length";
    }
    return stats;
}

bool Model::compile_shared_prefix(int                     batch_size,
                                  int                     prefix_len,
                                  int                     suffix_capacity,
                                  CompiledSharedPrefixIR& out_compiled,
                                  std::string*            out_error) const {
    const TargetCapabilities caps = backend_ ? backend_->capabilities() : TargetCapabilities{};
    return compile_shared_prefix_ir(compiled_.ir, cfg_, weight_shapes_, caps,
                                    batch_size, prefix_len, suffix_capacity,
                                    out_compiled, out_error);
}

bool Model::generate_shared_prefix(const String&              prefix,
                                   const std::vector<String>& suffixes,
                                   const GenerateOptions&     opts,
                                   SharedPrefixOutput&        out_output) {
    out_output = SharedPrefixOutput{};
    if (suffixes.empty()) return false;

    const int  n_ctx   = cfg_.get_int("n_ctx", 512);
    const int  eos_id  = cfg_.get_int("eos_id", 151645);
    const int  bos_id  = cfg_.get_int("bos_id", 151643);
    const auto eos_ids = cfg_.get_int_vec("eos_ids");

    std::vector<int32_t> prefix_ids = encode(prefix);
    if (prefix_ids.empty()) return false;

    std::vector<std::vector<int32_t>> suf_ids;
    suf_ids.reserve(suffixes.size());
    int max_suf = 0;
    for (const auto& s : suffixes) {
        auto ids = encode(s);
        max_suf = std::max(max_suf, static_cast<int>(ids.size()));
        suf_ids.push_back(std::move(ids));
    }

    const int P       = static_cast<int>(prefix_ids.size());
    const int max_new = std::max(1, opts.max_new_tokens);
    const int S_cap   = std::max(1, max_suf) + max_new;
    if (P + S_cap > n_ctx) {
        // 保护上下文上限
        const int allowed_new = std::max(1, n_ctx - P - std::max(1, max_suf));
        if (P + std::max(1, max_suf) >= n_ctx) return false;
        std::string err;
        if (!compile_shared_prefix(static_cast<int>(suffixes.size()), P, std::max(1, max_suf) + allowed_new,
                                   out_output.compiled_sp, &err)) {
            std::fprintf(stderr, "[llmoo] Shared-prefix IR compile failed: %s\n", err.c_str());
            return false;
        }
        if (!backend_->execute_shared_prefix_batch(compiled_, out_output.compiled_sp,
                                                   prefix_ids, suf_ids, allowed_new,
                                                   eos_id, bos_id, eos_ids,
                                                   out_output.stats)) {
            return false;
        }
    } else {
        std::string err;
        if (!compile_shared_prefix(static_cast<int>(suffixes.size()), P, S_cap,
                                   out_output.compiled_sp, &err)) {
            std::fprintf(stderr, "[llmoo] Shared-prefix IR compile failed: %s\n", err.c_str());
            return false;
        }
        if (!backend_->execute_shared_prefix_batch(compiled_, out_output.compiled_sp,
                                                   prefix_ids, suf_ids, max_new,
                                                   eos_id, bos_id, eos_ids,
                                                   out_output.stats)) {
            return false;
        }
    }

    const size_t B = suffixes.size();
    std::vector<std::string> effective_stops;
    append_unique_stop_flags(effective_stops, opts.stop_sequences);
    append_unique_stop_flags(effective_stops, llm_end_flags());

    out_output.token_ids      = out_output.stats.token_ids;
    out_output.finish_reasons = out_output.stats.finish_reasons;
    out_output.texts.resize(B);
    for (size_t b = 0; b < B; ++b) {
        std::string text;
        for (int32_t tid : out_output.token_ids[b]) {
            String piece = decode_token(tid);
            text.append(piece.c_str(), piece.size());
        }
        const size_t pos = find_earliest_stop_pos(text, effective_stops);
        if (pos != std::string::npos) {
            text.resize(pos);
            out_output.finish_reasons[b] = "stop";
        }
        out_output.texts[b] = std::move(text);
    }
    return true;
}

bool Model::forward_batch(const std::vector<float>& inputs, int batch_size, std::vector<float>& out_logits) {
#if !defined(__EMSCRIPTEN__) && defined(LLMOO_HAS_SERVER_POOL)
    if (remote_ && remote_->client.is_connected()) {
        return remote_->client.forward_batch(inputs, batch_size, out_logits);
    }
#endif
    return backend_ && backend_->forward_batch(compiled_, inputs, batch_size, out_logits);
}

int32_t Model::predict_class(const std::vector<float>& single_input) {
    std::vector<float> logits;
    if (!forward_batch(single_input, 1, logits) || logits.empty()) return -1;
    return sample_greedy(logits);
}

bool Model::train_step(const std::vector<float>&   inputs,
                       const std::vector<int32_t>& labels,
                       int                         batch_size,
                       const TrainConfig&          train_cfg,
                       TrainMetrics&               out_metrics) {
    last_error_.clear();
    if (!backend_) {
        last_error_ = "No active compute backend for train_step";
        return false;
    }
    if (!backend_->train_step(compiled_, inputs, labels, batch_size, train_cfg, out_metrics)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' train_step failed";
        return false;
    }
    return true;
}

bool Model::train_step_tokens(const std::vector<int32_t>& tokens,
                              const std::vector<int32_t>& targets,
                              const TrainConfig&          train_cfg,
                              TrainMetrics&               out_metrics,
                              float                       max_grad_norm) {
    last_error_.clear();
    if (!backend_) {
        last_error_ = "No active compute backend for train_step_tokens";
        return false;
    }
    if (!backend_->train_step_tokens(compiled_, tokens, targets, train_cfg, out_metrics, max_grad_norm)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' train_step_tokens failed";
        return false;
    }
    return true;
}

bool Model::train_step_mse(const std::vector<float>& inputs,
                           const std::vector<float>& targets,
                           int                       batch_size,
                           const TrainConfig&        train_cfg,
                           TrainMetrics&             out_metrics,
                           float                     max_grad_norm) {
    last_error_.clear();
    if (!backend_) {
        last_error_ = "No active compute backend for train_step_mse";
        return false;
    }
    if (!backend_->train_step_mse(compiled_, inputs, targets, batch_size, train_cfg, out_metrics, max_grad_norm)) {
        last_error_ = std::string("Backend '") + backend_->name() + "' train_step_mse failed";
        return false;
    }
    return true;
}

bool Model::evaluate(const DatasetView& dataset, int batch_size, TrainMetrics& out_metrics) {
    if (!dataset.features || !dataset.labels || dataset.n_samples <= 0 || batch_size <= 0) {
        return false;
    }

    double total_loss    = 0.0;
    int    total_correct = 0;
    int    total_count   = 0;

    std::vector<float> batch_x;
    std::vector<float> logits;

    int n_cls = 0;
    if (auto it = compiled_.slot_feature_dims.find("logits"); it != compiled_.slot_feature_dims.end()) {
        n_cls = it->second;
    }
    if (n_cls <= 0) {
        n_cls = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
    }
    if (n_cls <= 0) return false;

    for (int offset = 0; offset < dataset.n_samples; offset += batch_size) {
        const int cur_b = std::min(batch_size, dataset.n_samples - offset);
        batch_x.assign(
            dataset.features + static_cast<size_t>(offset) * static_cast<size_t>(dataset.feature_dim),
            dataset.features + static_cast<size_t>(offset + cur_b) * static_cast<size_t>(dataset.feature_dim));

        if (!forward_batch(batch_x, cur_b, logits)) return false;

        for (int b = 0; b < cur_b; ++b) {
            const float* row = logits.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cls);
            float max_v = row[0];
            int   pred  = 0;
            for (int c = 1; c < n_cls; ++c) {
                if (row[c] > max_v) {
                    max_v = row[c];
                    pred  = c;
                }
            }
            double sum_exp = 0.0;
            for (int c = 0; c < n_cls; ++c) {
                sum_exp += std::exp(static_cast<double>(row[c] - max_v));
            }
            const int target = dataset.labels[offset + b];
            total_loss += -(static_cast<double>(row[target] - max_v) - std::log(sum_exp));
            if (pred == target) total_correct += 1;
            total_count += 1;
        }
    }

    out_metrics.total    = total_count;
    out_metrics.correct  = total_correct;
    out_metrics.loss     = total_count > 0 ? total_loss / total_count : 0.0;
    out_metrics.accuracy = total_count > 0 ? static_cast<double>(total_correct) / total_count : 0.0;
    return true;
}

bool Model::train(const DatasetView& train_data,
                  const TrainConfig& train_cfg,
                  const DatasetView* val_data,
                  EpochCallback      on_epoch) {
    if (!train_data.features || !train_data.labels || train_data.n_samples <= 0) {
        return false;
    }

    std::vector<int> indices(static_cast<size_t>(train_data.n_samples));
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937_64 rng(train_cfg.seed);

    const int bs   = train_cfg.batch_size;
    const int fdim = train_data.feature_dim;

    std::vector<float>   batch_x(static_cast<size_t>(bs) * static_cast<size_t>(fdim));
    std::vector<int32_t> batch_y(static_cast<size_t>(bs));

    // 为保持静态训练图尺寸一致，仅对完整 batch 执行优化步（最后一个不足 batch_size 的尾批跳过或填充）
    const int n_batches = train_data.n_samples / bs;
    if (n_batches <= 0) return false;

    const io::ModelFileFormat ckpt_fmt = io::parse_model_format(train_cfg.save_format);

    auto save_checkpoint = [&](int epoch, const char* tag) {
        if (!backend_ || model_path_.empty()) return;
        const std::string ckpt_path = resolve_backup_path(model_path_, backup_policy_, epoch, tag, ckpt_fmt);
        std::error_code ec;
        std::filesystem::path cp(ckpt_path);
        if (cp.has_parent_path() && !cp.parent_path().empty()) {
            std::filesystem::create_directories(cp.parent_path(), ec);
        }
        if (!save_no_backup(ckpt_path.c_str(), ckpt_fmt)) {
            std::fprintf(stderr, "[llmoo] Failed to save checkpoint '%s'\n", ckpt_path.c_str());
        }
    };

    double best_loss = std::numeric_limits<double>::infinity();

    for (int epoch = 1; epoch <= train_cfg.epochs; ++epoch) {
        auto t0 = std::chrono::steady_clock::now();
        if (train_cfg.shuffle) {
            std::shuffle(indices.begin(), indices.end(), rng);
        }

        double sum_loss    = 0.0;
        int    sum_correct = 0;
        int    sum_total   = 0;

        for (int b = 0; b < n_batches; ++b) {
            for (int i = 0; i < bs; ++i) {
                const int idx = indices[static_cast<size_t>(b * bs + i)];
                const float* src = train_data.features + static_cast<size_t>(idx) * static_cast<size_t>(fdim);
                std::copy(src, src + fdim, batch_x.data() + static_cast<size_t>(i) * static_cast<size_t>(fdim));
                batch_y[static_cast<size_t>(i)] = train_data.labels[idx];
            }

            TrainMetrics step_m;
            if (!train_step(batch_x, batch_y, bs, train_cfg, step_m)) {
                return false;
            }
            sum_loss    += step_m.loss * step_m.total;
            sum_correct += step_m.correct;
            sum_total   += step_m.total;
        }

        TrainMetrics train_m;
        train_m.total    = sum_total;
        train_m.correct  = sum_correct;
        train_m.loss     = sum_total > 0 ? sum_loss / sum_total : 0.0;
        train_m.accuracy = sum_total > 0 ? static_cast<double>(sum_correct) / sum_total : 0.0;

        TrainMetrics val_m;
        const TrainMetrics* val_ptr = nullptr;
        if (val_data && val_data->n_samples > 0) {
            if (!evaluate(*val_data, bs, val_m)) return false;
            val_ptr = &val_m;
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double cur_loss = val_ptr ? val_ptr->loss : train_m.loss;
        if (backup_policy_.save_every_epoch) {
            save_checkpoint(epoch, "epoch");
        }
        if (backup_policy_.save_best && cur_loss < best_loss) {
            best_loss = cur_loss;
            save_checkpoint(epoch, "best");
        }

        if (on_epoch) {
            on_epoch(epoch, train_m, val_ptr, elapsed_ms);
        }
    }

    if (backup_policy_.save_latest) {
        save_checkpoint(train_cfg.epochs, "latest");
    }

    return true;
}

} // namespace llmoo
