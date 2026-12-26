#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/llmoo.hpp"
#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/media/image_io.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/oom/typechecker.hpp"
#include "llmoo/server/chat_template.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
EM_JS(int, llmoo_js_pread_local, (const char* vpath_ptr, double offset, uint32_t dst_ptr, uint32_t nbytes), {
    if (typeof self === 'undefined' || typeof self.__llmooPreadLocal !== 'function') return -1;
    var vpath = UTF8ToString(vpath_ptr >>> 0);
    return self.__llmooPreadLocal(vpath, offset, dst_ptr >>> 0, nbytes >>> 0);
});
EM_JS(int, llmoo_js_emit_stream_token, (const char* delta_ptr, int32_t token_id, int32_t completion_tokens, double decode_ms), {
    if (typeof self === 'undefined' || typeof self.__llmooOnStreamToken !== 'function') return 1;
    var delta = UTF8ToString(delta_ptr >>> 0);
    return self.__llmooOnStreamToken(delta, token_id | 0, completion_tokens | 0, Number(decode_ms)) ? 1 : 0;
});
#else
#define EMSCRIPTEN_KEEPALIVE
static int llmoo_js_pread_local(const char*, double, uint32_t, uint32_t) { return -1; }
static int llmoo_js_emit_stream_token(const char*, int32_t, int32_t, double) { return 1; }
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using json = nlohmann::json;

// ============================================================================
// Global Browser Studio State (Single-Threaded Dedicated Web Worker)
// ============================================================================

struct TrainSession {
    bool                           active           = false;
    llmoo::oom::CompiledTrainSpec  spec;
    llmoo::data::LoadedDataset     ds;
    llmoo::TrainConfig             tcfg;
    std::vector<int>               indices;
    std::mt19937_64                rng{42};
    int                            cur_epoch        = 1;
    int                            total_epochs     = 1;
    int                            step_in_epoch    = 0;
    int                            steps_per_epoch  = 0;
    int                            global_step      = 0;
    int                            total_steps      = 0;
    int                            batch_size       = 64;
    double                         epoch_loss_sum   = 0.0;
    int                            epoch_correct    = 0;
    int                            epoch_total      = 0;
    std::chrono::steady_clock::time_point epoch_t0;
};

struct ActiveModelMeta {
    bool        ready      = false;
    std::string arch;
    std::string oom_path;
    std::string oom_source;
    std::string input_mode = "tensor"; // "tensor" | "tokens"
    int         in_dim     = 0;
    int         out_dim    = 0;
    uint64_t    param_count = 0;
    std::string ir_text;
};

std::unique_ptr<llmoo::Model>                   g_model;
std::string                                     g_backend_kind       = "wgpu"; // "wgpu" (default) | "cpu"
std::string                                     g_model_backend_kind = "";
bool                                            g_wgpu_ready         = false;
llmoo::oom::OomLspSession                       g_lsp;
std::unordered_map<std::string, std::vector<uint8_t>> g_vfs_bytes;
std::unordered_map<std::string, std::string>    g_vfs_text;
std::unordered_map<std::string, uint64_t>       g_mapped_local_files;
uint64_t                                        g_local_pread_calls = 0;
uint64_t                                        g_local_pread_bytes = 0;
std::unordered_set<std::string>                 g_locked_paths = {"README.md", "README_ZH.md", "OOM-AGENT.md"};
ActiveModelMeta                                 g_meta;
TrainSession                                    g_train;
std::vector<uint8_t>                            g_export_buf;
std::vector<uint8_t>                            g_media_buf;
std::string                                     g_result_json;
bool                                            g_lsp_reader_installed = false;

const char* ret_json(const json& j) {
    // Use UTF-8 replacement error handler so truncated multi-byte sequences at max_tokens
    // boundaries can never throw nlohmann::json::type_error in browser WASM.
    g_result_json = j.dump(-1, ' ', false, json::error_handler_t::replace);
    return g_result_json.c_str();
}

size_t incomplete_utf8_tail_len(const std::string& s) {
    if (s.empty()) return 0;
    const size_t n = s.size();
    size_t i = n;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) {
        --i;
        if (n - i >= 4) return 0;
    }
    if (i == 0) return 0;
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u)      expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else return 0;
    const size_t have = n - (i - 1);
    return (have < expected) ? have : 0;
}

bool is_instruct_chat_model(const llmoo::ModelConfig& cfg) {
    if (!cfg.get_str("tokenizer.chat_template").empty()) return true;
    std::string ft = cfg.get_str("general.finetune");
    std::transform(ft.begin(), ft.end(), ft.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ft == "it" || ft == "instruct" || ft == "chat" ||
           ft.find("instruct") != std::string::npos || ft.find("chat") != std::string::npos;
}

bool has_explicit_chat_markers(const std::string& s) {
    static const char* const kMarkers[] = {
        "<start_of_turn>", "<end_of_turn>",
        "<|im_start|>", "<|im_end|>",
        "<|start_header_id|>", "<|header_start|>",
        "<|eot_id|>", "<|eot|>",
        "[INST]", "<|User|>", "<\xef\xbd\x9cUser\xef\xbd\x9c>",
        "<|start|>", "<|extra_0|>",
    };
    for (const char* m : kMarkers) {
        if (s.find(m) != std::string::npos) return true;
    }
    return false;
}

std::string norm_vpath(std::string p) {
    for (char& c : p) {
        if (c == '\\') c = '/';
    }
    if (p.rfind("vfs:///", 0) == 0) p.erase(0, 7);
    else if (p.rfind("vfs://", 0) == 0) p.erase(0, 6);
    else if (p.rfind("file:///", 0) == 0) p.erase(0, 8);
    else if (p.rfind("file://", 0) == 0) p.erase(0, 7);
    while (p.rfind("./", 0) == 0) p.erase(0, 2);
    while (!p.empty() && p.front() == '/') p.erase(0, 1);
    return p;
}

std::string vpath_parent(const std::string& p) {
    std::string n = norm_vpath(p);
    auto pos = n.rfind('/');
    return (pos == std::string::npos) ? "" : n.substr(0, pos);
}

std::string vpath_stem(const std::string& p) {
    std::string n = norm_vpath(p);
    auto slash = n.rfind('/');
    std::string base = (slash == std::string::npos) ? n : n.substr(slash + 1);
    auto dot = base.rfind('.');
    return (dot == std::string::npos) ? base : base.substr(0, dot);
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_text_like_path(const std::string& p) {
    return ends_with(p, ".oom") || ends_with(p, ".md") || ends_with(p, ".txt") ||
           ends_with(p, ".csv") || ends_with(p, ".jsonl") || ends_with(p, ".json");
}

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_model_binary_path(const std::string& p) {
    const std::string low = to_lower_str(p);
    if (ends_with(low, "tokenizer.bin")) return false;
    return ends_with(low, ".gguf") || ends_with(low, ".safetensors") ||
           ends_with(low, ".bin") || ends_with(low, ".llmoo");
}

void sync_lsp_virtual_path(const std::string& norm, const std::string& text) {
    g_vfs_text[norm] = text;
    g_lsp.set_virtual_file(norm, text);
    // Also mirror `arch/<rel>` as `<rel>` so `import "blocks/swiglu_ffn.oom"` resolves from any base_dir
    if (norm.rfind("arch/", 0) == 0) {
        const std::string rel = norm.substr(5);
        g_vfs_text[rel] = text;
        g_lsp.set_virtual_file(rel, text);
    } else if (norm.rfind("levels/", 0) == 0) {
        const std::string rel = norm.substr(7);
        g_vfs_text[rel] = text;
        g_lsp.set_virtual_file(rel, text);
    }
}

void remove_lsp_virtual_path(const std::string& norm) {
    g_vfs_text.erase(norm);
    g_lsp.remove_virtual_file(norm);
    if (norm.rfind("arch/", 0) == 0) {
        const std::string rel = norm.substr(5);
        g_vfs_text.erase(rel);
        g_lsp.remove_virtual_file(rel);
    } else if (norm.rfind("levels/", 0) == 0) {
        const std::string rel = norm.substr(7);
        g_vfs_text.erase(rel);
        g_lsp.remove_virtual_file(rel);
    }
}

const std::vector<uint8_t>* vfs_find_bytes_ptr(const std::string& raw_path,
                                               const std::string& base_dir,
                                               std::string*       out_key = nullptr) {
    const std::string n = norm_vpath(raw_path);
    std::vector<std::string> cands;
    cands.push_back(n);
    if (!base_dir.empty()) {
        std::filesystem::path joined = (std::filesystem::path(base_dir) / n).lexically_normal();
        cands.push_back(norm_vpath(joined.string()));
    }
    if (n.rfind("data/", 0) != 0) cands.push_back("data/" + n);
    if (n.rfind("models/", 0) != 0) cands.push_back("models/" + n);
    if (n.rfind("arch/", 0) != 0) cands.push_back("arch/" + n);

    for (const auto& c : cands) {
        auto it = g_vfs_bytes.find(c);
        if (it != g_vfs_bytes.end()) {
            if (out_key) *out_key = it->first;
            return &it->second;
        }
    }
    return nullptr;
}

bool vfs_read_bytes_any(const std::string& raw_path,
                        const std::string& base_dir,
                        std::vector<uint8_t>& out_bytes) {
    const std::string n = norm_vpath(raw_path);
    std::vector<std::string> cands;
    cands.push_back(n);
    if (!base_dir.empty()) {
        std::filesystem::path joined = (std::filesystem::path(base_dir) / n).lexically_normal();
        cands.push_back(norm_vpath(joined.string()));
    }
    if (n.rfind("data/", 0) != 0) cands.push_back("data/" + n);
    if (n.rfind("models/", 0) != 0) cands.push_back("models/" + n);
    if (n.rfind("arch/", 0) != 0) cands.push_back("arch/" + n);

    for (const auto& c : cands) {
        auto it = g_vfs_bytes.find(c);
        if (it != g_vfs_bytes.end()) {
            out_bytes = it->second;
            return true;
        }
        auto tit = g_vfs_text.find(c);
        if (tit != g_vfs_text.end()) {
            out_bytes.assign(tit->second.begin(), tit->second.end());
            return true;
        }
    }
    return false;
}

llmoo::data::FileReadProvider make_vfs_reader(const std::string& base_dir) {
    return [base_dir](const std::string& path, std::vector<uint8_t>& out_bytes) -> bool {
        return vfs_read_bytes_any(path, base_dir, out_bytes);
    };
}

bool is_arch_protected_path(const std::string& norm) {
    return norm.rfind("arch/", 0) == 0;
}

bool find_mapped_local_file(const std::string& raw_path,
                            const std::string& base_dir,
                            std::string&       out_vpath,
                            uint64_t&          out_size) {
    const std::string n = norm_vpath(raw_path);
    std::vector<std::string> cands;
    cands.push_back(n);
    if (!base_dir.empty()) {
        std::filesystem::path joined = (std::filesystem::path(base_dir) / n).lexically_normal();
        cands.push_back(norm_vpath(joined.string()));
    }
    if (n.rfind("models/", 0) != 0) cands.push_back("models/" + n);
    if (n.rfind("data/", 0) != 0) cands.push_back("data/" + n);

    for (const auto& c : cands) {
        auto it = g_mapped_local_files.find(c);
        if (it != g_mapped_local_files.end()) {
            out_vpath = it->first;
            out_size  = it->second;
            return true;
        }
    }
    return false;
}

bool local_pread_slice(const std::string& vpath, uint64_t total_size, uint64_t offset, uint8_t* dst, size_t nbytes) {
    if (nbytes == 0) return true;
    if (!dst || offset > total_size || nbytes > total_size - offset) return false;
    constexpr size_t kMaxChunk = 16u * 1024u * 1024u;
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min(kMaxChunk, nbytes - done);
        const int rd = llmoo_js_pread_local(
            vpath.c_str(),
            static_cast<double>(offset + done),
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst + done)),
            static_cast<uint32_t>(chunk));
        if (rd != static_cast<int>(chunk)) return false;
        g_local_pread_calls += 1;
        g_local_pread_bytes += static_cast<uint64_t>(chunk);
        done += chunk;
    }
    return true;
}

bool inspect_mapped_local_metadata(const std::string&      vpath,
                                   uint64_t                total_size,
                                   llmoo::io::ParsedModel& out_meta,
                                   std::string*            err) {
    if (total_size == 0) {
        if (err) *err = "Mapped local file is empty: " + vpath;
        return false;
    }
#ifdef LLMOO_HAS_STREAM_PREAD
    llmoo::io::PreadFn pread = [vpath, total_size](size_t offset, uint8_t* dst, size_t nbytes) -> bool {
        return local_pread_slice(vpath, total_size, static_cast<uint64_t>(offset), dst, nbytes);
    };
    const bool ok = llmoo::io::inspect_model_metadata_pread(
        pread, static_cast<size_t>(std::min<uint64_t>(total_size, std::numeric_limits<size_t>::max())), out_meta, err, vpath);
    if (ok && out_meta.tensors.empty() && out_meta.weight_shapes.empty()) {
        if (err) *err = "Model header contains 0 tensors: " + vpath;
        return false;
    }
    return ok;
#else
    // Pre-Wave-2 zero-upload fallback: read ONLY the header window via FileReaderSync pread (never into g_vfs_bytes!)
    uint8_t probe[16] = {};
    const size_t probe_n = static_cast<size_t>(std::min<uint64_t>(total_size, 16u));
    if (!local_pread_slice(vpath, total_size, 0, probe, probe_n)) {
        if (err) *err = "Failed to pread header probe from local mapped file: " + vpath;
        return false;
    }

    size_t hdr_len = static_cast<size_t>(std::min<uint64_t>(total_size, 262144u));
    const std::string low = to_lower_str(vpath);
    const bool is_gguf = (probe_n >= 4 && std::memcmp(probe, "GGUF", 4) == 0);
    const bool is_llmo = (probe_n >= 4 && std::memcmp(probe, "LLMO", 4) == 0);
    if (!is_gguf && !is_llmo && ends_with(low, ".safetensors") && probe_n >= 8) {
        uint64_t json_len = 0;
        std::memcpy(&json_len, probe, sizeof(uint64_t));
        if (json_len > 0 && json_len <= 16ULL * 1024ULL * 1024ULL) {
            hdr_len = static_cast<size_t>(std::min<uint64_t>(total_size, 8ULL + json_len));
        }
    } else if (!is_gguf && !is_llmo && ends_with(low, ".bin")) {
        hdr_len = static_cast<size_t>(std::min<uint64_t>(total_size, 4096u));
    }

    std::vector<uint8_t> hdr(hdr_len);
    if (!local_pread_slice(vpath, total_size, 0, hdr.data(), hdr.size())) {
        if (err) *err = "Failed to pread header window from local mapped file: " + vpath;
        return false;
    }
    if (llmoo::io::inspect_model_metadata_memory(hdr.data(), hdr.size(), out_meta, err, vpath)) {
        return true;
    }
    if (total_size > hdr_len && hdr_len < 4u * 1024u * 1024u) {
        const size_t retry_len = static_cast<size_t>(std::min<uint64_t>(total_size, 4u * 1024u * 1024u));
        hdr.resize(retry_len);
        if (local_pread_slice(vpath, total_size, 0, hdr.data(), hdr.size())) {
            return llmoo::io::inspect_model_metadata_memory(hdr.data(), hdr.size(), out_meta, err, vpath);
        }
    }
    return false;
#endif
}

llmoo::oom::ModelHeaderReadFn make_vfs_model_header_reader(const std::string& base_dir) {
    return [base_dir](const std::string& resolved_path,
                      llmoo::io::ParsedModel& out_meta,
                      std::string* err) -> bool {
        // 1. Zero-upload locally mapped file via Worker FileReaderSync pread (< 5ms even on multi-GB models!)
        std::string mapped_vpath;
        uint64_t mapped_size = 0;
        if (find_mapped_local_file(resolved_path, base_dir, mapped_vpath, mapped_size)) {
            return inspect_mapped_local_metadata(mapped_vpath, mapped_size, out_meta, err);
        }
        // 2. Standard in-memory VFS asset
        std::vector<uint8_t> bytes;
        if (!vfs_read_bytes_any(resolved_path, base_dir, bytes) || bytes.empty()) {
            return false;
        }
        const bool ok = llmoo::io::inspect_model_metadata_memory(
            bytes.data(), bytes.size(), out_meta, err, norm_vpath(resolved_path));
        if (ok && out_meta.tensors.empty() && out_meta.weight_shapes.empty()) {
            if (err) *err = "Model header contains 0 tensors: " + norm_vpath(resolved_path);
            return false;
        }
        return ok;
    };
}

void ensure_lsp_model_reader() {
    if (!g_lsp_reader_installed) {
        g_lsp.set_model_header_reader(make_vfs_model_header_reader(""));
        g_lsp_reader_installed = true;
    }
}

std::string detect_modality(const std::string& arch, const std::string& input_mode) {
    const std::string low = to_lower_str(arch);
    if (low == "whisper" || low == "whisper_asr") return "audio_asr";
    if (low == "codec_tts" || low == "voice_conv") return "audio_tts";
    if (low == "image_gen" || low == "dit") return "image_gen";
    if (input_mode == "tokens") return "text";
    return "tensor";
}

// Exact deterministic prompt -> [16, 16] DiT latent builder matching tiny_dit_art.safetensors
std::vector<float> build_dit_latents_from_prompt(const std::string& prompt) {
    const std::string p = to_lower_str(prompt.empty() ? "aurora" : prompt);
    auto has_any = [&](std::initializer_list<const char*> words) {
        for (const char* w : words) {
            if (p.find(w) != std::string::npos) return true;
        }
        return false;
    };

    float sw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (has_any({"aurora", "mountain", "lake", "forest", "snow", "northern", "极光", "山", "绿"})) sw[0] += 1.0f;
    if (has_any({"sunset", "ocean", "sun", "warm", "orange", "amber", "日落", "夕阳", "海", "海平线"})) sw[1] += 1.0f;
    if (has_any({"mandala", "rainbow", "cosmic", "flower", "star", "曼陀罗", "彩虹", "几何", "宇宙"})) sw[2] += 1.0f;
    if (has_any({"neon", "cyber", "city", "skyline", "night", "霓虹", "赛博", "城市", "楼"})) sw[3] += 1.0f;

    float sum = sw[0] + sw[1] + sw[2] + sw[3];
    if (sum <= 0.0f) {
        uint32_t h = 2166136261u;
        for (unsigned char c : p) {
            h ^= c;
            h *= 16777619u;
        }
        const uint32_t primary   = h % 4u;
        const uint32_t secondary = (primary + 1u + ((h >> 8) % 3u)) % 4u;
        const float    alpha     = 0.65f + 0.30f * (static_cast<float>((h >> 16) & 255u) / 255.0f);
        sw[primary]   = alpha;
        sw[secondary] = 1.0f - alpha;
    } else {
        for (int i = 0; i < 4; ++i) sw[i] /= sum;
    }

    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> lat(16 * 16, 0.0f);
    for (int gy = 0; gy < 4; ++gy) {
        for (int gx = 0; gx < 4; ++gx) {
            const size_t base = static_cast<size_t>(gy * 4 + gx) * 16u;
            const float ux = (static_cast<float>(gx) - 1.5f) / 1.5f;
            const float uy = (static_cast<float>(gy) - 1.5f) / 1.5f;
            const float r  = std::hypot(ux, uy);
            lat[base + 0]  = ux;
            lat[base + 1]  = uy;
            lat[base + 2]  = static_cast<float>(std::cos((kPi * gx) / 3.0));
            lat[base + 3]  = static_cast<float>(std::sin((kPi * gx) / 3.0));
            lat[base + 4]  = static_cast<float>(std::cos((kPi * gy) / 3.0));
            lat[base + 5]  = static_cast<float>(std::sin((kPi * gy) / 3.0));
            lat[base + 6]  = r;
            lat[base + 7]  = ux * uy;
            lat[base + 8]  = sw[0];
            lat[base + 9]  = sw[1];
            lat[base + 10] = sw[2];
            lat[base + 11] = sw[3];
            lat[base + 12] = ux * sw[0];
            lat[base + 13] = uy * sw[1];
            lat[base + 14] = r * sw[2];
            lat[base + 15] = (ux - uy) * sw[3];
        }
    }
    return lat;
}

const char* fused_kind_name(llmoo::FusedStepKind k) {
    using K = llmoo::FusedStepKind;
    switch (k) {
        case K::SingleOp:            return "SingleOp";
        case K::FusedQKV:            return "FusedQKV";
        case K::FusedParallelLinear: return "FusedParallelLinear";
        case K::FusedGateUpSwiGLU:   return "FusedGateUpSwiGLU";
        case K::FusedGateUpGeGLU:    return "FusedGateUpGeGLU";
        case K::FusedRopeCache:      return "FusedRopeCache";
        case K::FusedResidualNorm:   return "FusedResidualNorm";
        case K::FusedLinearResidual: return "FusedLinearResidual";
#ifdef LLMOO_HAS_IR_XRAY
        case K::FusedElemChain:      return "FusedElemChain";
#endif
#ifdef LLMOO_HAS_OPTIMIZE_OPS
        case K::FusedMoeRouterTopK:  return "FusedMoeRouterTopK";
#endif
    }
    return "SingleOp";
}

json build_compiled_ir_xray_json(const llmoo::CompiledIR& compiled) {
#ifdef LLMOO_HAS_IR_XRAY
    try {
        return json::parse(llmoo::format_compiled_ir_xray_json(compiled));
    } catch (...) {}
#endif
    json fused_counts = {
        {"SingleOp", 0},
        {"FusedQKV", 0},
        {"FusedParallelLinear", 0},
        {"FusedGateUpSwiGLU", 0},
        {"FusedGateUpGeGLU", 0},
        {"FusedRopeCache", 0},
        {"FusedResidualNorm", 0},
        {"FusedLinearResidual", 0},
        {"FusedElemChain", 0},
    };
    for (const auto& step : compiled.exec_plan) {
        const std::string kname = fused_kind_name(step.kind);
        fused_counts[kname] = fused_counts.value(kname, 0) + 1;
    }

    const int raw_ops = static_cast<int>(compiled.ir.ops.size());
    const int post_ops = static_cast<int>(compiled.ir.ops.size());
    const int exec_steps = static_cast<int>(compiled.exec_plan.size());
    const int vslots = static_cast<int>(compiled.slot_to_phys_buf.size());
    const int pbufs = static_cast<int>(compiled.phys_buf_dims.size());

    std::ostringstream zh, en;
    zh << "=== 6-Pass 编译器 IR 优化与融合报告 ===\n"
       << "• 自定义块代数折叠: 0 次\n"
       << "• 算子融合归并: " << raw_ops << " 原始算子 -> " << exec_steps << " 执行步 "
       << "(FusedQKV=" << fused_counts["FusedQKV"].get<int>()
       << ", FusedGateUpSwiGLU=" << fused_counts["FusedGateUpSwiGLU"].get<int>()
       << ", FusedResidualNorm=" << fused_counts["FusedResidualNorm"].get<int>()
       << ", FusedRopeCache=" << fused_counts["FusedRopeCache"].get<int>()
       << ", FusedLinearResidual=" << fused_counts["FusedLinearResidual"].get<int>()
       << ", FusedElemChain=" << fused_counts["FusedElemChain"].get<int>() << ")\n"
       << "• Prefill 末 Token 自动切片点: op #" << compiled.prefill_last_token_slice_op << "\n"
       << "• Pass-6 活跃度显存着色: " << vslots << " 虚拟槽 -> " << pbufs << " 物理 GPU 缓冲区 ("
       << compiled.total_phys_buf_elems_per_tok << " floats/tok)";

    en << "=== 6-Pass Compiler IR Optimization & Fusion Report ===\n"
       << "• Custom Block Algebraic Folds: 0\n"
       << "• Kernel Fusion: " << raw_ops << " raw ops -> " << exec_steps << " exec steps "
       << "(FusedQKV=" << fused_counts["FusedQKV"].get<int>()
       << ", FusedGateUpSwiGLU=" << fused_counts["FusedGateUpSwiGLU"].get<int>()
       << ", FusedResidualNorm=" << fused_counts["FusedResidualNorm"].get<int>()
       << ", FusedRopeCache=" << fused_counts["FusedRopeCache"].get<int>()
       << ", FusedLinearResidual=" << fused_counts["FusedLinearResidual"].get<int>()
       << ", FusedElemChain=" << fused_counts["FusedElemChain"].get<int>() << ")\n"
       << "• Prefill Last-Token Slice Op: #" << compiled.prefill_last_token_slice_op << "\n"
       << "• Pass-6 Liveness Buffer Reduction: " << vslots << " virtual slots -> " << pbufs << " physical GPU buffers ("
       << compiled.total_phys_buf_elems_per_tok << " floats/tok)";

    return {
        {"raw_ops_before_opt",           raw_ops},
        {"post_opt_op_count",            post_ops},
        {"folded_custom_blocks",         json::array()},
        {"exec_step_count",              exec_steps},
        {"fused_counts",                 fused_counts},
        {"prefill_last_token_slice_op",  compiled.prefill_last_token_slice_op},
        {"virtual_slot_count",           vslots},
        {"physical_buf_count",           pbufs},
        {"total_phys_buf_elems_per_tok", compiled.total_phys_buf_elems_per_tok},
        {"total_cache_bytes",            compiled.total_cache_bytes},
        {"report_zh",                    zh.str()},
        {"report_en",                    en.str()},
    };
}

// ============================================================================
// Persistent @use("...") Sync & Conflict Diff Helper (Works Pre & Post Wave-2!)
// ============================================================================
struct BridgeUseSyncResult {
    std::string status = "no_use";
    bool        ok     = true;
    bool        changed = false;
    std::string use_path;
    std::string current_arch;
    std::string synthesized_arch;
    std::string new_source;
    std::string unified_diff;
    std::string error_message;
};

#ifndef LLMOO_HAS_USE_SYNC_API
std::string normalize_arch_for_compare(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    bool in_line_comment = false;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_line_comment) {
            if (c == '\n') in_line_comment = false;
            continue;
        }
        if (!in_str && c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            in_line_comment = true;
            ++i;
            continue;
        }
        if (c == '"' && (i == 0 || s[i - 1] != '\\')) {
            in_str = !in_str;
            out.push_back(c);
            continue;
        }
        if (in_str) {
            out.push_back(c);
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            out.push_back(c);
        }
    }
    return out;
}

std::string build_simple_unified_diff(const std::string& old_text,
                                      const std::string& new_text,
                                      const std::string& use_path) {
    auto split_lines = [](const std::string& s) {
        std::vector<std::string> lines;
        std::istringstream iss(s);
        std::string ln;
        while (std::getline(iss, ln)) {
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            lines.push_back(ln);
        }
        return lines;
    };
    const auto a = split_lines(old_text);
    const auto b = split_lines(new_text);
    std::ostringstream diff;
    diff << "--- current fn arch\n";
    diff << "+++ @use(\"" << use_path << "\") fn arch\n";
    diff << "@@ -1," << a.size() << " +1," << b.size() << " @@\n";
    const size_t max_n = std::max(a.size(), b.size());
    for (size_t i = 0; i < max_n; ++i) {
        if (i < a.size() && i < b.size() && a[i] == b[i]) {
            diff << " " << a[i] << "\n";
        } else {
            if (i < a.size()) diff << "-" << a[i] << "\n";
            if (i < b.size()) diff << "+" << b[i] << "\n";
        }
    }
    return diff.str();
}

bool find_fn_arch_span(const std::string& src, size_t& out_start, size_t& out_end) {
    size_t pos = 0;
    while (pos < src.size()) {
        size_t found = src.find("fn arch", pos);
        if (found == std::string::npos) return false;
        size_t line_start = src.rfind('\n', found);
        line_start = (line_start == std::string::npos) ? 0 : line_start + 1;
        size_t comment_pos = src.find("//", line_start);
        if (comment_pos != std::string::npos && comment_pos < found) {
            pos = found + 7;
            continue;
        }
        size_t brace = src.find('{', found);
        if (brace == std::string::npos) return false;
        int depth = 0;
        bool in_str = false;
        bool in_cmt = false;
        for (size_t i = brace; i < src.size(); ++i) {
            char c = src[i];
            if (in_cmt) {
                if (c == '\n') in_cmt = false;
                continue;
            }
            if (!in_str && c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
                in_cmt = true;
                ++i;
                continue;
            }
            if (c == '"' && (i == 0 || src[i - 1] != '\\')) {
                in_str = !in_str;
                continue;
            }
            if (!in_str) {
                if (c == '{') ++depth;
                else if (c == '}') {
                    --depth;
                    if (depth == 0) {
                        out_start = line_start;
                        out_end   = i + 1;
                        return true;
                    }
                }
            }
        }
        return false;
    }
    return false;
}

std::string enhance_fallback_synthesized_arch(const std::string& raw_arch) {
    std::string out = raw_arch;
    const std::string comment_line = "    // The following code is generated from @use; please do not modify.\n";
    const std::string sig = "fn arch(cfg: Config) -> Arch {\n";
    auto sig_pos = out.find(sig);
    if (sig_pos != std::string::npos && out.find("generated from @use") == std::string::npos) {
        out.insert(sig_pos + sig.size(), comment_line);
    }
    if (out.find("weight token_embd(") != std::string::npos && out.find("weight output(") == std::string::npos) {
        auto emb_pos = out.find("weight token_embd(");
        auto eol = out.find('\n', emb_pos);
        if (eol != std::string::npos) {
            out.insert(eol + 1, "    weight output(\"output.weight\"): f32[n_embd, n_vocab] fallback(token_embd);\n");
        }
    }
    return out;
}

std::string strip_use_directive_for_legacy_compiler(const std::string& src) {
    std::istringstream iss(src);
    std::ostringstream oss;
    std::string line;
    bool first = true;
    while (std::getline(iss, line)) {
        if (!first) oss << '\n';
        first = false;
        std::string trimmed = line;
        size_t s = trimmed.find_first_not_of(" \t\r");
        if (s != std::string::npos && trimmed.compare(s, 4, "@use") == 0) {
            oss << "// " << line;
        } else {
            oss << line;
        }
    }
    if (!src.empty() && src.back() == '\n') oss << '\n';
    return oss.str();
}
#endif

BridgeUseSyncResult run_oom_use_sync(const std::string&                   src,
                                     bool                                 apply_conflict,
                                     const std::string&                   base_dir,
                                     const llmoo::oom::ModelHeaderReadFn& reader) {
    BridgeUseSyncResult out;
    out.new_source = src;
#ifdef LLMOO_HAS_USE_SYNC_API
    llmoo::oom::ScopedVirtualOomOverlay overlay(&g_vfs_text);
    auto res = llmoo::oom::sync_oom_use_directive(src, apply_conflict, base_dir, reader);
    using S = llmoo::oom::OomUseSyncStatus;
    switch (res.status) {
        case S::NoUse:            out.status = "no_use"; break;
        case S::InvalidPlacement: out.status = "invalid_placement"; break;
        case S::MissingTarget:    out.status = "missing_target"; break;
        case S::InspectError:     out.status = "inspect_error"; break;
        case S::InSync:           out.status = "in_sync"; break;
        case S::Inserted:         out.status = "inserted"; break;
        case S::Conflict:         out.status = "conflict"; break;
        case S::Applied:          out.status = "applied"; break;
    }
    out.ok               = res.ok;
    out.changed          = res.changed;
    out.use_path         = res.use_path;
    out.current_arch     = res.current_arch;
    out.synthesized_arch = res.synthesized_arch;
    out.new_source       = res.new_source.empty() ? src : res.new_source;
    out.unified_diff     = res.unified_diff;
    out.error_message    = res.error_message;
    return out;
#else
    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> pdiags;
    (void)llmoo::oom::parse_oom(src, mod, pdiags);
    if (!mod.has_use_directive) {
        out.status = "no_use";
        out.ok     = true;
        return out;
    }
    out.use_path = mod.use_model_path;
    if (mod.use_inside_arch) {
        out.status        = "invalid_placement";
        out.ok            = false;
        out.error_message = "error[E055]: @use(\"" + mod.use_model_path + "\") must be placed directly above 'fn arch', not inside it.";
        return out;
    }

    std::string mapped_vpath;
    uint64_t mapped_size = 0;
    std::vector<uint8_t> vfs_bytes;
    const bool target_exists =
        find_mapped_local_file(mod.use_model_path, base_dir, mapped_vpath, mapped_size) ||
        vfs_read_bytes_any(mod.use_model_path, base_dir, vfs_bytes);

    if (!target_exists) {
        out.status = "missing_target";
        out.ok     = true;
        return out;
    }

    llmoo::io::ParsedModel meta;
    std::string inspect_err;
    if (!reader || !reader(mod.use_model_path, meta, &inspect_err)) {
        out.status        = "inspect_error";
        out.ok            = false;
        out.error_message = inspect_err.empty() ? ("Failed to inspect @use target: " + mod.use_model_path) : inspect_err;
        return out;
    }

    out.synthesized_arch = enhance_fallback_synthesized_arch(llmoo::oom::synthesize_arch_fn_from_model(meta));
    while (!out.synthesized_arch.empty() && out.synthesized_arch.back() == '\n') {
        out.synthesized_arch.pop_back();
    }

    size_t arch_start = 0, arch_end = 0;
    const bool has_arch = find_fn_arch_span(src, arch_start, arch_end);

    if (!has_arch) {
        size_t use_pos = src.find("@use");
        size_t use_eol = (use_pos != std::string::npos) ? src.find('\n', use_pos) : std::string::npos;
        if (use_eol == std::string::npos) {
            out.new_source = src + "\n" + out.synthesized_arch + "\n";
        } else {
            out.new_source = src.substr(0, use_eol + 1) + out.synthesized_arch + "\n" + src.substr(use_eol + 1);
        }
        out.status  = "inserted";
        out.ok      = true;
        out.changed = true;
        return out;
    }

    out.current_arch = src.substr(arch_start, arch_end - arch_start);
    while (!out.current_arch.empty() && out.current_arch.back() == '\n') {
        out.current_arch.pop_back();
    }

    if (normalize_arch_for_compare(out.current_arch) == normalize_arch_for_compare(out.synthesized_arch)) {
        out.status  = "in_sync";
        out.ok      = true;
        out.changed = false;
        return out;
    }

    out.unified_diff = build_simple_unified_diff(out.current_arch, out.synthesized_arch, mod.use_model_path);
    if (!apply_conflict) {
        out.status        = "conflict";
        out.ok            = false;
        out.changed       = false;
        out.error_message = "error[E056]: 'fn arch' differs from @use(\"" + mod.use_model_path +
                            "\"). Click 'Apply Latest @use' (or pass --apply-use) to update fn arch while keeping @use.";
        return out;
    }

    out.new_source = src.substr(0, arch_start) + out.synthesized_arch + src.substr(arch_end);
    out.status     = "applied";
    out.ok         = true;
    out.changed    = true;
    return out;
#endif
}

json use_sync_to_json(const BridgeUseSyncResult& r) {
    return {
        {"ok",               r.ok},
        {"status",           r.status},
        {"changed",          r.changed},
        {"use_path",         r.use_path},
        {"new_source",       r.new_source},
        {"unified_diff",     r.unified_diff},
        {"current_arch",     r.current_arch},
        {"synthesized_arch", r.synthesized_arch},
        {"error",            r.error_message},
    };
}

std::string format_compiled_ir_text(const llmoo::CompiledIR&          compiled,
                                    const std::vector<llmoo::ParamSpec>* params,
                                    uint64_t                          param_count,
                                    bool                              has_train_fn) {
    std::ostringstream oss;
    const double param_mb = static_cast<double>(param_count) * 4.0 / (1024.0 * 1024.0);
    oss << "=== llmoo Compiled IR (" << compiled.ir.arch_name << ") ===\n";
    oss << "Target: " << compiled.target_caps.target_name
        << " | Params: " << param_count << " (" << std::fixed << std::setprecision(2) << param_mb << " MiB f32)"
        << " | Raw Ops: " << compiled.ir.ops.size()
        << " -> Exec Steps: " << compiled.exec_plan.size()
        << " | fn train: " << (has_train_fn ? "YES" : "NO") << "\n";

    oss << "Phys Activation Buffers: " << compiled.phys_buf_dims.size()
        << " (" << compiled.total_phys_buf_elems_per_tok << " floats/tok)"
        << " | Cache Memory: " << std::setprecision(2)
        << (static_cast<double>(compiled.total_cache_bytes) / (1024.0 * 1024.0)) << " MiB"
        << " | Prefill Slice Op: " << compiled.prefill_last_token_slice_op << "\n";

    if (!compiled.caches.empty()) {
        oss << "\n--- Resolved Caches (" << compiled.caches.size() << ") ---\n";
        for (const auto& c : compiled.caches) {
            oss << "  cache " << c.name
                << " : " << llmoo::cache_mode_name(c.mode)
                << "<" << llmoo::dtype_name(c.dtype) << ">"
                << "[len=" << c.length << ", dim=" << c.feature_dim << "]"
                << " layers=" << c.n_layers
                << " (" << (c.total_bytes / 1024) << " KiB)\n";
        }
    }

    if (params && !params->empty()) {
        oss << "\n--- Weights (" << params->size() << ") ---\n";
        const size_t limit = std::min<size_t>(params->size(), 24);
        for (size_t i = 0; i < limit; ++i) {
            const auto& p = (*params)[i];
            oss << "  [" << std::setw(2) << i << "] " << p.name << " : " << llmoo::dtype_name(p.dtype) << "[";
            for (size_t d = 0; d < p.shape.size(); ++d) {
                if (d > 0) oss << ", ";
                oss << p.shape[d];
            }
            oss << "]" << (p.trainable ? "" : " (frozen)") << "\n";
        }
        if (params->size() > limit) {
            oss << "  ... (+" << (params->size() - limit) << " more weights)\n";
        }
    }

    oss << "\n--- Execution Plan (" << compiled.exec_plan.size() << " steps) ---\n";
    const size_t max_steps = std::min<size_t>(compiled.exec_plan.size(), 96);
    for (size_t s = 0; s < max_steps; ++s) {
        const auto& step = compiled.exec_plan[s];
        oss << "  #" << std::setw(3) << s << " " << std::left << std::setw(20) << fused_kind_name(step.kind) << std::right;
        if (step.op_begin >= 0 && static_cast<size_t>(step.op_begin) < compiled.ir.ops.size()) {
            const auto& op = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
            oss << " ";
            if (op.layer_idx >= 0) oss << "[L" << op.layer_idx << "] ";
            if (step.kind == llmoo::FusedStepKind::SingleOp) {
                oss << llmoo::op_type_name(op.op);
                if (!op.weight.empty()) oss << "(" << op.weight << ")";
                if (!op.bias.empty()) oss << " + " << op.bias;
            } else {
                oss << "ops[" << step.op_begin << ".." << step.op_end << "): ";
                for (int k = step.op_begin; k < step.op_end && static_cast<size_t>(k) < compiled.ir.ops.size(); ++k) {
                    if (k > step.op_begin) oss << " + ";
                    oss << llmoo::op_type_name(compiled.ir.ops[static_cast<size_t>(k)].op);
                }
            }
            if (static_cast<size_t>(step.op_begin) < compiled.op_shapes.size()) {
                const auto& sh0 = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const int end_idx = std::max(step.op_begin, step.op_end - 1);
                const auto& sh1 = compiled.op_shapes[static_cast<size_t>(
                    std::min<size_t>(static_cast<size_t>(end_idx), compiled.op_shapes.size() - 1))];
                oss << "   (" << sh0.in0_dim << " -> " << sh1.out_dim << ")";
            }
        }
        oss << "\n";
    }
    if (compiled.exec_plan.size() > max_steps) {
        oss << "  ... (+" << (compiled.exec_plan.size() - max_steps) << " more steps)\n";
    }
    return oss.str();
}

json diag_to_json(const llmoo::oom::Diagnostic& d) {
    return {
        {"line",     d.span.line},
        {"col",      d.span.col},
        {"end_line", d.span.end_line},
        {"end_col",  d.span.end_col},
        {"severity", static_cast<int>(d.severity)},
        {"code",     d.code},
        {"message",  d.message},
        {"detail",   d.detail},
        {"hint",     d.hint},
    };
}

json span_to_lsp_range_json(const llmoo::oom::SourceSpan& sp) {
    return {
        {"start", {{"line", std::max(0, sp.line)},     {"character", std::max(0, sp.col)}}},
        {"end",   {{"line", std::max(0, sp.end_line)}, {"character", std::max(0, sp.end_col)}}},
    };
}

json arch_highlights_to_json(const std::vector<llmoo::oom::ArchHighlightSymbol>& syms) {
    json arr = json::array();
    for (const auto& s : syms) {
        json ranges = json::array();
        for (const auto& sp : s.ranges) ranges.push_back(span_to_lsp_range_json(sp));
        json trig = json::array();
        for (const auto& sp : s.trigger_ranges) trig.push_back(span_to_lsp_range_json(sp));
        arr.push_back({
            {"id",            s.id},
            {"name",          s.name},
            {"kind",          s.kind},
            {"darkBg",        s.dark_bg},
            {"brightBg",      s.bright_bg},
            {"brightBorder",  s.bright_border},
            {"brightFg",      s.bright_fg},
            {"relatedIds",    s.related_ids},
            {"ranges",        std::move(ranges)},
            {"triggerRanges", std::move(trig)},
        });
    }
    return arr;
}

json train_spec_to_json(const llmoo::oom::CompiledTrainSpec& sp) {
    json attrs = json::object();
    for (const auto& [k, v] : sp.dataset_attrs) {
        if (auto* s = std::get_if<std::string>(&v)) attrs[k] = *s;
        else if (auto* i = std::get_if<int64_t>(&v)) attrs[k] = *i;
        else if (auto* d = std::get_if<double>(&v)) attrs[k] = *d;
        else if (auto* b = std::get_if<bool>(&v)) attrs[k] = *b;
        else if (auto* sl = std::get_if<std::vector<std::string>>(&v)) attrs[k] = *sl;
    }
    return {
        {"present",           sp.present},
        {"dataset_format",    sp.dataset_format},
        {"dataset_attrs",     attrs},
        {"optimizer_type",    sp.optimizer_type},
        {"lr",                sp.lr},
        {"weight_decay",      sp.weight_decay},
        {"beta1",             sp.beta1},
        {"beta2",             sp.beta2},
        {"grad_clip",         sp.grad_clip},
        {"lr_schedule",       sp.lr_schedule},
        {"warmup_steps",      sp.warmup_steps},
        {"loss_type",         sp.loss_type},
        {"epochs",            sp.epochs},
        {"batch_size",        sp.batch_size},
        {"seed",              sp.seed},
        {"log_every",         sp.log_every},
        {"log_format",        sp.log_format},
        {"metrics",           sp.metrics},
        {"checkpoint_path",   sp.checkpoint_path},
        {"checkpoint_format", sp.checkpoint_format},
        {"save_best",         sp.save_best},
    };
}

void detect_io_from_compiled(const llmoo::CompiledIR& compiled,
                             const llmoo::ModelConfig& cfg,
                             std::string& out_mode,
                             int& out_in_dim,
                             int& out_out_dim) {
    bool has_emb = false;
    for (const auto& op : compiled.ir.ops) {
        if (op.op == llmoo::OpType::EMBEDDING) {
            has_emb = true;
            break;
        }
    }
    out_mode = has_emb ? "tokens" : "tensor";
    out_in_dim = 0;
    out_out_dim = 0;
    if (!compiled.op_shapes.empty()) {
        out_in_dim  = compiled.op_shapes.front().in0_dim;
        out_out_dim = compiled.op_shapes.back().out_dim;
    }
    if (out_in_dim <= 0)  out_in_dim  = cfg.get_int("in_dim", 0);
    if (out_out_dim <= 0) out_out_dim = cfg.get_any_or<int>({"out_dim", "n_cls", "n_vocab"}, 0);
}

uint64_t count_weight_params(const llmoo::TensorShapeMap& shapes) {
    uint64_t total = 0;
    for (const auto& [_, sh] : shapes) {
        total += static_cast<uint64_t>(std::max<int64_t>(0, sh.numel()));
    }
    return total;
}

uint64_t count_param_specs(const std::vector<llmoo::ParamSpec>& params) {
    uint64_t total = 0;
    for (const auto& p : params) {
        int64_t n = 1;
        for (int64_t d : p.shape) n *= std::max<int64_t>(1, d);
        total += static_cast<uint64_t>(n);
    }
    return total;
}

bool parse_cfg_json_into(const char* cfg_json, llmoo::ModelConfig& cfg, std::string& err) {
    if (!cfg_json || cfg_json[0] == '\0') return true;
    try {
        json j = json::parse(cfg_json);
        if (j.is_object()) {
            cfg.merge_json(j, true);
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("Invalid config JSON: ") + ex.what();
        return false;
    }
}

std::string active_backend_label() {
    return (g_backend_kind == "cpu") ? "CPU" : "WebGPU";
}

std::string model_last_error_str() {
#ifdef LLMOO_HAS_MULTI_BACKEND_SWITCH
    if (g_model && !g_model->last_error().empty()) {
        return g_model->last_error();
    }
#endif
    return {};
}

std::string format_backend_error(const std::string& base_msg) {
    const std::string detail = model_last_error_str();
    return detail.empty() ? base_msg : (base_msg + ": " + detail);
}

bool ensure_active_model(std::string& err) {
    if (g_backend_kind == "cpu") {
#ifdef LLMOO_HAS_MULTI_BACKEND_SWITCH
        if (!g_model || g_model_backend_kind != "cpu") {
            g_model              = std::make_unique<llmoo::Model>(llmoo::create_cpu_backend());
            g_model_backend_kind = "cpu";
        }
        return true;
#else
        err = "CPU backend switch requires LLMOO_HAS_MULTI_BACKEND_SWITCH support in core C++ headers.";
        return false;
#endif
    }

    if (!g_model || g_model_backend_kind != "wgpu") {
        g_model              = std::make_unique<llmoo::Model>();
        g_model_backend_kind = "wgpu";
    }
    const std::string bname = g_model->backend_name();
    g_wgpu_ready = (bname.find("unavailable") == std::string::npos);
    if (!g_wgpu_ready) {
        err = "WebGPU adapter/device unavailable in this browser context (" + bname +
              "). Switch the top-bar backend selector to CPU (WASM) to compile, train, and run without WebGPU.";
        return false;
    }
    return true;
}

bool init_model_from_oom_internal(const std::string& path_norm,
                                  const std::string& source,
                                  const llmoo::ModelConfig& in_cfg,
                                  uint32_t seed,
                                  json& out_json) {
    std::string err;
    if (!ensure_active_model(err)) {
        out_json = {{"ok", false}, {"backend_kind", g_backend_kind}, {"error", err}};
        return false;
    }

    const std::string base_dir = vpath_parent(path_norm);
    llmoo::oom::ScopedVirtualOomOverlay overlay(&g_vfs_text);

    auto reader = make_vfs_model_header_reader(base_dir);
    auto sync   = run_oom_use_sync(source, /*apply_conflict=*/true, base_dir, reader);
    if (!sync.ok) {
        out_json = {
            {"ok", false},
            {"error", sync.error_message},
            {"human_error", sync.error_message},
        };
        return false;
    }
    const std::string eff_source = (sync.changed && !sync.new_source.empty()) ? sync.new_source : source;
    if (sync.changed && !g_locked_paths.count(path_norm) && ends_with(path_norm, ".oom")) {
        g_vfs_bytes[path_norm].assign(eff_source.begin(), eff_source.end());
        sync_lsp_virtual_path(path_norm, eff_source);
    }

    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> parse_diags;
    if (!llmoo::oom::parse_oom(eff_source, mod, parse_diags)) {
        out_json = {
            {"ok", false},
            {"error", "Parse error in " + path_norm},
            {"human_error", llmoo::oom::format_oom_diagnostics_human(eff_source, parse_diags, path_norm)},
        };
        return false;
    }
    llmoo::oom::TypeCheckResult tc = llmoo::oom::typecheck_oom(mod, base_dir);
    if (!tc.ok) {
        out_json = {
            {"ok", false},
            {"error", "Typecheck error in " + path_norm},
            {"human_error", llmoo::oom::format_oom_diagnostics_human(eff_source, tc.diagnostics, path_norm)},
        };
        return false;
    }

    llmoo::ModelConfig cfg = in_cfg;
    std::string arch_name = !mod.arch_names.empty() ? mod.arch_names.front() : vpath_stem(path_norm);
    if (arch_name.empty()) arch_name = "custom_oom";
    cfg.arch = arch_name;
    cfg.set("arch", arch_name);
    if (!cfg.has("n_ctx")) cfg.set("n_ctx", 256);

    std::vector<llmoo::ParamSpec> params;
    if (!llmoo::oom::extract_oom_param_specs(eff_source, cfg, params, &err, base_dir)) {
        out_json = {{"ok", false}, {"error", err}, {"human_error", err}};
        return false;
    }

    const uint64_t total_params = count_param_specs(params);
    const uint64_t f32_bytes    = total_params * 4ULL;
    // Safety guard against accidentally allocating multi-GB LLM weights (e.g. Qwen3-4B) from scratch in browser WASM
    constexpr uint64_t kMaxBrowserInitBytes = 512ULL * 1024ULL * 1024ULL;
    if (f32_bytes > kMaxBrowserInitBytes) {
        std::ostringstream msg;
        msg << "Architecture '" << arch_name << "' declares " << total_params
            << " parameters (" << std::fixed << std::setprecision(1)
            << (static_cast<double>(f32_bytes) / (1024.0 * 1024.0))
            << " MiB F32), exceeding the 512 MiB browser " << active_backend_label() << " scratch-init safety limit. "
            << "Use Compile for static IR inspection, load a quantized weight file, or override smaller dimensions in config.";
        out_json = {
            {"ok", false},
            {"error", msg.str()},
            {"param_count", total_params},
        };
        return false;
    }

    // Register current live `.oom` source under a studio arch key (and its declared arch name)
    const std::string reg_arch = arch_name;
    llmoo::ArchRegistry::instance().register_oom_arch(reg_arch, eff_source, base_dir);
    cfg.arch = reg_arch;
    cfg.set("arch", reg_arch);

    if (!g_model->init_empty(cfg, static_cast<uint64_t>(seed))) {
        const std::string base_err =
            "Model::init_empty failed on " + active_backend_label() + " backend for arch '" + reg_arch + "'";
        out_json = {
            {"ok", false},
            {"backend_kind", g_backend_kind},
            {"backend_name", g_model->backend_name()},
            {"error", format_backend_error(base_err)},
        };
        return false;
    }

    g_meta.ready       = true;
    g_meta.arch        = reg_arch;
    g_meta.oom_path    = path_norm;
    g_meta.oom_source  = eff_source;
    g_meta.param_count = count_weight_params(g_model->weight_shapes());
    detect_io_from_compiled(g_model->compiled_ir(), g_model->config(), g_meta.input_mode, g_meta.in_dim, g_meta.out_dim);
    g_meta.ir_text = format_compiled_ir_text(g_model->compiled_ir(), &params, g_meta.param_count, mod.train_fn.present);

    out_json = {
        {"ok",             true},
        {"arch",           g_meta.arch},
        {"backend_kind",   g_backend_kind},
        {"backend_name",   g_model->backend_name()},
        {"param_count",    g_meta.param_count},
        {"n_ctx",          g_model->config().get_int("n_ctx", 4096)},
        {"input_mode",     g_meta.input_mode},
        {"modality",       detect_modality(g_meta.arch, g_meta.input_mode)},
        {"in_dim",         g_meta.in_dim},
        {"out_dim",        g_meta.out_dim},
        {"has_train_fn",   mod.train_fn.present},
        {"updated_source", sync.changed ? json(eff_source) : json(nullptr)},
        {"ir_text",        g_meta.ir_text},
    };
    return true;
}

float compute_scheduled_lr(const llmoo::oom::CompiledTrainSpec& spec, int step, int total_steps) {
    const double base_lr = spec.lr;
    if (total_steps <= 1) return static_cast<float>(base_lr);
    if (spec.warmup_steps > 0 && step < spec.warmup_steps) {
        return static_cast<float>(base_lr * static_cast<double>(step + 1) / static_cast<double>(spec.warmup_steps));
    }
    if (spec.lr_schedule == "cosine") {
        const int eff_step  = std::max(0, step - spec.warmup_steps);
        const int eff_total = std::max(1, total_steps - spec.warmup_steps);
        const double progress = std::min(1.0, static_cast<double>(eff_step) / static_cast<double>(eff_total));
        const double scale = 0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
        return static_cast<float>(base_lr * scale);
    }
    if (spec.lr_schedule == "linear") {
        const int eff_step  = std::max(0, step - spec.warmup_steps);
        const int eff_total = std::max(1, total_steps - spec.warmup_steps);
        const double progress = std::min(1.0, static_cast<double>(eff_step) / static_cast<double>(eff_total));
        return static_cast<float>(base_lr * std::max(0.05, 1.0 - progress));
    }
    return static_cast<float>(base_lr);
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
const char* llmoo_init_webgpu() {
    ensure_lsp_model_reader();
    std::string err;
    if (!ensure_active_model(err)) {
        return ret_json({
            {"ok",           false},
            {"has_webgpu",   g_wgpu_ready},
            {"backend_kind", g_backend_kind},
            {"backend_name", g_model ? g_model->backend_name() : (g_backend_kind == "cpu" ? "CPU" : "WGPU(unavailable)")},
            {"formats",      llmoo::data::DatasetLoaderRegistry::instance().list_formats()},
            {"error",        err},
        });
    }
    const llmoo::HardwareSpec hw = g_model->hardware_spec();
    return ret_json({
        {"ok",           true},
        {"has_webgpu",   g_wgpu_ready},
        {"backend_kind", g_backend_kind},
        {"backend_name", g_model->backend_name()},
        {"device_name",  hw.device_name},
        {"vram_bytes",   hw.vram_bytes},
        {"formats",      llmoo::data::DatasetLoaderRegistry::instance().list_formats()},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_set_backend(const char* kind) {
    ensure_lsp_model_reader();
    const std::string target = kind ? to_lower_str(std::string(kind)) : std::string();
    if (target != "wgpu" && target != "cpu") {
        return ret_json({
            {"ok",           false},
            {"backend_kind", g_backend_kind},
            {"backend_name", g_model ? g_model->backend_name() : (g_backend_kind == "cpu" ? "CPU" : "WGPU(unavailable)")},
            {"has_webgpu",   g_wgpu_ready},
            {"error",        "Invalid backend kind '" + target + "' (expected 'wgpu' or 'cpu')."},
        });
    }

    // Stop any active training and reset model readiness before swapping backend
    g_train.active = false;
    g_train.ds     = llmoo::data::LoadedDataset{};
    g_train.indices.clear();
    g_meta.ready = false;

    if (target == "cpu") {
#ifdef LLMOO_HAS_MULTI_BACKEND_SWITCH
        g_backend_kind       = "cpu";
        g_model              = std::make_unique<llmoo::Model>(llmoo::create_cpu_backend());
        g_model_backend_kind = "cpu";
        return ret_json({
            {"ok",           true},
            {"backend_kind", g_backend_kind},
            {"backend_name", g_model->backend_name()},
            {"has_webgpu",   g_wgpu_ready},
        });
#else
        return ret_json({
            {"ok",           false},
            {"backend_kind", g_backend_kind},
            {"backend_name", g_model ? g_model->backend_name() : "WGPU(Browser)"},
            {"has_webgpu",   g_wgpu_ready},
            {"error",        "CPU backend switch requires LLMOO_HAS_MULTI_BACKEND_SWITCH support."},
        });
#endif
    }

    // target == "wgpu"
    g_backend_kind       = "wgpu";
    g_model              = std::make_unique<llmoo::Model>();
    g_model_backend_kind = "wgpu";
    const std::string bname = g_model->backend_name();
    g_wgpu_ready = (bname.find("unavailable") == std::string::npos);
    if (!g_wgpu_ready) {
        return ret_json({
            {"ok",           false},
            {"backend_kind", g_backend_kind},
            {"backend_name", bname},
            {"has_webgpu",   false},
            {"error",        "WebGPU adapter/device unavailable in this browser context (" + bname +
                             "). Switch the top-bar backend selector to CPU (WASM) to continue without WebGPU."},
        });
    }
    return ret_json({
        {"ok",           true},
        {"backend_kind", g_backend_kind},
        {"backend_name", bname},
        {"has_webgpu",   true},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_get_backend() {
    ensure_lsp_model_reader();
    const std::string bname = g_model
        ? std::string(g_model->backend_name())
        : (g_backend_kind == "cpu" ? "CPU" : "WGPU(Browser)");
    return ret_json({
        {"ok",           true},
        {"backend_kind", g_backend_kind},
        {"backend_name", bname},
        {"has_webgpu",   g_wgpu_ready},
    });
}

EMSCRIPTEN_KEEPALIVE
int llmoo_vfs_set_file(const char* path, const uint8_t* data, uint32_t size) {
    ensure_lsp_model_reader();
    if (!path || path[0] == '\0') return 0;
    const std::string norm = norm_vpath(path);
    if (norm.empty()) return 0;

    // Immutable locked docs can only be populated once on initial boot
    if (g_locked_paths.count(norm) && g_vfs_bytes.count(norm)) {
        return 0;
    }

    std::vector<uint8_t> buf;
    if (data && size > 0) {
        buf.assign(data, data + size);
    }
    g_vfs_bytes[norm] = std::move(buf);

    if (is_text_like_path(norm)) {
        const auto& stored = g_vfs_bytes[norm];
        std::string txt(reinterpret_cast<const char*>(stored.data()), stored.size());
        sync_lsp_virtual_path(norm, txt);
    } else if (is_model_binary_path(norm)) {
        g_lsp.set_virtual_binary_file(norm, g_vfs_bytes[norm]);
    }
    return 1;
}

EMSCRIPTEN_KEEPALIVE
int llmoo_vfs_remove_file(const char* path) {
    if (!path || path[0] == '\0') return 0;
    const std::string norm = norm_vpath(path);
    if (g_locked_paths.count(norm) || is_arch_protected_path(norm)) {
        return 0; // Immutable built-in documentation & arch/ scripts cannot be removed
    }
    g_vfs_bytes.erase(norm);
    g_mapped_local_files.erase(norm);
    remove_lsp_virtual_path(norm);
    g_lsp.remove_virtual_binary_file(norm);
    return 1;
}

EMSCRIPTEN_KEEPALIVE
int llmoo_vfs_map_local_file(const char* path, double total_size) {
    ensure_lsp_model_reader();
    if (!path || path[0] == '\0' || total_size <= 0.0) return 0;
    const std::string norm = norm_vpath(path);
    if (norm.empty() || g_locked_paths.count(norm)) return 0;

    // Zero-upload / zero-copy: NEVER copy payload bytes into g_vfs_bytes!
    g_vfs_bytes.erase(norm);
    g_mapped_local_files[norm] = static_cast<uint64_t>(total_size);
    if (is_model_binary_path(norm)) {
        g_lsp.set_virtual_binary_file(norm, {});
    }
    return 1;
}

EMSCRIPTEN_KEEPALIVE
int llmoo_vfs_unmap_local_file(const char* path) {
    if (!path || path[0] == '\0') return 0;
    const std::string norm = norm_vpath(path);
    g_mapped_local_files.erase(norm);
    g_lsp.remove_virtual_binary_file(norm);
    return 1;
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_vfs_get_mapped_stats() {
    json mapped = json::array();
    bool any_in_vfs_bytes = false;
    for (const auto& [p, sz] : g_mapped_local_files) {
        const bool in_vfs = (g_vfs_bytes.count(p) > 0);
        if (in_vfs) any_in_vfs_bytes = true;
        mapped.push_back({{"path", p}, {"size", sz}, {"in_vfs_bytes", in_vfs}});
    }
    return ret_json({
        {"ok",                        true},
        {"mapped_files",              mapped},
        {"total_pread_calls",         g_local_pread_calls},
        {"total_pread_bytes",         g_local_pread_bytes},
        {"vfs_bytes_contains_mapped", any_in_vfs_bytes},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_pread_load_parsed_summary(const char* model_path, int max_ctx) {
    ensure_lsp_model_reader();
    const std::string m_norm = norm_vpath(model_path ? model_path : "");
    std::string mapped_vpath;
    uint64_t mapped_size = 0;
    if (!find_mapped_local_file(m_norm, "", mapped_vpath, mapped_size)) {
        return ret_json({{"ok", false}, {"error", "File is not locally mapped: " + m_norm}});
    }
    llmoo::io::ParsedModel parsed;
    std::string err;
#ifdef LLMOO_HAS_STREAM_PREAD
    llmoo::io::PreadFn pread = [mapped_vpath, mapped_size](size_t offset, uint8_t* dst, size_t nbytes) -> bool {
        return local_pread_slice(mapped_vpath, mapped_size, static_cast<uint64_t>(offset), dst, nbytes);
    };
    const bool ok = llmoo::io::load_model_pread(
        pread,
        static_cast<size_t>(std::min<uint64_t>(mapped_size, std::numeric_limits<size_t>::max())),
        max_ctx > 0 ? max_ctx : 256,
        parsed,
        &err,
        nullptr,
        0,
        mapped_vpath);
#else
    (void)max_ctx;
    const bool ok = inspect_mapped_local_metadata(mapped_vpath, mapped_size, parsed, &err);
#endif
    if (!ok) {
        return ret_json({{"ok", false}, {"error", err}});
    }
    return ret_json({
        {"ok",           true},
        {"path",         mapped_vpath},
        {"size",         mapped_size},
        {"format",       llmoo::io::model_format_name(parsed.format)},
        {"arch",         parsed.cfg.arch},
        {"tensor_count", parsed.weight_shapes.size()},
        {"pread_calls",  g_local_pread_calls},
        {"pread_bytes",  g_local_pread_bytes},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_lsp_handle(const char* jsonrpc_str) {
    ensure_lsp_model_reader();
    if (!jsonrpc_str) {
        return ret_json({{"ok", false}, {"error", "null message"}});
    }
    std::vector<std::string> notifs;
    auto resp = g_lsp.handle_message(jsonrpc_str, notifs);

    json j_resp = nullptr;
    if (resp.has_value()) {
        try { j_resp = json::parse(*resp); } catch (...) { j_resp = *resp; }
    }
    json j_notifs = json::array();
    for (const auto& n : notifs) {
        try { j_notifs.push_back(json::parse(n)); } catch (...) { j_notifs.push_back(n); }
    }
    return ret_json({
        {"ok",            true},
        {"response",      j_resp},
        {"notifications", j_notifs},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_lsp_analyze(const char* path, const char* source) {
    ensure_lsp_model_reader();
    const std::string norm = norm_vpath(path ? path : "<script.oom>");
    const std::string src  = source ? std::string(source) : std::string();
    const std::string uri  = "vfs:///" + norm;

    // Keep VFS synced with live editor text
    if (!g_locked_paths.count(norm) && ends_with(norm, ".oom")) {
        g_vfs_bytes[norm].assign(src.begin(), src.end());
        sync_lsp_virtual_path(norm, src);
    }

    auto res = g_lsp.analyze_document(uri, src);

    json j_diags = json::array();
    for (const auto& d : res.diagnostics) j_diags.push_back(diag_to_json(d));

    std::string formatted = res.formatted_diagnostics;
    bool ok_flag = res.ok;
#ifndef LLMOO_HAS_USE_SYNC_API
    if (src.find("@use") != std::string::npos) {
        auto sync_chk = run_oom_use_sync(src, false, vpath_parent(norm), make_vfs_model_header_reader(vpath_parent(norm)));
        if (sync_chk.status == "conflict" || sync_chk.status == "invalid_placement") {
            ok_flag = false;
            j_diags.push_back({
                {"line",     0},
                {"col",      0},
                {"end_line", 0},
                {"end_col",  4},
                {"severity", 1},
                {"code",     sync_chk.status == "conflict" ? "E056" : "E055"},
                {"message",  sync_chk.error_message},
                {"detail",   sync_chk.unified_diff},
                {"hint",     "Click 'Apply Latest @use' to update fn arch while preserving @use(...)"},
            });
            if (!formatted.empty()) formatted += "\n";
            formatted += sync_chk.error_message;
        }
    }
#endif

    json j_hints = json::array();
    for (const auto& h : res.inlay_hints) {
        j_hints.push_back({{"line", h.line}, {"col", h.col}, {"label", h.label}});
    }

    json j_syms = json::array();
    for (const auto& s : res.symbols) {
        j_syms.push_back({
            {"name",      s.name},
            {"container", s.container},
            {"type",      s.type.to_string()},
            {"line",      s.def_span.line},
            {"col",       s.def_span.col},
        });
    }

    return ret_json({
        {"ok",                    ok_flag},
        {"has_train_fn",          res.has_train_fn},
        {"diagnostics",           j_diags},
        {"formatted_diagnostics", formatted},
        {"inlay_hints",           j_hints},
        {"symbols",               j_syms},
        {"arch_highlights",       arch_highlights_to_json(res.arch_highlights)},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_sync_oom_use(const char* path, const char* source, int apply_conflict) {
    ensure_lsp_model_reader();
    const std::string norm     = norm_vpath(path ? path : "<script.oom>");
    const std::string base_dir = vpath_parent(norm);
    const std::string src      = source ? std::string(source) : std::string();

    auto reader = make_vfs_model_header_reader(base_dir);
    auto sync   = run_oom_use_sync(src, apply_conflict != 0, base_dir, reader);

    if (sync.ok && sync.changed && !g_locked_paths.count(norm) && ends_with(norm, ".oom")) {
        g_vfs_bytes[norm].assign(sync.new_source.begin(), sync.new_source.end());
        sync_lsp_virtual_path(norm, sync.new_source);
    }

    return ret_json(use_sync_to_json(sync));
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_expand_oom_use(const char* path, const char* source) {
    return llmoo_sync_oom_use(path, source, 0);
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_get_oom_skeleton(const char* arch_name) {
    std::string name = (arch_name && arch_name[0]) ? std::string(arch_name) : "custom_model";
    return ret_json({
        {"ok",        true},
        {"arch_name", name},
        {"source",    llmoo::oom::default_oom_skeleton(name)},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compile_oom(const char* path, const char* source, const char* cfg_json, int apply_use) {
    ensure_lsp_model_reader();
    const std::string norm     = norm_vpath(path ? path : "<script.oom>");
    const std::string base_dir = vpath_parent(norm);
    std::string       src      = source ? std::string(source) : std::string();

    // 1. Always run persistent @use("...") sync first (NEVER delete @use!)
    auto reader = make_vfs_model_header_reader(base_dir);
    auto sync   = run_oom_use_sync(src, apply_use != 0, base_dir, reader);
    if (!sync.ok) {
        std::string h_err = sync.error_message;
        if (!sync.unified_diff.empty()) {
            h_err += "\n\n" + sync.unified_diff;
        }
        return ret_json({
            {"ok",           false},
            {"has_train_fn", llmoo::oom::oom_has_train_fn(src)},
            {"use_sync",     use_sync_to_json(sync)},
            {"diagnostics",  json::array({{
                {"line", 0}, {"col", 0}, {"end_line", 0}, {"end_col", 4},
                {"severity", 1},
                {"code", sync.status == "conflict" ? "E056" : (sync.status == "invalid_placement" ? "E055" : "E020")},
                {"message", sync.error_message},
                {"detail", sync.unified_diff},
                {"hint", "Click 'Apply Latest @use' to update fn arch while preserving @use(...)"},
            }})},
            {"human_error",  h_err},
        });
    }
    if (sync.changed && !sync.new_source.empty()) {
        src = sync.new_source;
    }

    if (!g_locked_paths.count(norm) && ends_with(norm, ".oom")) {
        g_vfs_bytes[norm].assign(src.begin(), src.end());
        sync_lsp_virtual_path(norm, src);
    }

    llmoo::oom::ScopedVirtualOomOverlay overlay(&g_vfs_text);

    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> parse_diags;
    const bool parsed_ok = llmoo::oom::parse_oom(src, mod, parse_diags);
    llmoo::oom::TypeCheckResult tc = llmoo::oom::typecheck_oom(mod, base_dir);

    std::vector<llmoo::oom::Diagnostic> all_diags = parse_diags;
    all_diags.insert(all_diags.end(), tc.diagnostics.begin(), tc.diagnostics.end());

    json j_diags = json::array();
    for (const auto& d : all_diags) j_diags.push_back(diag_to_json(d));

    const std::string human_diag = llmoo::oom::format_oom_diagnostics_human(src, all_diags, norm);
    if (!parsed_ok || !tc.ok) {
        return ret_json({
            {"ok",             false},
            {"has_train_fn",   mod.train_fn.present},
            {"use_sync",       use_sync_to_json(sync)},
            {"updated_source", sync.changed ? json(src) : json(nullptr)},
            {"diagnostics",    j_diags},
            {"human_error",    human_diag},
        });
    }

    llmoo::ModelConfig cfg;
    llmoo::TensorShapeMap use_shapes;
    bool has_use_meta = false;
    if (mod.has_use_directive && !mod.use_from_forward && !mod.use_model_path.empty()) {
        llmoo::io::ParsedModel use_meta;
        if (reader && reader(mod.use_model_path, use_meta, nullptr)) {
            cfg.merge_from(use_meta.cfg, /*overwrite=*/true);
            if (!use_meta.weight_shapes.empty()) {
                use_shapes   = std::move(use_meta.weight_shapes);
                has_use_meta = true;
            }
        }
    }

    std::string cfg_err;
    if (!parse_cfg_json_into(cfg_json, cfg, cfg_err)) {
        return ret_json({
            {"ok",             false},
            {"has_train_fn",   mod.train_fn.present},
            {"use_sync",       use_sync_to_json(sync)},
            {"updated_source", sync.changed ? json(src) : json(nullptr)},
            {"diagnostics",    j_diags},
            {"human_error",    cfg_err},
        });
    }

    std::string arch_name = !mod.arch_names.empty() ? mod.arch_names.front() : vpath_stem(norm);
    if (arch_name.empty()) arch_name = "custom_oom";
    if (cfg.arch.empty()) {
        cfg.arch = arch_name;
        cfg.set("arch", arch_name);
    }
    if (!cfg.has("n_ctx")) cfg.set("n_ctx", 256);

    std::vector<llmoo::ParamSpec> params;
    std::string err;
#ifdef LLMOO_HAS_USE_SYNC_API
    const std::string& compile_src = src;
#else
    const std::string compile_src = strip_use_directive_for_legacy_compiler(src);
#endif
    if (!llmoo::oom::extract_oom_param_specs(compile_src, cfg, params, &err, base_dir)) {
        return ret_json({
            {"ok",             false},
            {"has_train_fn",   mod.train_fn.present},
            {"use_sync",       use_sync_to_json(sync)},
            {"updated_source", sync.changed ? json(src) : json(nullptr)},
            {"diagnostics",    j_diags},
            {"human_error",    err},
        });
    }

    llmoo::TensorShapeMap shapes;
    if (has_use_meta && !use_shapes.empty()) {
        shapes = std::move(use_shapes);
    } else {
        for (const auto& p : params) {
            shapes[p.name] = llmoo::TensorShape{p.shape, p.dtype, 0};
        }
    }

    llmoo::ModelIR ir;
#ifdef LLMOO_HAS_USE_SYNC_API
    llmoo::oom::OomCompileOptions copts;
    copts.apply_use     = (apply_use != 0);
    copts.base_dir      = base_dir;
    copts.source_name   = norm;
    copts.header_reader = reader;
    if (!llmoo::oom::compile_oom_to_ir_ex(src, cfg, shapes, ir, copts, &err)) {
#else
    if (!llmoo::oom::compile_oom_to_ir(compile_src, cfg, shapes, ir, &err, base_dir)) {
#endif
        return ret_json({
            {"ok",             false},
            {"has_train_fn",   mod.train_fn.present},
            {"use_sync",       use_sync_to_json(sync)},
            {"updated_source", sync.changed ? json(src) : json(nullptr)},
            {"diagnostics",    j_diags},
            {"human_error",    err},
        });
    }

    llmoo::TargetCapabilities caps;
    caps.target_name              = (g_backend_kind == "cpu")
                                        ? "CPU(WASM)"
                                        : (g_model ? g_model->backend_name() : "WGPU(Browser)");
    caps.fuse_qkv                 = true;
    caps.fuse_parallel_linear     = true;
    caps.fuse_gate_up_swiglu      = true;
    caps.fuse_gate_up_geglu       = true;
    caps.fuse_residual_norm       = true;
    caps.fuse_rope_cache          = true;
    caps.fuse_linear_residual     = true;
    caps.allow_mixed_quant_fusion = true;

    llmoo::CompiledIR compiled;
    if (!llmoo::compile_ir(ir, cfg, shapes, caps, compiled, &err)) {
        return ret_json({
            {"ok",             false},
            {"has_train_fn",   mod.train_fn.present},
            {"use_sync",       use_sync_to_json(sync)},
            {"updated_source", sync.changed ? json(src) : json(nullptr)},
            {"diagnostics",    j_diags},
            {"human_error",    err},
        });
    }

    llmoo::oom::CompiledTrainSpec train_spec;
    if (mod.train_fn.present) {
        std::string terr;
        if (!llmoo::oom::extract_oom_train_spec(compile_src, cfg, train_spec, &terr, base_dir)) {
            return ret_json({
                {"ok",             false},
                {"has_train_fn",   true},
                {"use_sync",       use_sync_to_json(sync)},
                {"updated_source", sync.changed ? json(src) : json(nullptr)},
                {"diagnostics",    j_diags},
                {"human_error",    terr},
            });
        }
    }

    const uint64_t param_count = (has_use_meta && !shapes.empty())
                                     ? count_weight_params(shapes)
                                     : count_param_specs(params);
    std::string input_mode;
    int in_dim = 0, out_dim = 0;
    detect_io_from_compiled(compiled, cfg, input_mode, in_dim, out_dim);
    if (in_dim <= 0 && mod.forward_fn.present) {
        for (const auto& fp : mod.forward_fn.params) {
            if (!fp.is_arch && fp.tensor_type && !fp.tensor_type->dims.empty()) {
                const auto& last_d = fp.tensor_type->dims.back();
                if (last_d.expr && last_d.expr->kind == llmoo::oom::Expr::Kind::IntLit && last_d.expr->int_val > 0) {
                    in_dim = static_cast<int>(last_d.expr->int_val);
                    break;
                }
            }
        }
    }
    const json ir_xray = build_compiled_ir_xray_json(compiled);
    std::string ir_text = format_compiled_ir_text(compiled, &params, param_count, mod.train_fn.present);
    if (ir_xray.contains("report_en") && ir_xray["report_en"].is_string()) {
        ir_text += "\n" + ir_xray["report_en"].get<std::string>() + "\n";
    }

    std::set<std::string> op_set;
    for (const auto& op : compiled.ir.ops) {
        op_set.insert(llmoo::op_type_name(op.op));
    }
    json j_used_ops = json::array();
    for (const auto& oname : op_set) j_used_ops.push_back(oname);

    json j_used_imports = json::array();
    for (const auto& imp : mod.imports) {
        j_used_imports.push_back({
            {"path",  imp.path},
            {"alias", imp.alias},
        });
    }

    return ret_json({
        {"ok",                true},
        {"arch",              arch_name},
        {"backend_kind",      g_backend_kind},
        {"backend_name",      caps.target_name},
        {"ir_text",           ir_text},
        {"ir_xray",           ir_xray},
        {"use_sync",          use_sync_to_json(sync)},
        {"updated_source",    sync.changed ? json(src) : json(nullptr)},
        {"param_count",       param_count},
        {"op_count",          compiled.ir.ops.size()},
        {"fused_step_count",  compiled.exec_plan.size()},
        {"used_ops",          j_used_ops},
        {"used_imports",      j_used_imports},
        {"has_use_directive", mod.has_use_directive},
        {"use_from_forward",  mod.use_from_forward},
        {"use_model_path",    mod.use_model_path},
        {"has_train_fn",      mod.train_fn.present},
        {"train_spec",        mod.train_fn.present ? train_spec_to_json(train_spec) : json(nullptr)},
        {"input_mode",        input_mode},
        {"modality",          detect_modality(arch_name, input_mode)},
        {"in_dim",            in_dim},
        {"out_dim",           out_dim},
        {"diagnostics",       j_diags},
        {"human_error",       human_diag},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_init_from_oom(const char* path, const char* source, const char* cfg_json, uint32_t seed) {
    g_train.active = false;
    const std::string norm = norm_vpath(path ? path : "<script.oom>");
    const std::string src  = source ? std::string(source) : std::string();
    if (!g_locked_paths.count(norm) && ends_with(norm, ".oom")) {
        g_vfs_bytes[norm].assign(src.begin(), src.end());
        sync_lsp_virtual_path(norm, src);
    }

    llmoo::ModelConfig cfg;
    std::string cfg_err;
    if (!parse_cfg_json_into(cfg_json, cfg, cfg_err)) {
        return ret_json({{"ok", false}, {"error", cfg_err}});
    }

    json res;
    init_model_from_oom_internal(norm, src, cfg, seed, res);
    return ret_json(res);
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_load_model_from_vfs(const char* model_path,
                                      const char* tok_path,
                                      const char* oom_path,
                                      int         max_ctx,
                                      const char* oom_source_override) {
    g_train.active = false;
    std::string err;
    if (!ensure_active_model(err)) {
        return ret_json({{"ok", false}, {"backend_kind", g_backend_kind}, {"error", err}});
    }

    const std::string m_norm = norm_vpath(model_path ? model_path : "");
    bool loaded_via_local_pread = false;
    std::string mapped_vpath;
    uint64_t mapped_size = 0;

#ifdef LLMOO_HAS_PREAD_INIT
    const std::vector<uint8_t>* vfs_model_ptr = nullptr;
    std::string vfs_model_key;

    if (find_mapped_local_file(m_norm, "", mapped_vpath, mapped_size)) {
        llmoo::io::ParsedModel hdr_meta;
        std::string hdr_err;
        if (!inspect_mapped_local_metadata(mapped_vpath, mapped_size, hdr_meta, &hdr_err)) {
            return ret_json({{"ok", false}, {"error", "Mapped local model header check failed: " + hdr_err}});
        }
        constexpr uint64_t kMaxLocalLoadBytes = 4096ULL * 1024ULL * 1024ULL;
        if (mapped_size > kMaxLocalLoadBytes) {
            return ret_json({
                {"ok", false},
                {"error", "Mapped local model '" + mapped_vpath + "' is " +
                          std::to_string(mapped_size / (1024ULL * 1024ULL)) +
                          " MiB (header inspected cleanly for @use via zero-copy pread, but exceeds browser 4 GiB streaming pread limit)."},
            });
        }
        loaded_via_local_pread = true;
    } else {
        vfs_model_ptr = vfs_find_bytes_ptr(m_norm, "", &vfs_model_key);
        if (!vfs_model_ptr || vfs_model_ptr->empty()) {
            return ret_json({{"ok", false}, {"error", "Model file not found in VFS: " + m_norm}});
        }
    }
#else
    std::vector<uint8_t> model_bytes;

    if (find_mapped_local_file(m_norm, "", mapped_vpath, mapped_size)) {
        llmoo::io::ParsedModel hdr_meta;
        std::string hdr_err;
        if (!inspect_mapped_local_metadata(mapped_vpath, mapped_size, hdr_meta, &hdr_err)) {
            return ret_json({{"ok", false}, {"error", "Mapped local model header check failed: " + hdr_err}});
        }
        constexpr uint64_t kMaxLocalLoadBytes = 1400ULL * 1024ULL * 1024ULL;
        if (mapped_size > kMaxLocalLoadBytes) {
            return ret_json({
                {"ok", false},
                {"error", "Mapped local model '" + mapped_vpath + "' is " +
                          std::to_string(mapped_size / (1024ULL * 1024ULL)) +
                          " MiB (header inspected cleanly for @use via zero-copy pread, but exceeds browser WASM32 1.4 GiB execution heap)."},
            });
        }
        model_bytes.resize(static_cast<size_t>(mapped_size));
        if (!local_pread_slice(mapped_vpath, mapped_size, 0, model_bytes.data(), model_bytes.size())) {
            return ret_json({{"ok", false}, {"error", "Failed to stream local mapped model via FileReaderSync pread: " + mapped_vpath}});
        }
        loaded_via_local_pread = true;
    } else if (!vfs_read_bytes_any(m_norm, "", model_bytes) || model_bytes.empty()) {
        return ret_json({{"ok", false}, {"error", "Model file not found in VFS: " + m_norm}});
    }
#endif

    std::vector<uint8_t> tok_bytes;
    std::string t_norm = norm_vpath(tok_path ? tok_path : "");
    if (t_norm.empty() && ends_with(m_norm, ".bin")) {
        const std::string dir = vpath_parent(m_norm);
        t_norm = dir.empty() ? "tokenizer.bin" : (dir + "/tokenizer.bin");
    }
    if (!t_norm.empty()) {
        std::string mapped_tok;
        uint64_t mapped_tok_sz = 0;
        if (find_mapped_local_file(t_norm, "", mapped_tok, mapped_tok_sz) && mapped_tok_sz <= 64ULL * 1024ULL * 1024ULL) {
            tok_bytes.resize(static_cast<size_t>(mapped_tok_sz));
            if (!local_pread_slice(mapped_tok, mapped_tok_sz, 0, tok_bytes.data(), tok_bytes.size())) {
                tok_bytes.clear();
            }
        } else {
            (void)vfs_read_bytes_any(t_norm, "", tok_bytes);
        }
    }

    std::string oom_src;
    const std::string o_norm = norm_vpath(oom_path ? oom_path : "");
    if (oom_source_override && oom_source_override[0] != '\0') {
        oom_src = std::string(oom_source_override);
    } else if (!o_norm.empty()) {
        auto it = g_vfs_text.find(o_norm);
        if (it != g_vfs_text.end()) {
            oom_src = it->second;
        } else {
            std::vector<uint8_t> ob;
            if (vfs_read_bytes_any(o_norm, "", ob)) {
                oom_src.assign(reinterpret_cast<const char*>(ob.data()), ob.size());
            }
        }
    }

    bool oom_src_changed = false;
    if (!oom_src.empty()) {
        const std::string base_dir = !o_norm.empty() ? vpath_parent(o_norm) : "arch";
        auto fallback_reader       = make_vfs_model_header_reader(base_dir);
        llmoo::oom::ModelHeaderReadFn target_reader =
            [&](const std::string& resolved_path, llmoo::io::ParsedModel& out_meta, std::string* rerr) -> bool {
#ifdef LLMOO_HAS_PREAD_INIT
                if (loaded_via_local_pread) {
                    if (inspect_mapped_local_metadata(mapped_vpath, mapped_size, out_meta, rerr)) {
                        return true;
                    }
                } else if (vfs_model_ptr && !vfs_model_ptr->empty()) {
                    if (llmoo::io::inspect_model_metadata_memory(
                            vfs_model_ptr->data(), vfs_model_ptr->size(), out_meta, rerr, m_norm)) {
                        return true;
                    }
                }
#else
                if (!model_bytes.empty() &&
                    llmoo::io::inspect_model_metadata_memory(
                        model_bytes.data(), model_bytes.size(), out_meta, rerr, m_norm)) {
                    return true;
                }
#endif
                return fallback_reader ? fallback_reader(resolved_path, out_meta, rerr) : false;
            };
        auto sync = run_oom_use_sync(oom_src, /*apply_conflict=*/true, base_dir, target_reader);
        if (sync.ok && sync.changed && !sync.new_source.empty()) {
            oom_src         = sync.new_source;
            oom_src_changed = true;
        }
        if ((oom_src_changed || (oom_source_override && oom_source_override[0] != '\0')) &&
            !o_norm.empty() && !g_locked_paths.count(o_norm) && ends_with(o_norm, ".oom")) {
            g_vfs_bytes[o_norm].assign(oom_src.begin(), oom_src.end());
            sync_lsp_virtual_path(o_norm, oom_src);
        }
    }

    const int ctx = (max_ctx > 0) ? max_ctx : 4096;
    llmoo::oom::ScopedVirtualOomOverlay overlay(&g_vfs_text);

#ifdef LLMOO_HAS_PREAD_INIT
    bool ok = false;
    if (loaded_via_local_pread) {
        llmoo::io::PreadFn local_pread = [mapped_vpath, mapped_size](size_t offset, uint8_t* dst, size_t nbytes) -> bool {
            return local_pread_slice(mapped_vpath, mapped_size, static_cast<uint64_t>(offset), dst, nbytes);
        };
        const size_t total_sz = static_cast<size_t>(std::min<uint64_t>(mapped_size, std::numeric_limits<size_t>::max()));
        ok = g_model->init_from_pread(
            local_pread,
            total_sz,
            oom_src,
            ctx,
            tok_bytes.empty() ? nullptr : tok_bytes.data(),
            tok_bytes.size(),
            m_norm);
    } else {
        auto vfs_it = g_vfs_bytes.find(vfs_model_key);
        if (vfs_it == g_vfs_bytes.end() || vfs_it->second.empty()) {
            return ret_json({{"ok", false}, {"error", "Model file not found in VFS: " + m_norm}});
        }
        const uint8_t* raw_ptr = vfs_it->second.data();
        const size_t   raw_sz  = vfs_it->second.size();
        llmoo::io::PreadFn mem_pread = [raw_ptr, raw_sz](size_t offset, uint8_t* dst, size_t nbytes) -> bool {
            if (nbytes == 0) return true;
            if (!dst || offset > raw_sz || nbytes > raw_sz - offset) return false;
            std::memcpy(dst, raw_ptr + offset, nbytes);
            return true;
        };
        ok = g_model->init_from_pread(
            mem_pread,
            raw_sz,
            oom_src,
            ctx,
            tok_bytes.empty() ? nullptr : tok_bytes.data(),
            tok_bytes.size(),
            m_norm);
    }
    const char* init_api_name = "Model::init_from_pread";
#else
    const bool ok = g_model->init_from_memory(
        model_bytes.data(),
        model_bytes.size(),
        oom_src,
        ctx,
        tok_bytes.empty() ? nullptr : tok_bytes.data(),
        tok_bytes.size(),
        m_norm);
    const char* init_api_name = "Model::init_from_memory";
#endif

    if (!ok) {
        const std::string base_err =
            std::string(init_api_name) + " failed on " + active_backend_label() + " backend for '" + m_norm + "'";
        return ret_json({
            {"ok", false},
            {"backend_kind", g_backend_kind},
            {"backend_name", g_model->backend_name()},
            {"error", format_backend_error(base_err)},
        });
    }

    g_meta.ready       = true;
    g_meta.arch        = g_model->config().arch;
    g_meta.oom_path    = o_norm;
    g_meta.oom_source  = oom_src;
    g_meta.param_count = count_weight_params(g_model->weight_shapes());
    detect_io_from_compiled(g_model->compiled_ir(), g_model->config(), g_meta.input_mode, g_meta.in_dim, g_meta.out_dim);
    const bool has_train = !oom_src.empty() ? llmoo::oom::oom_has_train_fn(oom_src) : false;
    g_meta.ir_text = format_compiled_ir_text(g_model->compiled_ir(), nullptr, g_meta.param_count, has_train);

    return ret_json({
        {"ok",                     true},
        {"arch",                   g_meta.arch},
        {"backend_kind",           g_backend_kind},
        {"backend_name",           g_model->backend_name()},
        {"vocab_size",             g_model->vocab_size()},
        {"param_count",            g_meta.param_count},
        {"n_ctx",                  g_model->config().get_int("n_ctx", ctx)},
        {"input_mode",             g_meta.input_mode},
        {"modality",               detect_modality(g_meta.arch, g_meta.input_mode)},
        {"in_dim",                 g_meta.in_dim},
        {"out_dim",                g_meta.out_dim},
        {"model_path",             m_norm},
        {"loaded_via_local_pread", loaded_via_local_pread},
        {"updated_source",         oom_src_changed ? json(oom_src) : json(nullptr)},
        {"ir_text",                g_meta.ir_text},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_export_model_bytes(const char* format_str) {
    if (!g_model || !g_meta.ready) {
        return ret_json({{"ok", false}, {"error", "No initialized or loaded model to export"}});
    }
    const std::string fstr = (format_str && format_str[0]) ? std::string(format_str) : "gguf";
    llmoo::io::ModelFileFormat fmt = llmoo::io::parse_model_format(fstr);
    if (fmt == llmoo::io::ModelFileFormat::Auto) fmt = llmoo::io::ModelFileFormat::GGUF;

    g_export_buf.clear();
    std::string err;
    if (!g_model->save_to_memory(fmt, g_export_buf, &err)) {
        return ret_json({{"ok", false}, {"error", err.empty() ? "Model::save_to_memory failed" : err}});
    }

    return ret_json({
        {"ok",     true},
        {"format", llmoo::io::model_format_name(fmt)},
        {"ext",    llmoo::io::model_format_extension(fmt)},
        {"arch",   g_meta.arch},
        {"ptr",    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_export_buf.data()))},
        {"size",   static_cast<uint32_t>(g_export_buf.size())},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_start_training(const char* oom_path,
                                 const char* source,
                                 const char* cfg_json,
                                 int         reuse_loaded_model) {
    g_train = TrainSession{};
    std::string err;
    if (!ensure_active_model(err)) {
        return ret_json({{"ok", false}, {"backend_kind", g_backend_kind}, {"error", err}});
    }

    const std::string norm     = norm_vpath(oom_path ? oom_path : "<script.oom>");
    const std::string base_dir = vpath_parent(norm);
    const std::string src      = source ? std::string(source) : std::string();

    if (!g_locked_paths.count(norm) && ends_with(norm, ".oom")) {
        g_vfs_bytes[norm].assign(src.begin(), src.end());
        sync_lsp_virtual_path(norm, src);
    }

    llmoo::oom::ScopedVirtualOomOverlay overlay(&g_vfs_text);

    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> parse_diags;
    if (!llmoo::oom::parse_oom(src, mod, parse_diags)) {
        return ret_json({
            {"ok", false},
            {"has_train_fn", false},
            {"error", "Parse error in " + norm},
            {"human_error", llmoo::oom::format_oom_diagnostics_human(src, parse_diags, norm)},
        });
    }
    llmoo::oom::TypeCheckResult tc = llmoo::oom::typecheck_oom(mod, base_dir);
    if (!tc.ok) {
        return ret_json({
            {"ok", false},
            {"has_train_fn", mod.train_fn.present},
            {"error", "Typecheck error in " + norm},
            {"human_error", llmoo::oom::format_oom_diagnostics_human(src, tc.diagnostics, norm)},
        });
    }
    if (!mod.train_fn.present) {
        return ret_json({
            {"ok", false},
            {"has_train_fn", false},
            {"error", "当前脚本 '" + norm + "' 未定义 fn train(a: Arch, cfg: Config) -> TrainSpec，仅支持推理编译。"},
        });
    }

    llmoo::ModelConfig cfg;
    if (!parse_cfg_json_into(cfg_json, cfg, err)) {
        return ret_json({{"ok", false}, {"error", err}});
    }

    std::string arch_name = !mod.arch_names.empty() ? mod.arch_names.front() : vpath_stem(norm);
    if (arch_name.empty()) arch_name = "custom_oom";

    const bool can_reuse = (reuse_loaded_model != 0) && g_meta.ready && (g_meta.arch == arch_name);
    if (can_reuse) {
        cfg.merge_from(g_model->config(), /*overwrite=*/false);
        cfg.arch = g_model->config().arch;
    } else {
        json init_res;
        if (!init_model_from_oom_internal(norm, src, cfg, /*seed=*/42, init_res)) {
            return ret_json(init_res);
        }
        cfg.merge_from(g_model->config(), /*overwrite=*/false);
    }

    if (!llmoo::oom::extract_oom_train_spec(src, cfg, g_train.spec, &err, base_dir)) {
        return ret_json({{"ok", false}, {"has_train_fn", true}, {"error", err}, {"human_error", err}});
    }

    const llmoo::ByteBpeTokenizer* tok_ptr =
        (can_reuse && !g_model->tokenizer().empty()) ? &g_model->tokenizer() : nullptr;
    auto reader = make_vfs_reader(base_dir);
    if (!llmoo::data::DatasetLoaderRegistry::instance().load(g_train.spec, reader, tok_ptr, g_train.ds, &err)) {
        return ret_json({{"ok", false}, {"has_train_fn", true}, {"error", "Dataset load failed: " + err}});
    }

    const int train_n = g_train.ds.train_sample_count();
    if (train_n <= 0) {
        return ret_json({{"ok", false}, {"error", "Loaded dataset has 0 training samples"}});
    }

    g_train.total_epochs = std::max(1, g_train.spec.epochs);
    g_train.batch_size   = std::max(1, std::min(g_train.spec.batch_size, train_n));

    if (g_train.ds.is_token_sequence) {
        // Causal LM runs 1 sequence window per GPU train_step_tokens call
        g_train.steps_per_epoch = std::max(1, train_n);
    } else {
        g_train.steps_per_epoch = std::max(1, train_n / g_train.batch_size);
    }
    g_train.total_steps = g_train.total_epochs * g_train.steps_per_epoch;

    g_train.tcfg = llmoo::TrainConfig{};
    g_train.tcfg.epochs       = g_train.total_epochs;
    g_train.tcfg.batch_size   = g_train.batch_size;
    g_train.tcfg.lr           = static_cast<float>(g_train.spec.lr);
    g_train.tcfg.weight_decay = static_cast<float>(g_train.spec.weight_decay);
    g_train.tcfg.beta1        = static_cast<float>(g_train.spec.beta1);
    g_train.tcfg.beta2        = static_cast<float>(g_train.spec.beta2);
    g_train.tcfg.optimizer    = (g_train.spec.optimizer_type == "sgd")
                                    ? llmoo::OptimizerType::SGD
                                    : llmoo::OptimizerType::AdamW;
    g_train.tcfg.shuffle      = true;
    g_train.tcfg.seed         = static_cast<uint64_t>(std::max(0, g_train.spec.seed));

    g_train.indices.resize(static_cast<size_t>(train_n));
    std::iota(g_train.indices.begin(), g_train.indices.end(), 0);
    g_train.rng.seed(g_train.tcfg.seed);
    std::shuffle(g_train.indices.begin(), g_train.indices.end(), g_train.rng);

    g_train.cur_epoch      = 1;
    g_train.step_in_epoch  = 0;
    g_train.global_step    = 0;
    g_train.epoch_loss_sum = 0.0;
    g_train.epoch_correct  = 0;
    g_train.epoch_total    = 0;
    g_train.epoch_t0       = std::chrono::steady_clock::now();
    g_train.active         = true;

    return ret_json({
        {"ok",                true},
        {"arch",              g_meta.arch},
        {"backend_kind",      g_backend_kind},
        {"backend_name",      g_model->backend_name()},
        {"param_count",       g_meta.param_count},
        {"reused_model",      can_reuse},
        {"dataset_format",    g_train.spec.dataset_format},
        {"train_samples",     train_n},
        {"val_samples",       g_train.ds.val_sample_count()},
        {"feature_dim",       g_train.ds.feature_dim},
        {"num_classes",       g_train.ds.num_classes},
        {"is_token_sequence", g_train.ds.is_token_sequence},
        {"seq_len",           g_train.ds.seq_len},
        {"epochs",            g_train.total_epochs},
        {"batch_size",        g_train.batch_size},
        {"steps_per_epoch",   g_train.steps_per_epoch},
        {"total_steps",       g_train.total_steps},
        {"optimizer",         g_train.spec.optimizer_type},
        {"lr",                g_train.spec.lr},
        {"loss_type",         g_train.spec.loss_type},
        {"log_format",        g_train.spec.log_format},
        {"ir_text",           g_meta.ir_text},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_train_next_step() {
    if (!g_train.active || !g_model) {
        return ret_json({{"ok", true}, {"done", true}, {"stopped", true}});
    }

    const auto step_t0 = std::chrono::steady_clock::now();
    const float cur_lr = compute_scheduled_lr(g_train.spec, g_train.global_step, g_train.total_steps);
    g_train.tcfg.lr    = cur_lr;

    llmoo::TrainMetrics step_m{};
    bool step_ok = false;

    if (g_train.ds.is_token_sequence) {
        const int idx     = g_train.indices[static_cast<size_t>(g_train.step_in_epoch)];
        const int seq_len = g_train.ds.seq_len;
        const size_t base = static_cast<size_t>(idx) * static_cast<size_t>(seq_len);
        std::vector<int32_t> tokens(static_cast<size_t>(seq_len));
        std::vector<int32_t> targets(static_cast<size_t>(seq_len));
        for (int t = 0; t < seq_len; ++t) {
            tokens[static_cast<size_t>(t)]  = static_cast<int32_t>(g_train.ds.train_x[base + static_cast<size_t>(t)]);
            targets[static_cast<size_t>(t)] = g_train.ds.train_y[base + static_cast<size_t>(t)];
        }
        step_ok = g_model->train_step_tokens(
            tokens, targets, g_train.tcfg, step_m, static_cast<float>(g_train.spec.grad_clip));
    } else {
        const int bs   = g_train.batch_size;
        const int fdim = g_train.ds.feature_dim;
        std::vector<float>   batch_x(static_cast<size_t>(bs) * static_cast<size_t>(fdim));
        std::vector<int32_t> batch_y(static_cast<size_t>(bs));
        for (int i = 0; i < bs; ++i) {
            const int idx    = g_train.indices[static_cast<size_t>(g_train.step_in_epoch * bs + i)];
            const float* src = g_train.ds.train_x.data() + static_cast<size_t>(idx) * static_cast<size_t>(fdim);
            std::copy(src, src + fdim, batch_x.data() + static_cast<size_t>(i) * static_cast<size_t>(fdim));
            batch_y[static_cast<size_t>(i)] = g_train.ds.train_y[static_cast<size_t>(idx)];
        }
        if (g_train.spec.loss_type == "mse") {
            std::vector<float> batch_tgt(static_cast<size_t>(bs));
            for (int i = 0; i < bs; ++i) batch_tgt[static_cast<size_t>(i)] = static_cast<float>(batch_y[static_cast<size_t>(i)]);
            step_ok = g_model->train_step_mse(
                batch_x, batch_tgt, bs, g_train.tcfg, step_m, static_cast<float>(g_train.spec.grad_clip));
        } else {
            step_ok = g_model->train_step(batch_x, batch_y, bs, g_train.tcfg, step_m);
        }
    }

    if (!step_ok) {
        g_train.active = false;
        return ret_json({
            {"ok", false},
            {"done", true},
            {"backend_kind", g_backend_kind},
            {"error", format_backend_error(active_backend_label() + " training step failed")},
        });
    }

    g_train.step_in_epoch  += 1;
    g_train.global_step    += 1;
    g_train.epoch_loss_sum += step_m.loss * std::max(1, step_m.total);
    g_train.epoch_correct  += step_m.correct;
    g_train.epoch_total    += std::max(1, step_m.total);

    const int reported_epoch = g_train.cur_epoch;
    const int reported_step  = g_train.step_in_epoch;
    const bool is_epoch_end  = (g_train.step_in_epoch >= g_train.steps_per_epoch);

    llmoo::TrainMetrics running_m{};
    running_m.total    = g_train.epoch_total;
    running_m.correct  = g_train.epoch_correct;
    running_m.loss     = (g_train.epoch_total > 0) ? (g_train.epoch_loss_sum / g_train.epoch_total) : step_m.loss;
    running_m.accuracy = (g_train.epoch_total > 0) ? (static_cast<double>(g_train.epoch_correct) / g_train.epoch_total) : step_m.accuracy;

    bool has_val = false;
    llmoo::TrainMetrics val_m{};
    if (is_epoch_end && !g_train.ds.is_token_sequence && g_train.ds.val_sample_count() > 0) {
        llmoo::DatasetView val_view{
            g_train.ds.val_x.data(),
            g_train.ds.val_y.data(),
            g_train.ds.val_sample_count(),
            g_train.ds.feature_dim,
        };
        if (g_model->evaluate(val_view, g_train.batch_size, val_m)) {
            has_val = true;
        }
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed_ms = is_epoch_end
        ? std::chrono::duration<double, std::milli>(now - g_train.epoch_t0).count()
        : std::chrono::duration<double, std::milli>(now - step_t0).count();

    const std::string log_line = llmoo::data::format_train_log_line(
        g_train.spec.log_format,
        reported_epoch,
        g_train.total_epochs,
        reported_step,
        g_train.steps_per_epoch,
        is_epoch_end ? running_m : step_m,
        has_val ? &val_m : nullptr,
        cur_lr,
        elapsed_ms);

    const int log_every = std::max(1, g_train.spec.log_every);
    const bool should_log = is_epoch_end || (reported_step == 1) || (reported_step % log_every == 0);

    bool done = false;
    if (is_epoch_end) {
        if (g_train.cur_epoch >= g_train.total_epochs) {
            done = true;
            g_train.active = false;
        } else {
            g_train.cur_epoch     += 1;
            g_train.step_in_epoch  = 0;
            g_train.epoch_loss_sum = 0.0;
            g_train.epoch_correct  = 0;
            g_train.epoch_total    = 0;
            g_train.epoch_t0       = std::chrono::steady_clock::now();
            std::shuffle(g_train.indices.begin(), g_train.indices.end(), g_train.rng);
        }
    }

    return ret_json({
        {"ok",              true},
        {"done",            done},
        {"is_epoch_end",    is_epoch_end},
        {"should_log",      should_log},
        {"epoch",           reported_epoch},
        {"epochs",          g_train.total_epochs},
        {"step",            reported_step},
        {"steps_per_epoch", g_train.steps_per_epoch},
        {"global_step",     g_train.global_step},
        {"total_steps",     g_train.total_steps},
        {"loss",            is_epoch_end ? running_m.loss : step_m.loss},
        {"acc",             is_epoch_end ? running_m.accuracy : step_m.accuracy},
        {"val_loss",        has_val ? json(val_m.loss) : json(nullptr)},
        {"val_acc",         has_val ? json(val_m.accuracy) : json(nullptr)},
        {"val_correct",     has_val ? json(val_m.correct) : json(nullptr)},
        {"val_total",       has_val ? json(val_m.total) : json(nullptr)},
        {"lr",              cur_lr},
        {"elapsed_ms",      elapsed_ms},
        {"log_line",        log_line},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_stop_training() {
    g_train.active = false;
    g_train.ds = llmoo::data::LoadedDataset{};
    g_train.indices.clear();
    return ret_json({{"ok", true}, {"stopped", true}});
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_evaluate_dataset_samples(const char* oom_path,
                                           const char* source,
                                           const char* cfg_json,
                                           int         max_samples) {
    if (!g_model || !g_meta.ready) {
        return ret_json({{"ok", false}, {"error", "模型尚未初始化或训练完成，请先训练或加载模型。"}});
    }

    const std::string norm     = norm_vpath(oom_path ? oom_path : g_meta.oom_path);
    const std::string base_dir = vpath_parent(norm);
    const std::string src      = (source && source[0]) ? std::string(source) : g_meta.oom_source;

    if (!g_locked_paths.count(norm) && ends_with(norm, ".oom") && !src.empty()) {
        g_vfs_bytes[norm].assign(src.begin(), src.end());
        sync_lsp_virtual_path(norm, src);
    }

    llmoo::oom::ScopedVirtualOomOverlay overlay(&g_vfs_text);

    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> parse_diags;
    if (!llmoo::oom::parse_oom(src, mod, parse_diags)) {
        return ret_json({
            {"ok", false},
            {"error", "Parse error in " + norm},
            {"human_error", llmoo::oom::format_oom_diagnostics_human(src, parse_diags, norm)},
        });
    }
    if (!mod.train_fn.present) {
        return ret_json({
            {"ok", false},
            {"has_train_fn", false},
            {"error", "当前脚本未定义 fn train(...)，无内置训练/验证数据集。"},
        });
    }

    llmoo::ModelConfig cfg = g_model->config();
    std::string err;
    if (!parse_cfg_json_into(cfg_json, cfg, err)) {
        return ret_json({{"ok", false}, {"error", err}});
    }

    llmoo::oom::CompiledTrainSpec spec;
    if (!llmoo::oom::extract_oom_train_spec(src, cfg, spec, &err, base_dir)) {
        return ret_json({{"ok", false}, {"error", err}, {"human_error", err}});
    }

    const llmoo::ByteBpeTokenizer* tok_ptr =
        !g_model->tokenizer().empty() ? &g_model->tokenizer() : nullptr;
    llmoo::data::LoadedDataset ds;
    auto reader = make_vfs_reader(base_dir);
    if (!llmoo::data::DatasetLoaderRegistry::instance().load(spec, reader, tok_ptr, ds, &err)) {
        return ret_json({{"ok", false}, {"error", "Dataset load failed: " + err}});
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int detail_limit = (max_samples > 0) ? max_samples : 128;
    json j_samples = json::array();
    int total_n = 0;
    int correct_count = 0;
    std::string split_name = "val";

    if (ds.is_token_sequence) {
        split_name = "train";
        total_n = ds.train_sample_count();
        if (total_n <= 0 || ds.seq_len <= 0) {
            return ret_json({{"ok", false}, {"error", "Token sequence dataset has 0 evaluation samples"}});
        }
        const int seq_len = ds.seq_len;
        const int vocab   = std::max(1, g_model->config().get_int("n_vocab", std::max(1, g_meta.out_dim)));
        auto fmt_tok = [&](int32_t tid) -> std::string {
            if (!g_model->tokenizer().empty()) {
                llmoo::String s = g_model->decode_token(tid);
                if (s.size() > 0) return std::string(s.c_str(), s.size());
            }
            if (tid >= 32 && tid < 127) {
                return std::string("'") + static_cast<char>(tid) + "'(" + std::to_string(tid) + ")";
            }
            return "#" + std::to_string(tid);
        };

        for (int i = 0; i < total_n; ++i) {
            const size_t base = static_cast<size_t>(i) * static_cast<size_t>(seq_len);
            std::vector<int32_t> tokens(static_cast<size_t>(seq_len));
            for (int t = 0; t < seq_len; ++t) {
                tokens[static_cast<size_t>(t)] = static_cast<int32_t>(ds.train_x[base + static_cast<size_t>(t)]);
            }
            const int32_t truth = ds.train_y[base + static_cast<size_t>(seq_len - 1)];

            g_model->reset_caches();
            std::vector<float> logits;
            if (!g_model->forward_tokens(tokens, 0, logits) || logits.empty()) {
                return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " forward_tokens failed during dataset validation")}});
            }
            const size_t row_off = (logits.size() >= static_cast<size_t>(vocab))
                ? (logits.size() - static_cast<size_t>(vocab))
                : 0;
            const int row_len = static_cast<int>(std::min<size_t>(static_cast<size_t>(vocab), logits.size()));
            const float* row = logits.data() + row_off;

            float max_v = row[0];
            int best = 0;
            for (int c = 1; c < row_len; ++c) {
                if (row[c] > max_v) { max_v = row[c]; best = c; }
            }
            double sum_e = 0.0;
            for (int c = 0; c < row_len; ++c) {
                sum_e += std::exp(static_cast<double>(row[c] - max_v));
            }
            const double conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
            const bool is_ok = (best == truth);
            if (is_ok) ++correct_count;

            if (i < detail_limit) {
                std::string ctx_str;
                const int ctx_start = std::max(0, seq_len - 18);
                for (int t = ctx_start; t < seq_len; ++t) {
                    const int32_t ch = tokens[static_cast<size_t>(t)];
                    ctx_str.push_back((ch >= 32 && ch < 127) ? static_cast<char>(ch) : ' ');
                }
                j_samples.push_back({
                    {"idx",         i + 1},
                    {"pred",        best},
                    {"truth",       truth},
                    {"pred_label",  fmt_tok(best)},
                    {"truth_label", fmt_tok(truth)},
                    {"context",     ctx_str},
                    {"confidence",  conf},
                    {"correct",     is_ok},
                });
            }
        }
    } else {
        const bool use_val = (ds.val_sample_count() > 0);
        split_name = use_val ? "val" : "train";
        const std::vector<float>&   xs = use_val ? ds.val_x : ds.train_x;
        const std::vector<int32_t>& ys = use_val ? ds.val_y : ds.train_y;
        total_n = use_val ? ds.val_sample_count() : ds.train_sample_count();
        const int fdim = ds.feature_dim;

        if (total_n <= 0 || fdim <= 0) {
            return ret_json({{"ok", false}, {"error", "Dataset has 0 evaluation samples"}});
        }

        const int chunk_sz = 64;
        for (int offset = 0; offset < total_n; offset += chunk_sz) {
            const int cur_bs = std::min(chunk_sz, total_n - offset);
            const size_t x_begin = static_cast<size_t>(offset) * static_cast<size_t>(fdim);
            const size_t x_end   = static_cast<size_t>(offset + cur_bs) * static_cast<size_t>(fdim);
            std::vector<float> batch_x(xs.begin() + static_cast<std::ptrdiff_t>(x_begin),
                                       xs.begin() + static_cast<std::ptrdiff_t>(x_end));
            std::vector<float> logits;
            if (!g_model->forward_batch(batch_x, cur_bs, logits) || logits.empty()) {
                return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " forward_batch failed during dataset validation")}});
            }
            const int out_dim = static_cast<int>(logits.size() / static_cast<size_t>(cur_bs));
            if (out_dim <= 0) {
                return ret_json({{"ok", false}, {"error", "Invalid output dimension during dataset validation"}});
            }

            for (int b = 0; b < cur_bs; ++b) {
                const int sample_i = offset + b;
                const float* row = logits.data() + static_cast<size_t>(b) * static_cast<size_t>(out_dim);
                float max_v = row[0];
                int best = 0;
                for (int c = 1; c < out_dim; ++c) {
                    if (row[c] > max_v) { max_v = row[c]; best = c; }
                }
                double sum_e = 0.0;
                for (int c = 0; c < out_dim; ++c) {
                    sum_e += std::exp(static_cast<double>(row[c] - max_v));
                }
                const double conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                const int32_t truth = ys[static_cast<size_t>(sample_i)];
                const bool is_ok = (best == truth);
                if (is_ok) ++correct_count;

                if (sample_i < detail_limit) {
                    j_samples.push_back({
                        {"idx",        sample_i + 1},
                        {"pred",       best},
                        {"truth",      truth},
                        {"confidence", conf},
                        {"correct",    is_ok},
                    });
                }
            }
        }
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    const double accuracy = (total_n > 0) ? (static_cast<double>(correct_count) / static_cast<double>(total_n)) : 0.0;

    return ret_json({
        {"ok",                true},
        {"arch",              g_meta.arch},
        {"dataset_format",    spec.dataset_format},
        {"split",             split_name},
        {"is_token_sequence", ds.is_token_sequence},
        {"total_samples",     total_n},
        {"correct_count",     correct_count},
        {"accuracy",          accuracy},
        {"elapsed_ms",        elapsed_ms},
        {"samples",           j_samples},
        {"truncated_count",   std::max(0, total_n - static_cast<int>(j_samples.size()))},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_tensor(const float* data, int n_floats) {
    if (!g_model || !g_meta.ready) {
        return ret_json({{"ok", false}, {"error", "请先编译并初始化或加载模型，再点击「计算」。"}});
    }
    if (!data || n_floats <= 0) {
        return ret_json({{"ok", false}, {"error", "Input tensor is empty"}});
    }
    const int in_dim = (g_meta.in_dim > 0) ? g_meta.in_dim : n_floats;
    if (n_floats % in_dim != 0) {
        return ret_json({
            {"ok", false},
            {"error", "Input float count (" + std::to_string(n_floats) +
                      ") is not a multiple of model in_dim (" + std::to_string(in_dim) + ")"},
        });
    }
    const int batch_size = n_floats / in_dim;
    std::vector<float> inp(data, data + n_floats);
    std::vector<float> logits;

    const auto t0 = std::chrono::steady_clock::now();
    if (!g_model->forward_batch(inp, batch_size, logits)) {
        return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " forward_batch failed")}});
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    const int out_dim = (batch_size > 0) ? static_cast<int>(logits.size() / static_cast<size_t>(batch_size)) : 0;
    std::vector<float> probs(logits.size(), 0.0f);
    int predicted_class = -1;
    float confidence    = 0.0f;

    for (int b = 0; b < batch_size && out_dim > 0; ++b) {
        const float* row = logits.data() + static_cast<size_t>(b) * static_cast<size_t>(out_dim);
        float* prow      = probs.data()  + static_cast<size_t>(b) * static_cast<size_t>(out_dim);
        float max_v = row[0];
        int   best  = 0;
        for (int c = 1; c < out_dim; ++c) {
            if (row[c] > max_v) { max_v = row[c]; best = c; }
        }
        double sum_e = 0.0;
        for (int c = 0; c < out_dim; ++c) {
            prow[c] = static_cast<float>(std::exp(static_cast<double>(row[c] - max_v)));
            sum_e  += static_cast<double>(prow[c]);
        }
        for (int c = 0; c < out_dim; ++c) {
            prow[c] = (sum_e > 0.0) ? static_cast<float>(prow[c] / sum_e) : 0.0f;
        }
        if (b == 0) {
            predicted_class = best;
            confidence      = prow[best];
        }
    }

    return ret_json({
        {"ok",              true},
        {"batch_size",      batch_size},
        {"in_dim",          in_dim},
        {"out_dim",         out_dim},
        {"logits",          logits},
        {"probs",           probs},
        {"predicted_class", predicted_class},
        {"confidence",      confidence},
        {"elapsed_ms",      elapsed_ms},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_text(const char* prompt, int max_tokens, float temperature) {
    if (!g_model || !g_meta.ready) {
        return ret_json({{"ok", false}, {"error", "请先加载支持文本推理的模型（例如 stories260K.bin），再点击「计算」。"}});
    }
    if (g_meta.input_mode != "tokens") {
        return ret_json({{"ok", false}, {"error", "当前模型 '" + g_meta.arch + "' 接收连续张量输入而非文本 Token，请切换输入类型或加载 stories260K.bin。"}});
    }

    const std::string p_str = prompt ? std::string(prompt) : std::string();
    const int model_ctx_cap = std::max(64, g_model->config().get_int("n_ctx", 4096));
    const int def_gen_toks  = std::min(1024, model_ctx_cap);
    llmoo::GenerateOptions opts;
    opts.max_new_tokens = std::max(1, std::min(max_tokens > 0 ? max_tokens : def_gen_toks, model_ctx_cap));
    opts.temperature    = std::max(0.0f, temperature);
    opts.top_p          = 0.9f;
    opts.seed           = 42;
    opts.stop_sequences = g_model->llm_end_flags();

    std::string effective_prompt = p_str;
    bool used_chat_template = false;
    const auto& cfg = g_model->config();
    if (!p_str.empty() && is_instruct_chat_model(cfg) && !has_explicit_chat_markers(p_str)) {
        std::string tpl_arch = cfg.get_str("general.architecture");
        if (tpl_arch.empty()) tpl_arch = cfg.arch;
        if (tpl_arch.empty()) tpl_arch = g_meta.arch;
        effective_prompt = llmoo::format_model_chat_prompt(
            tpl_arch, {llmoo::ChatMessage{"user", p_str}}, /*add_generation_prompt=*/true);
        for (const auto& s : llmoo::default_chat_stop_sequences(tpl_arch)) {
            if (!s.empty() && std::find(opts.stop_sequences.begin(), opts.stop_sequences.end(), s) == opts.stop_sequences.end()) {
                opts.stop_sequences.push_back(s);
            }
        }
        used_chat_template = true;
    }

    std::string completion;
    std::vector<int32_t> out_ids;
    int32_t stream_count = 0;
    bool has_first_tok = false;
    bool was_aborted = false;
    std::chrono::steady_clock::time_point first_tok_t{};

    const auto stats = g_model->generate_stream(
        llmoo::String(effective_prompt),
        opts,
        [&](const std::string& raw_delta, int32_t tid) -> bool {
            std::string delta = raw_delta;
            // On final flush (tid < 0), drop trailing incomplete multi-byte UTF-8 fragment
            // (e.g. truncated mid-character at max_tokens) to avoid U+FFFD replacement chars.
            if (tid < 0 && !delta.empty()) {
                const size_t tail = incomplete_utf8_tail_len(delta);
                if (tail > 0) delta.resize(delta.size() - tail);
            }
            completion += delta;
            if (tid >= 0) out_ids.push_back(tid);
            if (!delta.empty()) {
                const auto now = std::chrono::steady_clock::now();
                if (!has_first_tok) {
                    first_tok_t   = now;
                    has_first_tok = true;
                }
                ++stream_count;
                const double elapsed_ms = std::chrono::duration<double, std::milli>(now - first_tok_t).count();
                if (llmoo_js_emit_stream_token(delta.c_str(), tid, stream_count, elapsed_ms) == 0) {
                    was_aborted = true;
                    return false;
                }
            }
            return true;
        });

    const std::string full_text =
        (used_chat_template && !p_str.empty() && p_str.back() != '\n')
            ? (p_str + "\n\n" + completion)
            : (p_str + completion);

    return ret_json({
        {"ok",                true},
        {"prompt",            p_str},
        {"completion",        completion},
        {"full_text",         full_text},
        {"token_ids",         out_ids},
        {"prompt_tokens",     stats.prompt_tokens},
        {"completion_tokens", stats.completion_tokens},
        {"prefill_ms",        stats.prefill_ms},
        {"decode_ms",         stats.decode_ms},
        {"finish_reason",     was_aborted ? std::string("aborted") : stats.finish_reason},
        {"aborted",           was_aborted},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_tokens(const int32_t* tokens, int n_tokens, int max_tokens, float temperature) {
    if (!g_model || !g_meta.ready) {
        return ret_json({{"ok", false}, {"error", "请先加载或初始化 Token 模型后再点击「计算」。"}});
    }
    if (g_meta.input_mode != "tokens") {
        return ret_json({{"ok", false}, {"error", "当前模型 '" + g_meta.arch + "' 不接受 Token IDs 输入。"}});
    }
    if (!tokens || n_tokens <= 0) {
        return ret_json({{"ok", false}, {"error", "Token IDs array is empty"}});
    }

    std::vector<int32_t> in_toks(tokens, tokens + n_tokens);
    g_model->reset_caches();

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    if (!g_model->forward_tokens(in_toks, 0, logits)) {
        return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " forward_tokens failed")}});
    }

    const int n_ctx = std::max(64, g_model->config().get_int("n_ctx", 4096));
    const int def_n_gen = std::min(512, n_ctx);
    const int n_gen = std::max(1, std::min(max_tokens > 0 ? max_tokens : def_n_gen, n_ctx));
    const std::vector<std::string> stop_seqs = g_model->llm_end_flags();
    std::mt19937_64 rng(42);

    auto pick_next = [&](const std::vector<float>& lg) -> int32_t {
        if (lg.empty()) return 0;
        if (temperature <= 1e-6f) {
            return static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
        float max_v = *std::max_element(lg.begin(), lg.end());
        std::vector<double> probs(lg.size());
        double sum = 0.0;
        for (size_t i = 0; i < lg.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(lg[i] - max_v) / static_cast<double>(temperature));
            sum += probs[i];
        }
        std::uniform_real_distribution<double> u(0.0, sum);
        double r = u(rng), acc = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            if (acc >= r) return static_cast<int32_t>(i);
        }
        return static_cast<int32_t>(probs.size() - 1);
    };

    auto find_earliest_stop = [&](const std::string& buf) -> size_t {
        size_t best = std::string::npos;
        for (const auto& st : stop_seqs) {
            if (st.empty()) continue;
            const size_t pos = buf.find(st);
            if (pos != std::string::npos && (best == std::string::npos || pos < best)) {
                best = pos;
            }
        }
        return best;
    };

    auto calc_holdback = [&](const std::string& buf) -> size_t {
        size_t hold = 0;
        const size_t n = buf.size();
        for (const auto& st : stop_seqs) {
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
    };

    auto incomplete_utf8_tail_len = [](const std::string& s) -> size_t {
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
        const size_t have = n - (i - 1);
        return (have < expected) ? have : 0;
    };

    std::vector<int32_t> gen_toks;
    std::vector<size_t>  tok_starts;
    std::string decoded;
    std::string pending;
    int32_t next_id = pick_next(logits);
    int n_past = n_tokens;
    int32_t stream_count = 0;
    bool has_first_tok = false;
    bool was_aborted = false;
    std::chrono::steady_clock::time_point first_tok_t{};

    auto emit_stream_chunk = [&](const std::string& chunk, int32_t tid) -> bool {
        if (chunk.empty()) return true;
        decoded.append(chunk);
        if (n_gen > 1) {
            const auto now = std::chrono::steady_clock::now();
            if (!has_first_tok) {
                first_tok_t   = now;
                has_first_tok = true;
            }
            ++stream_count;
            const double decode_ms = std::chrono::duration<double, std::milli>(now - first_tok_t).count();
            if (llmoo_js_emit_stream_token(chunk.c_str(), tid, stream_count, decode_ms) == 0) {
                was_aborted = true;
                return false;
            }
        }
        return true;
    };

    for (int step = 0; step < n_gen; ++step) {
        if (g_model->is_stop_token(next_id)) break;
        const size_t tok_start = decoded.size() + pending.size();
        gen_toks.push_back(next_id);
        tok_starts.push_back(tok_start);
        if (!g_model->tokenizer().empty()) {
            llmoo::String piece = g_model->decode_token(next_id);
            pending.append(piece.c_str(), piece.size());

            const size_t stop_pos = find_earliest_stop(pending);
            if (stop_pos != std::string::npos) {
                const size_t cut_abs = decoded.size() + stop_pos;
                std::string head = pending.substr(0, stop_pos);
                const size_t h_tail = incomplete_utf8_tail_len(head);
                if (h_tail > 0) head.resize(head.size() - h_tail);
                pending.clear();
                (void)emit_stream_chunk(head, next_id);
                while (!tok_starts.empty() && tok_starts.back() >= cut_abs) {
                    tok_starts.pop_back();
                    gen_toks.pop_back();
                }
                break;
            }

            const size_t hold = calc_holdback(pending);
            const size_t safe_len = (pending.size() > hold) ? (pending.size() - hold) : 0;
            if (safe_len > 0) {
                const size_t utf8_tail = incomplete_utf8_tail_len(pending.substr(0, safe_len));
                const size_t emit_n = (safe_len > utf8_tail) ? (safe_len - utf8_tail) : 0;
                if (emit_n > 0) {
                    std::string chunk = pending.substr(0, emit_n);
                    pending.erase(0, emit_n);
                    if (!emit_stream_chunk(chunk, next_id)) {
                        break;
                    }
                }
            }
        }
        if (step + 1 >= n_gen || n_past >= n_ctx) break;
        std::vector<int32_t> cur = {next_id};
        if (!g_model->forward_tokens(cur, n_past, logits)) break;
        n_past += 1;
        next_id = pick_next(logits);
    }
    if (!pending.empty() && !was_aborted) {
        const size_t p_tail = incomplete_utf8_tail_len(pending);
        if (p_tail > 0) pending.resize(pending.size() - p_tail);
        if (!pending.empty()) {
            (void)emit_stream_chunk(pending, -1);
        }
        pending.clear();
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    // Return top-10 logits of final step for inspection
    std::vector<std::pair<float, int>> top;
    top.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) top.emplace_back(logits[i], static_cast<int>(i));
    const size_t k = std::min<size_t>(10, top.size());
    std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(k), top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    json j_top = json::array();
    for (size_t i = 0; i < k; ++i) {
        j_top.push_back({{"token_id", top[i].second}, {"logit", top[i].first}});
    }

    return ret_json({
        {"ok",               true},
        {"input_tokens",     in_toks},
        {"generated_tokens", gen_toks},
        {"decoded_text",     decoded},
        {"top_logits",       j_top},
        {"elapsed_ms",       elapsed_ms},
        {"aborted",          was_aborted},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_audio_asr(const uint8_t* wav_data, uint32_t wav_size, int max_tokens) {
    if (!wav_data || wav_size < 44) {
        return ret_json({{"ok", false}, {"error", "Valid WAV audio bytes are required (>= 44 bytes)"}});
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string wav_str(reinterpret_cast<const char*>(wav_data), static_cast<size_t>(wav_size));
    llmoo::media::WavAudio wav;
    if (!llmoo::media::read_wav_bytes(wav_str, wav, 16000) || wav.samples.empty()) {
        return ret_json({{"ok", false}, {"error", "Failed to decode WAV audio (PCM16 or IEEE-float supported)"}});
    }

    // Cap waveform to 4 seconds for responsive WebGPU browser DSP
    const size_t max_samples = static_cast<size_t>(wav.sample_rate) * 4u;
    if (wav.samples.size() > max_samples) {
        wav.samples.resize(max_samples);
    }

    int n_frames = 0;
    std::vector<float> mel = llmoo::media::compute_log_mel_80(wav.samples, n_frames, wav.sample_rate);
    const double duration_sec = static_cast<double>(wav.samples.size()) / static_cast<double>(std::max(1, wav.sample_rate));

    bool ran_wgpu_model = false;
    bool finite_ok = true;
    float logits_min = 0.0f, logits_max = 0.0f;
    int output_steps = 0;
    std::vector<int32_t> token_ids;
    std::string transcript;

    if (g_model && g_meta.ready && (g_meta.arch == "whisper" || g_meta.arch == "whisper_asr")) {
        const int max_ctx = std::max(16, g_model->config().get_int("n_ctx", 256));
        const int run_frames = std::min(n_frames, max_ctx);
        std::vector<float> mel_in(mel.begin(), mel.begin() + static_cast<size_t>(run_frames) * 80u);
        std::vector<float> logits;
        if (!g_model->forward_batch(mel_in, run_frames, logits) || logits.empty()) {
            return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " Whisper forward_batch failed")}});
        }
        ran_wgpu_model = true;
        logits_min = logits[0];
        logits_max = logits[0];
        for (float v : logits) {
            if (!std::isfinite(v)) { finite_ok = false; break; }
            if (v < logits_min) logits_min = v;
            if (v > logits_max) logits_max = v;
        }
        const int vocab = std::max(1, g_model->config().get_int("n_vocab", std::max(1, g_meta.out_dim)));
        output_steps = std::max(1, static_cast<int>(logits.size()) / vocab);
        const int limit = std::min(output_steps, std::max(1, max_tokens > 0 ? max_tokens : 64));
        for (int s = 0; s < limit; ++s) {
            const float* row = logits.data() + static_cast<size_t>(s) * static_cast<size_t>(vocab);
            const int best = static_cast<int>(std::max_element(row, row + vocab) - row);
            token_ids.push_back(best);
            if (!g_model->tokenizer().empty()) {
                llmoo::String piece = g_model->decode_token(best);
                transcript.append(piece.c_str(), piece.size());
            } else if (best >= 32 && best < 127) {
                transcript.push_back(static_cast<char>(best));
            }
        }
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    return ret_json({
        {"ok",             true},
        {"arch",           g_meta.ready ? g_meta.arch : "none"},
        {"sample_rate",    wav.sample_rate},
        {"duration_sec",   duration_sec},
        {"mel_frames",     n_frames},
        {"output_steps",   output_steps},
        {"finite",         finite_ok},
        {"logits_min",     logits_min},
        {"logits_max",     logits_max},
        {"token_ids",      token_ids},
        {"transcript",     transcript},
        {"ran_wgpu_model", ran_wgpu_model},
        {"elapsed_ms",     elapsed_ms},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_audio_tts(const char* prompt_or_tokens, const char* voice, float speed) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string raw = (prompt_or_tokens && prompt_or_tokens[0]) ? std::string(prompt_or_tokens) : "Hello llmoo WebGPU!";
    const std::string voice_str = (voice && voice[0]) ? std::string(voice) : "alloy";
    const float spd = (speed > 0.1f && speed <= 4.0f) ? speed : 1.0f;

    std::string text_for_synth = raw;
    std::vector<int32_t> toks;
    if (!raw.empty() && raw.front() == '[') {
        try {
            json arr = json::parse(raw);
            if (arr.is_array()) {
                text_for_synth.clear();
                for (const auto& el : arr) {
                    if (el.is_number_integer()) {
                        int32_t tid = el.get<int32_t>();
                        toks.push_back(tid);
                        if (tid >= 32 && tid < 127) text_for_synth.push_back(static_cast<char>(tid));
                    }
                }
                if (text_for_synth.empty()) text_for_synth = "llmoo codec tts audio";
            }
        } catch (...) {}
    }

    std::vector<float> mel_frames;
    int n_mel_frames = 0;
    bool ran_wgpu_model = false;
    bool finite_ok = true;
    float mel_min = 0.0f, mel_max = 0.0f;

    if (g_model && g_meta.ready && (g_meta.arch == "codec_tts" || g_meta.arch == "voice_conv")) {
        const int vcap = std::max(2, g_model->config().get_int("n_vocab", 256));
        const int max_ctx = std::max(8, g_model->config().get_int("n_ctx", 256));
        if (toks.empty()) {
            if (!g_model->tokenizer().empty()) {
                toks = g_model->encode(llmoo::String(text_for_synth));
            }
            if (toks.empty()) {
                for (unsigned char c : text_for_synth) {
                    toks.push_back(static_cast<int32_t>(c % static_cast<unsigned int>(vcap)));
                }
            }
        }
        for (int32_t& tid : toks) {
            if (tid < 0 || tid >= vcap) tid = ((tid % vcap) + vcap) % vcap;
        }
        while (toks.size() < 4) toks.push_back(32 % vcap);
        if (static_cast<int>(toks.size()) > max_ctx) toks.resize(static_cast<size_t>(max_ctx));

        g_model->reset_caches();
        if (!g_model->forward_tokens(toks, 0, mel_frames) || mel_frames.empty()) {
            return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " Codec-TTS forward_tokens failed")}});
        }
        ran_wgpu_model = true;
        n_mel_frames = std::max(1, static_cast<int>(mel_frames.size()) / 80);
        mel_min = mel_frames[0];
        mel_max = mel_frames[0];
        for (float v : mel_frames) {
            if (!std::isfinite(v)) { finite_ok = false; break; }
            if (v < mel_min) mel_min = v;
            if (v > mel_max) mel_max = v;
        }
    }

    const std::string wav_bytes = llmoo::media::synthesize_speech_wav(
        text_for_synth, mel_frames, n_mel_frames, voice_str, spd, 16000);
    g_media_buf.assign(wav_bytes.begin(), wav_bytes.end());
    const double duration_sec = (g_media_buf.size() > 44)
        ? static_cast<double>(g_media_buf.size() - 44) / (16000.0 * 2.0)
        : 0.0;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    return ret_json({
        {"ok",             true},
        {"arch",           g_meta.ready ? g_meta.arch : "synth"},
        {"ptr",            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_media_buf.data()))},
        {"size",           static_cast<uint32_t>(g_media_buf.size())},
        {"sample_rate",    16000},
        {"duration_sec",   duration_sec},
        {"mel_frames",     n_mel_frames},
        {"mel_min",        mel_min},
        {"mel_max",        mel_max},
        {"finite",         finite_ok},
        {"ran_wgpu_model", ran_wgpu_model},
        {"elapsed_ms",     elapsed_ms},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_voice_convert(const uint8_t* wav_data,
                                        uint32_t       wav_size,
                                        float          pitch_semitones,
                                        float          formant_shift) {
    if (!wav_data || wav_size < 44) {
        return ret_json({{"ok", false}, {"error", "Valid WAV audio bytes are required for voice conversion"}});
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string in_wav(reinterpret_cast<const char*>(wav_data), static_cast<size_t>(wav_size));
    llmoo::media::WavAudio decoded;
    int mel_frames = 0;
    bool ran_wgpu_model = false;
    if (llmoo::media::read_wav_bytes(in_wav, decoded, 16000) && !decoded.samples.empty()) {
        std::vector<float> mel = llmoo::media::compute_log_mel_80(decoded.samples, mel_frames, 16000);
        if (g_model && g_meta.ready && (g_meta.arch == "whisper" || g_meta.arch == "whisper_asr")) {
            const int run_f = std::min(mel_frames, std::max(8, g_model->config().get_int("n_ctx", 128)));
            std::vector<float> mel_in(mel.begin(), mel.begin() + static_cast<size_t>(run_f) * 80u);
            std::vector<float> dummy;
            ran_wgpu_model = g_model->forward_batch(mel_in, run_f, dummy);
        } else if (g_model && g_meta.ready && (g_meta.arch == "codec_tts" || g_meta.arch == "voice_conv")) {
            std::vector<int32_t> toks = {72, 101, 108, 108, 111, 32, 86, 67};
            std::vector<float> dummy;
            g_model->reset_caches();
            ran_wgpu_model = g_model->forward_tokens(toks, 0, dummy);
        }
    }

    std::string out_wav;
    if (!llmoo::media::convert_voice_wav(in_wav, pitch_semitones, formant_shift, out_wav)) {
        return ret_json({{"ok", false}, {"error", "Voice conversion failed: invalid WAV format"}});
    }
    g_media_buf.assign(out_wav.begin(), out_wav.end());
    const double duration_sec = (g_media_buf.size() > 44)
        ? static_cast<double>(g_media_buf.size() - 44) / (16000.0 * 2.0)
        : 0.0;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    return ret_json({
        {"ok",              true},
        {"ptr",             static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_media_buf.data()))},
        {"size",            static_cast<uint32_t>(g_media_buf.size())},
        {"sample_rate",     16000},
        {"duration_sec",    duration_sec},
        {"pitch_semitones", pitch_semitones},
        {"formant_shift",   formant_shift},
        {"mel_frames",      mel_frames},
        {"ran_wgpu_model",  ran_wgpu_model},
        {"elapsed_ms",      elapsed_ms},
    });
}

EMSCRIPTEN_KEEPALIVE
const char* llmoo_compute_image_gen(const char* prompt_or_latent_json, int width, int height) {
    if (!g_model || !g_meta.ready) {
        return ret_json({{"ok", false}, {"error", "请先加载图像生成模型（如 tiny_dit_art.safetensors + arch/image_gen.oom）"}});
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int out_w = std::max(16, std::min(512, width > 0 ? width : 128));
    const int out_h = std::max(16, std::min(512, height > 0 ? height : 128));
    const int grid_w = 4, grid_h = 4, patch_sz = 4;
    const int n_patches = grid_w * grid_h;
    const int model_in_dim = std::max(1, g_model->config().get_int("input_dim", g_meta.in_dim > 0 ? g_meta.in_dim : 16));

    const std::string raw = (prompt_or_latent_json && prompt_or_latent_json[0])
        ? std::string(prompt_or_latent_json)
        : "aurora borealis over snowy alpine mountains and lake";

    std::vector<float> latents;
    bool parsed_json_latents = false;
    if (!raw.empty() && raw.front() == '[') {
        try {
            json arr = json::parse(raw);
            if (arr.is_array() && !arr.empty()) {
                for (const auto& el : arr) {
                    if (el.is_number()) latents.push_back(el.get<float>());
                }
                if (static_cast<int>(latents.size()) == n_patches * model_in_dim) {
                    parsed_json_latents = true;
                } else {
                    latents.clear();
                }
            }
        } catch (...) {}
    }
    if (!parsed_json_latents) {
        std::vector<float> base_lat = build_dit_latents_from_prompt(raw);
        latents.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(model_in_dim), 0.0f);
        for (size_t i = 0; i < latents.size(); ++i) {
            latents[i] = base_lat[i % base_lat.size()];
        }
    }

    std::vector<float> patch_out;
    if (!g_model->forward_batch(latents, n_patches, patch_out) || patch_out.empty()) {
        return ret_json({{"ok", false}, {"error", format_backend_error(active_backend_label() + " DiT forward_batch failed")}});
    }

    bool finite_ok = true;
    float p_min = patch_out[0], p_max = patch_out[0];
    for (float v : patch_out) {
        if (!std::isfinite(v)) { finite_ok = false; break; }
        if (v < p_min) p_min = v;
        if (v > p_max) p_max = v;
    }

    std::vector<uint8_t> rgb = llmoo::media::patches_to_rgb_image(
        patch_out, grid_w, grid_h, patch_sz, out_w, out_h);
    const std::string png = llmoo::media::encode_rgb_png(rgb, out_w, out_h);
    g_media_buf.assign(png.begin(), png.end());

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    return ret_json({
        {"ok",             true},
        {"arch",           g_meta.arch},
        {"ptr",            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_media_buf.data()))},
        {"size",           static_cast<uint32_t>(g_media_buf.size())},
        {"width",          out_w},
        {"height",         out_h},
        {"n_patches",      n_patches},
        {"finite",         finite_ok},
        {"patch_min",      p_min},
        {"patch_max",      p_max},
        {"ran_wgpu_model", true},
        {"elapsed_ms",     elapsed_ms},
    });
}

} // extern "C"
