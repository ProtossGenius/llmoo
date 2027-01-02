#include "llmoo/server/openai_api.hpp"
#include "llmoo/server/chat_template.hpp"
#include "llmoo/server/remote_client.hpp"
#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/media/image_io.hpp"
#include "llmoo/media/outetts_pipeline.hpp"
#include "llmoo/media/video_io.hpp"
#include "llmoo/model/ltx25_pipeline.hpp"
#include "llmoo/model/minimax_h3_pipeline.hpp"
#include "llmoo/model/video_pipeline.hpp"
#include "admin_dashboard_html.hpp"
#include "multimodal_chat_html.hpp"
#include "httplib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace llmoo {

// ============================================================================
// Thread-Safe Request Trace Recorder (`llmoo server --record <trace.jsonl>`)
// ============================================================================
RequestTraceRecorder::RequestTraceRecorder()
    : start_tp_(std::chrono::steady_clock::now()) {}

RequestTraceRecorder::RequestTraceRecorder(const std::string& path, bool enabled)
    : start_tp_(std::chrono::steady_clock::now()) {
    configure(path, enabled, /*truncate=*/false);
}

bool RequestTraceRecorder::configure(const std::string& path, bool enabled, bool truncate) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!path.empty()) {
        path_ = path;
        std::error_code ec;
        const auto parent = std::filesystem::path(path_).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, ec);
        }
        if (truncate) {
            std::ofstream ofs(path_, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) return false;
            count_.store(0, std::memory_order_relaxed);
            start_tp_ = std::chrono::steady_clock::now();
        }
    }
    enabled_.store(enabled && !path_.empty(), std::memory_order_release);
    return true;
}

void RequestTraceRecorder::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    if (enabled && path_.empty()) {
        path_ = "/tmp/llmoo_trace.jsonl";
    }
    enabled_.store(enabled, std::memory_order_release);
}

bool RequestTraceRecorder::is_enabled() const noexcept {
    return enabled_.load(std::memory_order_acquire);
}

std::string RequestTraceRecorder::output_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return path_;
}

RequestRecorderStatus RequestTraceRecorder::status() const {
    std::lock_guard<std::mutex> lk(mu_);
    RequestRecorderStatus st;
    st.enabled         = enabled_.load(std::memory_order_acquire);
    st.output_path     = path_;
    st.recorded_count  = count_.load(std::memory_order_relaxed);
    st.active_inflight = inflight_.load(std::memory_order_relaxed);
    st.uptime_ms       = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start_tp_)
                             .count();
    return st;
}

int RequestTraceRecorder::enter_request() noexcept {
    return inflight_.fetch_add(1, std::memory_order_acq_rel) + 1;
}

void RequestTraceRecorder::leave_request() noexcept {
    int prev = inflight_.fetch_sub(1, std::memory_order_acq_rel);
    if (prev <= 0) {
        inflight_.store(0, std::memory_order_release);
    }
}

int RequestTraceRecorder::active_inflight() const noexcept {
    return inflight_.load(std::memory_order_acquire);
}

std::string RequestTraceRecorder::to_jsonl_line(const RecordedRequestEvent& ev) {
    std::string msgs = ev.messages_json.empty() ? "[]" : ev.messages_json;
    // Strip newlines inside messages_json so JSONL remains strictly one JSON object per line
    std::string compact_msgs;
    compact_msgs.reserve(msgs.size());
    for (char c : msgs) {
        if (c == '\r' || c == '\n') compact_msgs.push_back(' ');
        else compact_msgs.push_back(c);
    }
    std::ostringstream os;
    os << "{\"t_offset_ms\":" << std::max<int64_t>(0, ev.t_offset_ms)
       << ",\"endpoint\":" << json_quote(ev.endpoint)
       << ",\"prompt\":" << json_quote(ev.prompt)
       << ",\"messages\":" << compact_msgs
       << ",\"max_tokens\":" << ev.max_tokens
       << ",\"temperature\":" << ev.temperature
       << ",\"top_p\":" << ev.top_p
       << ",\"stream\":" << (ev.stream ? "true" : "false")
       << ",\"active_inflight\":" << std::max(1, ev.active_inflight)
       << ",\"max_ctx\":" << ev.max_ctx
       << "}";
    return os.str();
}

bool RequestTraceRecorder::record(const RecordedRequestEvent& ev_in) {
    if (!enabled_.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || path_.empty()) return false;

    RecordedRequestEvent ev = ev_in;
    if (ev.t_offset_ms < 0) {
        ev.t_offset_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start_tp_)
                             .count();
    }
    std::error_code ec;
    const auto parent = std::filesystem::path(path_).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
    std::ofstream ofs(path_, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) return false;
    const std::string line = to_jsonl_line(ev);
    ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
    ofs.put('\n');
    ofs.flush();
    if (!ofs.good()) return false;
    count_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// ============================================================================
// Thread-Safe Runtime KV Prefix Cache Controller (OFF by default!)
// ============================================================================
KvCacheController::KvCacheController(const std::string& cache_dir, bool enabled) {
    configure(cache_dir, enabled);
}

void KvCacheController::configure(const std::string& cache_dir, bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cache_dir.empty()) {
        dir_ = cache_dir;
    } else if (dir_.empty()) {
        dir_ = "/tmp/llmoo_kv_cache";
    }
    enabled_.store(enabled, std::memory_order_release);
}

void KvCacheController::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    if (enabled && dir_.empty()) {
        dir_ = "/tmp/llmoo_kv_cache";
    }
    enabled_.store(enabled, std::memory_order_release);
}

bool KvCacheController::is_enabled() const noexcept {
    return enabled_.load(std::memory_order_acquire);
}

std::string KvCacheController::cache_dir() const {
    if (!enabled_.load(std::memory_order_acquire)) return {};
    std::lock_guard<std::mutex> lk(mu_);
    return dir_;
}

std::string KvCacheController::configured_dir() const {
    std::lock_guard<std::mutex> lk(mu_);
    return dir_;
}

KvCacheStatus KvCacheController::status() const {
    std::lock_guard<std::mutex> lk(mu_);
    KvCacheStatus st;
    st.enabled         = enabled_.load(std::memory_order_acquire);
    st.default_enabled = false;
    st.configured_dir  = dir_;
    st.cache_dir       = st.enabled ? dir_ : std::string();
    return st;
}

// ============================================================================
// Thread-Safe Per-Model Configurable Prompt Length Controller (Default 4096)
// ============================================================================
PromptLimitController::PromptLimitController(int default_max_prompt_tokens)
    : default_limit_(std::max(64, default_max_prompt_tokens)) {}

std::string PromptLimitController::normalize_key(const std::string& model_id) {
    namespace fs = std::filesystem;
    std::string k = fs::path(model_id).filename().string();
    if (k.empty()) k = model_id;
    for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return k;
}

int PromptLimitController::default_limit() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return default_limit_;
}

void PromptLimitController::set_default_limit(int max_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    default_limit_ = std::max(64, max_tokens);
}

void PromptLimitController::set_model_limit(const std::string& model_id, int max_tokens) {
    if (model_id.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (max_tokens <= 0) {
        per_model_.erase(model_id);
        per_model_.erase(normalize_key(model_id));
        return;
    }
    per_model_[model_id] = std::max(64, max_tokens);
}

void PromptLimitController::clear_model_limit(const std::string& model_id) {
    if (model_id.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    per_model_.erase(model_id);
    const std::string nk = normalize_key(model_id);
    for (auto it = per_model_.begin(); it != per_model_.end(); ) {
        if (normalize_key(it->first) == nk) it = per_model_.erase(it);
        else ++it;
    }
}

int PromptLimitController::resolve_for_model(const std::string& model_id, int hard_native_cap) const {
    namespace fs = std::filesystem;
    int lim = default_limit_;
    {
        std::lock_guard<std::mutex> lk(mu_);
        lim = default_limit_;
        if (!model_id.empty()) {
            if (auto it = per_model_.find(model_id); it != per_model_.end()) {
                lim = it->second;
            } else {
                const std::string nk   = normalize_key(model_id);
                std::string stem       = fs::path(nk).stem().string();
                for (const auto& [k, v] : per_model_) {
                    const std::string kn = normalize_key(k);
                    const std::string ks = fs::path(kn).stem().string();
                    if (kn == nk || (!stem.empty() && (ks == stem || kn == stem || ks == nk))) {
                        lim = v;
                        break;
                    }
                }
            }
        }
    }
    if (hard_native_cap > 0 && lim > hard_native_cap) {
        lim = hard_native_cap;
    }
    return std::max(64, lim);
}

PromptLimitsSnapshot PromptLimitController::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    PromptLimitsSnapshot snap;
    snap.default_max_prompt_tokens = default_limit_;
    snap.per_model                 = per_model_;
    return snap;
}

namespace {

std::string to_lower_ascii_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string classify_helper_role(const std::string& name_or_path) {
    namespace fs = std::filesystem;
    const std::string base = to_lower_ascii_str(fs::path(name_or_path).filename().string());
    if (base.empty()) return {};

    // Vision projectors
    if (base.find("mmproj") != std::string::npos) return "mmproj";

    // Vocoders (WavTokenizer, etc.)
    if (base.find("wavtokenizer") != std::string::npos ||
        base.find("vocoder") != std::string::npos) {
        return "vocoder";
    }

    // Text encoders (T5-v1.1-XXL, UMT5-XXL, CLIP)
    if (base.find("t5-v1_1") != std::string::npos || base.find("t5_v1_1") != std::string::npos ||
        base.find("t5-v1.1") != std::string::npos) {
        return "t5_ltx";
    }
    if (base.find("umt5") != std::string::npos) {
        return "umt5_wan";
    }
    if (base.find("t5-xxl") != std::string::npos || base.find("t5_xxl") != std::string::npos ||
        base.find("t5-encoder") != std::string::npos || base.find("t5_encoder") != std::string::npos ||
        base.find("text_encoder") != std::string::npos || base.find("text-encoder") != std::string::npos ||
        base.find("clip_l") != std::string::npos || base.find("clip-l") != std::string::npos ||
        base.find("clip_g") != std::string::npos || base.find("clip-g") != std::string::npos) {
        return "t5_encoder";
    }

    // VAEs (LTX-Video-VAE, Wan2.1 VAE, Flux ae.safetensors, SDXL VAE)
    const bool is_vae =
        base == "ae.safetensors" ||
        base.find("-vae") != std::string::npos || base.find("_vae") != std::string::npos ||
        base.find("vae-") != std::string::npos || base.find("vae_") != std::string::npos ||
        base.find("vae.") != std::string::npos || base.find(".vae") != std::string::npos;
    if (is_vae) {
        if (base.find("ltx") != std::string::npos) return "vae_ltx";
        if (base.find("wan") != std::string::npos) return "vae_wan";
        return "vae_image";
    }

    return {};
}

bool is_asr_model_arch(const std::string& arch_low) {
    return arch_low == "whisper" || arch_low == "whisper_asr" ||
           arch_low == "sensevoice" || arch_low == "sensevoice_small" ||
           arch_low == "paraformer" || arch_low == "conformer_asr" || arch_low == "funasr" ||
           arch_low == "moonshine" || arch_low == "parakeet" ||
           arch_low == "wav2vec2" || arch_low == "hubert" || arch_low == "zipformer";
}

} // namespace

std::string classify_model_category(const std::string& name_or_path, const std::string& arch) {
    namespace fs = std::filesystem;
    if (!classify_helper_role(name_or_path).empty()) {
        return "helper";
    }
    const std::string base = to_lower_ascii_str(fs::path(name_or_path).filename().string());
    const std::string alow = to_lower_ascii_str(arch);

    // Speech-to-Text / ASR models (SenseVoice, Paraformer, Moonshine, Parakeet, Wav2Vec2, Whisper)
    // Classify alongside Whisper as pool-managed "llm" models before TTS substring checks (e.g. "sensevoice").
    if (is_asr_model_arch(alow) ||
        base.find("whisper") != std::string::npos ||
        base.find("sensevoice") != std::string::npos || base.find("sense-voice") != std::string::npos ||
        base.find("paraformer") != std::string::npos || base.find("conformer-asr") != std::string::npos ||
        base.find("conformer_asr") != std::string::npos || base.find("funasr") != std::string::npos ||
        base.find("moonshine") != std::string::npos || base.find("parakeet") != std::string::npos ||
        base.find("wav2vec2") != std::string::npos || base.find("hubert") != std::string::npos ||
        base.find("zipformer") != std::string::npos) {
        return "llm";
    }

    // Video models (LTX-Video, LTX-2.5, Wan2.1/2.2, MiniMax H3 / Hailuo H3, HunyuanVideo, CogVideoX, Mochi)
    if (alow == "ltx_video" || alow == "ltxv" || alow == "ltx" || alow == "ltx-video" ||
        alow == "ltx2_5" || alow == "ltx_2_5" || alow == "ltx2" || alow == "ltx_2" ||
        alow == "ltx-2.5" || alow == "ltx-2" ||
        alow == "wan_t2v" || alow == "wan2.1" || alow == "wan21" || alow == "wan" ||
        alow == "minimax_h3" || alow == "hailuo_h3" || alow == "minimax_video" || alow == "h3_video" ||
        alow == "minimax-h3" || alow == "hailuo-h3" ||
        alow == "hunyuan_video" || alow == "hunyuan_t2v" ||
        alow == "cogvideox" || alow == "cogvideox_5b" || alow == "mochi" || alow == "mochi_1" ||
        base.find("ltx-video") != std::string::npos || base.find("ltx_video") != std::string::npos ||
        base.find("ltxv") != std::string::npos || base.find("ltx2") != std::string::npos ||
        base.find("ltx-2") != std::string::npos || base.find("ltx_2") != std::string::npos ||
        base.find("wan2.1") != std::string::npos || base.find("wan2_1") != std::string::npos ||
        base.find("wan-t2v") != std::string::npos || base.find("wan_t2v") != std::string::npos ||
        base.find("wan2.2") != std::string::npos ||
        base.find("minimax-h3") != std::string::npos || base.find("minimax_h3") != std::string::npos ||
        base.find("hailuo-h3") != std::string::npos || base.find("hailuo_h3") != std::string::npos ||
        base.find("hailuo") != std::string::npos ||
        base.find("hunyuanvideo") != std::string::npos || base.find("hunyuan-video") != std::string::npos ||
        base.find("hunyuan_video") != std::string::npos ||
        base.find("cogvideo") != std::string::npos ||
        base.find("mochi-1") != std::string::npos || base.find("mochi_1") != std::string::npos ||
        base.find("mochi") != std::string::npos ||
        base.find("t2v") != std::string::npos || base.find("i2v") != std::string::npos) {
        return "video";
    }

    // Image models (Flux, Chroma, SD3 / SD3.5 / MMDiT, Lumina2 / Next-DiT / Z-Image, Sana, PixArt, SDXL)
    if (alow == "image_gen" || alow == "dit" ||
        alow == "flux" || alow == "flux1" || alow == "flux_dev" || alow == "flux_schnell" || alow == "chroma" ||
        alow == "sd3" || alow == "sd3_5" || alow == "mmdit" ||
        alow == "lumina2" || alow == "lumina_image" || alow == "next_dit" || alow == "z_image" ||
        alow == "sana" || alow == "pixart" || alow == "pixart_sigma" ||
        base.find("pixart") != std::string::npos || base.find("flux") != std::string::npos ||
        base.find("chroma") != std::string::npos ||
        base.find("sdxl") != std::string::npos || base.find("sd3") != std::string::npos ||
        base.find("mmdit") != std::string::npos ||
        base.find("stable-diffusion") != std::string::npos || base.find("image_gen") != std::string::npos ||
        base.find("-dit") != std::string::npos || base.find("_dit") != std::string::npos ||
        base.find("next-dit") != std::string::npos || base.find("next_dit") != std::string::npos ||
        base.find("lumina") != std::string::npos ||
        base.find("z-image") != std::string::npos || base.find("z_image") != std::string::npos ||
        base.find("sana") != std::string::npos) {
        return "image";
    }

    // TTS models (OuteTTS, CodecTTS, CosyVoice/2, Spark-TTS, Llasa, Orpheus-TTS, Fish-Speech, F5-TTS, E2-TTS, Dia-TTS, Kokoro)
    if (alow == "outetts" || alow == "llama_tts" || alow == "codec_tts" || alow == "voice_conv" ||
        alow == "cosyvoice" || alow == "cosyvoice2" || alow == "spark_tts" ||
        alow == "llasa" || alow == "orpheus_tts" || alow == "fish_speech" || alow == "indextts" ||
        alow == "f5_tts" || alow == "e2_tts" || alow == "dia_tts" || alow == "kokoro" || alow == "zipvoice" ||
        base.find("outetts") != std::string::npos || base.find("oute-tts") != std::string::npos ||
        base.find("oute_tts") != std::string::npos || base.find("kokoro") != std::string::npos ||
        base.find("cosyvoice") != std::string::npos ||
        base.find("spark-tts") != std::string::npos || base.find("spark_tts") != std::string::npos ||
        base.find("sparktts") != std::string::npos ||
        base.find("llasa") != std::string::npos || base.find("orpheus") != std::string::npos ||
        base.find("fish-speech") != std::string::npos || base.find("fish_speech") != std::string::npos ||
        base.find("indextts") != std::string::npos || base.find("index-tts") != std::string::npos ||
        base.find("f5-tts") != std::string::npos || base.find("f5_tts") != std::string::npos ||
        base.find("f5tts") != std::string::npos ||
        base.find("e2-tts") != std::string::npos || base.find("e2_tts") != std::string::npos ||
        base.find("e2tts") != std::string::npos ||
        base.find("dia-tts") != std::string::npos || base.find("dia_tts") != std::string::npos ||
        base.find("dia-1.6b") != std::string::npos ||
        base.find("zipvoice") != std::string::npos ||
        base.find("codec_tts") != std::string::npos || base.find("-tts") != std::string::npos ||
        base.find("_tts") != std::string::npos) {
        return "tts";
    }

    return "llm";
}

namespace {

int64_t unix_timestamp_now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

std::string next_request_id(const char* prefix) {
    static std::atomic<uint64_t> seq{1};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%lld-%llu",
                  prefix,
                  static_cast<long long>(unix_timestamp_now()),
                  static_cast<unsigned long long>(seq.fetch_add(1, std::memory_order_relaxed)));
    return std::string(buf);
}

std::string make_error_json(const std::string& message, const char* type = "invalid_request_error") {
    std::ostringstream os;
    os << "{\"error\":{\"message\":" << json_quote(message)
       << ",\"type\":" << json_quote(type)
       << ",\"param\":null,\"code\":null}}";
    return os.str();
}

void merge_stop_sequences(std::vector<std::string>& dst, const std::vector<std::string>& extra) {
    for (const auto& s : extra) {
        if (!s.empty() && std::find(dst.begin(), dst.end(), s) == dst.end()) {
            dst.push_back(s);
        }
    }
}

GenerateOptions parse_generate_options(const JsonValue& body, int default_max_tokens = 1024) {
    GenerateOptions opts;
    opts.max_new_tokens = static_cast<int>(body["max_output_tokens"].as_int(
        body["max_tokens"].as_int(
            body["max_completion_tokens"].as_int(default_max_tokens))));
    opts.max_new_tokens = std::max(1, opts.max_new_tokens);
    double def_temp = 0.0;
    if (const char* e = std::getenv("LLMOO_DEFAULT_TEMP")) def_temp = std::atof(e);
    double def_top_p = 1.0;
    if (const char* e = std::getenv("LLMOO_DEFAULT_TOP_P")) def_top_p = std::atof(e);
    opts.temperature    = static_cast<float>(body["temperature"].as_double(def_temp));
    opts.top_p          = static_cast<float>(body["top_p"].as_double(def_top_p));
    opts.seed           = static_cast<uint64_t>(std::max<int64_t>(0, body["seed"].as_int(0)));

    if (body.contains("stop")) {
        const auto& st = body["stop"];
        if (st.is_string() && !st.as_string().empty()) {
            opts.stop_sequences.push_back(st.as_string());
        } else if (st.is_array()) {
            for (const auto& item : st.as_array()) {
                if (item.is_string() && !item.as_string().empty()) {
                    opts.stop_sequences.push_back(item.as_string());
                }
            }
        }
    }
    return opts;
}

std::string extract_message_content(const JsonValue& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string merged;
        for (const auto& part : content.as_array()) {
            if (!part.is_object()) continue;
            const std::string ptype = part["type"].as_string();
            if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                merged += part["text"].as_string();
            } else if (ptype == "image_url" || ptype == "input_image") {
                std::string url;
                if (part["image_url"].is_object()) {
                    url = part["image_url"]["url"].as_string();
                } else if (part["image_url"].is_string()) {
                    url = part["image_url"].as_string();
                }
                const std::string b64_tag = "base64,";
                auto pos = url.find(b64_tag);
                if (pos != std::string::npos) {
                    std::string raw;
                    media::ImageInfo info;
                    if (media::base64_decode(url.substr(pos + b64_tag.size()), raw) &&
                        media::inspect_or_decode_image(raw, info)) {
                        merged += "[image:" + std::to_string(info.width) + "x" +
                                  std::to_string(info.height) + "x" + std::to_string(info.channels) + "]";
                    } else {
                        merged += "[image:base64]";
                    }
                } else if (!url.empty()) {
                    merged += "[image_url:" + url + "]";
                }
            } else if (ptype == "input_audio") {
                std::string data;
                if (part["input_audio"].is_object()) data = part["input_audio"]["data"].as_string();
                std::string raw;
                media::WavAudio wav;
                if (!data.empty() && media::base64_decode(data, raw) && media::read_wav_bytes(raw, wav, 16000)) {
                    int n_frames = 0;
                    (void)media::compute_log_mel_80(wav.samples, n_frames, wav.sample_rate);
                    merged += "[audio:" + std::to_string(wav.samples.size()) + "samples," +
                              std::to_string(n_frames) + "mel_frames]";
                } else {
                    merged += "[audio]";
                }
            }
        }
        return merged;
    }
    return {};
}

std::string format_timings_json(const GenerateStats& st) {
    const double prefill_tps = (st.prefill_ms > 0.0) ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
    const double decode_tps  = (st.decode_ms > 0.0)  ? (st.completion_tokens * 1000.0 / st.decode_ms) : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f}",
                  st.prefill_ms, prefill_tps, st.decode_ms, decode_tps);
    return std::string(buf);
}

using ParsedToolCall = ParsedResponseToolCall;

bool is_muse_glimmer_arch(const std::string& arch) {
    std::string a = arch;
    std::transform(a.begin(), a.end(), a.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return a.rfind("muse-glimmer", 0) == 0 || a.rfind("muse_glimmer", 0) == 0;
}

std::string replace_all_copy(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string esc_atem_text(const std::string& s) {
    std::string out = replace_all_copy(s, "<|", "< |");
    out = replace_all_copy(out, "<image>", "< image>");
    out = replace_all_copy(out, "<video>", "< video>");
    return out;
}

std::string esc_atem_header(const std::string& s) {
    std::string out = esc_atem_text(s);
    for (char& c : out) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return out;
}

std::string esc_atem_attr(const std::string& s) {
    std::string out = esc_atem_header(s);
    out = replace_all_copy(out, "&", "&amp;");
    out = replace_all_copy(out, "\"", "&quot;");
    out = replace_all_copy(out, "'", "&#39;");
    out = replace_all_copy(out, "<", "&lt;");
    out = replace_all_copy(out, ">", "&gt;");
    return out;
}

std::string unescape_xml_attr(const std::string& s) {
    std::string out = replace_all_copy(s, "&quot;", "\"");
    out = replace_all_copy(out, "&#39;", "'");
    out = replace_all_copy(out, "&lt;", "<");
    out = replace_all_copy(out, "&gt;", ">");
    out = replace_all_copy(out, "&amp;", "&");
    return out;
}

std::string serialize_json_value(const JsonValue& v) {
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_int()) return std::to_string(v.as_int());
    if (v.is_double()) {
        std::ostringstream os;
        os << v.as_double();
        return os.str();
    }
    if (v.is_string()) return json_quote(v.as_string());
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out += ",";
            out += serialize_json_value(arr[i]);
        }
        out += "]";
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& kv : v.as_object()) {
            if (!first) out += ",";
            first = false;
            out += json_quote(kv.first) + ":" + serialize_json_value(kv.second);
        }
        out += "}";
        return out;
    }
    return "null";
}

std::string resolve_reasoning_effort(const JsonValue& body) {
    std::string effort;
    if (body["reasoning"].is_object() && body["reasoning"]["effort"].is_string()) {
        effort = body["reasoning"]["effort"].as_string();
    } else if (body["reasoning_effort"].is_string()) {
        effort = body["reasoning_effort"].as_string();
    }
    if (effort == "none" || effort == "off" || effort == "minimal") return "off";
    if (effort == "low") return "low";
    if (effort == "medium" || effort == "high") return "high";
    if (effort == "xhigh") return "xhigh";
    // 默认按 off 处理（未显式开启 reasoning 时避免贪心解码陷入长 <think> 死循环）
    return "off";
}

std::string format_qwen4_tool_call_xml(const std::string& name, const std::string& args_json) {
    std::ostringstream os;
    os << "<tool_call>\n<function=" << name << ">\n";
    try {
        JsonValue j = JsonValue::parse(args_json);
        if (j.is_object()) {
            for (const auto& kv : j.as_object()) {
                os << "<parameter=" << kv.first << ">\n";
                if (kv.second.is_string()) {
                    os << kv.second.as_string();
                } else {
                    os << serialize_json_value(kv.second);
                }
                os << "\n</parameter>\n";
            }
        }
    } catch (...) {
        if (!args_json.empty()) {
            os << "<parameter=input>\n" << args_json << "\n</parameter>\n";
        }
    }
    os << "</function>\n</tool_call>";
    return os.str();
}

std::string format_tools_system_block(const JsonValue& tools, std::unordered_set<std::string>& out_custom_tools) {
    out_custom_tools.clear();
    if (!tools.is_array() || tools.as_array().empty()) return {};
    std::ostringstream os;
    os << "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
       << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& t : tools.as_array()) {
        if (!t.is_object()) continue;
        const std::string ttype = t["type"].as_string();
        if (ttype == "custom") {
            const std::string tname = t["name"].as_string();
            if (!tname.empty()) out_custom_tools.insert(tname);
            const std::string tdesc = t["description"].as_string();
            os << "{\"type\":\"function\",\"function\":{\"name\":" << json_quote(tname)
               << ",\"description\":" << json_quote(tdesc)
               << ",\"parameters\":{\"type\":\"object\",\"properties\":{\"input\":{\"type\":\"string\",\"description\":\"Raw freeform input payload for this tool\"}},\"required\":[\"input\"]}}}\n";
        } else if (ttype == "function" && t.contains("function")) {
            os << serialize_json_value(t) << "\n";
        } else if (ttype == "function") {
            // OpenAI Responses API 扁平格式: {"type":"function","name":...,"description":...,"parameters":...}
            os << "{\"type\":\"function\",\"function\":{\"name\":" << json_quote(t["name"].as_string())
               << ",\"description\":" << json_quote(t["description"].as_string());
            if (t.contains("parameters")) {
                os << ",\"parameters\":" << serialize_json_value(t["parameters"]);
            }
            os << "}}\n";
        } else {
            os << serialize_json_value(t) << "\n";
        }
    }
    os << "</tools>\n\n"
       << "If you choose to call a function, use exactly this format:\n"
       << "<tool_call>\n"
       << "<function={function-name}>\n"
       << "<parameter={parameter-name}>\n"
       << "{parameter-value}\n"
       << "</parameter>\n"
       << "</function>\n"
       << "</tool_call>";
    return os.str();
}

std::string extract_response_content(const JsonValue& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string merged;
        for (const auto& part : content.as_array()) {
            if (!part.is_object()) continue;
            const std::string t = part["type"].as_string();
            if (t == "text" || t == "input_text" || t == "output_text") {
                merged += part["text"].as_string();
            }
        }
        return merged;
    }
    return {};
}

std::string format_atem_tool_call_xml(const std::string& name, const std::string& args_json) {
    std::ostringstream os;
    os << "<atem:function_calls>\n<atem:invoke name=\"" << esc_atem_attr(name) << "\">\n";
    try {
        JsonValue j = JsonValue::parse(args_json);
        if (j.is_object()) {
            for (const auto& kv : j.as_object()) {
                os << "<atem:parameter name=\"" << esc_atem_attr(kv.first) << "\">";
                if (kv.second.is_string()) {
                    os << esc_atem_text(kv.second.as_string());
                } else {
                    os << esc_atem_text(serialize_json_value(kv.second));
                }
                os << "</atem:parameter>\n";
            }
        }
    } catch (...) {
        if (!args_json.empty()) {
            os << "<atem:parameter name=\"input\">" << esc_atem_text(args_json) << "</atem:parameter>\n";
        }
    }
    os << "</atem:invoke>\n</atem:function_calls>";
    return os.str();
}

std::string format_muse_glimmer_responses_prompt(const JsonValue&                 body,
                                                 std::unordered_set<std::string>& out_custom_tools) {
    out_custom_tools.clear();
    const std::string effort = resolve_reasoning_effort(body);
    int strength = 4;
    if (effort == "off")        strength = 2;
    else if (effort == "low")   strength = 4;
    else if (effort == "medium") strength = 32;
    else if (effort == "high")  strength = 256;
    else if (effort == "xhigh") strength = 512;

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    sys_parts.push_back("Current date: 2026-12-23.");

    std::string instructions;
    if (body["instructions"].is_string() && !body["instructions"].as_string().empty()) {
        instructions = esc_atem_text(body["instructions"].as_string());
        instructions = replace_all_copy(instructions, "Reasoning effort", "Reasoning strength");
        instructions = replace_all_copy(instructions, "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all_copy(instructions, "reasoning effort", "reasoning strength");
        instructions = replace_all_copy(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        sys_parts.push_back(instructions);
    }

    std::string first_tool_name;
    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].as_array().empty()) {
        std::ostringstream ts;
        ts << "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
           << "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
           << "<atem:function_calls>\n"
           << "<atem:invoke name=\"$FUNCTION_NAME\">\n"
           << "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
           << "...\n"
           << "</atem:invoke>\n"
           << "</atem:function_calls>\n\n"
           << "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           << "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
           << "Here are the functions available in JSONSchema format:\n"
           << "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const auto& t : body["tools"].as_array()) {
            if (!t.is_object()) continue;
            const std::string ttype = t["type"].as_string();
            std::string tname;
            std::string tdesc;
            std::string params_json = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
            if (ttype == "custom") {
                tname = t["name"].as_string();
                tdesc = t["description"].as_string();
                if (!tname.empty()) out_custom_tools.insert(tname);
                params_json = "{\"type\":\"object\",\"properties\":{\"input\":{\"type\":\"string\",\"description\":\"Raw freeform input payload for this tool\"}},\"required\":[\"input\"],\"additionalProperties\":false}";
            } else if (ttype == "function" && t.contains("function") && t["function"].is_object()) {
                const auto& fn = t["function"];
                tname = fn["name"].as_string();
                tdesc = fn["description"].as_string();
                if (fn.contains("parameters")) params_json = serialize_json_value(fn["parameters"]);
            } else if (ttype == "function") {
                tname = t["name"].as_string();
                tdesc = t["description"].as_string();
                if (t.contains("parameters")) params_json = serialize_json_value(t["parameters"]);
            } else {
                continue;
            }
            if (tname.empty()) continue;
            if (first_tool_name.empty()) first_tool_name = tname;
            ts << "\n{\"name\": " << json_quote(esc_atem_text(tname))
               << ", \"description\": " << json_quote(esc_atem_text(tdesc))
               << ", \"parameters\": " << esc_atem_text(params_json) << "}";
        }
        ts << "\n\nHere are examples of how to call functions in the tool set. "
           << "To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
           << "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
           << "to=example_function_name_1\n\n"
           << "<atem:function_calls>\n<atem:invoke name=\"example_function_name_1\">\n"
           << "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           << "</atem:invoke>\n</atem:function_calls>\n\n"
           << "Tool Use Constraints:\n"
           << "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
        sys_parts.push_back(ts.str());
    }

    sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");

    {
        std::ostringstream rs;
        rs << "Use the appropriate recipient for each message:\n\n"
           << "- \"self\": private reasoning and tool planning.\n"
           << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        if (!first_tool_name.empty()) {
            rs << "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        }
        rs << "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
           << "# Valid recipients: \"self\", \"commentary\"";
        if (!first_tool_name.empty()) {
            rs << ", \"[func_name] (e.g., " << esc_atem_header(first_tool_name) << ")\"";
        }
        rs << ", \"user\".";
        sys_parts.push_back(rs.str());
    }

    std::string out = "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";

    std::unordered_map<std::string, std::string> call_id_to_name;
    const auto& input = body["input"];
    if (input.is_string()) {
        out += "<|start|>user<|message|>" + esc_atem_text(input.as_string()) + "<|eot|>";
    } else if (input.is_array()) {
        for (const auto& item : input.as_array()) {
            if (!item.is_object()) continue;
            const std::string type = item["type"].as_string();
            if (type == "function_call") {
                const std::string name = item["name"].as_string();
                const std::string cid  = item["call_id"].as_string();
                if (!cid.empty() && !name.empty()) call_id_to_name[cid] = name;
                const std::string args = item["arguments"].is_string()
                                             ? item["arguments"].as_string()
                                             : serialize_json_value(item["arguments"]);
                out += "<|start|>assistant to=" + esc_atem_header(name) + "<|message|>" +
                       format_atem_tool_call_xml(name, args) + "<|eot|>";
            } else if (type == "custom_tool_call") {
                const std::string name = item["name"].as_string();
                const std::string cid  = item["call_id"].as_string();
                if (!cid.empty() && !name.empty()) call_id_to_name[cid] = name;
                const std::string inp  = item["input"].is_string()
                                             ? item["input"].as_string()
                                             : serialize_json_value(item["input"]);
                out += "<|start|>assistant to=" + esc_atem_header(name) + "<|message|>"
                       "<atem:function_calls>\n<atem:invoke name=\"" + esc_atem_attr(name) + "\">\n"
                       "<atem:parameter name=\"input\">" + esc_atem_text(inp) + "</atem:parameter>\n"
                       "</atem:invoke>\n</atem:function_calls><|eot|>";
            } else if (type == "function_call_output" || type == "custom_tool_call_output") {
                const std::string cid = item["call_id"].as_string();
                std::string tname = "tool";
                if (auto it = call_id_to_name.find(cid); it != call_id_to_name.end()) {
                    tname = it->second;
                } else if (item["name"].is_string() && !item["name"].as_string().empty()) {
                    tname = item["name"].as_string();
                }
                const std::string output = item["output"].is_string()
                                               ? item["output"].as_string()
                                               : serialize_json_value(item["output"]);
                out += "<|start|>tool " + esc_atem_header(tname) + "<|message|><tool_output name=\"" +
                       esc_atem_attr(tname) + "\">\n" + esc_atem_text(output) + "\n</tool_output><|eot|>";
            } else if (type == "reasoning") {
                continue;
            } else {
                std::string role = item["role"].as_string();
                if (role.empty()) role = "user";
                std::string text = esc_atem_text(extract_response_content(item["content"]));
                if (role == "assistant") {
                    out += "<|start|>assistant to=user<|message|>" + text + "<|eot|>";
                } else {
                    out += "<|start|>" + esc_atem_header(role) + "<|message|>" + text + "<|eot|>";
                }
            }
        }
    }

    out += "<|start|>assistant";
    return out;
}

std::string format_responses_prompt(const std::string&               arch,
                                    const JsonValue&                 body,
                                    std::unordered_set<std::string>& out_custom_tools) {
    if (is_muse_glimmer_arch(arch)) {
        return format_muse_glimmer_responses_prompt(body, out_custom_tools);
    }
    const std::string effort = resolve_reasoning_effort(body);
    std::string out;

    // 按 Qwen4 encoding_qwen4.py 规范：首条 system 消息承载 reasoning effort 指令与 tools 声明
    std::string lead_sys = "Reasoning effort is set to " + effort + ".";
    if (body.contains("tools")) {
        std::string tb = format_tools_system_block(body["tools"], out_custom_tools);
        if (!tb.empty()) {
            lead_sys += "\n\n" + tb;
        }
    }
    out += "<|im_start|>system\n" + lead_sys + "<|im_end|>\n";

    if (body["instructions"].is_string() && !body["instructions"].as_string().empty()) {
        out += "<|im_start|>system\n" + body["instructions"].as_string() + "<|im_end|>\n";
    }

    const auto& input = body["input"];
    if (input.is_string()) {
        out += "<|im_start|>user\n" + input.as_string() + "<|im_end|>\n";
    } else if (input.is_array()) {
        for (const auto& item : input.as_array()) {
            if (!item.is_object()) continue;
            const std::string type = item["type"].as_string();
            if (type == "function_call") {
                const std::string name = item["name"].as_string();
                const std::string args = item["arguments"].is_string()
                                             ? item["arguments"].as_string()
                                             : serialize_json_value(item["arguments"]);
                out += "<|im_start|>assistant\n<think></think>" + format_qwen4_tool_call_xml(name, args) + "<|im_end|>\n";
            } else if (type == "function_call_output" || type == "custom_tool_call_output") {
                const std::string output = item["output"].is_string()
                                               ? item["output"].as_string()
                                               : serialize_json_value(item["output"]);
                out += "<|im_start|>tool\n" + output + "\n<|im_end|>\n";
            } else if (type == "custom_tool_call") {
                const std::string name = item["name"].as_string();
                const std::string inp  = item["input"].is_string()
                                             ? item["input"].as_string()
                                             : serialize_json_value(item["input"]);
                out += "<|im_start|>assistant\n<think></think><tool_call>\n<function=" + name +
                       ">\n<parameter=input>\n" + inp + "\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
            } else if (type == "reasoning") {
                continue;
            } else {
                std::string role = item["role"].as_string();
                if (role.empty()) role = "user";
                if (role == "developer") role = "system";
                std::string text = extract_response_content(item["content"]);
                if (role == "assistant") {
                    out += "<|im_start|>assistant\n<think></think>" + text + "<|im_end|>\n";
                } else {
                    out += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
                }
            }
        }
    }

    // 按 encoding_qwen4.py: off 模式预填 <think></think>（无多余换行），否则预填 <think>
    if (effort == "off") {
        out += "<|im_start|>assistant\n<think></think>";
    } else {
        out += "<|im_start|>assistant\n<think>";
    }
    return out;
}

void parse_atem_block(const std::string&           body,
                      std::string&                 out_non_call_text,
                      std::vector<ParsedToolCall>& out_calls) {
    static const std::string kFcOpen   = "<atem:function_calls>";
    static const std::string kFcClose  = "</atem:function_calls>";
    static const std::string kInvTag   = "<atem:invoke";
    static const std::string kInvClose = "</atem:invoke>";
    static const std::string kParTag   = "<atem:parameter";
    static const std::string kParClose = "</atem:parameter>";

    // Helper: parse `<tag ... name="val" ...>` or `<tag ... name='val' ...>` starting at tag_pos.
    // Returns true and sets out_name and out_after_gt (position immediately after '>').
    auto parse_open_tag = [](const std::string& s,
                             size_t             tag_pos,
                             size_t             tag_len,
                             std::string&       out_name,
                             size_t&            out_after_gt) -> bool {
        size_t p = tag_pos + tag_len;
        // Must be followed by whitespace before attributes
        if (p >= s.size() || (s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n')) {
            return false;
        }
        size_t gt = s.find('>', p);
        if (gt == std::string::npos) return false;
        size_t name_attr = s.find("name=", p);
        if (name_attr == std::string::npos || name_attr >= gt) return false;
        size_t qpos = name_attr + 5;
        while (qpos < gt && (s[qpos] == ' ' || s[qpos] == '\t')) ++qpos;
        if (qpos >= gt || (s[qpos] != '"' && s[qpos] != '\'')) return false;
        const char quote = s[qpos];
        const size_t val_beg = qpos + 1;
        const size_t val_end = s.find(quote, val_beg);
        if (val_end == std::string::npos || val_end >= gt) return false;
        // Only optional whitespace allowed between closing quote and '>' (or other attrs)
        out_name     = unescape_xml_attr(s.substr(val_beg, val_end - val_beg));
        out_after_gt = gt + 1;
        return true;
    };

    auto parse_invokes = [&](const std::string& chunk) {
        size_t cur = 0;
        while (cur < chunk.size()) {
            size_t is = chunk.find(kInvTag, cur);
            if (is == std::string::npos) break;
            std::string fn_name;
            size_t body_beg = 0;
            if (!parse_open_tag(chunk, is, kInvTag.size(), fn_name, body_beg)) {
                cur = is + kInvTag.size();
                continue;
            }
            size_t ie = chunk.find(kInvClose, body_beg);
            std::string inv_body = (ie != std::string::npos)
                                       ? chunk.substr(body_beg, ie - body_beg)
                                       : chunk.substr(body_beg);

            std::ostringstream args_os;
            args_os << "{";
            bool first_p           = true;
            bool saw_param_tag     = false;
            bool truncated_param   = false;
            size_t pcur            = 0;
            while (pcur < inv_body.size()) {
                size_t ps = inv_body.find(kParTag, pcur);
                if (ps == std::string::npos) break;
                saw_param_tag = true;
                std::string pname;
                size_t pv_beg = 0;
                if (!parse_open_tag(inv_body, ps, kParTag.size(), pname, pv_beg)) {
                    truncated_param = true;
                    break;
                }
                size_t pe = inv_body.find(kParClose, pv_beg);
                if (pe == std::string::npos) {
                    truncated_param = true;
                    break;
                }
                std::string pval = inv_body.substr(pv_beg, pe - pv_beg);

                std::string ptrim = pval;
                while (!ptrim.empty() && (ptrim.front() == ' ' || ptrim.front() == '\t' || ptrim.front() == '\r' || ptrim.front() == '\n')) ptrim.erase(ptrim.begin());
                while (!ptrim.empty() && (ptrim.back() == ' ' || ptrim.back() == '\t' || ptrim.back() == '\r' || ptrim.back() == '\n')) ptrim.pop_back();

                bool is_raw_json = false;
                if (!ptrim.empty() && (ptrim[0] == '[' || ptrim[0] == '{' || ptrim == "true" || ptrim == "false" || ptrim == "null" ||
                                       (ptrim[0] >= '0' && ptrim[0] <= '9') || ptrim[0] == '-')) {
                    try {
                        (void)JsonValue::parse(ptrim);
                        is_raw_json = true;
                    } catch (...) {}
                }
                if (!first_p) args_os << ",";
                first_p = false;
                args_os << json_quote(pname) << ":" << (is_raw_json ? ptrim : json_quote(pval));
                pcur = pe + kParClose.size();
            }
            args_os << "}";
            // Avoid emitting a bogus empty `{}` tool call if a parameter was started but truncated at EOF
            if (!fn_name.empty() && !(saw_param_tag && first_p && truncated_param)) {
                ParsedToolCall tc;
                tc.id             = next_request_id("call");
                tc.name           = std::move(fn_name);
                tc.arguments_json = args_os.str();
                out_calls.push_back(std::move(tc));
            }
            cur = (ie != std::string::npos) ? (ie + kInvClose.size()) : chunk.size();
        }
    };

    size_t pos = 0;
    while (pos < body.size()) {
        size_t o = body.find(kFcOpen, pos);
        if (o == std::string::npos) {
            std::string rem = body.substr(pos);
            if (rem.find(kInvTag) != std::string::npos) {
                parse_invokes(rem);
            } else {
                out_non_call_text += rem;
            }
            break;
        }
        out_non_call_text += body.substr(pos, o - pos);
        size_t c = body.find(kFcClose, o + kFcOpen.size());
        std::string payload = (c != std::string::npos)
                                  ? body.substr(o + kFcOpen.size(), c - (o + kFcOpen.size()))
                                  : body.substr(o + kFcOpen.size());
        parse_invokes(payload);
        pos = (c != std::string::npos) ? (c + kFcClose.size()) : body.size();
    }
}

void parse_qwen_tool_calls(const std::string&                    raw_in,
                           const std::unordered_set<std::string>& custom_tools,
                           std::string&                          out_text,
                           std::vector<ParsedToolCall>&          out_calls) {
    out_text.clear();
    out_calls.clear();

    // 0) Meta Muse-Glimmer ATEM protocol: `<|start|>assistant to=<recipient><|message|>...<|eom|>` + `<atem:function_calls>`
    if (raw_in.find("<|message|>") != std::string::npos ||
        raw_in.find("<atem:function_calls>") != std::string::npos ||
        raw_in.find("<atem:invoke") != std::string::npos) {
        size_t seg_pos = 0;
        while (seg_pos < raw_in.size()) {
            size_t eom = raw_in.find("<|eom|>", seg_pos);
            size_t eot = raw_in.find("<|eot|>", seg_pos);
            size_t end = std::min(eom, eot);
            std::string seg = (end == std::string::npos)
                                  ? raw_in.substr(seg_pos)
                                  : raw_in.substr(seg_pos, end - seg_pos);
            seg_pos = (end == std::string::npos) ? raw_in.size() : (end + 7);

            std::string recipient;
            std::string body = seg;
            size_t mpos = seg.find("<|message|>");
            if (mpos != std::string::npos) {
                std::string hdr = seg.substr(0, mpos);
                body            = seg.substr(mpos + 11);
                size_t to_pos = hdr.find("to=");
                if (to_pos != std::string::npos) {
                    recipient = hdr.substr(to_pos + 3);
                    while (!recipient.empty() && (recipient.front() == ' ' || recipient.front() == '\t')) recipient.erase(recipient.begin());
                    while (!recipient.empty() && (recipient.back() == ' ' || recipient.back() == '\t' || recipient.back() == '\r' || recipient.back() == '\n')) recipient.pop_back();
                }
            }
            if (recipient == "self") {
                continue; // private reasoning channel
            }
            std::string non_call;
            parse_atem_block(body, non_call, out_calls);
            if (recipient.empty() || recipient == "user" || recipient == "commentary") {
                if (!non_call.empty()) {
                    if (!out_text.empty() && out_text.back() != '\n') out_text += "\n";
                    out_text += non_call;
                }
            }
        }
        for (auto& tc : out_calls) {
            if (custom_tools.count(tc.name) > 0) {
                tc.is_custom = true;
                try {
                    JsonValue j = JsonValue::parse(tc.arguments_json);
                    if (j.is_object() && j["input"].is_string()) {
                        tc.custom_input = j["input"].as_string();
                    } else if (j.is_object() && j.as_object().size() == 1 && j.as_object().begin()->second.is_string()) {
                        tc.custom_input = j.as_object().begin()->second.as_string();
                    } else {
                        tc.custom_input = tc.arguments_json;
                    }
                } catch (...) {
                    tc.custom_input = tc.arguments_json;
                }
            }
        }
        while (!out_text.empty() && (out_text.back() == ' ' || out_text.back() == '\n' || out_text.back() == '\r')) {
            out_text.pop_back();
        }
        return;
    }

    // 剥离模型输出的 <think>...</think> 块（或未带前缀 <think> 但以 </think> 闭合的思考前缀）
    std::string raw = raw_in;
    {
        size_t tc = raw.find("</think>");
        if (tc != std::string::npos) {
            size_t to = raw.find("<think>");
            if (to == std::string::npos || to < tc) {
                raw = raw.substr(tc + 8);
            }
        }
    }
    static const std::string kOpen  = "<tool_call>";
    static const std::string kClose = "</tool_call>";
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t o = raw.find(kOpen, pos);
        if (o == std::string::npos) {
            out_text += raw.substr(pos);
            break;
        }
        out_text += raw.substr(pos, o - pos);
        size_t c = raw.find(kClose, o + kOpen.size());
        if (c == std::string::npos) {
            out_text += raw.substr(o);
            break;
        }
        std::string payload = raw.substr(o + kOpen.size(), c - (o + kOpen.size()));
        bool parsed_ok = false;
        // 1) JSON format: {"name": "...", "arguments": {...}}
        try {
            JsonValue j = JsonValue::parse(payload);
            if (j.is_object() && j["name"].is_string() && !j["name"].as_string().empty()) {
                ParsedToolCall tc;
                tc.id   = next_request_id("call");
                tc.name = j["name"].as_string();
                if (j.contains("arguments")) {
                    tc.arguments_json = j["arguments"].is_string()
                                            ? j["arguments"].as_string()
                                            : serialize_json_value(j["arguments"]);
                } else {
                    tc.arguments_json = "{}";
                }
                out_calls.push_back(std::move(tc));
                parsed_ok = true;
            }
        } catch (...) {
        }
        // 2) Qwen3.5/Qwen4 native XML format: <function=NAME><parameter=KEY>VAL</parameter></function>
        if (!parsed_ok) {
            size_t fn_pos = payload.find("<function=");
            if (fn_pos != std::string::npos) {
                size_t fn_gt = payload.find('>', fn_pos + 10);
                if (fn_gt != std::string::npos) {
                    std::string fn_name = payload.substr(fn_pos + 10, fn_gt - (fn_pos + 10));
                    while (!fn_name.empty() && (fn_name.back() == ' ' || fn_name.back() == '\r' || fn_name.back() == '\n')) fn_name.pop_back();
                    size_t fn_end = payload.find("</function>", fn_gt + 1);
                    std::string fn_body = (fn_end != std::string::npos)
                                              ? payload.substr(fn_gt + 1, fn_end - (fn_gt + 1))
                                              : payload.substr(fn_gt + 1);
                    std::ostringstream args_os;
                    args_os << "{";
                    bool first_p = true;
                    size_t pcur = 0;
                    while (pcur < fn_body.size()) {
                        size_t ps = fn_body.find("<parameter=", pcur);
                        if (ps == std::string::npos) break;
                        size_t pgt = fn_body.find('>', ps + 11);
                        if (pgt == std::string::npos) break;
                        std::string pname = fn_body.substr(ps + 11, pgt - (ps + 11));
                        size_t pe = fn_body.find("</parameter>", pgt + 1);
                        if (pe == std::string::npos) break;
                        std::string pval = fn_body.substr(pgt + 1, pe - (pgt + 1));
                        if (!pval.empty() && pval.front() == '\n') pval.erase(pval.begin());
                        if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                        if (!first_p) args_os << ",";
                        first_p = false;
                        args_os << json_quote(pname) << ":";
                        // Preserve valid JSON literals (bool/number/array/object), otherwise quote as string
                        bool is_raw_json = false;
                        if (!pval.empty() && (pval[0] == '[' || pval[0] == '{' || pval == "true" || pval == "false" || pval == "null" ||
                                              (pval[0] >= '0' && pval[0] <= '9') || pval[0] == '-')) {
                            try {
                                (void)JsonValue::parse(pval);
                                is_raw_json = true;
                            } catch (...) {}
                        }
                        args_os << (is_raw_json ? pval : json_quote(pval));
                        pcur = pe + 12;
                    }
                    args_os << "}";
                    if (!fn_name.empty()) {
                        ParsedToolCall tc;
                        tc.id             = next_request_id("call");
                        tc.name           = fn_name;
                        tc.arguments_json = args_os.str();
                        out_calls.push_back(std::move(tc));
                        parsed_ok = true;
                    }
                }
            }
        }
        if (!parsed_ok) {
            out_text += raw.substr(o, (c + kClose.size()) - o);
        }
        pos = c + kClose.size();
    }
    // 对 type=="custom" 的工具（如 Codex 的 apply_patch），提取原始 freeform input 字符串
    for (auto& tc : out_calls) {
        if (custom_tools.count(tc.name) > 0) {
            tc.is_custom = true;
            try {
                JsonValue j = JsonValue::parse(tc.arguments_json);
                if (j.is_object() && j["input"].is_string()) {
                    tc.custom_input = j["input"].as_string();
                } else if (j.is_object() && j.as_object().size() == 1 && j.as_object().begin()->second.is_string()) {
                    tc.custom_input = j.as_object().begin()->second.as_string();
                } else {
                    tc.custom_input = tc.arguments_json;
                }
            } catch (...) {
                tc.custom_input = tc.arguments_json;
            }
        }
    }
    while (!out_text.empty() && (out_text.back() == ' ' || out_text.back() == '\n' || out_text.back() == '\r')) {
        out_text.pop_back();
    }
}

std::string build_responses_json(const std::string&                 resp_id,
                                 int64_t                            created,
                                 const std::string&                 model_name,
                                 const std::string&                 text,
                                 const std::vector<ParsedToolCall>& calls,
                                 const GenerateStats&               stats) {
    std::ostringstream os;
    os << "{\"id\":" << json_quote(resp_id)
       << ",\"object\":\"response\""
       << ",\"created_at\":" << created
       << ",\"status\":\"completed\""
       << ",\"model\":" << json_quote(model_name)
       << ",\"output\":[";
    bool first_item = true;
    if (!text.empty() || calls.empty()) {
        first_item = false;
        os << "{\"id\":" << json_quote(resp_id + "-msg")
           << ",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\""
           << ",\"content\":[{\"type\":\"output_text\",\"text\":" << json_quote(text)
           << ",\"annotations\":[]}]}";
    }
    for (const auto& tc : calls) {
        if (!first_item) os << ",";
        first_item = false;
        if (tc.is_custom) {
            os << "{\"id\":" << json_quote("ctc-" + tc.id)
               << ",\"type\":\"custom_tool_call\",\"status\":\"completed\""
               << ",\"call_id\":" << json_quote(tc.id)
               << ",\"name\":" << json_quote(tc.name)
               << ",\"input\":" << json_quote(tc.custom_input) << "}";
        } else {
            os << "{\"id\":" << json_quote("fc-" + tc.id)
               << ",\"type\":\"function_call\",\"status\":\"completed\""
               << ",\"call_id\":" << json_quote(tc.id)
               << ",\"name\":" << json_quote(tc.name)
               << ",\"arguments\":" << json_quote(tc.arguments_json) << "}";
        }
    }
    os << "],\"usage\":{\"input_tokens\":" << stats.prompt_tokens
       << ",\"output_tokens\":" << stats.completion_tokens
       << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
       << ",\"timings\":" << format_timings_json(stats)
       << "}";
    return os.str();
}

} // namespace

void parse_responses_model_output(const std::string&                    raw_in,
                                  const std::unordered_set<std::string>& custom_tools,
                                  std::string&                          out_text,
                                  std::vector<ParsedResponseToolCall>&  out_calls) {
    parse_qwen_tool_calls(raw_in, custom_tools, out_text, out_calls);
}

std::string format_chat_prompt(const JsonValue& messages, bool add_generation_prompt) {
    std::vector<ChatMessage> msgs;
    if (messages.is_array()) {
        for (const auto& msg : messages.as_array()) {
            if (!msg.is_object()) continue;
            std::string role = msg["role"].as_string();
            if (role.empty()) role = "user";
            msgs.push_back({std::move(role), extract_message_content(msg["content"])});
        }
    }
    return format_model_chat_prompt("qwen2", msgs, add_generation_prompt);
}

static std::string format_chat_prompt_for_arch(const std::string& arch,
                                               const JsonValue&   messages,
                                               bool               add_generation_prompt) {
    std::vector<ChatMessage> msgs;
    if (messages.is_array()) {
        for (const auto& msg : messages.as_array()) {
            if (!msg.is_object()) continue;
            std::string role = msg["role"].as_string();
            if (role.empty()) role = "user";
            msgs.push_back({std::move(role), extract_message_content(msg["content"])});
        }
    }
    return format_model_chat_prompt(arch, msgs, add_generation_prompt);
}

namespace {

std::string format_shared_prefix_response(const std::string&       req_id,
                                          const char*              object_name,
                                          int64_t                  created,
                                          const std::string&       model_name,
                                          const SharedPrefixOutput& sp_out,
                                          bool                     as_chat) {
    const auto& st = sp_out.stats;
    const double total_ms = st.prefix_prefill_ms + st.suffix_prefill_ms + st.decode_ms;
    const double agg_dec_tps = (st.decode_ms > 0.0)
                                   ? (static_cast<double>(st.completion_tokens_total) * 1000.0 / st.decode_ms)
                                   : 0.0;
    char kv_buf[256];
    std::snprintf(kv_buf, sizeof(kv_buf),
                  "{\"shared_kv_bytes\":%zu,\"independent_kv_bytes\":%zu,\"saved_kv_bytes\":%zu,"
                  "\"savings_pct\":%.2f,\"used_cascade_batch\":%s}",
                  st.shared_kv_bytes, st.independent_kv_bytes, st.saved_kv_bytes,
                  st.kv_savings_pct, st.used_cascade_batch ? "true" : "false");

    char time_buf[256];
    std::snprintf(time_buf, sizeof(time_buf),
                  "{\"prefix_prefill_ms\":%.2f,\"suffix_prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                  "\"total_ms\":%.2f,\"aggregate_decode_tps\":%.2f}",
                  st.prefix_prefill_ms, st.suffix_prefill_ms, st.decode_ms, total_ms, agg_dec_tps);

    std::ostringstream os;
    os << "{\"id\":" << json_quote(req_id)
       << ",\"object\":" << json_quote(object_name)
       << ",\"created\":" << created
       << ",\"model\":" << json_quote(model_name)
       << ",\"choices\":[";
    for (size_t i = 0; i < sp_out.texts.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"index\":" << i;
        if (as_chat) {
            os << ",\"message\":{\"role\":\"assistant\",\"content\":" << json_quote(sp_out.texts[i]) << "}";
        } else {
            os << ",\"text\":" << json_quote(sp_out.texts[i]) << ",\"logprobs\":null";
        }
        os << ",\"finish_reason\":" << json_quote(sp_out.finish_reasons[i]) << "}";
    }
    os << "],\"usage\":{\"batch_size\":" << sp_out.texts.size()
       << ",\"prefix_tokens\":" << st.prefix_tokens
       << ",\"suffix_tokens\":" << st.suffix_tokens_total
       << ",\"completion_tokens\":" << st.completion_tokens_total
       << ",\"total_tokens\":" << (st.prefix_tokens + st.suffix_tokens_total + st.completion_tokens_total)
       << "},\"kv_cache\":" << kv_buf
       << ",\"timings\":" << time_buf
       << "}";
    return os.str();
}

struct ResolvedTarget {
    Model*                             model = nullptr;
    std::mutex*                        mu    = nullptr;
    std::string                        model_id;
    std::shared_ptr<ManagedModelEntry> pool_ref;
    ServerModelPool*                   pool  = nullptr;

    explicit operator bool() const noexcept { return model != nullptr && mu != nullptr; }
    void touch() const {
        if (pool && pool_ref) pool->touch_model(pool_ref);
    }
    std::shared_ptr<void> enter_inflight() const {
        if (!pool_ref) return nullptr;
        pool_ref->active_inflight.fetch_add(1, std::memory_order_acq_rel);
        auto ref = pool_ref;
        return std::shared_ptr<void>(nullptr, [ref](void*) {
            int prev = ref->active_inflight.fetch_sub(1, std::memory_order_acq_rel);
            if (prev <= 0) ref->active_inflight.store(0, std::memory_order_release);
        });
    }
};

// Enforce runtime KV cache policy before every inference call (while holding model exec mutex!).
// When KV cache is OFF, strictly clears kv_cache_dir and calls reset_caches() -> zero disk prefix I/O.
void enforce_kv_policy(Model& model, const std::shared_ptr<KvCacheController>& kv_ctrl) {
    if (!kv_ctrl || !kv_ctrl->is_enabled()) {
        if (!model.kv_cache_dir().empty()) {
            model.set_kv_cache_dir("");
        }
        model.reset_caches();
    } else {
        const std::string dir = kv_ctrl->cache_dir();
        if (model.kv_cache_dir() != dir) {
            model.set_kv_cache_dir(dir);
        }
    }
}

// Forward-compatible bridge for VideoGenerationRequest::reference_image_paths & max_text_seq_len
// (added on sibling video-t5-multiref branch; auto-wires cleanly on merge with zero manual changes!)
template <typename VReq>
void apply_video_reference_images_compat(VReq& vreq, const std::vector<std::string>& ref_paths) {
    if constexpr (requires { vreq.reference_image_paths; }) {
        vreq.reference_image_paths = ref_paths;
    } else {
        (void)vreq;
        (void)ref_paths;
    }
}

template <typename VReq>
void apply_video_prompt_limit_compat(VReq& vreq, int resolved_prompt_limit) {
    const int lim = std::max(64, resolved_prompt_limit);
    if constexpr (requires { vreq.max_text_seq_len; }) {
        // Dynamic model-adaptive prompt length (0 = auto-size up to max_text_seq_len, default 4096)
        vreq.text_seq_len     = 0;
        vreq.max_text_seq_len = lim;
    } else {
        // TODO: wire max_text_seq_len on merge (handled automatically by if constexpr branch above!)
        // Pre-merge fallback: expand text_seq_len cleanly for prompt length while keeping synthetic tests fast
        const size_t approx_tokens = std::max<size_t>(32u, (vreq.prompt.size() + 3u) / 3u + 16u);
        const int    rounded       = static_cast<int>(((approx_tokens + 15u) / 16u) * 16u);
        vreq.text_seq_len          = std::clamp(rounded, 32, lim);
    }
}

// Safe temporary media store backing GET /api/v1/media/<name> with HTTP Range support
class PortalMediaStore {
public:
    explicit PortalMediaStore(std::string dir = "") : dir_(std::move(dir)) {
        if (dir_.empty()) {
            dir_ = (std::filesystem::temp_directory_path() / "llmoo_server_media").string();
        }
    }

    const std::string& dir() const noexcept { return dir_; }

    static bool is_safe_filename(const std::string& name) {
        if (name.empty() || name.size() > 160) return false;
        if (name.find("..") != std::string::npos) return false;
        for (char c : name) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
            if (!ok) return false;
        }
        return true;
    }

    static std::string mime_for_name(const std::string& name) {
        const std::string low = to_lower_ascii_str(name);
        auto ew = [&](const char* suf) {
            const size_t sl = std::strlen(suf);
            return low.size() >= sl && low.compare(low.size() - sl, sl, suf) == 0;
        };
        if (ew(".png")) return "image/png";
        if (ew(".jpg") || ew(".jpeg")) return "image/jpeg";
        if (ew(".mp4")) return "video/mp4";
        if (ew(".avi")) return "video/x-msvideo";
        if (ew(".gif")) return "image/gif";
        if (ew(".wav")) return "audio/wav";
        return "application/octet-stream";
    }

    std::string save_bytes(const char* prefix, const std::string& ext, const std::string& bytes) {
        namespace fs = std::filesystem;
        std::lock_guard<std::mutex> lk(mu_);
        std::error_code ec;
        fs::create_directories(dir_, ec);
        std::string clean_ext = ext;
        if (!clean_ext.empty() && clean_ext[0] == '.') clean_ext.erase(clean_ext.begin());
        if (clean_ext.empty()) clean_ext = "bin";
        const std::string fname = next_request_id(prefix) + "." + clean_ext;
        const fs::path full     = fs::path(dir_) / fname;
        std::ofstream ofs(full, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return {};
        ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        ofs.close();
        saved_order_.push_back(fname);
        while (saved_order_.size() > 200u) {
            const std::string old = saved_order_.front();
            saved_order_.erase(saved_order_.begin());
            fs::remove(fs::path(dir_) / old, ec);
        }
        return fname;
    }

    std::string resolve_reference_image(const std::string& path_or_data_url) {
        namespace fs = std::filesystem;
        if (path_or_data_url.empty()) return {};
        std::error_code ec;
        if (path_or_data_url.rfind("data:", 0) != 0 && fs::is_regular_file(path_or_data_url, ec)) {
            return path_or_data_url;
        }
        std::string ext = "png";
        std::string b64 = path_or_data_url;
        const size_t bpos = path_or_data_url.find("base64,");
        if (bpos != std::string::npos) {
            const std::string hdr = to_lower_ascii_str(path_or_data_url.substr(0, bpos));
            if (hdr.find("jpeg") != std::string::npos || hdr.find("jpg") != std::string::npos) ext = "jpg";
            else if (hdr.find("webp") != std::string::npos) ext = "webp";
            b64 = path_or_data_url.substr(bpos + 7);
        }
        std::string raw;
        if (!media::base64_decode(b64, raw) || raw.empty()) return {};
        const std::string fname = save_bytes("ref", ext, raw);
        if (fname.empty()) return {};
        return (fs::path(dir_) / fname).string();
    }

    bool resolve_safe_path(const std::string& name, std::filesystem::path& out_path) const {
        namespace fs = std::filesystem;
        if (!is_safe_filename(name)) return false;
        std::error_code ec;
        const fs::path base = fs::weakly_canonical(fs::path(dir_), ec);
        const fs::path cand = fs::weakly_canonical(fs::path(dir_) / name, ec);
        if (ec || !fs::is_regular_file(cand, ec)) return false;
        if (cand.parent_path() != base) return false;
        out_path = cand;
        return true;
    }

private:
    mutable std::mutex       mu_;
    std::string              dir_;
    std::vector<std::string> saved_order_;
};

struct CachedNeuralTts {
    std::mutex                              mu;
    std::string                             model_id;
    std::string                             llm_path;
    std::string                             vocoder_path;
    std::string                             backend;
    size_t                                  weight_bytes = 0;
    std::unique_ptr<media::OuteTtsPipeline> pipe;

    media::OuteTtsPipeline& ensure_pipe() {
        if (!pipe) pipe = std::make_unique<media::OuteTtsPipeline>();
        return *pipe;
    }
    bool is_loaded() const { return pipe && pipe->is_llm_loaded(); }
    void unload() {
        pipe.reset();
        model_id.clear();
        llm_path.clear();
        vocoder_path.clear();
        backend.clear();
        weight_bytes = 0;
    }
};

struct CachedVideoPipe {
    std::mutex                     mu;
    std::string                    model_id;
    std::string                    dit_path;
    std::string                    t5_path;
    std::string                    vae_path;
    std::string                    backend;
    std::string                    arch_name;
    size_t                         weight_bytes = 0;
    std::unique_ptr<VideoPipeline> pipe;

    bool is_loaded() const { return pipe != nullptr; }
    void unload() {
        pipe.reset();
        model_id.clear();
        dit_path.clear();
        t5_path.clear();
        vae_path.clear();
        backend.clear();
        arch_name.clear();
        weight_bytes = 0;
    }
};

struct DedicatedTailSnapshot {
    std::string        tail_id;
    int                width          = 0;
    int                height         = 0;
    bool               two_stage      = true;
    std::string        tail_frame_media_id;
    std::string        tail_frame_url;
    std::string        video_url;
    std::string        prompt;

    // LTX-2.5 Stage 1 & Stage 2 latent tail carries (carry_video_px = 9 -> 2 latent frames)
    std::vector<float> cv1;
    std::vector<float> ca1;
    std::vector<float> cv2;
    std::vector<float> ca2;
    int                carry_v_lat    = 0;
    int                carry_a_lat    = 0;
    int                carry_video_px = 9;

    // MiniMax-H3 encoded tail keyframe latent [24, H/16, W/16]
    std::vector<float> h3_tail_kf_latent;
    int                h3_tail_h_lat  = 0;
    int                h3_tail_w_lat  = 0;
};

struct DedicatedVideoRuntime {
    std::mutex                         mu;
    DedicatedVideoServerConfig         cfg;
    std::unique_ptr<Ltx25Pipeline>     ltx25;
    std::unique_ptr<MiniMaxH3Pipeline> h3;
    bool                               ready = false;
    std::string                        backend_name;

    // Active tail-frame continuity state (default target when from_tail_id is omitted)
    bool               has_tail_state   = false;
    std::string        active_tail_id;
    int                tail_width       = 0;
    int                tail_height      = 0;
    bool               tail_two_stage   = true;
    std::string        tail_frame_media_id;
    std::string        tail_frame_url;
    std::string        last_video_url;
    std::string        last_prompt;
    uint64_t           clip_counter     = 0;
    int                carry_video_px   = 9;

    // Per-clip tail snapshot store (capped at 128 entries; ~0.43 MB/clip for LTX-2.5, ~0.13 MB for H3)
    std::unordered_map<std::string, DedicatedTailSnapshot> tail_snapshots;
    std::vector<std::string>                               tail_order;

    bool is_active() const noexcept { return ready && cfg.enabled(); }

    const DedicatedTailSnapshot* find_snapshot_locked(const std::string& tid) const {
        if (tid.empty()) return nullptr;
        auto it = tail_snapshots.find(tid);
        return (it != tail_snapshots.end()) ? &it->second : nullptr;
    }

    void store_snapshot_locked(DedicatedTailSnapshot snap) {
        const std::string tid = snap.tail_id;
        tail_snapshots[tid] = std::move(snap);
        tail_order.push_back(tid);
        while (tail_order.size() > 128u) {
            const std::string old = tail_order.front();
            tail_order.erase(tail_order.begin());
            if (old != active_tail_id) {
                tail_snapshots.erase(old);
            }
        }
    }

    void apply_active_snapshot_locked(const DedicatedTailSnapshot& snap) {
        active_tail_id      = snap.tail_id;
        has_tail_state      = true;
        tail_width          = snap.width;
        tail_height         = snap.height;
        tail_two_stage      = snap.two_stage;
        tail_frame_media_id = snap.tail_frame_media_id;
        tail_frame_url      = snap.tail_frame_url;
        last_video_url      = snap.video_url;
        last_prompt         = snap.prompt;
    }

    void reset_tail_locked(bool clear_snapshots = false) {
        has_tail_state = false;
        active_tail_id.clear();
        tail_width     = 0;
        tail_height    = 0;
        tail_two_stage = true;
        tail_frame_media_id.clear();
        tail_frame_url.clear();
        if (clear_snapshots) {
            tail_snapshots.clear();
            tail_order.clear();
            last_video_url.clear();
            last_prompt.clear();
            clip_counter = 0;
        }
    }

    bool init(const DedicatedVideoServerConfig& in_cfg, std::string* out_err) {
        std::lock_guard<std::mutex> lk(mu);
        cfg = in_cfg;
        ready = false;
        ltx25.reset();
        h3.reset();
        reset_tail_locked(/*clear_snapshots=*/true);
        if (!cfg.enabled()) return true;

        if (cfg.engine == "ltx-2.5") {
            auto p = std::make_unique<Ltx25Pipeline>();
            Ltx25ModelPaths mp;
            mp.dit_path          = cfg.dit_path;
            mp.video_vae_path    = cfg.video_vae_path;
            mp.upsampler_path    = cfg.upsampler_path;
            mp.audio_vae_path    = cfg.audio_vae_path;
            mp.text_encoder_path = cfg.text_encoder_path;
            if (!p->init(mp, cfg.preferred_backend, out_err)) {
                return false;
            }
            backend_name = p->backend_name();
            ltx25        = std::move(p);
            ready        = true;
            return true;
        }
        if (cfg.engine == "minimax-h3") {
            auto p = std::make_unique<MiniMaxH3Pipeline>();
            MiniMaxH3ModelPaths mp;
            mp.dit_path          = cfg.dit_path;
            mp.lora_path         = cfg.lora_path;
            mp.lora_strength     = cfg.lora_strength;
            mp.text_encoder_path = cfg.text_encoder_path;
            mp.video_vae_path    = cfg.video_vae_path;
            mp.audio_vae_path    = cfg.audio_vae_path;
            if (!p->init(mp, cfg.preferred_backend, out_err)) {
                return false;
            }
            backend_name = p->backend_name();
            h3           = std::move(p);
            ready        = true;
            return true;
        }
        if (out_err) *out_err = "Unsupported dedicated video engine: " + cfg.engine;
        return false;
    }

    std::string state_json_locked() const {
        const int def_frames = (cfg.engine == "minimax-h3") ? 39 : 49;
        std::ostringstream os;
        os << "{\"ok\":true"
           << ",\"ready\":" << (ready ? "true" : "false")
           << ",\"engine\":" << json_quote(cfg.engine)
           << ",\"model\":" << json_quote(cfg.model_id)
           << ",\"backend\":" << json_quote(backend_name)
           << ",\"has_tail_frame\":" << (has_tail_state ? "true" : "false")
           << ",\"active_tail_id\":" << json_quote(active_tail_id)
           << ",\"tail_width\":" << tail_width
           << ",\"tail_height\":" << tail_height
           << ",\"tail_frame_url\":" << json_quote(tail_frame_url)
           << ",\"last_video_url\":" << json_quote(last_video_url)
           << ",\"last_prompt\":" << json_quote(last_prompt)
           << ",\"clip_count\":" << clip_counter
           << ",\"snapshot_count\":" << tail_snapshots.size()
           << ",\"defaults\":{\"width\":768,\"height\":448,\"frames\":" << def_frames << ",\"fps\":24}"
           << "}";
        return os.str();
    }
};

std::vector<float> slice_ltx_video_tail_ncthw(const std::vector<float>& src, int C, int T, int H, int W, int k) {
    k = std::min(k, T);
    std::vector<float> out(static_cast<size_t>(C) * k * H * W);
    const size_t hw = static_cast<size_t>(H) * W;
    const int t0 = T - k;
    for (int c = 0; c < C; ++c) {
        const float* sp = src.data() + (static_cast<size_t>(c) * T + t0) * hw;
        float*       dp = out.data() + (static_cast<size_t>(c) * k) * hw;
        std::memcpy(dp, sp, static_cast<size_t>(k) * hw * sizeof(float));
    }
    return out;
}

std::vector<float> slice_ltx_audio_tail_nctm(const std::vector<float>& src, int C, int T_aud, int F, int k) {
    k = std::min(k, T_aud);
    std::vector<float> out(static_cast<size_t>(C) * k * F);
    const int t0 = T_aud - k;
    for (int c = 0; c < C; ++c) {
        const float* sp = src.data() + (static_cast<size_t>(c) * T_aud + t0) * F;
        float*       dp = out.data() + (static_cast<size_t>(c) * k) * F;
        std::memcpy(dp, sp, static_cast<size_t>(k) * F * sizeof(float));
    }
    return out;
}

std::string encode_rgb_f32_frame_png(const float* frame_hwc_01, int H, int W) {
    const size_t n = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u;
    std::vector<uint8_t> u8(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = std::clamp(frame_hwc_01[i] * 255.0f, 0.0f, 255.0f);
        u8[i] = static_cast<uint8_t>(std::lround(v));
    }
    return media::encode_rgb_png(u8, W, H);
}

struct CatalogHelperItem {
    std::string name;
    std::string path;
    std::string role;
    size_t      size_bytes = 0;
};

struct CatalogCompanions {
    std::string t5_path;
    std::string t5_name;
    std::string vae_path;
    std::string vae_name;
    std::string vocoder_path;
    std::string vocoder_name;
};

struct CatalogModelItem {
    std::string       id;
    std::string       name;
    std::string       path;
    std::string       category;
    std::string       format;
    size_t            size_bytes = 0;
    bool              loaded     = false;
    std::string       loaded_model_id;
    CatalogCompanions companions;
};

struct CatalogSnapshot {
    std::string                    models_dir;
    std::vector<CatalogModelItem>  models;
    std::vector<CatalogHelperItem> helpers;
    int                            count_llm   = 0;
    int                            count_image = 0;
    int                            count_video = 0;
    int                            count_tts   = 0;
};

struct PortalRuntimeState {
    std::string                            models_dir;
    PortalMediaStore                       media_store;
    std::shared_ptr<CachedNeuralTts>       tts_cache       = std::make_shared<CachedNeuralTts>();
    std::shared_ptr<CachedVideoPipe>       video_cache     = std::make_shared<CachedVideoPipe>();
    std::shared_ptr<DedicatedVideoRuntime> dedicated_video = std::make_shared<DedicatedVideoRuntime>();

    explicit PortalRuntimeState(std::string mdir = "", std::string media_dir = "")
        : models_dir(std::move(mdir)), media_store(std::move(media_dir)) {}
};

CatalogSnapshot scan_models_catalog(const PortalRuntimeState& portal, const ServerModelPool* pool_ptr) {
    namespace fs = std::filesystem;
    CatalogSnapshot snap;
    snap.models_dir = portal.models_dir;

    std::unordered_map<std::string, std::string> loaded_by_canon;
    std::vector<ModelStatusSnapshot> pool_models;
    if (pool_ptr) {
        pool_models = pool_ptr->list_models();
        for (const auto& pm : pool_models) {
            if (!pm.model_path.empty()) loaded_by_canon[canonicalize_model_path(pm.model_path)] = pm.model_id;
        }
    }
    std::string cached_vid_canon, cached_vid_id;
    if (portal.video_cache) {
        std::lock_guard<std::mutex> lk(portal.video_cache->mu);
        if (portal.video_cache->is_loaded()) {
            cached_vid_canon = canonicalize_model_path(portal.video_cache->dit_path);
            cached_vid_id    = portal.video_cache->model_id;
        }
    }
    std::string cached_tts_canon, cached_tts_id;
    if (portal.tts_cache) {
        std::lock_guard<std::mutex> lk(portal.tts_cache->mu);
        if (portal.tts_cache->is_loaded()) {
            cached_tts_canon = canonicalize_model_path(portal.tts_cache->llm_path);
            cached_tts_id    = portal.tts_cache->model_id;
        }
    }

    std::set<std::string> seen_canon;
    auto inspect_file = [&](const fs::path& p) {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return;
        const std::string fname = p.filename().string();
        if (fname.empty() || fname[0] == '.') return;
        const std::string ext = to_lower_ascii_str(p.extension().string());
        if (ext != ".gguf" && ext != ".safetensors" && ext != ".llmooc" && ext != ".llmoo" && ext != ".bin") {
            return;
        }
        const std::string low = to_lower_ascii_str(fname);
        if (ext == ".llmooc" && low.find("-slave") != std::string::npos) return;
        if (ext == ".safetensors" && low.find("-of-") != std::string::npos && low.find("-00001-of-") == std::string::npos) {
            return;
        }
        const std::string canon = canonicalize_model_path(p.string());
        if (!seen_canon.insert(canon).second) return;
        const size_t fsz = static_cast<size_t>(fs::file_size(p, ec));

        const std::string hrole = classify_helper_role(fname);
        if (!hrole.empty()) {
            snap.helpers.push_back(CatalogHelperItem{fname, canon, hrole, fsz});
            return;
        }

        CatalogModelItem item;
        item.id         = fname;
        item.name       = fname;
        item.path       = canon;
        item.category   = classify_model_category(fname);
        item.format     = ext.empty() ? "" : ext.substr(1);
        item.size_bytes = fsz;

        if (auto it = loaded_by_canon.find(canon); it != loaded_by_canon.end()) {
            item.loaded          = true;
            item.loaded_model_id = it->second;
        } else if (!cached_vid_canon.empty() && canon == cached_vid_canon) {
            item.loaded          = true;
            item.loaded_model_id = cached_vid_id;
        } else if (!cached_tts_canon.empty() && canon == cached_tts_canon) {
            item.loaded          = true;
            item.loaded_model_id = cached_tts_id;
        }
        snap.models.push_back(std::move(item));
    };

    if (!portal.models_dir.empty()) {
        std::error_code ec;
        if (fs::is_directory(portal.models_dir, ec)) {
            for (const auto& ent : fs::directory_iterator(portal.models_dir, ec)) {
                std::error_code e2;
                if (ent.is_regular_file(e2)) {
                    inspect_file(ent.path());
                } else if (ent.is_directory(e2)) {
                    const std::string dname = ent.path().filename().string();
                    if (dname.empty() || dname[0] == '.') continue;
                    if (fs::is_regular_file(ent.path() / "config.json", e2)) {
                        size_t dir_bytes = 0;
                        bool has_st      = false;
                        for (const auto& sub : fs::directory_iterator(ent.path(), e2)) {
                            if (sub.is_regular_file(e2) &&
                                to_lower_ascii_str(sub.path().extension().string()) == ".safetensors") {
                                has_st = true;
                                dir_bytes += static_cast<size_t>(fs::file_size(sub.path(), e2));
                            }
                        }
                        if (has_st) {
                            const std::string canon = canonicalize_model_path(ent.path().string());
                            if (seen_canon.insert(canon).second) {
                                const std::string hrole = classify_helper_role(dname);
                                if (!hrole.empty()) {
                                    snap.helpers.push_back(CatalogHelperItem{dname, canon, hrole, dir_bytes});
                                } else {
                                    CatalogModelItem item;
                                    item.id         = dname;
                                    item.name       = dname;
                                    item.path       = canon;
                                    item.category   = classify_model_category(dname);
                                    item.format     = "safetensors";
                                    item.size_bytes = dir_bytes;
                                    if (auto it = loaded_by_canon.find(canon); it != loaded_by_canon.end()) {
                                        item.loaded          = true;
                                        item.loaded_model_id = it->second;
                                    }
                                    snap.models.push_back(std::move(item));
                                }
                            }
                            continue;
                        }
                    }
                    for (const auto& sub : fs::directory_iterator(ent.path(), e2)) {
                        if (sub.is_regular_file(e2)) inspect_file(sub.path());
                    }
                }
            }
        }
    }

    for (const auto& pm : pool_models) {
        const std::string canon = pm.model_path.empty() ? std::string() : canonicalize_model_path(pm.model_path);
        if (!canon.empty() && seen_canon.count(canon)) continue;
        CatalogModelItem item;
        item.id              = pm.model_id;
        item.name            = pm.model_id;
        item.path            = canon;
        item.category        = classify_model_category(pm.model_path.empty() ? pm.model_id : pm.model_path, pm.arch);
        if (item.category == "helper") item.category = "llm";
        item.format          = pm.arch;
        item.size_bytes      = pm.weight_bytes;
        item.loaded          = true;
        item.loaded_model_id = pm.model_id;
        snap.models.push_back(std::move(item));
    }

    std::sort(snap.helpers.begin(), snap.helpers.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    std::sort(snap.models.begin(), snap.models.end(), [](const auto& a, const auto& b) {
        if (a.category != b.category) return a.category < b.category;
        if (a.loaded != b.loaded) return a.loaded > b.loaded;
        return a.name < b.name;
    });

    auto find_helper = [&](std::initializer_list<const char*> roles) -> const CatalogHelperItem* {
        for (const char* r : roles) {
            for (const auto& h : snap.helpers) {
                if (h.role == r) return &h;
            }
        }
        return nullptr;
    };

    for (auto& m : snap.models) {
        if (m.category == "video") {
            const bool is_ltx = VideoArchSpec::is_ltx_arch_name(m.name);
            const auto* t5  = is_ltx ? find_helper({"t5_ltx", "t5_encoder", "umt5_wan"})
                                     : find_helper({"umt5_wan", "t5_encoder", "t5_ltx"});
            const auto* vae = is_ltx ? find_helper({"vae_ltx"})
                                     : find_helper({"vae_wan"});
            if (t5)  { m.companions.t5_path  = t5->path;  m.companions.t5_name  = t5->name; }
            if (vae) { m.companions.vae_path = vae->path; m.companions.vae_name = vae->name; }
            snap.count_video += 1;
        } else if (m.category == "image") {
            if (const auto* t5 = find_helper({"t5_ltx", "t5_encoder", "umt5_wan"})) {
                m.companions.t5_path = t5->path;
                m.companions.t5_name = t5->name;
            }
            if (const auto* vae = find_helper({"vae_image"})) {
                m.companions.vae_path = vae->path;
                m.companions.vae_name = vae->name;
            }
            snap.count_image += 1;
        } else if (m.category == "tts") {
            if (const auto* voc = find_helper({"vocoder"})) {
                m.companions.vocoder_path = voc->path;
                m.companions.vocoder_name = voc->name;
            }
            snap.count_tts += 1;
        } else {
            snap.count_llm += 1;
        }
    }
    return snap;
}

bool find_catalog_item(const CatalogSnapshot& snap, const std::string& req_model, CatalogModelItem& out) {
    namespace fs = std::filesystem;
    if (req_model.empty()) return false;
    const std::string low_req  = to_lower_ascii_str(req_model);
    const std::string req_stem = to_lower_ascii_str(fs::path(req_model).stem().string());
    const std::string canon    = canonicalize_model_path(req_model);
    for (const auto& m : snap.models) {
        const std::string low_id   = to_lower_ascii_str(m.id);
        const std::string id_stem  = to_lower_ascii_str(fs::path(m.id).stem().string());
        if (m.id == req_model || m.name == req_model || m.loaded_model_id == req_model ||
            (!m.path.empty() && m.path == canon) ||
            low_id == low_req ||
            (!req_stem.empty() && (id_stem == low_req || id_stem == req_stem))) {
            out = m;
            return true;
        }
    }
    return false;
}

using TargetResolver = std::function<ResolvedTarget(const std::string&)>;
using ModelsListFn   = std::function<std::vector<std::string>()>;

std::string encode_f32_vec_b64(const std::vector<float>& vals) {
    if (vals.empty()) return {};
    std::string raw(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
    return media::base64_encode(raw);
}

bool decode_f32_vec_b64(const std::string& b64, std::vector<float>& out) {
    out.clear();
    if (b64.empty()) return true;
    std::string raw;
    if (!media::base64_decode(b64, raw)) return false;
    if ((raw.size() % sizeof(float)) != 0) return false;
    out.resize(raw.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

void register_shared_prefix_routes_impl(httplib::Server& svr,
                                        TargetResolver   resolve,
                                        ModelsListFn     list_models,
                                        ServerModelPool* pool_ptr,
                                        bool             include_meta_routes) {
    if (include_meta_routes) {
        svr.set_default_headers({
            {"Access-Control-Allow-Origin", "*"},
            {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
            {"Access-Control-Allow-Headers", "Content-Type, Authorization"}
        });
        svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
            res.status = 204;
        });
        svr.Get("/health", [resolve, pool_ptr](const httplib::Request&, httplib::Response& res) {
            auto target = resolve("");
            std::ostringstream os;
            os << "{\"status\":\"ok\",\"mode\":\"shared_prefix\"";
            if (target) {
                os << ",\"backend\":" << json_quote(target.model->backend_name())
                   << ",\"model\":" << json_quote(target.model_id)
                   << ",\"arch\":" << json_quote(target.model->config().arch)
                   << ",\"n_ctx\":" << target.model->config().get_int("n_ctx", 0)
                   << ",\"mtp\":" << (target.model->has_mtp() ? "true" : "false");
            } else if (pool_ptr) {
                auto h = pool_ptr->health_snapshot();
                os << ",\"backend\":" << json_quote(h.backend) << ",\"loaded_models\":" << h.loaded_models;
            }
            os << "}";
            res.set_content(os.str(), "application/json");
        });
        svr.Get("/v1/models", [list_models](const httplib::Request&, httplib::Response& res) {
            const int64_t now = unix_timestamp_now();
            const auto ids = list_models();
            std::ostringstream os;
            os << "{\"object\":\"list\",\"data\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) os << ",";
                os << "{\"id\":" << json_quote(ids[i])
                   << ",\"object\":\"model\",\"created\":" << now
                   << ",\"owned_by\":\"llmoo\"}";
            }
            os << "]}";
            res.set_content(os.str(), "application/json");
        });
    }

    // POST /v1/shared_prefix/completions
    // 请求体: {"prefix": "...", "suffixes": ["...", ...], "max_tokens": 64, "model": "..."}
    svr.Post("/v1/shared_prefix/completions", [resolve](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prefix"].is_string() || body["prefix"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prefix' must be a non-empty string"), "application/json");
            return;
        }
        if (!body["suffixes"].is_array() || body["suffixes"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'suffixes' must be a non-empty array of strings"), "application/json");
            return;
        }

        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        if (!target) {
            res.status = 503;
            res.set_content(make_error_json("No model loaded on llmoo_server", "service_unavailable"), "application/json");
            return;
        }
        target.touch();

        std::vector<String> suffixes;
        suffixes.reserve(body["suffixes"].as_array().size());
        for (const auto& item : body["suffixes"].as_array()) {
            if (!item.is_string()) {
                res.status = 400;
                res.set_content(make_error_json("Every element in 'suffixes' must be a string"), "application/json");
                return;
            }
            suffixes.emplace_back(item.as_string());
        }

        GenerateOptions opts = parse_generate_options(body, 64);
        const std::string model_name = !req_model.empty() ? req_model : target.model_id;

        SharedPrefixOutput sp_out;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(*target.mu);
            ok = target.model->generate_shared_prefix(String(body["prefix"].as_string()), suffixes, opts, sp_out);
        }
        if (!ok) {
            res.status = 500;
            res.set_content(make_error_json("Shared-prefix execution failed (check n_ctx limit)", "server_error"),
                            "application/json");
            return;
        }
        res.set_content(
            format_shared_prefix_response(next_request_id("spcmpl"), "shared_prefix.completion",
                                          unix_timestamp_now(), model_name, sp_out, /*as_chat=*/false),
            "application/json");
    });

    // POST /v1/shared_prefix/chat/completions
    // 请求体: {"shared_messages": [...], "requests": [{"messages": [...]}, ...], "max_tokens": 64}
    svr.Post("/v1/shared_prefix/chat/completions", [resolve](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["shared_messages"].is_array() || body["shared_messages"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'shared_messages' must be a non-empty array"), "application/json");
            return;
        }
        if (!body["requests"].is_array() || body["requests"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'requests' must be a non-empty array"), "application/json");
            return;
        }

        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        if (!target) {
            res.status = 503;
            res.set_content(make_error_json("No model loaded on llmoo_server", "service_unavailable"), "application/json");
            return;
        }
        target.touch();

        const std::string arch = target.model->config().arch;
        const std::string shared_prefix = format_chat_prompt_for_arch(arch, body["shared_messages"], /*add_generation_prompt=*/false);
        std::vector<String> suffixes;
        suffixes.reserve(body["requests"].as_array().size());
        for (const auto& r : body["requests"].as_array()) {
            if (r.is_object() && r["messages"].is_array()) {
                suffixes.emplace_back(format_chat_prompt_for_arch(arch, r["messages"], /*add_generation_prompt=*/true));
            } else if (r.is_string()) {
                std::vector<ChatMessage> one_msg = {{"user", r.as_string()}};
                suffixes.emplace_back(format_model_chat_prompt(arch, one_msg, /*add_generation_prompt=*/true));
            } else {
                res.status = 400;
                res.set_content(make_error_json("Each element in 'requests' must be {\"messages\":[...]} or string"),
                                "application/json");
                return;
            }
        }

        GenerateOptions opts = parse_generate_options(body, 64);
        const std::string model_name = !req_model.empty() ? req_model : target.model_id;

        SharedPrefixOutput sp_out;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(*target.mu);
            ok = target.model->generate_shared_prefix(String(shared_prefix), suffixes, opts, sp_out);
        }
        if (!ok) {
            res.status = 500;
            res.set_content(make_error_json("Shared-prefix chat execution failed (check n_ctx limit)", "server_error"),
                            "application/json");
            return;
        }
        res.set_content(
            format_shared_prefix_response(next_request_id("spchat"), "shared_prefix.chat.completion",
                                          unix_timestamp_now(), model_name, sp_out, /*as_chat=*/true),
            "application/json");
    });
}

void register_openai_routes_impl(httplib::Server&                       svr,
                                 TargetResolver                         resolve,
                                 ModelsListFn                           list_models,
                                 ServerModelPool*                       pool_ptr,
                                 std::shared_ptr<RequestTraceRecorder>  recorder_sp,
                                 std::shared_ptr<KvCacheController>     kv_ctrl_sp,
                                 std::shared_ptr<PortalRuntimeState>    portal_sp,
                                 std::shared_ptr<PromptLimitController> prompt_limits_sp) {
    if (!kv_ctrl_sp)       kv_ctrl_sp       = std::make_shared<KvCacheController>();
    if (!portal_sp)        portal_sp        = std::make_shared<PortalRuntimeState>();
    if (!prompt_limits_sp) prompt_limits_sp = std::make_shared<PromptLimitController>();

    auto format_prompt_limits_json = [prompt_limits_sp, portal_sp, pool_ptr](bool include_ok) -> std::string {
        const auto snap = prompt_limits_sp->snapshot();
        const auto cat  = scan_models_catalog(*portal_sp, pool_ptr);
        std::ostringstream os;
        os << "{";
        if (include_ok) os << "\"ok\":true,";
        os << "\"default_max_prompt_tokens\":" << snap.default_max_prompt_tokens << ",\"per_model\":{";
        bool first_pm = true;
        std::vector<std::pair<std::string, int>> sorted_pm(snap.per_model.begin(), snap.per_model.end());
        std::sort(sorted_pm.begin(), sorted_pm.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [mid, lim] : sorted_pm) {
            if (!first_pm) os << ",";
            first_pm = false;
            os << json_quote(mid) << ":" << lim;
        }
        os << "},\"effective_models\":[";
        for (size_t i = 0; i < cat.models.size(); ++i) {
            const auto& m = cat.models[i];
            if (i > 0) os << ",";
            const int eff = prompt_limits_sp->resolve_for_model(m.id);
            os << "{\"model\":" << json_quote(m.id)
               << ",\"category\":" << json_quote(m.category)
               << ",\"max_prompt_tokens\":" << eff
               << ",\"loaded\":" << (m.loaded ? "true" : "false")
               << "}";
        }
        os << "]}";
        return os.str();
    };

    // GET /api/v1/prompt_limits
    svr.Get("/api/v1/prompt_limits", [format_prompt_limits_json](const httplib::Request&, httplib::Response& res) {
        res.set_content(format_prompt_limits_json(/*include_ok=*/false), "application/json");
    });

    // POST /api/v1/prompt_limits
    // Body: {"default_max_prompt_tokens": 4096} and/or {"model": "<id>", "max_prompt_tokens": 8192}
    svr.Post("/api/v1/prompt_limits", [prompt_limits_sp, format_prompt_limits_json](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object()) {
            res.status = 400;
            res.set_content(make_error_json("JSON object required"), "application/json");
            return;
        }
        if (body.contains("default_max_prompt_tokens") && body["default_max_prompt_tokens"].is_number()) {
            prompt_limits_sp->set_default_limit(static_cast<int>(body["default_max_prompt_tokens"].as_int(4096)));
        }
        if (body["model"].is_string() && !body["model"].as_string().empty()) {
            const std::string mid = body["model"].as_string();
            if (body["clear"].as_bool(false) || (body.contains("max_prompt_tokens") && body["max_prompt_tokens"].as_int(0) <= 0)) {
                prompt_limits_sp->clear_model_limit(mid);
            } else if (body.contains("max_prompt_tokens") && body["max_prompt_tokens"].is_number()) {
                prompt_limits_sp->set_model_limit(mid, static_cast<int>(body["max_prompt_tokens"].as_int(4096)));
            }
        }
        if (body["per_model"].is_object()) {
            for (const auto& [mid, val] : body["per_model"].as_object()) {
                if (val.is_number()) {
                    prompt_limits_sp->set_model_limit(mid, static_cast<int>(val.as_int(0)));
                }
            }
        }
        res.set_content(format_prompt_limits_json(/*include_ok=*/true), "application/json");
    });

    auto format_kv_status_json = [](const KvCacheStatus& st, bool include_ok) -> std::string {
        std::ostringstream os;
        os << "{";
        if (include_ok) os << "\"ok\":true,";
        os << "\"enabled\":" << (st.enabled ? "true" : "false")
           << ",\"default_enabled\":" << (st.default_enabled ? "true" : "false")
           << ",\"cache_dir\":" << json_quote(st.cache_dir)
           << ",\"configured_dir\":" << json_quote(st.configured_dir)
           << ",\"label\":" << json_quote(st.enabled ? "KV 缓存: 已开启 (ON)" : "KV 缓存: 默认关闭 (OFF)")
           << "}";
        return os.str();
    };

    // GET /api/v1/kv_cache/status
    svr.Get("/api/v1/kv_cache/status", [kv_ctrl_sp, format_kv_status_json](const httplib::Request&, httplib::Response& res) {
        res.set_content(format_kv_status_json(kv_ctrl_sp->status(), /*include_ok=*/false), "application/json");
    });

    // POST /api/v1/kv_cache/toggle
    svr.Post("/api/v1/kv_cache/toggle", [kv_ctrl_sp, pool_ptr, format_kv_status_json](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        if (!req.body.empty()) {
            try {
                body = JsonValue::parse(req.body);
            } catch (const std::exception& ex) {
                res.status = 400;
                res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
                return;
            }
        }
        bool next_en = !kv_ctrl_sp->is_enabled();
        std::string next_dir = kv_ctrl_sp->configured_dir();
        if (body.is_object()) {
            if (body.contains("enabled") && body["enabled"].is_bool()) {
                next_en = body["enabled"].as_bool();
            }
            if (body["cache_dir"].is_string() && !body["cache_dir"].as_string().empty()) {
                next_dir = body["cache_dir"].as_string();
            } else if (body["dir"].is_string() && !body["dir"].as_string().empty()) {
                next_dir = body["dir"].as_string();
            }
        }
        kv_ctrl_sp->configure(next_dir, next_en);
        if (pool_ptr) {
            pool_ptr->apply_kv_cache_dir(kv_ctrl_sp->cache_dir());
        }
        res.set_content(format_kv_status_json(kv_ctrl_sp->status(), /*include_ok=*/true), "application/json");
    });

    // GET /api/v1/catalog
    svr.Get("/api/v1/catalog", [portal_sp, pool_ptr](const httplib::Request&, httplib::Response& res) {
        const auto snap = scan_models_catalog(*portal_sp, pool_ptr);
        std::ostringstream os;
        os << "{\"models_dir\":" << json_quote(snap.models_dir) << ",\"models\":[";
        for (size_t i = 0; i < snap.models.size(); ++i) {
            const auto& m = snap.models[i];
            if (i > 0) os << ",";
            os << "{\"id\":" << json_quote(m.id)
               << ",\"name\":" << json_quote(m.name)
               << ",\"path\":" << json_quote(m.path)
               << ",\"category\":" << json_quote(m.category)
               << ",\"format\":" << json_quote(m.format)
               << ",\"size_bytes\":" << m.size_bytes
               << ",\"loaded\":" << (m.loaded ? "true" : "false")
               << ",\"loaded_model_id\":" << json_quote(m.loaded_model_id)
               << ",\"companions\":{";
            bool first_c = true;
            auto put_c = [&](const char* k, const std::string& v) {
                if (v.empty()) return;
                if (!first_c) os << ",";
                first_c = false;
                os << json_quote(k) << ":" << json_quote(v);
            };
            put_c("t5_path", m.companions.t5_path);
            put_c("t5_name", m.companions.t5_name);
            put_c("vae_path", m.companions.vae_path);
            put_c("vae_name", m.companions.vae_name);
            put_c("vocoder_path", m.companions.vocoder_path);
            put_c("vocoder_name", m.companions.vocoder_name);
            os << "}}";
        }
        os << "],\"helpers\":[";
        for (size_t i = 0; i < snap.helpers.size(); ++i) {
            const auto& h = snap.helpers[i];
            if (i > 0) os << ",";
            os << "{\"name\":" << json_quote(h.name)
               << ",\"path\":" << json_quote(h.path)
               << ",\"role\":" << json_quote(h.role)
               << ",\"size_bytes\":" << h.size_bytes << "}";
        }
        os << "],\"counts\":{\"llm\":" << snap.count_llm
           << ",\"image\":" << snap.count_image
           << ",\"video\":" << snap.count_video
           << ",\"tts\":" << snap.count_tts
           << ",\"helpers\":" << snap.helpers.size()
           << "}}";
        res.set_content(os.str(), "application/json");
    });

    // GET /api/v1/media/<name> — Safe static media serving with HTTP Range (206) support
    svr.Get(R"(/api/v1/media/([A-Za-z0-9._-]+))", [portal_sp](const httplib::Request& req, httplib::Response& res) {
        const std::string name = req.matches[1].str();
        std::filesystem::path fpath;
        if (!portal_sp->media_store.resolve_safe_path(name, fpath)) {
            res.status = 404;
            res.set_content(make_error_json("Media file not found: " + name, "not_found"), "application/json");
            return;
        }
        std::error_code ec;
        const uint64_t total_size = static_cast<uint64_t>(std::filesystem::file_size(fpath, ec));
        if (ec) {
            res.status = 500;
            res.set_content(make_error_json("Failed reading media file size", "server_error"), "application/json");
            return;
        }
        const std::string mime = PortalMediaStore::mime_for_name(name);
        res.set_header("Accept-Ranges", "bytes");
        res.set_header("Cache-Control", "public, max-age=3600");
        if (req.has_param("download") && req.get_param_value("download") == "1") {
            res.set_header("Content-Disposition", "attachment; filename=\"" + name + "\"");
        }

        if (req.has_header("Range") && total_size > 0) {
            const std::string rh = req.get_header_value("Range");
            if (rh.rfind("bytes=", 0) == 0) {
                std::string spec = rh.substr(6);
                const size_t comma = spec.find(',');
                if (comma != std::string::npos) spec = spec.substr(0, comma);
                const size_t dash = spec.find('-');
                if (dash != std::string::npos) {
                    const std::string s_start = spec.substr(0, dash);
                    const std::string s_end   = spec.substr(dash + 1);
                    uint64_t start = 0;
                    uint64_t end   = total_size - 1;
                    bool valid     = true;
                    try {
                        if (s_start.empty() && !s_end.empty()) {
                            const uint64_t suffix = std::stoull(s_end);
                            start = (suffix >= total_size) ? 0 : (total_size - suffix);
                        } else {
                            start = s_start.empty() ? 0 : std::stoull(s_start);
                            if (!s_end.empty()) end = std::min<uint64_t>(std::stoull(s_end), total_size - 1);
                        }
                    } catch (...) {
                        valid = false;
                    }
                    if (!valid || start >= total_size || start > end) {
                        res.status = 416;
                        res.set_header("Content-Range", "bytes */" + std::to_string(total_size));
                        return;
                    }
                    const uint64_t len = end - start + 1;
                    std::ifstream ifs(fpath, std::ios::binary);
                    if (!ifs.is_open()) {
                        res.status = 500;
                        return;
                    }
                    ifs.seekg(static_cast<std::streamoff>(start));
                    std::string chunk(static_cast<size_t>(len), '\0');
                    ifs.read(chunk.data(), static_cast<std::streamsize>(len));
                    chunk.resize(static_cast<size_t>(ifs.gcount()));
                    res.status = 206;
                    res.set_header("Content-Range",
                                   "bytes " + std::to_string(start) + "-" +
                                   std::to_string(start + chunk.size() - 1) + "/" + std::to_string(total_size));
                    res.set_content(std::move(chunk), mime);
                    return;
                }
            }
        }

        std::ifstream ifs(fpath, std::ios::binary);
        if (!ifs.is_open()) {
            res.status = 500;
            return;
        }
        std::string all((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        res.status = 200;
        res.set_content(std::move(all), mime);
    });
    auto format_recorder_status_json = [](const RequestRecorderStatus& st, bool include_ok) -> std::string {
        std::ostringstream os;
        os << "{";
        if (include_ok) os << "\"ok\":true,";
        os << "\"enabled\":" << (st.enabled ? "true" : "false")
           << ",\"path\":" << json_quote(st.output_path)
           << ",\"output_path\":" << json_quote(st.output_path)
           << ",\"recorded_count\":" << st.recorded_count
           << ",\"active_inflight\":" << st.active_inflight
           << ",\"uptime_ms\":" << st.uptime_ms
           << "}";
        return os.str();
    };

    auto make_inflight_token = [](const std::shared_ptr<RequestTraceRecorder>& rec, int& out_inflight) -> std::shared_ptr<void> {
        if (!rec) {
            out_inflight = 1;
            return nullptr;
        }
        out_inflight = rec->enter_request();
        return std::shared_ptr<void>(nullptr, [rec](void*) { rec->leave_request(); });
    };

    // GET /api/v1/record/status
    svr.Get("/api/v1/record/status", [recorder_sp, format_recorder_status_json](const httplib::Request&, httplib::Response& res) {
        const auto st = recorder_sp ? recorder_sp->status() : RequestRecorderStatus{};
        res.set_content(format_recorder_status_json(st, /*include_ok=*/false), "application/json");
    });

    // POST /api/v1/record/toggle
    // Body (all fields optional): {"enabled": true/false, "path": "/tmp/trace.jsonl", "truncate": false}
    svr.Post("/api/v1/record/toggle", [recorder_sp, format_recorder_status_json](const httplib::Request& req, httplib::Response& res) {
        if (!recorder_sp) {
            res.status = 500;
            res.set_content(make_error_json("Request recorder unavailable", "server_error"), "application/json");
            return;
        }
        JsonValue body;
        if (!req.body.empty()) {
            try {
                body = JsonValue::parse(req.body);
            } catch (const std::exception& ex) {
                res.status = 400;
                res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
                return;
            }
        }
        const bool cur_enabled = recorder_sp->is_enabled();
        bool next_enabled      = !cur_enabled;
        std::string next_path  = recorder_sp->output_path();
        bool truncate          = false;
        if (body.is_object()) {
            if (body.contains("enabled") && body["enabled"].is_bool()) {
                next_enabled = body["enabled"].as_bool();
            }
            if (body["path"].is_string() && !body["path"].as_string().empty()) {
                next_path = body["path"].as_string();
            } else if (body["output_path"].is_string() && !body["output_path"].as_string().empty()) {
                next_path = body["output_path"].as_string();
            }
            truncate = body["truncate"].as_bool(false);
        }
        if (next_enabled && next_path.empty()) {
            next_path = "/tmp/llmoo_trace.jsonl";
        }
        if (!recorder_sp->configure(next_path, next_enabled, truncate)) {
            res.status = 500;
            res.set_content(make_error_json("Failed to configure trace recorder path: " + next_path, "server_error"),
                            "application/json");
            return;
        }
        res.set_content(format_recorder_status_json(recorder_sp->status(), /*include_ok=*/true), "application/json");
    });
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization"}
    });

    svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });

    // GET /health
    svr.Get("/health", [resolve, pool_ptr, portal_sp](const httplib::Request&, httplib::Response& res) {
        auto target = resolve("");
        std::ostringstream os;
        os << "{\"status\":\"ok\"";
        if (target) {
            os << ",\"backend\":" << json_quote(target.model->backend_name())
               << ",\"model\":" << json_quote(target.model_id)
               << ",\"arch\":" << json_quote(target.model->config().arch)
               << ",\"n_ctx\":" << target.model->config().get_int("n_ctx", 0)
               << ",\"mtp\":" << (target.model->has_mtp() ? "true" : "false");
        } else if (portal_sp && portal_sp->dedicated_video && portal_sp->dedicated_video->is_active()) {
            auto dv = portal_sp->dedicated_video;
            std::lock_guard<std::mutex> lk(dv->mu);
            os << ",\"backend\":" << json_quote(dv->backend_name)
               << ",\"model\":" << json_quote(dv->cfg.model_id)
               << ",\"arch\":" << json_quote(dv->cfg.engine)
               << ",\"video_engine\":" << json_quote(dv->cfg.engine)
               << ",\"has_tail_frame\":" << (dv->has_tail_state ? "true" : "false")
               << ",\"tail_frame_url\":" << json_quote(dv->tail_frame_url);
        }
        if (pool_ptr) {
            auto h = pool_ptr->health_snapshot();
            if (!target && !(portal_sp && portal_sp->dedicated_video && portal_sp->dedicated_video->is_active())) {
                os << ",\"backend\":" << json_quote(h.backend);
            }
            const int extra_vid = (portal_sp && portal_sp->dedicated_video && portal_sp->dedicated_video->is_active()) ? 1 : 0;
            os << ",\"loaded_models\":" << (h.loaded_models + extra_vid)
               << ",\"default_ttl_seconds\":" << h.default_ttl_sec;
        }
        os << "}";
        res.set_content(os.str(), "application/json");
    });

    // GET /api/v1/video/state — active dedicated video engine (LTX-2.5 / MiniMax-H3) & tail-frame status
    svr.Get("/api/v1/video/state", [portal_sp](const httplib::Request&, httplib::Response& res) {
        auto dv = portal_sp->dedicated_video;
        std::lock_guard<std::mutex> lk(dv->mu);
        res.set_content(dv->state_json_locked(), "application/json");
    });

    // POST /api/v1/video/reset_tail — clear active tail pointer (or all snapshots when clear_all=true)
    svr.Post("/api/v1/video/reset_tail", [portal_sp](const httplib::Request& req, httplib::Response& res) {
        bool clear_all = false;
        if (!req.body.empty()) {
            try {
                JsonValue body = JsonValue::parse(req.body);
                if (body.is_object()) clear_all = body["clear_all"].as_bool(false);
            } catch (...) {
            }
        }
        auto dv = portal_sp->dedicated_video;
        std::lock_guard<std::mutex> lk(dv->mu);
        dv->reset_tail_locked(clear_all);
        res.set_content(dv->state_json_locked(), "application/json");
    });

    // POST /api/v1/video/set_active_tail — switch active continuation tail to a specific historical clip snapshot
    svr.Post("/api/v1/video/set_active_tail", [portal_sp](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string tid = body["tail_id"].is_string() ? body["tail_id"].as_string() : "";
        auto dv = portal_sp->dedicated_video;
        std::lock_guard<std::mutex> lk(dv->mu);
        if (tid.empty() || tid == "none") {
            dv->reset_tail_locked(/*clear_snapshots=*/false);
            res.set_content(dv->state_json_locked(), "application/json");
            return;
        }
        const DedicatedTailSnapshot* snap = dv->find_snapshot_locked(tid);
        if (!snap) {
            res.status = 404;
            res.set_content(make_error_json("Unknown tail_id snapshot: " + tid, "not_found"), "application/json");
            return;
        }
        dv->apply_active_snapshot_locked(*snap);
        res.set_content(dv->state_json_locked(), "application/json");
    });

    // GET /v1/models
    svr.Get("/v1/models", [list_models](const httplib::Request&, httplib::Response& res) {
        const int64_t now = unix_timestamp_now();
        const auto ids = list_models();
        std::ostringstream os;
        os << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) os << ",";
            os << "{"
               << "\"id\":" << json_quote(ids[i])
               << ",\"object\":\"model\""
               << ",\"created\":" << now
               << ",\"owned_by\":\"llmoo\""
               << "}";
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/responses (OpenAI Responses API, compatible with Codex CLI + Qwen tool calls + MTP)
    svr.Post("/v1/responses", [resolve, recorder_sp, kv_ctrl_sp, make_inflight_token](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object()) {
            res.status = 400;
            res.set_content(make_error_json("Request body must be a JSON object"), "application/json");
            return;
        }

        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        if (!target) {
            res.status = 503;
            res.set_content(make_error_json("No model loaded on llmoo_server", "service_unavailable"), "application/json");
            return;
        }
        target.touch();

        int inflight_now = 1;
        auto inflight_guard = make_inflight_token(recorder_sp, inflight_now);

        std::unordered_set<std::string> custom_tools;
        const std::string arch    = target.model->config().arch;
        const bool        is_muse = is_muse_glimmer_arch(arch);
        const std::string prompt  = format_responses_prompt(arch, body, custom_tools);
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 65536);
        merge_stop_sequences(opts.stop_sequences, target.model->llm_end_flags());
        const std::string resp_id = next_request_id("resp");
        const int64_t     created = unix_timestamp_now();
        const std::string model_name = !req_model.empty() ? req_model : target.model_id;

        if (recorder_sp && recorder_sp->is_enabled()) {
            RecordedRequestEvent ev;
            ev.endpoint        = "/v1/responses";
            ev.prompt          = prompt;
            if (body["input"].is_array()) {
                ev.messages_json = serialize_json_value(body["input"]);
            } else if (body["input"].is_string()) {
                ev.messages_json = "[{\"role\":\"user\",\"content\":" + json_quote(body["input"].as_string()) + "}]";
            } else {
                ev.messages_json = "[]";
            }
            ev.max_tokens      = opts.max_new_tokens;
            ev.temperature     = opts.temperature;
            ev.top_p           = opts.top_p;
            ev.stream          = stream;
            ev.active_inflight = inflight_now;
            ev.max_ctx         = target.model->config().get_int("n_ctx", 4096);
            recorder_sp->record(ev);
        }

        std::printf("\n[llmoo/resp] START id=%s stream=%s effort=%s custom_tools=%zu prompt_bytes=%zu max_new=%d\n",
                    resp_id.c_str(), stream ? "true" : "false", resolve_reasoning_effort(body).c_str(),
                    custom_tools.size(), prompt.size(), opts.max_new_tokens);
        std::fflush(stdout);

        if (!stream) {
            std::string raw_text;
            GenerateStats stats;
            auto model_inflight = target.enter_inflight();
            std::printf("[llmoo/resp] DECODE(%s) >>>\n", resp_id.c_str());
            {
                std::lock_guard<std::mutex> lk(*target.mu);
                enforce_kv_policy(*target.model, kv_ctrl_sp);
                stats = target.model->generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t) -> bool {
                        raw_text += delta;
                        std::fwrite(delta.data(), 1, delta.size(), stdout);
                        std::fflush(stdout);
                        return true;
                    });
            }
            std::string clean_text;
            std::vector<ParsedToolCall> calls;
            parse_qwen_tool_calls(raw_text, custom_tools, clean_text, calls);
            const double dec_tps = (stats.decode_ms > 0.0) ? (stats.completion_tokens * 1000.0 / stats.decode_ms) : 0.0;
            std::printf("\n<<< [llmoo/resp] DONE id=%s prompt_tok=%d gen_tok=%d prefill_ms=%.1f decode_ms=%.1f decode_tps=%.2f finish=%s tool_calls=%zu\n",
                        resp_id.c_str(), stats.prompt_tokens, stats.completion_tokens,
                        stats.prefill_ms, stats.decode_ms, dec_tps, stats.finish_reason.c_str(), calls.size());
            for (size_t i = 0; i < calls.size(); ++i) {
                std::printf("[llmoo/resp]   tool_call[%zu]: type=%s id=%s name=%s payload_bytes=%zu\n",
                            i, calls[i].is_custom ? "custom_tool_call" : "function_call",
                            calls[i].id.c_str(), calls[i].name.c_str(),
                            calls[i].is_custom ? calls[i].custom_input.size() : calls[i].arguments_json.size());
            }
            std::fflush(stdout);
            res.set_content(build_responses_json(resp_id, created, model_name, clean_text, calls, stats),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [target, prompt, opts, resp_id, created, model_name, custom_tools, is_muse, inflight_guard, kv_ctrl_sp](size_t, httplib::DataSink& sink) {
                auto model_inflight = target.enter_inflight();
                auto send_event = [&](const char* event_name, const std::string& json_payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = std::string("event: ") + event_name + "\ndata: " + json_payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };

                {
                    std::ostringstream os;
                    os << "{\"type\":\"response.created\",\"response\":{\"id\":" << json_quote(resp_id)
                       << ",\"object\":\"response\",\"created_at\":" << created
                       << ",\"status\":\"in_progress\",\"model\":" << json_quote(model_name)
                       << ",\"output\":[]}}";
                    if (!send_event("response.created", os.str())) {
                        sink.done();
                        return false;
                    }
                }

                // 缓冲跨 token 截断的 UTF-8 多字节序列，防止发出非法 UTF-8 导致 Codex 报 error decoding response body
                auto take_valid_utf8_prefix = [](std::string& buf) -> std::string {
                    size_t n = buf.size();
                    if (n == 0) return {};
                    size_t tail = 0;
                    // 检查末尾最多 3 字节是否是一个未完结的 UTF-8 起始序列
                    for (size_t back = 1; back <= 3 && back <= n; ++back) {
                        unsigned char c = static_cast<unsigned char>(buf[n - back]);
                        if ((c & 0xC0) == 0x80) continue; // continuation byte
                        size_t expected = 1;
                        if ((c & 0xE0) == 0xC0)      expected = 2;
                        else if ((c & 0xF0) == 0xE0) expected = 3;
                        else if ((c & 0xF8) == 0xF0) expected = 4;
                        if (back < expected) {
                            tail = back;
                        }
                        break;
                    }
                    if (tail == n) return {};
                    std::string out = buf.substr(0, n - tail);
                    buf.erase(0, n - tail);
                    return out;
                };

                const std::string msg_item_id = resp_id + "-msg";
                bool msg_opened = false;
                std::string raw_text;
                std::string streamed_text;
                std::string utf8_pending;
                GenerateStats stats;
                auto last_sse_ping = std::chrono::steady_clock::now();
                std::printf("[llmoo/resp] DECODE(%s) >>>\n", resp_id.c_str());
                std::fflush(stdout);
                {
                    std::lock_guard<std::mutex> lk(*target.mu);
                    enforce_kv_policy(*target.model, kv_ctrl_sp);
                    stats = target.model->generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t) -> bool {
                            raw_text += delta;
                            std::fwrite(delta.data(), 1, delta.size(), stdout);
                            std::fflush(stdout);
                            if (is_muse ||
                                raw_text.find("<tool_call>") != std::string::npos ||
                                raw_text.find("<atem:function_calls>") != std::string::npos) {
                                // 缓冲工具调用 / ATEM 多通道输出期间定期发送标准 response.in_progress SSE 事件，
                                // 刷新 Codex / OpenAI SSE 客户端的 stream_idle_timeout 计时器并检测断连
                                auto now = std::chrono::steady_clock::now();
                                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sse_ping).count() >= 4000) {
                                    last_sse_ping = now;
                                    std::ostringstream ping_os;
                                    ping_os << "{\"type\":\"response.in_progress\",\"response\":{\"id\":" << json_quote(resp_id)
                                            << ",\"object\":\"response\",\"created_at\":" << created
                                            << ",\"status\":\"in_progress\",\"model\":" << json_quote(model_name)
                                            << ",\"output\":[]}}";
                                    if (!send_event("response.in_progress", ping_os.str())) return false;
                                }
                                return true; // Defer tool_call / ATEM XML until complete
                            }
                            utf8_pending += delta;
                            std::string safe_delta = take_valid_utf8_prefix(utf8_pending);
                            if (safe_delta.empty()) return true;
                            if (!msg_opened) {
                                msg_opened = true;
                                std::ostringstream oi;
                                oi << "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":"
                                   << json_quote(msg_item_id)
                                   << ",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
                                if (!send_event("response.output_item.added", oi.str())) return false;
                                std::ostringstream op;
                                op << "{\"type\":\"response.content_part.added\",\"item_id\":" << json_quote(msg_item_id)
                                   << ",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}";
                                if (!send_event("response.content_part.added", op.str())) return false;
                            }
                            streamed_text += safe_delta;
                            last_sse_ping = std::chrono::steady_clock::now();
                            std::ostringstream od;
                            od << "{\"type\":\"response.output_text.delta\",\"item_id\":" << json_quote(msg_item_id)
                               << ",\"output_index\":0,\"content_index\":0,\"delta\":" << json_quote(safe_delta) << "}";
                            return send_event("response.output_text.delta", od.str());
                        });
                }

                std::string clean_text;
                std::vector<ParsedToolCall> calls;
                parse_qwen_tool_calls(raw_text, custom_tools, clean_text, calls);
                const double dec_tps = (stats.decode_ms > 0.0) ? (stats.completion_tokens * 1000.0 / stats.decode_ms) : 0.0;
                std::printf("\n<<< [llmoo/resp] DONE id=%s prompt_tok=%d gen_tok=%d prefill_ms=%.1f decode_ms=%.1f decode_tps=%.2f finish=%s tool_calls=%zu\n",
                            resp_id.c_str(), stats.prompt_tokens, stats.completion_tokens,
                            stats.prefill_ms, stats.decode_ms, dec_tps, stats.finish_reason.c_str(), calls.size());
                for (size_t i = 0; i < calls.size(); ++i) {
                    std::printf("[llmoo/resp]   tool_call[%zu]: type=%s id=%s name=%s payload_bytes=%zu\n",
                                i, calls[i].is_custom ? "custom_tool_call" : "function_call",
                                calls[i].id.c_str(), calls[i].name.c_str(),
                                calls[i].is_custom ? calls[i].custom_input.size() : calls[i].arguments_json.size());
                }
                std::fflush(stdout);
                int next_idx = 0;

                if (!msg_opened && (!clean_text.empty() || calls.empty())) {
                    msg_opened    = true;
                    streamed_text = clean_text;
                    std::ostringstream oi;
                    oi << "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":"
                       << json_quote(msg_item_id)
                       << ",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
                    send_event("response.output_item.added", oi.str());
                    std::ostringstream op;
                    op << "{\"type\":\"response.content_part.added\",\"item_id\":" << json_quote(msg_item_id)
                       << ",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}";
                    send_event("response.content_part.added", op.str());
                    if (!clean_text.empty()) {
                        std::ostringstream od;
                        od << "{\"type\":\"response.output_text.delta\",\"item_id\":" << json_quote(msg_item_id)
                           << ",\"output_index\":0,\"content_index\":0,\"delta\":" << json_quote(clean_text) << "}";
                        send_event("response.output_text.delta", od.str());
                    }
                }

                if (msg_opened) {
                    std::ostringstream odone;
                    odone << "{\"type\":\"response.output_text.done\",\"item_id\":" << json_quote(msg_item_id)
                          << ",\"output_index\":0,\"content_index\":0,\"text\":" << json_quote(streamed_text) << "}";
                    send_event("response.output_text.done", odone.str());

                    std::ostringstream opdone;
                    opdone << "{\"type\":\"response.content_part.done\",\"item_id\":" << json_quote(msg_item_id)
                           << ",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":"
                           << json_quote(streamed_text) << ",\"annotations\":[]}}";
                    send_event("response.content_part.done", opdone.str());

                    std::ostringstream oidone;
                    oidone << "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":"
                           << json_quote(msg_item_id)
                           << ",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\""
                           << ",\"content\":[{\"type\":\"output_text\",\"text\":" << json_quote(streamed_text)
                           << ",\"annotations\":[]}]}}";
                    send_event("response.output_item.done", oidone.str());
                    next_idx = 1;
                }

                for (const auto& tc : calls) {
                    if (tc.is_custom) {
                        const std::string ctc_id = "ctc-" + tc.id;
                        std::ostringstream oa;
                        oa << "{\"type\":\"response.output_item.added\",\"output_index\":" << next_idx
                           << ",\"item\":{\"id\":" << json_quote(ctc_id)
                           << ",\"type\":\"custom_tool_call\",\"status\":\"in_progress\",\"call_id\":"
                           << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                           << ",\"input\":\"\"}}";
                        send_event("response.output_item.added", oa.str());

                        std::ostringstream oinp;
                        oinp << "{\"type\":\"response.custom_tool_call_input.done\",\"item_id\":" << json_quote(ctc_id)
                             << ",\"output_index\":" << next_idx
                             << ",\"input\":" << json_quote(tc.custom_input) << "}";
                        send_event("response.custom_tool_call_input.done", oinp.str());

                        std::ostringstream ocd;
                        ocd << "{\"type\":\"response.output_item.done\",\"output_index\":" << next_idx
                            << ",\"item\":{\"id\":" << json_quote(ctc_id)
                            << ",\"type\":\"custom_tool_call\",\"status\":\"completed\",\"call_id\":"
                            << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                            << ",\"input\":" << json_quote(tc.custom_input) << "}}";
                        send_event("response.output_item.done", ocd.str());
                    } else {
                        const std::string fc_id = "fc-" + tc.id;
                        std::ostringstream oa;
                        oa << "{\"type\":\"response.output_item.added\",\"output_index\":" << next_idx
                           << ",\"item\":{\"id\":" << json_quote(fc_id)
                           << ",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":"
                           << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                           << ",\"arguments\":\"\"}}";
                        send_event("response.output_item.added", oa.str());

                        std::ostringstream oarg;
                        oarg << "{\"type\":\"response.function_call_arguments.done\",\"item_id\":" << json_quote(fc_id)
                             << ",\"output_index\":" << next_idx
                             << ",\"arguments\":" << json_quote(tc.arguments_json) << "}";
                        send_event("response.function_call_arguments.done", oarg.str());

                        std::ostringstream ocd;
                        ocd << "{\"type\":\"response.output_item.done\",\"output_index\":" << next_idx
                            << ",\"item\":{\"id\":" << json_quote(fc_id)
                            << ",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":"
                            << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                            << ",\"arguments\":" << json_quote(tc.arguments_json) << "}}";
                        send_event("response.output_item.done", ocd.str());
                    }
                    ++next_idx;
                }

                {
                    std::string final_resp = build_responses_json(resp_id, created, model_name, clean_text, calls, stats);
                    send_event("response.completed", "{\"type\":\"response.completed\",\"response\":" + final_resp + "}");
                }
                sink.done();
                return true;
            });
    });

    // POST /v1/chat/completions
    svr.Post("/v1/chat/completions", [resolve, recorder_sp, kv_ctrl_sp, make_inflight_token](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["messages"].is_array() || body["messages"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'messages' must be a non-empty array"), "application/json");
            return;
        }

        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        if (!target) {
            res.status = 503;
            res.set_content(make_error_json("No model loaded on llmoo_server", "service_unavailable"), "application/json");
            return;
        }
        target.touch();

        int inflight_now = 1;
        auto inflight_guard = make_inflight_token(recorder_sp, inflight_now);

        const std::string arch    = target.model->config().arch;
        const std::string prompt  = format_chat_prompt_for_arch(arch, body["messages"], /*add_generation_prompt=*/true);
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 1024);
        if (opts.stop_sequences.empty()) {
            opts.stop_sequences = default_chat_stop_sequences(arch);
        }
        merge_stop_sequences(opts.stop_sequences, target.model->llm_end_flags());
        const std::string req_id  = next_request_id("chatcmpl");
        const int64_t     created = unix_timestamp_now();
        const std::string model_name = !req_model.empty() ? req_model : target.model_id;

        if (recorder_sp && recorder_sp->is_enabled()) {
            RecordedRequestEvent ev;
            ev.endpoint        = "/v1/chat/completions";
            ev.prompt          = prompt;
            ev.messages_json   = serialize_json_value(body["messages"]);
            ev.max_tokens      = opts.max_new_tokens;
            ev.temperature     = opts.temperature;
            ev.top_p           = opts.top_p;
            ev.stream          = stream;
            ev.active_inflight = inflight_now;
            ev.max_ctx         = target.model->config().get_int("n_ctx", 4096);
            recorder_sp->record(ev);
        }

        if (!stream) {
            std::string full_text;
            GenerateStats stats;
            auto model_inflight = target.enter_inflight();
            {
                std::lock_guard<std::mutex> lk(*target.mu);
                enforce_kv_policy(*target.model, kv_ctrl_sp);
                stats = target.model->generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t) -> bool {
                        full_text += delta;
                        return true;
                    });
            }

            std::ostringstream os;
            os << "{\"id\":" << json_quote(req_id)
               << ",\"object\":\"chat.completion\""
               << ",\"created\":" << created
               << ",\"model\":" << json_quote(model_name)
               << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
               << json_quote(full_text)
               << "},\"finish_reason\":" << json_quote(stats.finish_reason) << "}]"
               << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
               << ",\"timings\":" << format_timings_json(stats)
               << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [target, prompt, opts, req_id, created, model_name, inflight_guard, kv_ctrl_sp](size_t, httplib::DataSink& sink) {
                auto model_inflight = target.enter_inflight();
                auto send_sse = [&](const std::string& json_payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = "data: " + json_payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };

                // 首个 SSE chunk 发送 role="assistant"
                {
                    std::ostringstream os;
                    os << "{\"id\":" << json_quote(req_id)
                       << ",\"object\":\"chat.completion.chunk\""
                       << ",\"created\":" << created
                       << ",\"model\":" << json_quote(model_name)
                       << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}";
                    if (!send_sse(os.str())) {
                        sink.done();
                        return false;
                    }
                }

                GenerateStats stats;
                {
                    std::lock_guard<std::mutex> lk(*target.mu);
                    enforce_kv_policy(*target.model, kv_ctrl_sp);
                    stats = target.model->generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t) -> bool {
                            std::ostringstream os;
                            os << "{\"id\":" << json_quote(req_id)
                               << ",\"object\":\"chat.completion.chunk\""
                               << ",\"created\":" << created
                               << ",\"model\":" << json_quote(model_name)
                               << ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" << json_quote(delta)
                               << "},\"finish_reason\":null}]}";
                            return send_sse(os.str());
                        });
                }

                // 结束 chunk（带 finish_reason + usage + timings）
                {
                    std::ostringstream os;
                    os << "{\"id\":" << json_quote(req_id)
                       << ",\"object\":\"chat.completion.chunk\""
                       << ",\"created\":" << created
                       << ",\"model\":" << json_quote(model_name)
                       << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
                       << json_quote(stats.finish_reason) << "}]"
                       << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                       << ",\"completion_tokens\":" << stats.completion_tokens
                       << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
                       << ",\"timings\":" << format_timings_json(stats)
                       << "}";
                    send_sse(os.str());
                }
                if (sink.is_writable()) {
                    const char* done_frame = "data: [DONE]\n\n";
                    sink.write(done_frame, 14);
                }
                sink.done();
                return true;
            });
    });

    // POST /v1/completions
    svr.Post("/v1/completions", [resolve, recorder_sp, kv_ctrl_sp, make_inflight_token](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prompt"].is_string()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prompt' must be a string"), "application/json");
            return;
        }

        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        if (!target) {
            res.status = 503;
            res.set_content(make_error_json("No model loaded on llmoo_server", "service_unavailable"), "application/json");
            return;
        }
        target.touch();

        int inflight_now = 1;
        auto inflight_guard = make_inflight_token(recorder_sp, inflight_now);

        const std::string prompt  = body["prompt"].as_string();
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 1024);
        merge_stop_sequences(opts.stop_sequences, target.model->llm_end_flags());
        const std::string req_id  = next_request_id("cmpl");
        const int64_t     created = unix_timestamp_now();
        const std::string model_name = !req_model.empty() ? req_model : target.model_id;

        if (recorder_sp && recorder_sp->is_enabled()) {
            RecordedRequestEvent ev;
            ev.endpoint        = "/v1/completions";
            ev.prompt          = prompt;
            ev.messages_json   = "[]";
            ev.max_tokens      = opts.max_new_tokens;
            ev.temperature     = opts.temperature;
            ev.top_p           = opts.top_p;
            ev.stream          = stream;
            ev.active_inflight = inflight_now;
            ev.max_ctx         = target.model->config().get_int("n_ctx", 4096);
            recorder_sp->record(ev);
        }

        if (!stream) {
            std::string full_text;
            GenerateStats stats;
            auto model_inflight = target.enter_inflight();
            {
                std::lock_guard<std::mutex> lk(*target.mu);
                enforce_kv_policy(*target.model, kv_ctrl_sp);
                stats = target.model->generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t) -> bool {
                        full_text += delta;
                        return true;
                    });
            }

            std::ostringstream os;
            os << "{\"id\":" << json_quote(req_id)
               << ",\"object\":\"text_completion\""
               << ",\"created\":" << created
               << ",\"model\":" << json_quote(model_name)
               << ",\"choices\":[{\"index\":0,\"text\":" << json_quote(full_text)
               << ",\"logprobs\":null,\"finish_reason\":" << json_quote(stats.finish_reason) << "}]"
               << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
               << ",\"timings\":" << format_timings_json(stats)
               << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [target, prompt, opts, req_id, created, model_name, inflight_guard, kv_ctrl_sp](size_t, httplib::DataSink& sink) {
                auto model_inflight = target.enter_inflight();
                auto send_sse = [&](const std::string& json_payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = "data: " + json_payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };

                GenerateStats stats;
                {
                    std::lock_guard<std::mutex> lk(*target.mu);
                    enforce_kv_policy(*target.model, kv_ctrl_sp);
                    stats = target.model->generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t) -> bool {
                            std::ostringstream os;
                            os << "{\"id\":" << json_quote(req_id)
                               << ",\"object\":\"text_completion\""
                               << ",\"created\":" << created
                               << ",\"model\":" << json_quote(model_name)
                               << ",\"choices\":[{\"index\":0,\"text\":" << json_quote(delta)
                               << ",\"logprobs\":null,\"finish_reason\":null}]}";
                            return send_sse(os.str());
                        });
                }

                {
                    std::ostringstream os;
                    os << "{\"id\":" << json_quote(req_id)
                       << ",\"object\":\"text_completion\""
                       << ",\"created\":" << created
                       << ",\"model\":" << json_quote(model_name)
                       << ",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":"
                       << json_quote(stats.finish_reason) << "}]"
                       << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                       << ",\"completion_tokens\":" << stats.completion_tokens
                       << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
                       << ",\"timings\":" << format_timings_json(stats)
                       << "}";
                    send_sse(os.str());
                }
                if (sink.is_writable()) {
                    const char* done_frame = "data: [DONE]\n\n";
                    sink.write(done_frame, 14);
                }
                sink.done();
                return true;
            });
    });

    // POST /v1/embeddings
    svr.Post("/v1/embeddings", [resolve](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body.contains("input")) {
            res.status = 400;
            res.set_content(make_error_json("Field 'input' is required"), "application/json");
            return;
        }

        std::vector<std::string> inputs;
        if (body["input"].is_string()) {
            inputs.push_back(body["input"].as_string());
        } else if (body["input"].is_array()) {
            for (const auto& item : body["input"].as_array()) {
                if (item.is_string()) inputs.push_back(item.as_string());
            }
        }
        if (inputs.empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'input' must be a non-empty string or array of strings"), "application/json");
            return;
        }

        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        if (!target) {
            res.status = 503;
            res.set_content(make_error_json("No model loaded on llmoo_server", "service_unavailable"), "application/json");
            return;
        }
        target.touch();

        const std::string model_name = !req_model.empty() ? req_model : target.model_id;
        int total_tokens = 0;
        std::ostringstream os;
        os << "{\"object\":\"list\",\"data\":[";

        for (size_t idx = 0; idx < inputs.size(); ++idx) {
            std::vector<float> vec;
            int n_tok = 0;
            {
                std::lock_guard<std::mutex> lk(*target.mu);
                auto toks = target.model->encode(String(inputs[idx]));
                if (toks.empty()) {
                    const int vcap = std::max(2, target.model->config().get_int("n_vocab", 256));
                    for (unsigned char c : inputs[idx]) toks.push_back(static_cast<int32_t>(c % vcap));
                    if (toks.empty()) toks.push_back(1);
                }
                n_tok = static_cast<int>(toks.size());
                total_tokens += n_tok;
                target.model->reset_caches();
                std::vector<float> out;
                if (target.model->forward_tokens(toks, 0, out) && !out.empty()) {
                    // Cap embedding dimensionality cleanly if running against a full vocab LM head
                    const size_t dim = std::min<size_t>(out.size(), 1024u);
                    vec.assign(out.begin(), out.begin() + static_cast<ptrdiff_t>(dim));
                }
            }
            if (vec.empty()) {
                vec.assign(64, 0.0f);
                for (size_t i = 0; i < inputs[idx].size(); ++i) {
                    vec[i % 64] += static_cast<float>(static_cast<unsigned char>(inputs[idx][i])) / 255.0f;
                }
            }
            double ss = 0.0;
            for (float v : vec) ss += static_cast<double>(v) * static_cast<double>(v);
            const float inv = (ss > 1e-12) ? static_cast<float>(1.0 / std::sqrt(ss)) : 0.0f;
            for (float& v : vec) v *= inv;

            if (idx > 0) os << ",";
            os << "{\"object\":\"embedding\",\"index\":" << idx << ",\"embedding\":[";
            for (size_t d = 0; d < vec.size(); ++d) {
                if (d > 0) os << ",";
                char num[32];
                std::snprintf(num, sizeof(num), "%.6f", vec[d]);
                os << num;
            }
            os << "]}";
        }
        os << "],\"model\":" << json_quote(model_name)
           << ",\"usage\":{\"prompt_tokens\":" << total_tokens
           << ",\"total_tokens\":" << total_tokens << "}}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/audio/transcriptions (Whisper / ASR, multipart WAV or JSON audio_b64)
    svr.Post("/v1/audio/transcriptions", [resolve](const httplib::Request& req, httplib::Response& res) {
        std::string wav_bytes;
        std::string prompt_hint;
        std::string req_model;
        if (req.is_multipart_form_data()) {
            if (req.form.has_file("file")) {
                wav_bytes = req.form.get_file("file").content;
            }
            if (req.form.has_field("prompt")) {
                prompt_hint = req.form.get_field("prompt");
            }
            if (req.form.has_field("model")) {
                req_model = req.form.get_field("model");
            }
        } else {
            try {
                JsonValue body = JsonValue::parse(req.body);
                if (body.is_object()) {
                    if (body["audio_b64"].is_string()) {
                        (void)media::base64_decode(body["audio_b64"].as_string(), wav_bytes);
                    }
                    if (body["prompt"].is_string()) prompt_hint = body["prompt"].as_string();
                    if (body["model"].is_string()) req_model = body["model"].as_string();
                }
            } catch (...) {}
        }

        media::WavAudio wav;
        if (wav_bytes.empty() || !media::read_wav_bytes(wav_bytes, wav, 16000)) {
            res.status = 400;
            res.set_content(make_error_json("Valid WAV audio is required (multipart 'file' or JSON 'audio_b64')"), "application/json");
            return;
        }

        int n_frames = 0;
        std::vector<float> mel = media::compute_log_mel_80(wav.samples, n_frames, wav.sample_rate);
        std::string transcript;
        if (auto target = resolve(req_model)) {
            target.touch();
            std::lock_guard<std::mutex> lk(*target.mu);
            if (is_asr_model_arch(to_lower_ascii_str(target.model->config().arch))) {
                std::vector<float> logits;
                if (target.model->forward_batch(mel, n_frames, logits) && !logits.empty()) {
                    const int vocab = std::max(1, target.model->config().get_int("n_vocab", 1));
                    const int out_steps = std::max(1, static_cast<int>(logits.size()) / vocab);
                    for (int t = 0; t < std::min(out_steps, 64); ++t) {
                        const float* row = logits.data() + static_cast<size_t>(t) * vocab;
                        int best = static_cast<int>(std::max_element(row, row + vocab) - row);
                        transcript += target.model->decode_token(best).c_str();
                    }
                }
            }
        }
        if (transcript.empty()) {
            const double dur_sec = static_cast<double>(wav.samples.size()) / static_cast<double>(std::max(1, wav.sample_rate));
            char summary[256];
            std::snprintf(summary, sizeof(summary),
                          "[audio %.2fs, %d mel frames%s%s]",
                          dur_sec, n_frames,
                          prompt_hint.empty() ? "" : ", prompt: ",
                          prompt_hint.c_str());
            transcript = summary;
        }

        std::ostringstream os;
        os << "{\"text\":" << json_quote(transcript)
           << ",\"duration_sec\":" << (static_cast<double>(wav.samples.size()) / std::max(1, wav.sample_rate))
           << ",\"mel_frames\":" << n_frames << "}";
        res.set_content(os.str(), "application/json");
    });

    auto tts_cache = portal_sp->tts_cache;

    // GET /v1/audio/speaker_profile (list built-in 8 Chinese drama voice presets)
    svr.Get("/v1/audio/speaker_profile", [](const httplib::Request&, httplib::Response& res) {
        std::ostringstream os;
        os << "{\"presets\":[";
        const auto names = media::SpeakerProfile::builtin_preset_names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (i > 0) os << ",";
            media::SpeakerProfile sp;
            if (media::SpeakerProfile::get_builtin_preset(names[i], sp)) {
                os << sp.to_json();
            }
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/audio/speaker_profile (extract from WAV / prompt-driven voice gacha / resolve preset)
    svr.Post("/v1/audio/speaker_profile", [](const httplib::Request& req, httplib::Response& res) {
        std::string action       = "gacha";
        std::string voice_prompt;
        std::string preset_name;
        std::string profile_name = "custom_voice";
        std::string wav_bytes;
        uint64_t    seed         = 42;
        float       temperature  = 0.7f;

        if (req.is_multipart_form_data()) {
            if (req.form.has_file("file")) {
                wav_bytes = req.form.get_file("file").content;
                action    = "extract";
            }
            if (req.form.has_field("action")) action = req.form.get_field("action");
            if (req.form.has_field("name"))   profile_name = req.form.get_field("name");
            if (req.form.has_field("voice_prompt")) voice_prompt = req.form.get_field("voice_prompt");
            if (req.form.has_field("seed")) seed = static_cast<uint64_t>(std::strtoull(req.form.get_field("seed").c_str(), nullptr, 10));
            if (req.form.has_field("temperature")) temperature = std::strtof(req.form.get_field("temperature").c_str(), nullptr);
        } else {
            JsonValue body;
            try {
                body = JsonValue::parse(req.body);
            } catch (const std::exception& ex) {
                res.status = 400;
                res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
                return;
            }
            if (!body.is_object()) {
                res.status = 400;
                res.set_content(make_error_json("JSON body must be an object"), "application/json");
                return;
            }
            if (body["action"].is_string()) action = body["action"].as_string();
            if (body["name"].is_string()) profile_name = body["name"].as_string();
            if (body["preset"].is_string()) { preset_name = body["preset"].as_string(); if (!body.contains("action")) action = "preset"; }
            if (body["voice_prompt"].is_string()) voice_prompt = body["voice_prompt"].as_string();
            else if (body["prompt"].is_string())  voice_prompt = body["prompt"].as_string();
            if (body["wav_b64"].is_string()) {
                (void)media::base64_decode(body["wav_b64"].as_string(), wav_bytes);
                if (!body.contains("action")) action = "extract";
            } else if (body["ref_wav_path"].is_string()) {
                std::ifstream ifs(body["ref_wav_path"].as_string(), std::ios::binary);
                if (ifs) wav_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (!body.contains("action")) action = "extract";
            }
            seed        = static_cast<uint64_t>(std::max<int64_t>(0, body["seed"].as_int(42)));
            temperature = static_cast<float>(body["temperature"].as_double(body["temp"].as_double(0.7)));
        }

        media::SpeakerProfile sp;
        std::string err;
        if (action == "extract") {
            if (wav_bytes.empty() || !media::OuteTtsPipeline::extract_speaker_profile_from_wav(wav_bytes, sp, profile_name, &err)) {
                res.status = 400;
                res.set_content(make_error_json(err.empty() ? "Valid WAV audio required for speaker extraction" : err), "application/json");
                return;
            }
        } else if (action == "preset") {
            if (!media::SpeakerProfile::get_builtin_preset(preset_name.empty() ? profile_name : preset_name, sp)) {
                res.status = 404;
                res.set_content(make_error_json("Unknown speaker preset"), "application/json");
                return;
            }
        } else {
            sp = media::OuteTtsPipeline::sample_speaker_profile_from_prompt(voice_prompt, seed, temperature);
        }
        res.set_content(sp.to_json(), "application/json");
    });

    // POST /v1/audio/speech (Neural OuteTTS-0.3 + WavTokenizer-75 TTS -> 24 kHz PCM16 WAV, with catalog auto-pairing & media URL)
    svr.Post("/v1/audio/speech", [resolve, tts_cache, portal_sp, pool_ptr](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string text = body.is_object()
                                     ? (body["input"].is_string() ? body["input"].as_string()
                                        : (body["text"].is_string() ? body["text"].as_string() : ""))
                                     : "";
        if (text.empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'input' must be a non-empty string"), "application/json");
            return;
        }

        const std::string voice       = body["voice"].is_string() ? body["voice"].as_string() : "linxuan";
        const float       speed       = static_cast<float>(body["speed"].as_double(1.0));
        const float       temperature = static_cast<float>(body["temperature"].as_double(body["temp"].as_double(0.35)));
        const int         top_k       = std::max(1, static_cast<int>(body["top_k"].as_int(40)));
        const float       top_p       = static_cast<float>(body["top_p"].as_double(0.90));
        const float       rep_pen     = static_cast<float>(body["repetition_penalty"].as_double(1.10));
        const uint64_t    seed        = static_cast<uint64_t>(std::max<int64_t>(0, body["seed"].as_int(42)));
        const std::string req_model   = body["model"].is_string() ? body["model"].as_string() : "";
        const std::string backend_req = body["backend"].is_string() ? body["backend"].as_string() : "";
        const std::string resp_fmt    = body["response_format"].is_string() ? body["response_format"].as_string() : "wav";

        // Resolve OuteTTS LLM + WavTokenizer GGUF paths (explicit > catalog auto-pairing > env)
        std::string tts_llm_path = body["tts_model"].is_string() ? body["tts_model"].as_string() : "";
        std::string voc_path     = body["vocoder"].is_string() ? body["vocoder"].as_string() : "";
        if (tts_llm_path.empty() && !req_model.empty() && std::filesystem::exists(req_model)) {
            tts_llm_path = req_model;
        }
        if ((tts_llm_path.empty() || voc_path.empty()) && !portal_sp->models_dir.empty()) {
            const auto cat = scan_models_catalog(*portal_sp, pool_ptr);
            CatalogModelItem citem;
            if (!req_model.empty() && find_catalog_item(cat, req_model, citem) && citem.category == "tts") {
                if (tts_llm_path.empty()) tts_llm_path = citem.path;
                if (voc_path.empty())     voc_path     = citem.companions.vocoder_path;
            } else if (!tts_llm_path.empty() && voc_path.empty()) {
                for (const auto& h : cat.helpers) {
                    if (h.role == "vocoder") { voc_path = h.path; break; }
                }
            }
        }
        if (tts_llm_path.empty()) {
            if (const char* env_m = std::getenv("LLMOO_TTS_MODEL")) tts_llm_path = env_m;
        }
        if (voc_path.empty()) {
            if (const char* env_v = std::getenv("LLMOO_TTS_VOCODER")) voc_path = env_v;
        }

        auto finish_wav_response = [&](const std::string& wav_bytes,
                                       const std::string& used_backend,
                                       const std::string& profile_id,
                                       double dur_sec,
                                       double rtf) {
            const std::string fname = portal_sp->media_store.save_bytes("aud", "wav", wav_bytes);
            const std::string url   = fname.empty() ? std::string() : ("/api/v1/media/" + fname);
            const std::string dl    = url.empty() ? std::string() : (url + "?download=1");
            if (resp_fmt == "json" || resp_fmt == "url") {
                std::ostringstream os;
                os << "{\"url\":" << json_quote(url)
                   << ",\"download_url\":" << json_quote(dl)
                   << ",\"media_id\":" << json_quote(fname)
                   << ",\"mime_type\":\"audio/wav\""
                   << ",\"size_bytes\":" << wav_bytes.size()
                   << ",\"voice\":" << json_quote(profile_id.empty() ? voice : profile_id)
                   << ",\"model\":" << json_quote(req_model.empty() ? "tts" : req_model)
                   << ",\"backend\":" << json_quote(used_backend)
                   << ",\"duration_sec\":" << dur_sec
                   << ",\"rtf\":" << rtf << "}";
                res.set_content(os.str(), "application/json");
                return;
            }
            res.set_header("Content-Disposition", "attachment; filename=\"speech.wav\"");
            if (!url.empty()) {
                res.set_header("X-LLMOO-Media-Url", url);
                res.set_header("X-LLMOO-Download-Url", dl);
            }
            if (!used_backend.empty()) res.set_header("X-LLMOO-TTS-Backend", used_backend);
            if (!profile_id.empty())   res.set_header("X-LLMOO-TTS-Profile", profile_id);
            if (dur_sec > 0.0)         res.set_header("X-LLMOO-TTS-Duration", std::to_string(dur_sec));
            if (rtf > 0.0)             res.set_header("X-LLMOO-TTS-RTF", std::to_string(rtf));
            res.set_content(wav_bytes, "audio/wav");
        };

        if (!tts_llm_path.empty() && !voc_path.empty() &&
            std::filesystem::exists(tts_llm_path) && std::filesystem::exists(voc_path)) {
            media::SpeakerProfile prof;
            std::string sp_err;
            if (body["speaker_profile_path"].is_string() && !body["speaker_profile_path"].as_string().empty()) {
                if (!media::SpeakerProfile::load_file(body["speaker_profile_path"].as_string(), prof, &sp_err)) {
                    res.status = 400;
                    res.set_content(make_error_json(sp_err), "application/json");
                    return;
                }
            } else if (body["speaker_profile_json"].is_string() && !body["speaker_profile_json"].as_string().empty()) {
                if (!media::SpeakerProfile::from_json(body["speaker_profile_json"].as_string(), prof, &sp_err)) {
                    res.status = 400;
                    res.set_content(make_error_json(sp_err), "application/json");
                    return;
                }
            } else if (body["ref_wav_b64"].is_string() && !body["ref_wav_b64"].as_string().empty()) {
                std::string wav_in;
                if (!media::base64_decode(body["ref_wav_b64"].as_string(), wav_in) ||
                    !media::OuteTtsPipeline::extract_speaker_profile_from_wav(wav_in, prof, voice, &sp_err)) {
                    res.status = 400;
                    res.set_content(make_error_json(sp_err.empty() ? "Invalid ref_wav_b64" : sp_err), "application/json");
                    return;
                }
            } else if (body["voice_prompt"].is_string() && !body["voice_prompt"].as_string().empty()) {
                prof = media::OuteTtsPipeline::sample_speaker_profile_from_prompt(body["voice_prompt"].as_string(), seed, temperature);
            } else {
                if (!media::SpeakerProfile::get_builtin_preset(voice, prof)) {
                    prof = media::OuteTtsPipeline::sample_speaker_profile_from_prompt(voice, seed, temperature);
                }
            }

            std::lock_guard<std::mutex> lk(tts_cache->mu);
            auto& tpipe = tts_cache->ensure_pipe();
            std::string err;
            if (!tpipe.is_llm_loaded() || tts_cache->llm_path != tts_llm_path || tts_cache->backend != backend_req) {
                if (!tpipe.init_llm(tts_llm_path, 4096, backend_req, &err)) {
                    res.status = 500;
                    res.set_content(make_error_json("OuteTTS LLM load failed: " + err, "server_error"), "application/json");
                    return;
                }
                tts_cache->llm_path = tts_llm_path;
                tts_cache->model_id = req_model.empty() ? std::filesystem::path(tts_llm_path).filename().string() : req_model;
                tts_cache->backend  = backend_req;
                std::error_code f_ec;
                tts_cache->weight_bytes = static_cast<size_t>(std::filesystem::file_size(tts_llm_path, f_ec));
            }
            if (!tpipe.is_vocoder_loaded() || tts_cache->vocoder_path != voc_path) {
                if (!tpipe.init_vocoder(voc_path, &err)) {
                    res.status = 500;
                    res.set_content(make_error_json("WavTokenizer vocoder load failed: " + err, "server_error"), "application/json");
                    return;
                }
                tts_cache->vocoder_path = voc_path;
            }

            media::TtsSynthesisRequest treq;
            treq.text                = text;
            treq.speaker             = prof;
            treq.use_speaker_profile = !body["no_speaker"].as_bool(false);
            treq.temperature         = temperature;
            treq.top_k               = top_k;
            treq.top_p               = top_p;
            treq.repetition_penalty  = rep_pen;
            treq.seed                = seed;
            treq.speed               = speed;

            media::TtsSynthesisResult tres;
            if (!tpipe.synthesize(treq, tres, &err)) {
                res.status = 500;
                res.set_content(make_error_json("Neural TTS synthesis failed: " + err, "server_error"), "application/json");
                return;
            }
            finish_wav_response(tres.wav_bytes, tres.stats.backend_name, prof.profile_id,
                                tres.stats.audio_duration_sec, tres.stats.rtf);
            return;
        }

        // Lightweight fallback when OuteTTS/WavTokenizer GGUFs are not configured
        std::vector<float> mel_frames;
        int n_frames = 0;
        if (auto target = resolve(req_model)) {
            target.touch();
            std::lock_guard<std::mutex> lk(*target.mu);
            if (target.model->config().arch == "codec_tts" || target.model->config().arch == "voice_conv") {
                auto toks = target.model->encode(String(text));
                if (toks.empty()) {
                    const int vcap = std::max(2, target.model->config().get_int("n_vocab", 256));
                    for (unsigned char c : text) toks.push_back(static_cast<int32_t>(c % vcap));
                }
                if (target.model->forward_tokens(toks, 0, mel_frames) && !mel_frames.empty()) {
                    n_frames = std::max(1, static_cast<int>(mel_frames.size()) / 80);
                }
            }
        }
        std::string wav = media::synthesize_speech_wav(text, mel_frames, n_frames, voice, speed, 16000);
        const double dur_sec = (wav.size() > 44) ? (static_cast<double>(wav.size() - 44) / (16000.0 * 2.0)) : 0.0;
        finish_wav_response(wav, "dsp", voice, dur_sec, 0.0);
    });

    // POST /v1/audio/voice_conversion (Voice Converter -> PCM16 WAV or JSON audio_b64)
    svr.Post("/v1/audio/voice_conversion", [](const httplib::Request& req, httplib::Response& res) {
        std::string in_wav;
        float pitch_semitones = 4.0f;
        float formant_shift   = 1.12f;
        std::string response_format = "wav";

        if (req.is_multipart_form_data()) {
            if (req.form.has_file("file")) in_wav = req.form.get_file("file").content;
            if (req.form.has_field("pitch_semitones")) pitch_semitones = std::strtof(req.form.get_field("pitch_semitones").c_str(), nullptr);
            if (req.form.has_field("formant_shift"))   formant_shift   = std::strtof(req.form.get_field("formant_shift").c_str(), nullptr);
            if (req.form.has_field("response_format")) response_format = req.form.get_field("response_format");
        } else {
            try {
                JsonValue body = JsonValue::parse(req.body);
                if (body.is_object()) {
                    if (body["audio_b64"].is_string()) (void)media::base64_decode(body["audio_b64"].as_string(), in_wav);
                    pitch_semitones = static_cast<float>(body["pitch_semitones"].as_double(4.0));
                    formant_shift   = static_cast<float>(body["formant_shift"].as_double(1.12));
                    if (body["response_format"].is_string()) response_format = body["response_format"].as_string();
                }
            } catch (...) {}
        }

        std::string out_wav;
        if (in_wav.empty() || !media::convert_voice_wav(in_wav, pitch_semitones, formant_shift, out_wav)) {
            res.status = 400;
            res.set_content(make_error_json("Valid WAV input is required for voice conversion"), "application/json");
            return;
        }

        if (response_format == "b64_json") {
            std::ostringstream os;
            os << "{\"audio_b64\":" << json_quote(media::base64_encode(out_wav))
               << ",\"pitch_semitones\":" << pitch_semitones
               << ",\"formant_shift\":" << formant_shift << "}";
            res.set_content(os.str(), "application/json");
        } else {
            res.set_content(out_wav, "audio/wav");
        }
    });

    // POST /v1/images/generations (Text-to-Image DiT -> PNG b64_json + downloadable /api/v1/media/<id> URL)
    svr.Post("/v1/images/generations", [resolve, portal_sp](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prompt"].is_string() || body["prompt"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prompt' must be a non-empty string"), "application/json");
            return;
        }

        const std::string prompt    = body["prompt"].as_string();
        const std::string req_model = body["model"].is_string() ? body["model"].as_string() : "";
        auto target = resolve(req_model);
        const int n_images = std::max(1, std::min(4, static_cast<int>(body["n"].as_int(1))));
        int width = 64, height = 64;
        if (body["size"].is_string()) {
            const std::string sz = body["size"].as_string();
            auto xpos = sz.find('x');
            if (xpos == std::string::npos) xpos = sz.find('*');
            if (xpos != std::string::npos) {
                int w = std::atoi(sz.substr(0, xpos).c_str());
                int h = std::atoi(sz.substr(xpos + 1).c_str());
                if (w >= 16 && w <= 1024 && h >= 16 && h <= 1024) {
                    width = w;
                    height = h;
                }
            }
        }
        if (body["width"].is_number())  width  = std::clamp(static_cast<int>(body["width"].as_int(width)), 16, 1024);
        if (body["height"].is_number()) height = std::clamp(static_cast<int>(body["height"].as_int(height)), 16, 1024);

        // Deterministic prompt hash seed (+ optional explicit seed) -> latent patches -> image_gen.oom DiT -> RGB PNG
        uint64_t seed = 1469598103934665603ULL;
        for (unsigned char c : prompt) {
            seed ^= c;
            seed *= 1099511628211ULL;
        }
        if (body["seed"].is_number() && body["seed"].as_int(0) > 0) {
            seed ^= static_cast<uint64_t>(body["seed"].as_int(0)) * 0x9e3779b97f4a7c15ULL;
        }

        const int grid_w = 4, grid_h = 4, patch_sz = 4;
        const int n_patches = grid_w * grid_h;
        const int in_dim = 16;

        std::ostringstream os;
        os << "{\"created\":" << unix_timestamp_now() << ",\"data\":[";

        for (int img_i = 0; img_i < n_images; ++img_i) {
            std::vector<float> latents(static_cast<size_t>(n_patches) * in_dim, 0.0f);
            uint64_t s = seed + static_cast<uint64_t>(img_i) * 0x9e3779b97f4a7c15ULL;
            for (int p = 0; p < n_patches; ++p) {
                for (int d = 0; d < in_dim; ++d) {
                    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                    float u = static_cast<float>((s * 2685821657736338717ULL) >> 40) / static_cast<float>(1ULL << 24);
                    latents[static_cast<size_t>(p) * in_dim + d] = (u - 0.5f) * 2.0f;
                }
            }

            std::vector<float> patch_out;
            bool ran_loaded = false;
            if (target) {
                target.touch();
                auto inflight = target.enter_inflight();
                std::lock_guard<std::mutex> lk(*target.mu);
                if (target.model->config().arch == "image_gen" || target.model->config().arch == "dit") {
                    const int m_in = target.model->config().get_int("input_dim", in_dim);
                    std::vector<float> m_lat(static_cast<size_t>(n_patches) * m_in, 0.0f);
                    for (size_t k = 0; k < m_lat.size(); ++k) m_lat[k] = latents[k % latents.size()];
                    ran_loaded = target.model->forward_batch(m_lat, n_patches, patch_out);
                }
            }
            if (!ran_loaded || patch_out.empty()) {
                Model dit;
                ModelConfig dcfg;
                dcfg.arch = "image_gen";
                dcfg.set("input_dim", in_dim);
                dcfg.set("n_embd", 32);
                dcfg.set("n_ff", 64);
                dcfg.set("n_layer", 1);
                dcfg.set("n_head", 4);
                dcfg.set("head_dim", 8);
                dcfg.set("patch_dim", patch_sz * patch_sz * 3);
                if (dit.init_empty(dcfg, seed + static_cast<uint64_t>(img_i))) {
                    (void)dit.forward_batch(latents, n_patches, patch_out);
                }
            }

            // Expand patch output cleanly if loaded DiT uses compact latent patch_dim != 48
            const size_t expected_rgb_elems = static_cast<size_t>(n_patches) * static_cast<size_t>(patch_sz * patch_sz * 3);
            if (!patch_out.empty() && patch_out.size() < expected_rgb_elems) {
                std::vector<float> expanded(expected_rgb_elems, 0.5f);
                for (size_t k = 0; k < expected_rgb_elems; ++k) {
                    expanded[k] = patch_out[k % patch_out.size()];
                }
                patch_out = std::move(expanded);
            }

            auto rgb = media::patches_to_rgb_image(patch_out, grid_w, grid_h, patch_sz, width, height);
            std::string png = media::encode_rgb_png(rgb, width, height);
            const std::string fname = portal_sp->media_store.save_bytes("img", "png", png);
            const std::string url   = fname.empty() ? std::string() : ("/api/v1/media/" + fname);
            const std::string dl    = url.empty() ? std::string() : (url + "?download=1");
            if (img_i > 0) os << ",";
            os << "{\"b64_json\":" << json_quote(media::base64_encode(png))
               << ",\"url\":" << json_quote(url)
               << ",\"download_url\":" << json_quote(dl)
               << ",\"media_id\":" << json_quote(fname)
               << ",\"width\":" << width
               << ",\"height\":" << height
               << ",\"revised_prompt\":" << json_quote(prompt) << "}";
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/videos/generations (Unified Wan2.1 & LTX-Video-2B + auto-companion pairing + reference_images + playable /api/v1/media/<id> URL)
    svr.Post("/v1/videos/generations", [resolve, portal_sp, pool_ptr, prompt_limits_sp](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prompt"].is_string() || body["prompt"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prompt' must be a non-empty string"), "application/json");
            return;
        }

        const std::string prompt     = body["prompt"].as_string();
        const std::string neg_prompt = body["negative_prompt"].is_string() ? body["negative_prompt"].as_string() : "";
        const std::string req_model  = body["model"].is_string() ? body["model"].as_string() : "";
        const std::string req_arch   = body["arch"].is_string() ? body["arch"].as_string() : "";
        const std::string req_fmt    = body["format"].is_string() ? body["format"].as_string() : "";
        const std::string req_sched  = body["scheduler"].is_string() ? body["scheduler"].as_string() : "";
        const bool        distilled  = body["distilled"].as_bool(req_sched == "ltx_distilled" || req_sched == "distilled");

        // Fast-path: Dedicated LTX-2.5 or MiniMax-H3 video engine with native .oom prompt encoding & tail-frame chaining
        if (portal_sp && portal_sp->dedicated_video && portal_sp->dedicated_video->is_active()) {
            auto dv = portal_sp->dedicated_video;
            std::lock_guard<std::mutex> lk(dv->mu);

            bool reuse_last_frame = true;
            if (body.contains("reuse_last_frame") && body["reuse_last_frame"].is_bool()) {
                reuse_last_frame = body["reuse_last_frame"].as_bool();
            } else if (body.contains("reuse_prev_tail") && body["reuse_prev_tail"].is_bool()) {
                reuse_last_frame = body["reuse_prev_tail"].as_bool();
            } else if (body.contains("chain_from_prev_tail") && body["chain_from_prev_tail"].is_bool()) {
                reuse_last_frame = body["chain_from_prev_tail"].as_bool();
            }

            const bool has_explicit_from_tail = body.contains("from_tail_id") && body["from_tail_id"].is_string();
            const std::string from_tail_id    = has_explicit_from_tail ? body["from_tail_id"].as_string() : std::string();
            const bool set_as_latest_tail     = body["set_as_latest_tail"].as_bool(true);

            // Resolve which predecessor tail snapshot to condition on (supports regenerating ANY segment #k cleanly!)
            const DedicatedTailSnapshot* src_snap = nullptr;
            if (reuse_last_frame) {
                if (has_explicit_from_tail) {
                    if (!from_tail_id.empty() && from_tail_id != "none") {
                        src_snap = dv->find_snapshot_locked(from_tail_id);
                        if (!src_snap) {
                            res.status = 409;
                            res.set_content(
                                make_error_json("前序片段的尾帧缓存不存在（可能后端服务已重启），请先重新生成前序片段或取消勾选复用尾帧",
                                                "conflict"),
                                "application/json");
                            return;
                        }
                    }
                } else if (dv->has_tail_state && !dv->active_tail_id.empty()) {
                    src_snap = dv->find_snapshot_locked(dv->active_tail_id);
                }
            }

            int width = 768, height = 448;
            if (body["size"].is_string()) {
                const std::string sz = body["size"].as_string();
                auto xpos = sz.find('x');
                if (xpos == std::string::npos) xpos = sz.find('*');
                if (xpos != std::string::npos) {
                    int w = std::atoi(sz.substr(0, xpos).c_str());
                    int h = std::atoi(sz.substr(xpos + 1).c_str());
                    if (w >= 256 && w <= 1280 && h >= 256 && h <= 1280) {
                        width  = w;
                        height = h;
                    }
                }
            }
            if (body["width"].is_number())  width  = std::clamp(static_cast<int>(body["width"].as_int(width)), 256, 1280);
            if (body["height"].is_number()) height = std::clamp(static_cast<int>(body["height"].as_int(height)), 256, 1280);

            int req_frames = (dv->cfg.engine == "minimax-h3") ? 39 : 49;
            if (body["num_frames"].is_number())  req_frames = static_cast<int>(body["num_frames"].as_int(req_frames));
            else if (body["frames"].is_number()) req_frames = static_cast<int>(body["frames"].as_int(req_frames));
            const int fps = std::clamp(static_cast<int>(body["fps"].as_int(24)), 8, 60);

            uint64_t seed = 0;
            if (body["seed"].is_number() && body["seed"].as_int(-1) >= 0) {
                seed = static_cast<uint64_t>(body["seed"].as_int(42));
            } else {
                std::random_device rd;
                seed = static_cast<uint64_t>(rd()) & 0x7FFFFFFFULL;
            }
            const bool include_b64 = body["include_b64"].as_bool(false) ||
                                     (body["response_format"].is_string() && body["response_format"].as_string() == "b64_json");

            // Negative prompt & Classifier-Free Guidance (CFG) parameters
            std::string trimmed_neg_prompt = neg_prompt;
            {
                size_t a = 0;
                while (a < trimmed_neg_prompt.size() && std::isspace(static_cast<unsigned char>(trimmed_neg_prompt[a]))) ++a;
                size_t b = trimmed_neg_prompt.size();
                while (b > a && std::isspace(static_cast<unsigned char>(trimmed_neg_prompt[b - 1]))) --b;
                trimmed_neg_prompt = trimmed_neg_prompt.substr(a, b - a);
            }
            float cfg_scale = trimmed_neg_prompt.empty() ? 1.0f : 2.0f;
            if (body["cfg_scale"].is_number()) {
                cfg_scale = std::clamp(static_cast<float>(body["cfg_scale"].as_double(1.0)), 1.0f, 15.0f);
            } else if (body["guidance_scale"].is_number()) {
                cfg_scale = std::clamp(static_cast<float>(body["guidance_scale"].as_double(1.0)), 1.0f, 15.0f);
            }
            const float cfg_rescale = std::clamp(static_cast<float>(body["cfg_rescale"].as_double(0.7)), 0.0f, 1.0f);

            std::string mp4_bytes;
            std::string tail_png_bytes;
            bool        reused_prev_tail = false;
            std::string parent_tail_id;
            int         out_frames       = 0;
            int         out_w            = width;
            int         out_h            = height;
            double      total_sec        = 0.0;
            std::string timings_json;
            std::string gen_err;
            DedicatedTailSnapshot new_snap;
            new_snap.tail_id = next_request_id("tstate");
            bool has_new_snap = false;

            if (dv->cfg.engine == "ltx-2.5" && dv->ltx25) {
                const bool default_two_stage = dv->ltx25->has_upsampler() && (width >= 512 && height >= 320);
                const bool two_stage = body["two_stage"].is_bool()
                                           ? (body["two_stage"].as_bool() && dv->ltx25->has_upsampler())
                                           : default_two_stage;
                const int align_xy = two_stage ? 64 : 32;
                width  = std::max(align_xy * 4, (width / align_xy) * align_xy);
                height = std::max(align_xy * 4, (height / align_xy) * align_xy);
                req_frames = std::clamp(req_frames, 9, 257);
                req_frames = ((req_frames - 1) / 8) * 8 + 1;

                const bool can_reuse = (src_snap != nullptr) &&
                                       src_snap->width == width && src_snap->height == height &&
                                       src_snap->two_stage == two_stage &&
                                       !src_snap->cv1.empty() && src_snap->carry_v_lat > 0;
                const int carry_px   = can_reuse ? src_snap->carry_video_px : dv->carry_video_px; // 9 -> 2 latent frames
                const int trim_px    = can_reuse ? (carry_px - 1) : 0; // frame 8 == exact previous tail frame
                const int gen_frames = can_reuse ? std::min(257, req_frames + trim_px) : req_frames;

                Ltx25ClipConfig ccfg;
                ccfg.clip_name       = "srv_" + std::to_string(dv->clip_counter + 1);
                ccfg.prompt          = prompt;
                ccfg.negative_prompt = trimmed_neg_prompt;
                ccfg.cfg_scale       = cfg_scale;
                ccfg.cfg_rescale     = cfg_rescale;
                ccfg.seed            = seed;
                ccfg.width           = width;
                ccfg.height          = height;
                ccfg.num_frames      = gen_frames;
                ccfg.fps             = static_cast<float>(fps);
                ccfg.two_stage       = two_stage;
                ccfg.dump_stage1_mp4 = false;
                ccfg.dump_latents    = false;

                Ltx25ClipOutput clip_out;
                const bool ok = dv->ltx25->generate_clip(
                    ccfg,
                    can_reuse ? &src_snap->cv1 : nullptr, can_reuse ? src_snap->carry_v_lat : 0,
                    can_reuse ? &src_snap->ca1 : nullptr, can_reuse ? src_snap->carry_a_lat : 0,
                    (can_reuse && two_stage) ? &src_snap->cv2 : nullptr,
                    (can_reuse && two_stage) ? &src_snap->ca2 : nullptr,
                    clip_out, &gen_err);
                if (!ok) {
                    res.status = 500;
                    res.set_content(make_error_json("LTX-2.5 generation failed: " + gen_err, "server_error"), "application/json");
                    return;
                }

                reused_prev_tail = can_reuse;
                if (can_reuse && src_snap) parent_tail_id = src_snap->tail_id;
                out_w = clip_out.width;
                out_h = clip_out.height;
                const int start_f = (can_reuse && clip_out.num_frames > trim_px) ? trim_px : 0;
                out_frames = clip_out.num_frames - start_f;
                const size_t frame_elems = static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3u;
                const float* rgb_start   = clip_out.rgb_fhwc.data() + static_cast<size_t>(start_f) * frame_elems;

                const std::string tmp_mp4 = (std::filesystem::temp_directory_path() / (next_request_id("llmoo_ltx25") + ".mp4")).string();
                if (!Ltx25Pipeline::write_rgb_f32_mp4(rgb_start, out_frames, out_h, out_w, static_cast<float>(fps), tmp_mp4, &gen_err)) {
                    res.status = 500;
                    res.set_content(make_error_json("LTX-2.5 MP4 encode failed: " + gen_err, "server_error"), "application/json");
                    return;
                }
                {
                    std::ifstream ifs(tmp_mp4, std::ios::binary);
                    mp4_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    std::error_code ec;
                    std::filesystem::remove(tmp_mp4, ec);
                }

                // Capture outgoing tail carries into a standalone per-clip snapshot
                const int T_lat = (gen_frames - 1) / 8 + 1;
                const int H1 = (two_stage ? height / 2 : height) / 32;
                const int W1 = (two_stage ? width / 2 : width) / 32;
                const int H2 = two_stage ? (H1 * 2) : H1;
                const int W2 = two_stage ? (W1 * 2) : W1;
                const int T_aud = Ltx25Pipeline::audio_latent_frames_for_duration(static_cast<double>(gen_frames) / static_cast<double>(fps));
                const int next_cv_lat = std::min(T_lat, (dv->carry_video_px - 1) / 8 + 1);
                const int next_ca_lat = std::min(T_aud, Ltx25Pipeline::audio_latent_frames_for_duration(static_cast<double>(dv->carry_video_px) / static_cast<double>(fps)));
                new_snap.width          = width;
                new_snap.height         = height;
                new_snap.two_stage      = two_stage;
                new_snap.cv1            = slice_ltx_video_tail_ncthw(clip_out.s1_video_ncthw, 128, T_lat, H1, W1, next_cv_lat);
                new_snap.ca1            = slice_ltx_audio_tail_nctm(clip_out.s1_audio_nctm, 8, T_aud, 16, next_ca_lat);
                new_snap.cv2            = slice_ltx_video_tail_ncthw(clip_out.final_video_ncthw, 128, T_lat, H2, W2, next_cv_lat);
                new_snap.ca2            = slice_ltx_audio_tail_nctm(clip_out.final_audio_nctm, 8, T_aud, 16, next_ca_lat);
                new_snap.carry_v_lat    = next_cv_lat;
                new_snap.carry_a_lat    = next_ca_lat;
                new_snap.carry_video_px = dv->carry_video_px;
                has_new_snap            = true;

                if (out_frames > 0) {
                    const float* last_rgb = rgb_start + static_cast<size_t>(out_frames - 1) * frame_elems;
                    tail_png_bytes = encode_rgb_f32_frame_png(last_rgb, out_h, out_w);
                }

                total_sec = clip_out.timings.total_sec;
                std::ostringstream ts;
                ts << "{\"stage1_sec\":" << clip_out.timings.stage1_sec
                   << ",\"upsample_sec\":" << clip_out.timings.upsample_sec
                   << ",\"stage2_sec\":" << clip_out.timings.stage2_sec
                   << ",\"vae_decode_sec\":" << clip_out.timings.vae_decode_sec
                   << ",\"total_sec\":" << clip_out.timings.total_sec << "}";
                timings_json = ts.str();
            } else if (dv->cfg.engine == "minimax-h3" && dv->h3) {
                width  = std::max(256, (width / 32) * 32);
                height = std::max(256, (height / 32) * 32);
                req_frames = MiniMaxH3Pipeline::align_frame_count(std::clamp(req_frames, 5, 209));
                const int steps = std::clamp(static_cast<int>(body["steps"].as_int(4)), 1, 50);

                const int H_lat = height / 16;
                const int W_lat = width / 16;
                const bool can_reuse = (src_snap != nullptr) &&
                                       src_snap->h3_tail_h_lat == H_lat && src_snap->h3_tail_w_lat == W_lat &&
                                       src_snap->h3_tail_kf_latent.size() == static_cast<size_t>(24) * H_lat * W_lat;

                const std::string tmp_mp4 = (std::filesystem::temp_directory_path() / (next_request_id("llmoo_h3") + ".mp4")).string();
                MiniMaxH3ClipOutput h3_out;
                std::vector<float>  new_tail_kf;
                if (!dv->h3->generate_interactive_clip(
                        prompt, width, height, req_frames, fps, steps, seed,
                        can_reuse ? &src_snap->h3_tail_kf_latent : nullptr,
                        tmp_mp4, h3_out, new_tail_kf, &gen_err,
                        trimmed_neg_prompt, cfg_scale)) {
                    res.status = 500;
                    res.set_content(make_error_json("MiniMax-H3 generation failed: " + gen_err, "server_error"), "application/json");
                    return;
                }
                {
                    std::ifstream ifs(tmp_mp4, std::ios::binary);
                    mp4_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    std::error_code ec;
                    std::filesystem::remove(tmp_mp4, ec);
                }

                reused_prev_tail = can_reuse;
                if (can_reuse && src_snap) parent_tail_id = src_snap->tail_id;
                out_w            = h3_out.out_w;
                out_h            = h3_out.out_h;
                out_frames       = h3_out.out_frames;
                if (!new_tail_kf.empty()) {
                    new_snap.width             = out_w;
                    new_snap.height            = out_h;
                    new_snap.h3_tail_kf_latent = std::move(new_tail_kf);
                    new_snap.h3_tail_h_lat     = H_lat;
                    new_snap.h3_tail_w_lat     = W_lat;
                    has_new_snap               = true;
                }
                if (out_frames > 0 && h3_out.rgb_fhwc.size() >= static_cast<size_t>(out_frames) * out_h * out_w * 3u) {
                    const float* last_rgb = h3_out.rgb_fhwc.data() + static_cast<size_t>(out_frames - 1) * out_h * out_w * 3u;
                    tail_png_bytes = encode_rgb_f32_frame_png(last_rgb, out_h, out_w);
                }

                total_sec = h3_out.timings.total_sec;
                std::ostringstream ts;
                ts << "{\"dit_load_sec\":" << h3_out.timings.dit_load_sec
                   << ",\"dit_sample_sec\":" << h3_out.timings.dit_sample_sec
                   << ",\"video_vae_decode_sec\":" << h3_out.timings.video_vae_decode_sec
                   << ",\"audio_vae_decode_sec\":" << h3_out.timings.audio_vae_decode_sec
                   << ",\"keyframe_encode_sec\":" << h3_out.timings.keyframe_encode_sec
                   << ",\"total_sec\":" << h3_out.timings.total_sec << "}";
                timings_json = ts.str();
            } else {
                res.status = 503;
                res.set_content(make_error_json("Dedicated video engine not ready", "service_unavailable"), "application/json");
                return;
            }

            const std::string vid_fname = portal_sp->media_store.save_bytes("vid", "mp4", mp4_bytes);
            const std::string vid_url   = vid_fname.empty() ? std::string() : ("/api/v1/media/" + vid_fname);
            const std::string dl_url    = vid_url.empty() ? std::string() : (vid_url + "?download=1");
            std::string tail_fname, tail_url;
            if (!tail_png_bytes.empty()) {
                tail_fname = portal_sp->media_store.save_bytes("tail", "png", tail_png_bytes);
                if (!tail_fname.empty()) tail_url = "/api/v1/media/" + tail_fname;
            }

            std::string saved_tail_id;
            if (has_new_snap) {
                new_snap.tail_frame_media_id = tail_fname;
                new_snap.tail_frame_url      = tail_url;
                new_snap.video_url           = vid_url;
                new_snap.prompt              = prompt;
                saved_tail_id                = new_snap.tail_id;
                if (set_as_latest_tail) {
                    dv->apply_active_snapshot_locked(new_snap);
                }
                dv->store_snapshot_locked(std::move(new_snap));
            }
            dv->clip_counter++;

            std::ostringstream os;
            os << "{\"created\":" << unix_timestamp_now()
               << ",\"model\":" << json_quote(dv->cfg.model_id)
               << ",\"engine\":" << json_quote(dv->cfg.engine)
               << ",\"reused_prev_tail\":" << (reused_prev_tail ? "true" : "false")
               << ",\"has_tail_frame\":" << (dv->has_tail_state ? "true" : "false")
               << ",\"tail_id\":" << json_quote(saved_tail_id)
               << ",\"parent_tail_id\":" << json_quote(parent_tail_id)
               << ",\"active_tail_id\":" << json_quote(dv->active_tail_id)
               << ",\"active_tail_frame_url\":" << json_quote(dv->tail_frame_url)
               << ",\"tail_frame_url\":" << json_quote(tail_url)
               << ",\"negative_prompt\":" << json_quote(trimmed_neg_prompt)
               << ",\"cfg_scale\":" << cfg_scale
               << ",\"total_sec\":" << total_sec
               << ",\"timings\":" << (timings_json.empty() ? "{}" : timings_json)
               << ",\"data\":[{";
            if (include_b64) {
                os << "\"b64_json\":" << json_quote(media::base64_encode(mp4_bytes)) << ",";
            }
            os << "\"url\":" << json_quote(vid_url)
               << ",\"download_url\":" << json_quote(dl_url)
               << ",\"media_id\":" << json_quote(vid_fname)
               << ",\"tail_id\":" << json_quote(saved_tail_id)
               << ",\"parent_tail_id\":" << json_quote(parent_tail_id)
               << ",\"tail_frame_url\":" << json_quote(tail_url)
               << ",\"format\":\"mp4\""
               << ",\"mime_type\":\"video/mp4\""
               << ",\"width\":" << out_w
               << ",\"height\":" << out_h
               << ",\"frames\":" << out_frames
               << ",\"fps\":" << fps
               << ",\"seed\":" << seed
               << ",\"cfg_scale\":" << cfg_scale
               << ",\"negative_prompt\":" << json_quote(trimmed_neg_prompt)
               << ",\"reused_prev_tail\":" << (reused_prev_tail ? "true" : "false")
               << ",\"revised_prompt\":" << json_quote(prompt)
               << "}]}";
            res.set_content(os.str(), "application/json");
            return;
        }

        std::string dit_path = body["dit_path"].is_string()
                                   ? body["dit_path"].as_string()
                                   : (body["model_path"].is_string() ? body["model_path"].as_string() : "");
        std::string t5_path  = body["t5_path"].is_string() ? body["t5_path"].as_string() : "";
        std::string vae_path = body["vae_path"].is_string() ? body["vae_path"].as_string() : "";
        const std::string pref_be = body["backend"].is_string() ? body["backend"].as_string() : "";

        // Auto-pair DiT + T5 + VAE from --models-dir catalog when omitted
        if ((dit_path.empty() || t5_path.empty() || vae_path.empty()) && !portal_sp->models_dir.empty()) {
            const auto cat = scan_models_catalog(*portal_sp, pool_ptr);
            CatalogModelItem citem;
            if (!req_model.empty() && find_catalog_item(cat, req_model, citem) && citem.category == "video") {
                if (dit_path.empty()) dit_path = citem.path;
                if (t5_path.empty())  t5_path  = citem.companions.t5_path;
                if (vae_path.empty()) vae_path = citem.companions.vae_path;
            }
        }
        if (dit_path.empty() && !req_model.empty() && std::filesystem::exists(req_model) &&
            classify_model_category(req_model) == "video") {
            dit_path = req_model;
        }

        auto target = dit_path.empty() ? resolve(req_model) : ResolvedTarget{};

        bool use_ltx = (!req_arch.empty() && VideoArchSpec::is_ltx_arch_name(req_arch)) ||
                       (req_arch.empty() && (VideoArchSpec::is_ltx_arch_name(req_model) ||
                                             VideoArchSpec::is_ltx_arch_name(dit_path)));
        ModelConfig loaded_video_cfg;
        bool has_loaded_video_cfg = false;
        if (target) {
            target.touch();
            std::lock_guard<std::mutex> lk(*target.mu);
            const std::string& a = target.model->config().arch;
            if (VideoArchSpec::is_ltx_arch_name(a)) {
                if (req_arch.empty()) use_ltx = true;
                loaded_video_cfg     = target.model->config();
                has_loaded_video_cfg = true;
            } else if (a == "wan_t2v" || a == "wan" || a == "wan2.1" || a == "wan21") {
                loaded_video_cfg     = target.model->config();
                has_loaded_video_cfg = true;
            }
        }

        const VideoArchSpec vspec = use_ltx ? VideoArchSpec::ltx_video() : VideoArchSpec::wan21_t2v();
        const int frames = std::clamp(static_cast<int>(body["frames"].as_int(use_ltx ? 9 : 5)), 1, 129);
        const int steps  = std::clamp(static_cast<int>(body["steps"].as_int(8)), 1, 100);
        const int fps    = std::clamp(static_cast<int>(body["fps"].as_int(use_ltx ? 24 : 8)), 1, 60);
        const float default_cfg = use_ltx ? (distilled ? 1.0f : 3.0f) : 5.0f;
        const float cfg_scale  = static_cast<float>(body["cfg_scale"].as_double(body["cfg"].as_double(default_cfg)));
        const float flow_shift = static_cast<float>(body["shift"].as_double(0.0));
        const float teacache   = static_cast<float>(body["teacache"].as_double(0.15));
        const uint64_t seed    = static_cast<uint64_t>(std::max<int64_t>(0, body["seed"].as_int(42)));

        int width = 64, height = 64;
        if (body["size"].is_string()) {
            const std::string sz = body["size"].as_string();
            auto xpos = sz.find('x');
            if (xpos == std::string::npos) xpos = sz.find('*');
            if (xpos != std::string::npos) {
                int w = std::atoi(sz.substr(0, xpos).c_str());
                int h = std::atoi(sz.substr(xpos + 1).c_str());
                if (w >= 16 && w <= 1280 && h >= 16 && h <= 1280) {
                    width  = w;
                    height = h;
                }
            }
        }
        if (body["width"].is_number())  width  = std::clamp(static_cast<int>(body["width"].as_int(width)), 16, 1280);
        if (body["height"].is_number()) height = std::clamp(static_cast<int>(body["height"].as_int(height)), 16, 1280);

        VideoGenerationRequest vreq;
        vreq.prompt                    = prompt;
        vreq.negative_prompt           = neg_prompt;
        vreq.frames                    = frames;
        vreq.width                     = width;
        vreq.height                    = height;
        vreq.steps                     = steps;
        vreq.fps                       = fps;
        vreq.cfg_scale                 = cfg_scale;
        vreq.flow_shift                = flow_shift;
        vreq.teacache_threshold        = teacache;
        vreq.distilled                 = distilled;
        vreq.boundary_lock_strength    = static_cast<float>(body["boundary_strength"].as_double(0.92));
        vreq.boundary_feather_strength = static_cast<float>(body["boundary_feather"].as_double(0.25));
        if (req_sched == "euler" || req_sched == "Euler") {
            vreq.scheduler = FlowSchedulerKind::Euler;
        } else if (distilled || (use_ltx && steps == 8 && req_sched.empty())) {
            vreq.scheduler = FlowSchedulerKind::LtxDistilled;
            vreq.distilled = true;
        } else {
            vreq.scheduler = FlowSchedulerKind::UniPC;
        }
        vreq.seed = seed;

        // Model-adaptive prompt limit (default 4096, configurable per-model via /api/v1/prompt_limits)
        const int resolved_prompt_lim = prompt_limits_sp->resolve_for_model(
            !req_model.empty() ? req_model : (!dit_path.empty() ? dit_path : vspec.oom_arch));
        apply_video_prompt_limit_compat(vreq, resolved_prompt_lim);

        // Optional reference_images[] (local paths or base64 data URLs)
        std::vector<std::string> resolved_refs;
        if (body["reference_images"].is_array()) {
            for (const auto& ritem : body["reference_images"].as_array()) {
                if (!ritem.is_string() || ritem.as_string().empty()) continue;
                const std::string rp = portal_sp->media_store.resolve_reference_image(ritem.as_string());
                if (!rp.empty()) resolved_refs.push_back(rp);
            }
        }
        if (!resolved_refs.empty()) {
            apply_video_reference_images_compat(vreq, resolved_refs);
        }

        // Optional boundary-latent continuity conditioning via file path or raw float32 base64
        auto decode_lat_b64 = [](const std::string& b64, std::vector<float>& dst) -> bool {
            std::string raw;
            if (!media::base64_decode(b64, raw) || raw.size() < 4 || (raw.size() % sizeof(float)) != 0) return false;
            dst.resize(raw.size() / sizeof(float));
            std::memcpy(dst.data(), raw.data(), raw.size());
            return true;
        };
        if (body["init_first_latent_path"].is_string() && !body["init_first_latent_path"].as_string().empty()) {
            (void)VideoPipeline::load_latent_slice_file(body["init_first_latent_path"].as_string(), vreq.init_first_latent);
        } else if (body["init_first_latent_b64"].is_string() && !body["init_first_latent_b64"].as_string().empty()) {
            (void)decode_lat_b64(body["init_first_latent_b64"].as_string(), vreq.init_first_latent);
        }
        if (body["init_last_latent_path"].is_string() && !body["init_last_latent_path"].as_string().empty()) {
            (void)VideoPipeline::load_latent_slice_file(body["init_last_latent_path"].as_string(), vreq.init_last_latent);
        } else if (body["init_last_latent_b64"].is_string() && !body["init_last_latent_b64"].as_string().empty()) {
            (void)decode_lat_b64(body["init_last_latent_b64"].as_string(), vreq.init_last_latent);
        }

        VideoGenerationResult vres;
        std::string err;
        if (!dit_path.empty() && std::filesystem::exists(dit_path)) {
            auto vc = portal_sp->video_cache;
            std::lock_guard<std::mutex> lk(vc->mu);
            const bool need_reload = !vc->is_loaded() || vc->dit_path != dit_path ||
                                     vc->t5_path != t5_path || vc->vae_path != vae_path ||
                                     vc->backend != pref_be;
            if (need_reload) {
                auto pipe = std::make_unique<VideoPipeline>(vspec);
                if (!pipe->init_dit(dit_path, pref_be, &err)) {
                    res.status = 500;
                    res.set_content(make_error_json("Real Video DiT init failed: " + err, "server_error"), "application/json");
                    return;
                }
                if (!t5_path.empty() && std::filesystem::exists(t5_path)) {
                    (void)pipe->init_t5(t5_path, &err);
                }
                if (!vae_path.empty() && std::filesystem::exists(vae_path)) {
                    (void)pipe->init_vae(vae_path, &err);
                }
                vc->pipe      = std::move(pipe);
                vc->dit_path  = dit_path;
                vc->t5_path   = t5_path;
                vc->vae_path  = vae_path;
                vc->backend   = pref_be;
                vc->model_id  = req_model.empty() ? std::filesystem::path(dit_path).filename().string() : req_model;
                vc->arch_name = vspec.oom_arch;
                std::error_code f_ec;
                vc->weight_bytes = static_cast<size_t>(std::filesystem::file_size(dit_path, f_ec));
            }
            if (!vc->pipe->generate(vreq, vres, &err)) {
                res.status = 500;
                res.set_content(make_error_json("Video generation failed: " + err, "server_error"), "application/json");
                return;
            }
        } else {
            VideoPipeline pipeline(vspec);
            ModelConfig vcfg;
            if (has_loaded_video_cfg &&
                ((use_ltx && VideoArchSpec::is_ltx_arch_name(loaded_video_cfg.arch)) ||
                 (!use_ltx && !VideoArchSpec::is_ltx_arch_name(loaded_video_cfg.arch)))) {
                vcfg = loaded_video_cfg;
            } else {
                vcfg.arch = vspec.oom_arch;
                vcfg.set("n_embd", 64);
                vcfg.set("n_layer", 2);
                vcfg.set("n_head", 4);
                vcfg.set("head_dim", 16);
                vcfg.set("n_ff", 128);
                vcfg.set("patch_in_dim", use_ltx ? 128 : 64);
                vcfg.set("patch_out_dim", use_ltx ? 128 : 64);
                vcfg.set("time_dim", 64);
                vcfg.set("text_dim", 64);
                vcfg.set("rope_base", 10000.0);
            }
            if (!pipeline.init_dit_synthetic(vcfg, seed, pref_be, &err)) {
                res.status = 500;
                res.set_content(make_error_json("Video pipeline init failed: " + err, "server_error"), "application/json");
                return;
            }
            if (!pipeline.generate(vreq, vres, &err)) {
                res.status = 500;
                res.set_content(make_error_json("Video generation failed: " + err, "server_error"), "application/json");
                return;
            }
        }

        if (body["save_head_latent"].is_string() && !body["save_head_latent"].as_string().empty()) {
            (void)VideoPipeline::save_latent_slice_file(body["save_head_latent"].as_string(), vres.first_latent_slice,
                                                        vres.latent_h, vres.latent_w, vres.latent_c);
        }
        if (body["save_tail_latent"].is_string() && !body["save_tail_latent"].as_string().empty()) {
            (void)VideoPipeline::save_latent_slice_file(body["save_tail_latent"].as_string(), vres.last_latent_slice,
                                                        vres.latent_h, vres.latent_w, vres.latent_c);
        }

        // Encode to requested format (default: png for frames==1, mp4 via ffmpeg with AVI fallback for multi-frame)
        media::VideoFormat vfmt = (frames == 1 && req_fmt.empty()) ? media::VideoFormat::Png
                                  : (req_fmt.empty() ? media::VideoFormat::Mp4 : media::VideoFormat::Avi);
        if (req_fmt == "gif")      vfmt = media::VideoFormat::Gif;
        else if (req_fmt == "y4m") vfmt = media::VideoFormat::Y4m;
        else if (req_fmt == "mp4") vfmt = media::VideoFormat::Mp4;
        else if (req_fmt == "png") vfmt = media::VideoFormat::Png;
        else if (req_fmt == "avi") vfmt = media::VideoFormat::Avi;

        std::string payload_bytes;
        if (vfmt == media::VideoFormat::Png) {
            payload_bytes = media::encode_rgb_png(vres.frames_rgb[0], vres.width, vres.height);
        } else if (vfmt == media::VideoFormat::Gif) {
            payload_bytes = media::encode_animated_gif(vres.frames_rgb, vres.width, vres.height, vres.fps);
        } else if (vfmt == media::VideoFormat::Y4m) {
            payload_bytes = media::encode_y4m(vres.frames_rgb, vres.width, vres.height, vres.fps);
        } else if (vfmt == media::VideoFormat::Mp4) {
            const std::string tmp_mp4 = (std::filesystem::temp_directory_path() / (next_request_id("llmoo_vid") + ".mp4")).string();
            std::string ff_err;
            if (media::write_mp4_via_ffmpeg(tmp_mp4, vres.frames_rgb, vres.width, vres.height, vres.fps, &ff_err)) {
                std::ifstream ifs(tmp_mp4, std::ios::binary);
                payload_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                std::error_code ec;
                std::filesystem::remove(tmp_mp4, ec);
            } else {
                vfmt          = media::VideoFormat::Avi;
                payload_bytes = media::encode_mjpeg_avi(vres.frames_rgb, vres.width, vres.height, vres.fps);
            }
        } else {
            payload_bytes = media::encode_mjpeg_avi(vres.frames_rgb, vres.width, vres.height, vres.fps);
        }

        const std::string fmt_name = std::string(media::video_format_ext(vfmt)).substr(1);
        const std::string fname    = portal_sp->media_store.save_bytes("vid", fmt_name, payload_bytes);
        const std::string url      = fname.empty() ? std::string() : ("/api/v1/media/" + fname);
        const std::string dl       = url.empty() ? std::string() : (url + "?download=1");
        const bool return_latents  = body["return_latents"].as_bool(false);
        std::ostringstream os;
        os << "{\"created\":" << unix_timestamp_now()
           << ",\"data\":[{\"b64_json\":" << json_quote(media::base64_encode(payload_bytes))
           << ",\"url\":" << json_quote(url)
           << ",\"download_url\":" << json_quote(dl)
           << ",\"media_id\":" << json_quote(fname)
           << ",\"format\":" << json_quote(fmt_name)
           << ",\"mime_type\":" << json_quote(media::video_format_mime_type(vfmt))
           << ",\"width\":" << vres.width
           << ",\"height\":" << vres.height
           << ",\"frames\":" << vres.num_frames
           << ",\"fps\":" << vres.fps
           << ",\"reference_images_count\":" << resolved_refs.size()
           << ",\"revised_prompt\":" << json_quote(prompt);
        if (return_latents && !vres.first_latent_slice.empty() && !vres.last_latent_slice.empty()) {
            const std::string first_raw(reinterpret_cast<const char*>(vres.first_latent_slice.data()),
                                        vres.first_latent_slice.size() * sizeof(float));
            const std::string last_raw(reinterpret_cast<const char*>(vres.last_latent_slice.data()),
                                       vres.last_latent_slice.size() * sizeof(float));
            os << ",\"first_latent_b64\":" << json_quote(media::base64_encode(first_raw))
               << ",\"last_latent_b64\":" << json_quote(media::base64_encode(last_raw))
               << ",\"latent_shape\":[" << vres.latent_h << "," << vres.latent_w << "," << vres.latent_c << "]";
        }
        os << "}],\"metrics\":{"
           << "\"arch\":" << json_quote(vres.stats.arch_name)
           << ",\"distilled\":" << (vres.stats.used_distilled_sched ? "true" : "false")
           << ",\"used_first_latent_lock\":" << (vres.stats.used_first_latent_lock ? "true" : "false")
           << ",\"used_last_latent_lock\":" << (vres.stats.used_last_latent_lock ? "true" : "false")
           << ",\"teacache_skipped_steps\":" << vres.stats.teacache_skipped_steps
           << ",\"total_steps\":" << vres.stats.total_steps
           << ",\"executed_steps\":" << vres.stats.executed_steps
           << ",\"vid_steps_per_sec\":" << vres.stats.vid_steps_per_sec
           << ",\"vid_fps\":" << vres.stats.vid_fps
           << ",\"dit_denoise_ms\":" << vres.stats.dit_denoise_ms
           << ",\"vae_decode_ms\":" << vres.stats.vae_decode_ms
           << ",\"total_ms\":" << vres.stats.total_ms
           << ",\"backend\":" << json_quote(vres.stats.backend_name)
           << "}}";
        res.set_content(os.str(), "application/json");
    });

    // 同时在主 OpenAI 服务上暴露同头多请求扩展路由
    register_shared_prefix_routes_impl(svr, resolve, list_models, pool_ptr, /*include_meta_routes=*/false);
}

} // namespace

void register_shared_prefix_routes(httplib::Server& svr, OpenAiServerContext& ctx, bool include_meta_routes) {
    TargetResolver resolver = [&ctx](const std::string&) -> ResolvedTarget {
        return ResolvedTarget{&ctx.model, &ctx.mu, ctx.model_id, nullptr, nullptr};
    };
    ModelsListFn list_fn = [&ctx]() -> std::vector<std::string> {
        return {ctx.model_id};
    };
    register_shared_prefix_routes_impl(svr, std::move(resolver), std::move(list_fn), nullptr, include_meta_routes);
}

void register_openai_routes(httplib::Server& svr, OpenAiServerContext& ctx) {
    TargetResolver resolver = [&ctx](const std::string&) -> ResolvedTarget {
        return ResolvedTarget{&ctx.model, &ctx.mu, ctx.model_id, nullptr, nullptr};
    };
    ModelsListFn list_fn = [&ctx]() -> std::vector<std::string> {
        return {ctx.model_id};
    };
    std::shared_ptr<RequestTraceRecorder> rec_sp =
        ctx.recorder ? std::shared_ptr<RequestTraceRecorder>(ctx.recorder, [](RequestTraceRecorder*) {})
                     : std::make_shared<RequestTraceRecorder>();
    std::shared_ptr<KvCacheController> kv_sp =
        ctx.kv_cache ? std::shared_ptr<KvCacheController>(ctx.kv_cache, [](KvCacheController*) {})
                     : std::make_shared<KvCacheController>();
    std::shared_ptr<PromptLimitController> pl_sp =
        ctx.prompt_limits ? std::shared_ptr<PromptLimitController>(ctx.prompt_limits, [](PromptLimitController*) {})
                          : std::make_shared<PromptLimitController>();
    auto portal_sp = std::make_shared<PortalRuntimeState>();
    register_openai_routes_impl(svr, std::move(resolver), std::move(list_fn), nullptr,
                                std::move(rec_sp), std::move(kv_sp), std::move(portal_sp), std::move(pl_sp));
}

void register_server_pool_routes(httplib::Server&           svr,
                                 ServerModelPool&           pool,
                                 RequestTraceRecorder*      recorder,
                                 const ServerPortalOptions* portal_opts) {
    std::shared_ptr<RequestTraceRecorder> rec_sp =
        recorder ? std::shared_ptr<RequestTraceRecorder>(recorder, [](RequestTraceRecorder*) {})
                 : std::make_shared<RequestTraceRecorder>();
    std::shared_ptr<KvCacheController> kv_sp =
        (portal_opts && portal_opts->kv_cache)
            ? std::shared_ptr<KvCacheController>(portal_opts->kv_cache, [](KvCacheController*) {})
            : std::make_shared<KvCacheController>();
    std::shared_ptr<PromptLimitController> pl_sp =
        (portal_opts && portal_opts->prompt_limits)
            ? std::shared_ptr<PromptLimitController>(portal_opts->prompt_limits, [](PromptLimitController*) {})
            : std::make_shared<PromptLimitController>();
    auto portal_sp = std::make_shared<PortalRuntimeState>(
        portal_opts ? portal_opts->models_dir : std::string(),
        portal_opts ? portal_opts->media_temp_dir : std::string());

    if (portal_opts && portal_opts->dedicated_video.enabled()) {
        std::string dv_err;
        const bool ok = portal_sp->dedicated_video->init(portal_opts->dedicated_video, &dv_err);
        if (portal_opts->dedicated_video_ok)  *portal_opts->dedicated_video_ok  = ok;
        if (portal_opts->dedicated_video_err) *portal_opts->dedicated_video_err = dv_err;
    }

    // Keep pool's default KV cache policy strictly synchronized with KvCacheController (default OFF)
    pool.apply_kv_cache_dir(kv_sp->cache_dir());

    auto resolve_llmooc_model_path = [](const std::string& p, int& io_max_ctx, std::string* out_err) -> std::string {
        const std::string low = to_lower_ascii_str(p);
        const bool is_art = (low.size() >= 7 && low.compare(low.size() - 7, 7, ".llmooc") == 0) ||
                            is_aot_artifact_file(p);
        if (!is_art) return p;
        AotArtifact art;
        if (!load_aot_artifact(p, art, out_err)) return {};
        if (art.options.max_ctx > io_max_ctx) io_max_ctx = art.options.max_ctx;
        std::string bound = art.manifest.model_path_hint;
        if (!bound.empty() && !std::filesystem::exists(bound)) {
            auto rel = std::filesystem::path(p).parent_path() / bound;
            if (std::filesystem::exists(rel)) bound = rel.string();
        }
        if (bound.empty() && out_err) {
            *out_err = "Compiled artifact '" + p + "' has no bound model_path_hint";
        }
        return bound;
    };

    TargetResolver resolver = [&pool, portal_sp, kv_sp, pl_sp, resolve_llmooc_model_path](const std::string& req_model) -> ResolvedTarget {
        if (!req_model.empty()) {
            // 1. Instant hit if already loaded in pool
            if (auto loaded = pool.find_loaded_model(req_model); loaded && loaded->model) {
                return ResolvedTarget{loaded->model.get(), &loaded->exec_mu, loaded->model_id, loaded, &pool};
            }
            // 2. On-demand auto-load from --models-dir catalog (or direct file path) for LLM / Image models
            std::string auto_path;
            std::string auto_id = req_model;
            if (!portal_sp->models_dir.empty()) {
                const auto cat = scan_models_catalog(*portal_sp, &pool);
                CatalogModelItem citem;
                if (find_catalog_item(cat, req_model, citem) &&
                    (citem.category == "llm" || citem.category == "image") &&
                    !citem.path.empty()) {
                    auto_path = citem.path;
                    auto_id   = citem.id;
                }
            }
            if (auto_path.empty()) {
                std::error_code ec;
                if (std::filesystem::exists(req_model, ec)) {
                    const std::string cat = classify_model_category(req_model);
                    if (cat == "llm" || cat == "image") {
                        auto_path = req_model;
                        auto_id   = std::filesystem::path(req_model).filename().string();
                    }
                }
            }
            if (!auto_path.empty()) {
                int target_ctx = std::max(4096, pl_sp->resolve_for_model(auto_id));
                std::string aerr;
                std::string eff_path = resolve_llmooc_model_path(auto_path, target_ctx, &aerr);
                if (!eff_path.empty()) {
                    ModelLoadRequest lreq;
                    lreq.model_path   = eff_path;
                    lreq.model_id     = auto_id;
                    lreq.max_ctx      = target_ctx;
                    lreq.kv_cache_dir = kv_sp->cache_dir();
                    std::string out_id;
                    bool reused = false;
                    if (pool.load_model(lreq, out_id, reused, nullptr)) {
                        if (auto loaded = pool.find_loaded_model(out_id); loaded && loaded->model) {
                            return ResolvedTarget{loaded->model.get(), &loaded->exec_mu, loaded->model_id, loaded, &pool};
                        }
                    }
                }
            }
        }
        // 3. Fallback to default loaded model in pool (OpenAI compatibility)
        auto entry = pool.resolve_model(req_model);
        if (!entry || !entry->model) return ResolvedTarget{};
        return ResolvedTarget{entry->model.get(), &entry->exec_mu, entry->model_id, entry, &pool};
    };

    ModelsListFn list_fn = [&pool, portal_sp]() -> std::vector<std::string> {
        std::vector<std::string> ids;
        std::unordered_set<std::string> seen;
        if (portal_sp && portal_sp->dedicated_video && portal_sp->dedicated_video->is_active()) {
            const std::string& dvid = portal_sp->dedicated_video->cfg.model_id;
            if (!dvid.empty() && seen.insert(dvid).second) ids.push_back(dvid);
        }
        for (const auto& s : pool.list_models()) {
            if (seen.insert(s.model_id).second) ids.push_back(s.model_id);
        }
        if (!portal_sp->models_dir.empty()) {
            for (const auto& cm : scan_models_catalog(*portal_sp, &pool).models) {
                if (seen.insert(cm.id).second) ids.push_back(cm.id);
            }
        }
        return ids;
    };

    // 1. Mount all standard OpenAI, Trace Recorder, KV Cache, Prompt Limits, Catalog, Media & Shared-Prefix routes
    register_openai_routes_impl(svr, std::move(resolver), std::move(list_fn), &pool,
                                rec_sp, kv_sp, portal_sp, pl_sp);

    // 2. Self-Contained Zero-CDN Web Portals:
    //    - GET / & GET /chat -> Unified Multimodal Chat & Generation Workspace
    //    - GET /admin        -> Loaded-Models & KV-Cache Admin Console
    auto serve_chat_portal = [](const httplib::Request&, httplib::Response& res) {
        res.set_content(kMultimodalChatHtml, "text/html; charset=utf-8");
    };
    auto serve_admin_dashboard = [](const httplib::Request&, httplib::Response& res) {
        res.set_content(kAdminDashboardHtml, "text/html; charset=utf-8");
    };
    svr.Get("/", serve_chat_portal);
    svr.Get("/chat", serve_chat_portal);
    svr.Get("/admin", serve_admin_dashboard);

    // 3. GET /api/v1/health
    svr.Get("/api/v1/health", [&pool, kv_sp, portal_sp, pl_sp](const httplib::Request&, httplib::Response& res) {
        const auto h    = pool.health_snapshot();
        const auto kvst = kv_sp->status();
        std::ostringstream os;
        os << "{\"status\":\"ok\""
           << ",\"pid\":" << h.pid
           << ",\"host\":" << json_quote(h.host)
           << ",\"port\":" << h.port
           << ",\"backend\":" << json_quote(h.backend)
           << ",\"default_ttl_seconds\":" << h.default_ttl_sec
           << ",\"loaded_models\":" << h.loaded_models
           << ",\"active_models\":" << h.active_models
           << ",\"idle_models\":" << h.idle_models
           << ",\"pinned_models\":" << h.pinned_models
           << ",\"total_weight_bytes\":" << h.total_weight_bytes
           << ",\"total_cache_bytes\":" << h.total_cache_bytes
           << ",\"total_vram_bytes\":" << (h.total_weight_bytes + h.total_cache_bytes)
           << ",\"started_at\":" << h.started_at
           << ",\"uptime_sec\":" << h.uptime_sec
           << ",\"serving_schedule_supported\":" << (h.serving_schedule_supported ? "true" : "false")
           << ",\"kv_cache_enabled\":" << (kvst.enabled ? "true" : "false")
           << ",\"kv_cache_dir\":" << json_quote(kvst.cache_dir)
           << ",\"default_max_prompt_tokens\":" << pl_sp->default_limit()
           << ",\"models_dir\":" << json_quote(portal_sp->models_dir)
           << "}";
        res.set_content(os.str(), "application/json");
    });

    // 4. GET /api/v1/models
    svr.Get("/api/v1/models", [&pool, portal_sp, pl_sp](const httplib::Request&, httplib::Response& res) {
        const auto list = pool.list_models();
        std::ostringstream os;
        os << "{\"default_ttl_seconds\":" << pool.default_ttl_seconds() << ",\"models\":[";
        bool first_entry = true;
        for (size_t i = 0; i < list.size(); ++i) {
            const auto& m = list[i];
            if (!first_entry) os << ",";
            first_entry = false;
            std::string cat = classify_model_category(m.model_path.empty() ? m.model_id : m.model_path, m.arch);
            if (cat == "helper") cat = "llm";
            os << "{\"model_id\":" << json_quote(m.model_id)
               << ",\"category\":" << json_quote(cat)
               << ",\"model_path\":" << json_quote(m.model_path)
               << ",\"oom_path\":" << json_quote(m.oom_path)
               << ",\"backend\":" << json_quote(m.backend)
               << ",\"arch\":" << json_quote(m.arch)
               << ",\"n_ctx\":" << m.n_ctx
               << ",\"max_prompt_tokens\":" << pl_sp->resolve_for_model(m.model_id)
               << ",\"vocab_size\":" << m.vocab_size
               << ",\"weight_bytes\":" << m.weight_bytes
               << ",\"cache_bytes\":" << m.cache_bytes
               << ",\"vram_bytes\":" << (m.weight_bytes + m.cache_bytes)
               << ",\"pinned\":" << (m.pinned ? "true" : "false")
               << ",\"has_mtp\":" << (m.has_mtp ? "true" : "false")
               << ",\"serving_schedule\":" << (m.serving_schedule ? "true" : "false")
               << ",\"status\":" << json_quote(m.status)
               << ",\"active_leases\":" << m.active_leases
               << ",\"active_inflight\":" << m.active_inflight
               << ",\"client_pids\":[";
            for (size_t k = 0; k < m.client_pids.size(); ++k) {
                if (k > 0) os << ",";
                os << m.client_pids[k];
            }
            os << "],\"client_cmds\":[";
            for (size_t k = 0; k < m.client_cmds.size(); ++k) {
                if (k > 0) os << ",";
                os << json_quote(m.client_cmds[k]);
            }
            os << "],\"ttl_seconds\":" << m.ttl_seconds
               << ",\"remaining_ttl_sec\":" << m.remaining_ttl_sec
               << ",\"loaded_at\":" << m.loaded_at
               << ",\"last_used_at\":" << m.last_used_at
               << ",\"idle_since\":" << m.idle_since
               << ",\"request_count\":" << m.request_count
               << "}";
        }
        // Also surface any loaded cached Video / TTS media pipelines so /admin displays & unloads them live
        if (portal_sp->video_cache) {
            std::lock_guard<std::mutex> lk(portal_sp->video_cache->mu);
            if (portal_sp->video_cache->is_loaded()) {
                if (!first_entry) os << ",";
                first_entry = false;
                const auto& vc = *portal_sp->video_cache;
                os << "{\"model_id\":" << json_quote(vc.model_id)
                   << ",\"kind\":\"media_pipeline\""
                   << ",\"category\":\"video\""
                   << ",\"model_path\":" << json_quote(vc.dit_path)
                   << ",\"oom_path\":\"\""
                   << ",\"backend\":" << json_quote(vc.pipe->backend_name())
                   << ",\"arch\":" << json_quote(vc.arch_name)
                   << ",\"n_ctx\":0"
                   << ",\"max_prompt_tokens\":" << pl_sp->resolve_for_model(vc.model_id)
                   << ",\"vocab_size\":0"
                   << ",\"weight_bytes\":" << vc.weight_bytes
                   << ",\"cache_bytes\":0"
                   << ",\"vram_bytes\":" << vc.weight_bytes
                   << ",\"pinned\":false,\"has_mtp\":false,\"serving_schedule\":false"
                   << ",\"status\":\"idle_cached\",\"active_leases\":0,\"active_inflight\":0"
                   << ",\"client_pids\":[],\"client_cmds\":[]"
                   << ",\"ttl_seconds\":" << pool.default_ttl_seconds()
                   << ",\"remaining_ttl_sec\":-1,\"loaded_at\":0,\"last_used_at\":0,\"idle_since\":0,\"request_count\":0}";
            }
        }
        if (portal_sp->tts_cache) {
            std::lock_guard<std::mutex> lk(portal_sp->tts_cache->mu);
            if (portal_sp->tts_cache->is_loaded()) {
                if (!first_entry) os << ",";
                first_entry = false;
                const auto& tc = *portal_sp->tts_cache;
                os << "{\"model_id\":" << json_quote(tc.model_id)
                   << ",\"kind\":\"media_pipeline\""
                   << ",\"category\":\"tts\""
                   << ",\"model_path\":" << json_quote(tc.llm_path)
                   << ",\"oom_path\":\"\""
                   << ",\"backend\":" << json_quote(tc.backend.empty() ? "auto" : tc.backend)
                   << ",\"arch\":\"outetts\""
                   << ",\"n_ctx\":4096"
                   << ",\"max_prompt_tokens\":" << pl_sp->resolve_for_model(tc.model_id)
                   << ",\"vocab_size\":0"
                   << ",\"weight_bytes\":" << tc.weight_bytes
                   << ",\"cache_bytes\":0"
                   << ",\"vram_bytes\":" << tc.weight_bytes
                   << ",\"pinned\":false,\"has_mtp\":false,\"serving_schedule\":false"
                   << ",\"status\":\"idle_cached\",\"active_leases\":0,\"active_inflight\":0"
                   << ",\"client_pids\":[],\"client_cmds\":[]"
                   << ",\"ttl_seconds\":" << pool.default_ttl_seconds()
                   << ",\"remaining_ttl_sec\":-1,\"loaded_at\":0,\"last_used_at\":0,\"idle_since\":0,\"request_count\":0}";
            }
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    // 5. POST /api/v1/models/load
    svr.Post("/api/v1/models/load", [&pool, portal_sp, kv_sp, pl_sp, resolve_llmooc_model_path](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["model_path"].is_string() || body["model_path"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'model_path' is required"), "application/json");
            return;
        }

        const std::string raw_path = body["model_path"].as_string();
        const std::string req_id   = body["model_id"].as_string();
        const std::string req_cat  = body["category"].is_string() && !body["category"].as_string().empty()
                                         ? body["category"].as_string()
                                         : classify_model_category(raw_path);

        // Preload Video DiT + auto-paired T5/VAE into cached VideoPipeline
        if (req_cat == "video") {
            const auto cat = scan_models_catalog(*portal_sp, &pool);
            CatalogModelItem citem;
            std::string t5_path  = body["t5_path"].as_string();
            std::string vae_path = body["vae_path"].as_string();
            if (find_catalog_item(cat, raw_path, citem) || (!req_id.empty() && find_catalog_item(cat, req_id, citem))) {
                if (t5_path.empty())  t5_path  = citem.companions.t5_path;
                if (vae_path.empty()) vae_path = citem.companions.vae_path;
            }
            const bool use_ltx        = VideoArchSpec::is_ltx_arch_name(raw_path);
            const VideoArchSpec vspec = use_ltx ? VideoArchSpec::ltx_video() : VideoArchSpec::wan21_t2v();
            auto vc = portal_sp->video_cache;
            std::lock_guard<std::mutex> lk(vc->mu);
            const std::string canon_dit = canonicalize_model_path(raw_path);
            if (vc->is_loaded() && canonicalize_model_path(vc->dit_path) == canon_dit) {
                std::ostringstream os;
                os << "{\"ok\":true,\"model_id\":" << json_quote(vc->model_id)
                   << ",\"category\":\"video\",\"reused\":true,\"backend\":" << json_quote(vc->pipe->backend_name())
                   << ",\"arch\":" << json_quote(vc->arch_name) << ",\"weight_bytes\":" << vc->weight_bytes << "}";
                res.set_content(os.str(), "application/json");
                return;
            }
            auto pipe = std::make_unique<VideoPipeline>(vspec);
            std::string err;
            if (!pipe->init_dit(raw_path, "", &err)) {
                res.status = 500;
                res.set_content(make_error_json("Failed to load Video DiT: " + err, "server_error"), "application/json");
                return;
            }
            if (!t5_path.empty() && std::filesystem::exists(t5_path)) (void)pipe->init_t5(t5_path, nullptr);
            if (!vae_path.empty() && std::filesystem::exists(vae_path)) (void)pipe->init_vae(vae_path, nullptr);
            vc->pipe      = std::move(pipe);
            vc->dit_path  = raw_path;
            vc->t5_path   = t5_path;
            vc->vae_path  = vae_path;
            vc->backend   = "";
            vc->model_id  = req_id.empty() ? std::filesystem::path(raw_path).filename().string() : req_id;
            vc->arch_name = vspec.oom_arch;
            std::error_code f_ec;
            vc->weight_bytes = static_cast<size_t>(std::filesystem::file_size(raw_path, f_ec));
            std::ostringstream os;
            os << "{\"ok\":true,\"model_id\":" << json_quote(vc->model_id)
               << ",\"category\":\"video\",\"reused\":false,\"backend\":" << json_quote(vc->pipe->backend_name())
               << ",\"arch\":" << json_quote(vc->arch_name) << ",\"weight_bytes\":" << vc->weight_bytes << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        // Preload TTS + auto-paired WavTokenizer into cached OuteTtsPipeline
        if (req_cat == "tts") {
            const auto cat = scan_models_catalog(*portal_sp, &pool);
            CatalogModelItem citem;
            std::string voc_path = body["vocoder"].as_string();
            if (find_catalog_item(cat, raw_path, citem) || (!req_id.empty() && find_catalog_item(cat, req_id, citem))) {
                if (voc_path.empty()) voc_path = citem.companions.vocoder_path;
            }
            if (voc_path.empty()) {
                for (const auto& h : cat.helpers) {
                    if (h.role == "vocoder") { voc_path = h.path; break; }
                }
            }
            auto tc = portal_sp->tts_cache;
            std::lock_guard<std::mutex> lk(tc->mu);
            auto& tpipe = tc->ensure_pipe();
            std::string err;
            if (!tpipe.init_llm(raw_path, 4096, "", &err)) {
                res.status = 500;
                res.set_content(make_error_json("Failed to load TTS model: " + err, "server_error"), "application/json");
                return;
            }
            if (!voc_path.empty() && std::filesystem::exists(voc_path)) {
                (void)tpipe.init_vocoder(voc_path, &err);
            }
            tc->llm_path     = raw_path;
            tc->vocoder_path = voc_path;
            tc->model_id     = req_id.empty() ? std::filesystem::path(raw_path).filename().string() : req_id;
            std::error_code f_ec;
            tc->weight_bytes = static_cast<size_t>(std::filesystem::file_size(raw_path, f_ec));
            std::ostringstream os;
            os << "{\"ok\":true,\"model_id\":" << json_quote(tc->model_id)
               << ",\"category\":\"tts\",\"reused\":false,\"arch\":\"outetts\",\"weight_bytes\":" << tc->weight_bytes << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        // Standard LLM / Image / .llmooc pool load
        const bool ctx_explicit = body.contains("max_ctx") && body["max_ctx"].is_number();
        int max_ctx             = static_cast<int>(body["max_ctx"].as_int(4096));
        const std::string lim_key = req_id.empty() ? std::filesystem::path(raw_path).filename().string() : req_id;
        if (!ctx_explicit) {
            max_ctx = std::max(max_ctx, pl_sp->resolve_for_model(lim_key));
        }

        std::string aerr;
        std::string resolved_path = resolve_llmooc_model_path(raw_path, max_ctx, &aerr);
        if (resolved_path.empty()) {
            res.status = 500;
            res.set_content(make_error_json(aerr.empty() ? "Failed to resolve artifact" : aerr, "server_error"),
                            "application/json");
            return;
        }

        ModelLoadRequest lreq;
        lreq.model_path   = resolved_path;
        lreq.oom_path     = body["oom_path"].as_string();
        lreq.model_id     = req_id;
        lreq.max_ctx      = max_ctx;
        lreq.pin          = body["pin"].as_bool(false);
        lreq.use_mtp      = body["use_mtp"].as_bool(false);
        lreq.n_drafts     = static_cast<int>(body["n_drafts"].as_int(0));
        lreq.kv_cache_dir = kv_sp->cache_dir();
        lreq.apply_use    = body["apply_use"].as_bool(false);
        lreq.ttl_seconds  = static_cast<int>(body["ttl_seconds"].as_int(0));

        std::string model_id;
        bool reused = false;
        std::string err;
        if (!pool.load_model(lreq, model_id, reused, &err)) {
            res.status = 500;
            res.set_content(make_error_json(err.empty() ? "Failed to load model" : err, "server_error"),
                            "application/json");
            return;
        }
        auto entry = pool.resolve_model(model_id);
        std::ostringstream os;
        os << "{\"ok\":true"
           << ",\"model_id\":" << json_quote(model_id)
           << ",\"reused\":" << (reused ? "true" : "false");
        if (entry && entry->model) {
            os << ",\"backend\":" << json_quote(entry->model->backend_name())
               << ",\"arch\":" << json_quote(entry->model->config().arch)
               << ",\"weight_bytes\":" << entry->weight_bytes
               << ",\"cache_bytes\":" << entry->cache_bytes
               << ",\"pinned\":" << (entry->pinned ? "true" : "false")
               << ",\"ttl_seconds\":" << entry->ttl_seconds;
        }
        os << "}";
        res.set_content(os.str(), "application/json");
    });

    // 6. POST /api/v1/models/unload
    svr.Post("/api/v1/models/unload", [&pool, portal_sp](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object()) {
            res.status = 400;
            res.set_content(make_error_json("JSON object required"), "application/json");
            return;
        }
        if (body["all_idle"].as_bool(false)) {
            std::vector<std::string> ids;
            size_t n = pool.unload_all_idle(&ids);
            if (portal_sp->video_cache) {
                std::lock_guard<std::mutex> lk(portal_sp->video_cache->mu);
                if (portal_sp->video_cache->is_loaded()) {
                    ids.push_back(portal_sp->video_cache->model_id);
                    portal_sp->video_cache->unload();
                    ++n;
                }
            }
            if (portal_sp->tts_cache) {
                std::lock_guard<std::mutex> lk(portal_sp->tts_cache->mu);
                if (portal_sp->tts_cache->is_loaded()) {
                    ids.push_back(portal_sp->tts_cache->model_id);
                    portal_sp->tts_cache->unload();
                    ++n;
                }
            }
            std::ostringstream os;
            os << "{\"ok\":true,\"unloaded_count\":" << n << ",\"unloaded_ids\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) os << ",";
                os << json_quote(ids[i]);
            }
            os << "]}";
            res.set_content(os.str(), "application/json");
            return;
        }
        const std::string model_id = body["model_id"].as_string();
        if (model_id.empty()) {
            res.status = 400;
            res.set_content(make_error_json("Provide 'model_id' or 'all_idle': true"), "application/json");
            return;
        }
        // Check cached Video / TTS media pipelines first if not found in LLM pool
        const bool force = body["force"].as_bool(true);
        std::string err;
        if (!pool.unload_model(model_id, force, &err)) {
            bool unloaded_media = false;
            if (portal_sp->video_cache) {
                std::lock_guard<std::mutex> lk(portal_sp->video_cache->mu);
                if (portal_sp->video_cache->is_loaded() && portal_sp->video_cache->model_id == model_id) {
                    portal_sp->video_cache->unload();
                    unloaded_media = true;
                }
            }
            if (!unloaded_media && portal_sp->tts_cache) {
                std::lock_guard<std::mutex> lk(portal_sp->tts_cache->mu);
                if (portal_sp->tts_cache->is_loaded() && portal_sp->tts_cache->model_id == model_id) {
                    portal_sp->tts_cache->unload();
                    unloaded_media = true;
                }
            }
            if (!unloaded_media) {
                res.status = 404;
                res.set_content(make_error_json(err), "application/json");
                return;
            }
        }
        std::ostringstream os;
        os << "{\"ok\":true,\"unloaded_count\":1,\"unloaded_ids\":[" << json_quote(model_id) << "]}";
        res.set_content(os.str(), "application/json");
    });

    // 7. POST /api/v1/models/pin
    svr.Post("/api/v1/models/pin", [&pool](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string model_id = body["model_id"].as_string();
        if (model_id.empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'model_id' is required"), "application/json");
            return;
        }
        const bool pinned = body["pinned"].as_bool(true);
        std::string err;
        if (!pool.set_pin(model_id, pinned, &err)) {
            res.status = 404;
            res.set_content(make_error_json(err), "application/json");
            return;
        }
        std::ostringstream os;
        os << "{\"ok\":true,\"model_id\":" << json_quote(model_id)
           << ",\"pinned\":" << (pinned ? "true" : "false") << "}";
        res.set_content(os.str(), "application/json");
    });

    // 8. POST /api/v1/models/ttl
    svr.Post("/api/v1/models/ttl", [&pool](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string model_id    = body["model_id"].as_string();
        const int         ttl_sec     = static_cast<int>(body["ttl_seconds"].as_int(0));
        const bool        reset_timer = body["reset_timer"].as_bool(true);
        std::string err;
        if (!pool.set_ttl(model_id, ttl_sec, reset_timer, &err)) {
            res.status = 404;
            res.set_content(make_error_json(err), "application/json");
            return;
        }
        std::ostringstream os;
        os << "{\"ok\":true,\"default_ttl_seconds\":" << pool.default_ttl_seconds()
           << ",\"model_id\":" << json_quote(model_id)
           << ",\"ttl_seconds\":" << (ttl_sec > 0 ? ttl_sec : pool.default_ttl_seconds()) << "}";
        res.set_content(os.str(), "application/json");
    });

    // 9. POST /api/v1/sessions/acquire
    svr.Post("/api/v1/sessions/acquire", [&pool](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["model_path"].is_string() || body["model_path"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'model_path' is required"), "application/json");
            return;
        }
        SessionAcquireRequest areq;
        areq.model_path = body["model_path"].as_string();
        areq.oom_path   = body["oom_path"].as_string();
        areq.model_id   = body["model_id"].as_string();
        areq.max_ctx    = static_cast<int>(body["max_ctx"].as_int(4096));
        areq.client_pid = body["client_pid"].as_int(0);
        areq.client_cmd = body["client_cmd"].as_string();
        areq.use_mtp    = body["use_mtp"].as_bool(false);
        areq.n_drafts   = static_cast<int>(body["n_drafts"].as_int(0));
        areq.apply_use  = body["apply_use"].as_bool(false);

        const auto ares = pool.acquire_session(areq);
        if (!ares.ok) {
            res.status = 500;
            res.set_content(make_error_json(ares.error.empty() ? "Failed to acquire model session" : ares.error,
                                            "server_error"),
                            "application/json");
            return;
        }
        std::ostringstream os;
        os << "{\"ok\":true"
           << ",\"session_id\":" << json_quote(ares.session_id)
           << ",\"model_id\":" << json_quote(ares.model_id)
           << ",\"reused\":" << (ares.reused ? "true" : "false")
           << ",\"backend\":" << json_quote(ares.backend)
           << ",\"arch\":" << json_quote(ares.arch)
           << ",\"n_ctx\":" << ares.n_ctx
           << ",\"vocab_size\":" << ares.vocab_size
           << ",\"weight_bytes\":" << ares.weight_bytes
           << ",\"cache_bytes\":" << ares.cache_bytes
           << ",\"ttl_seconds\":" << ares.ttl_seconds
           << ",\"has_mtp\":" << (ares.has_mtp ? "true" : "false")
           << ",\"config_json\":" << json_quote(ares.config_json)
           << "}";
        res.set_content(os.str(), "application/json");
    });

    // 10. POST /api/v1/sessions/release
    svr.Post("/api/v1/sessions/release", [&pool](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string sid = body["session_id"].as_string();
        int rem_leases = 0;
        int ttl_sec    = pool.default_ttl_seconds();
        const bool released = pool.release_session(sid, &rem_leases, &ttl_sec);
        std::ostringstream os;
        os << "{\"ok\":true,\"released\":" << (released ? "true" : "false")
           << ",\"active_leases\":" << rem_leases
           << ",\"ttl_seconds\":" << ttl_sec << "}";
        res.set_content(os.str(), "application/json");
    });

    // 11. POST /api/v1/sessions/generate (streaming SSE + non-streaming)
    svr.Post("/api/v1/sessions/generate", [&pool, kv_sp](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string sid = body["session_id"].as_string();
        auto entry = pool.resolve_session(sid);
        if (!entry || !entry->model) {
            res.status = 404;
            res.set_content(make_error_json("Unknown or expired session_id"), "application/json");
            return;
        }
        const std::string prompt = body["prompt"].as_string();
        const bool        stream = body["stream"].as_bool(false);

        GenerateOptions opts;
        opts.max_new_tokens = std::max(1, static_cast<int>(body["max_new_tokens"].as_int(
            body["max_tokens"].as_int(1024))));
        opts.temperature = static_cast<float>(body["temperature"].as_double(0.0));
        opts.top_p       = static_cast<float>(body["top_p"].as_double(1.0));
        opts.seed        = static_cast<uint64_t>(std::max<int64_t>(0, body["seed"].as_int(0)));
        if (body["stop_sequences"].is_array()) {
            for (const auto& s : body["stop_sequences"].as_array()) {
                if (s.is_string() && !s.as_string().empty()) opts.stop_sequences.push_back(s.as_string());
            }
        }
        merge_stop_sequences(opts.stop_sequences, entry->model->llm_end_flags());

        if (!stream) {
            std::string full_text;
            std::vector<int32_t> tok_ids;
            GenerateStats stats;
            entry->active_inflight.fetch_add(1, std::memory_order_acq_rel);
            auto inflight_dec = std::shared_ptr<void>(nullptr, [entry](void*) {
                int prev = entry->active_inflight.fetch_sub(1, std::memory_order_acq_rel);
                if (prev <= 0) entry->active_inflight.store(0, std::memory_order_release);
            });
            {
                std::lock_guard<std::mutex> lk(entry->exec_mu);
                enforce_kv_policy(*entry->model, kv_sp);
                stats = entry->model->generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t tid) -> bool {
                        full_text += delta;
                        if (tid >= 0) tok_ids.push_back(tid);
                        return true;
                    });
            }
            std::ostringstream os;
            os << "{\"ok\":true,\"text\":" << json_quote(full_text) << ",\"token_ids\":[";
            for (size_t i = 0; i < tok_ids.size(); ++i) {
                if (i > 0) os << ",";
                os << tok_ids[i];
            }
            os << "],\"stats\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"prefill_ms\":" << stats.prefill_ms
               << ",\"decode_ms\":" << stats.decode_ms
               << ",\"finish_reason\":" << json_quote(stats.finish_reason) << "}}";
            res.set_content(os.str(), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [entry, prompt, opts, kv_sp](size_t, httplib::DataSink& sink) {
                entry->active_inflight.fetch_add(1, std::memory_order_acq_rel);
                auto inflight_dec = std::shared_ptr<void>(nullptr, [entry](void*) {
                    int prev = entry->active_inflight.fetch_sub(1, std::memory_order_acq_rel);
                    if (prev <= 0) entry->active_inflight.store(0, std::memory_order_release);
                });
                auto send_ev = [&](const std::string& payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = "data: " + payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };
                GenerateStats stats;
                {
                    std::lock_guard<std::mutex> lk(entry->exec_mu);
                    enforce_kv_policy(*entry->model, kv_sp);
                    stats = entry->model->generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t tid) -> bool {
                            std::ostringstream os;
                            os << "{\"type\":\"token\",\"delta\":" << json_quote(delta)
                               << ",\"token_id\":" << tid << "}";
                            return send_ev(os.str());
                        });
                }
                {
                    std::ostringstream os;
                    os << "{\"type\":\"done\",\"stats\":{\"prompt_tokens\":" << stats.prompt_tokens
                       << ",\"completion_tokens\":" << stats.completion_tokens
                       << ",\"prefill_ms\":" << stats.prefill_ms
                       << ",\"decode_ms\":" << stats.decode_ms
                       << ",\"finish_reason\":" << json_quote(stats.finish_reason) << "}}";
                    send_ev(os.str());
                }
                sink.done();
                return true;
            });
    });

    // 12. POST /api/v1/sessions/forward
    svr.Post("/api/v1/sessions/forward", [&pool](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string sid = body["session_id"].as_string();
        auto entry = pool.resolve_session(sid);
        if (!entry || !entry->model) {
            res.status = 404;
            res.set_content(make_error_json("Unknown or expired session_id"), "application/json");
            return;
        }
        const std::string mode = body["mode"].is_string() ? body["mode"].as_string() : "tokens";

        if (mode == "reset_caches") {
            std::lock_guard<std::mutex> lk(entry->exec_mu);
            entry->model->reset_caches();
            res.set_content("{\"ok\":true}", "application/json");
            return;
        }
        if (mode == "truncate_caches") {
            const int n_past = static_cast<int>(body["n_past"].as_int(0));
            std::lock_guard<std::mutex> lk(entry->exec_mu);
            entry->model->truncate_caches(n_past);
            res.set_content("{\"ok\":true}", "application/json");
            return;
        }
        if (mode == "batch") {
            const int batch_size = static_cast<int>(body["batch_size"].as_int(1));
            std::vector<float> inputs;
            if (!decode_f32_vec_b64(body["inputs_f32_b64"].as_string(), inputs)) {
                res.status = 400;
                res.set_content(make_error_json("Invalid inputs_f32_b64"), "application/json");
                return;
            }
            std::vector<float> logits;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(entry->exec_mu);
                ok = entry->model->forward_batch(inputs, batch_size, logits);
            }
            if (!ok) {
                res.status = 500;
                res.set_content(make_error_json("forward_batch failed", "server_error"), "application/json");
                return;
            }
            std::ostringstream os;
            os << "{\"ok\":true,\"n_logits\":" << logits.size()
               << ",\"logits_f32_b64\":" << json_quote(encode_f32_vec_b64(logits)) << "}";
            res.set_content(os.str(), "application/json");
            return;
        }
        if (mode == "decode_greedy_steps") {
            const int32_t first_token = static_cast<int32_t>(body["first_token"].as_int(0));
            const int     n_past      = static_cast<int>(body["n_past"].as_int(0));
            const int     n_steps     = static_cast<int>(body["n_steps"].as_int(1));
            const bool    stop_on_eos = body["stop_on_eos"].as_bool(true);
            std::vector<int32_t> out_tokens;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(entry->exec_mu);
                ok = entry->model->decode_greedy_steps(first_token, n_past, n_steps, stop_on_eos, out_tokens);
            }
            if (!ok) {
                res.status = 500;
                res.set_content(make_error_json("decode_greedy_steps failed", "server_error"), "application/json");
                return;
            }
            std::ostringstream os;
            os << "{\"ok\":true,\"tokens\":[";
            for (size_t i = 0; i < out_tokens.size(); ++i) {
                if (i > 0) os << ",";
                os << out_tokens[i];
            }
            os << "]}";
            res.set_content(os.str(), "application/json");
            return;
        }

        std::vector<int32_t> tokens;
        if (body["tokens"].is_array()) {
            for (const auto& t : body["tokens"].as_array()) {
                tokens.push_back(static_cast<int32_t>(t.as_int(0)));
            }
        }
        const int n_past = static_cast<int>(body["n_past"].as_int(0));
        if (mode == "greedy") {
            int32_t next_tok = 0;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(entry->exec_mu);
                ok = entry->model->forward_tokens_greedy(tokens, n_past, next_tok);
            }
            if (!ok) {
                res.status = 500;
                res.set_content(make_error_json("forward_tokens_greedy failed", "server_error"), "application/json");
                return;
            }
            std::ostringstream os;
            os << "{\"ok\":true,\"next_token\":" << next_tok << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        // Default: mode == "tokens"
        std::vector<float> logits;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(entry->exec_mu);
            ok = entry->model->forward_tokens(tokens, n_past, logits);
        }
        if (!ok) {
            res.status = 500;
            res.set_content(make_error_json("forward_tokens failed", "server_error"), "application/json");
            return;
        }
        std::ostringstream os;
        os << "{\"ok\":true,\"n_logits\":" << logits.size()
           << ",\"logits_f32_b64\":" << json_quote(encode_f32_vec_b64(logits)) << "}";
        res.set_content(os.str(), "application/json");
    });

    // 13. POST /api/v1/sessions/encode
    svr.Post("/api/v1/sessions/encode", [&pool](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        const std::string sid = body["session_id"].as_string();
        auto entry = pool.resolve_session(sid);
        if (!entry || !entry->model) {
            res.status = 404;
            res.set_content(make_error_json("Unknown or expired session_id"), "application/json");
            return;
        }
        const std::string action = body["action"].is_string() ? body["action"].as_string() : "encode";
        if (action == "decode_token") {
            const int32_t tid = static_cast<int32_t>(body["token_id"].as_int(0));
            String piece;
            {
                std::lock_guard<std::mutex> lk(entry->exec_mu);
                piece = entry->model->decode_token(tid);
            }
            std::ostringstream os;
            os << "{\"ok\":true,\"text\":" << json_quote(piece.c_str()) << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        const std::string text = body["text"].as_string();
        std::vector<int32_t> toks;
        {
            std::lock_guard<std::mutex> lk(entry->exec_mu);
            toks = entry->model->encode(String(text));
        }
        std::ostringstream os;
        os << "{\"ok\":true,\"tokens\":[";
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i > 0) os << ",";
            os << toks[i];
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    // 14. GET /api/v1/arch_presets
    svr.Get("/api/v1/arch_presets", [](const httplib::Request&, httplib::Response& res) {
        std::vector<std::string> arch_dirs;
        std::vector<ArchPresetFile> files;
        std::vector<std::string> embedded;
        ServerModelPool::list_arch_presets(arch_dirs, files, embedded);

        std::ostringstream os;
        os << "{\"arch_dirs\":[";
        for (size_t i = 0; i < arch_dirs.size(); ++i) {
            if (i > 0) os << ",";
            os << json_quote(arch_dirs[i]);
        }
        os << "],\"files\":[";
        for (size_t i = 0; i < files.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"name\":" << json_quote(files[i].name)
               << ",\"path\":" << json_quote(files[i].path)
               << ",\"source\":" << json_quote(files[i].source) << "}";
        }
        os << "],\"embedded\":[";
        for (size_t i = 0; i < embedded.size(); ++i) {
            if (i > 0) os << ",";
            os << json_quote(embedded[i]);
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });
}

bool detect_dedicated_video_bundle(const std::string&          model_arg,
                                   DedicatedVideoServerConfig& out_cfg,
                                   std::string*                out_err) {
    namespace fs = std::filesystem;
    out_cfg = DedicatedVideoServerConfig{};
    if (model_arg.empty()) return false;

    std::error_code ec;
    fs::path p(model_arg);
    if (!fs::exists(p, ec)) return false;

    auto find_first_st = [](const fs::path& dir, const std::string& must_contain = "",
                            const std::string& must_not_contain = "") -> std::string {
        std::error_code lec;
        if (!fs::is_directory(dir, lec)) return {};
        std::vector<std::string> cands;
        for (const auto& entry : fs::directory_iterator(dir, lec)) {
            if (!entry.is_regular_file(lec)) continue;
            const std::string fn = entry.path().filename().string();
            const std::string low = to_lower_ascii_str(fn);
            if (low.size() < 12 || low.compare(low.size() - 12, 12, ".safetensors") != 0) continue;
            if (!must_contain.empty() && low.find(must_contain) == std::string::npos) continue;
            if (!must_not_contain.empty() && low.find(must_not_contain) != std::string::npos) continue;
            cands.push_back(entry.path().string());
        }
        std::sort(cands.begin(), cands.end());
        return cands.empty() ? std::string() : cands.front();
    };

    fs::path root_dir;
    std::string explicit_dit;
    if (fs::is_directory(p, ec)) {
        root_dir = fs::weakly_canonical(p, ec);
    } else if (fs::is_regular_file(p, ec)) {
        const std::string low = to_lower_ascii_str(p.filename().string());
        if (low.find("ltx-2.5") != std::string::npos || low.find("ltx2_5") != std::string::npos ||
            low.find("minimax_h3") != std::string::npos || low.find("minimax-h3") != std::string::npos) {
            explicit_dit = fs::weakly_canonical(p, ec).string();
            fs::path par = fs::weakly_canonical(p, ec).parent_path();
            if (to_lower_ascii_str(par.filename().string()) == "diffusion_models") {
                root_dir = par.parent_path();
            } else {
                root_dir = par;
            }
        } else {
            return false;
        }
    } else {
        return false;
    }

    // 1. Check LTX-2.5 bundle
    std::string ltx_dit = (!explicit_dit.empty() &&
                           (to_lower_ascii_str(explicit_dit).find("ltx-2.5") != std::string::npos ||
                            to_lower_ascii_str(explicit_dit).find("ltx2_5") != std::string::npos))
                              ? explicit_dit
                              : find_first_st(root_dir / "diffusion_models", "ltx-2.5");
    if (ltx_dit.empty() && explicit_dit.empty()) {
        ltx_dit = find_first_st(root_dir / "diffusion_models", "ltx2");
    }
    if (!ltx_dit.empty()) {
        out_cfg.engine            = "ltx-2.5";
        out_cfg.model_id          = "ltx-2.5";
        out_cfg.root_dir          = root_dir.string();
        out_cfg.dit_path          = ltx_dit;
        out_cfg.text_encoder_path = find_first_st(root_dir / "text_encoders", "gemma");
        if (out_cfg.text_encoder_path.empty()) out_cfg.text_encoder_path = find_first_st(root_dir / "text_encoders");
        out_cfg.video_vae_path    = find_first_st(root_dir / "vae", "video");
        if (out_cfg.video_vae_path.empty()) out_cfg.video_vae_path = find_first_st(root_dir / "vae", "", "audio");
        out_cfg.audio_vae_path    = find_first_st(root_dir / "vae", "audio");
        out_cfg.upsampler_path    = find_first_st(root_dir / "latent_upscale_models");
        return true;
    }

    // 2. Check MiniMax-H3 bundle
    std::string h3_dit = (!explicit_dit.empty() &&
                          (to_lower_ascii_str(explicit_dit).find("minimax_h3") != std::string::npos ||
                           to_lower_ascii_str(explicit_dit).find("minimax-h3") != std::string::npos))
                             ? explicit_dit
                             : find_first_st(root_dir / "diffusion_models", "minimax_h3");
    if (!h3_dit.empty()) {
        out_cfg.engine            = "minimax-h3";
        out_cfg.model_id          = "minimax-h3";
        out_cfg.root_dir          = root_dir.string();
        out_cfg.dit_path          = h3_dit;
        out_cfg.lora_path         = find_first_st(root_dir / "loras", "turbo");
        if (out_cfg.lora_path.empty()) out_cfg.lora_path = find_first_st(root_dir / "loras");
        out_cfg.lora_strength     = 1.0f;
        out_cfg.text_encoder_path = find_first_st(root_dir / "text_encoders", "qwen");
        if (out_cfg.text_encoder_path.empty()) out_cfg.text_encoder_path = find_first_st(root_dir / "text_encoders");
        out_cfg.video_vae_path    = find_first_st(root_dir / "vae", "video");
        if (out_cfg.video_vae_path.empty()) out_cfg.video_vae_path = find_first_st(root_dir / "vae", "", "audio");
        out_cfg.audio_vae_path    = find_first_st(root_dir / "vae", "audio");
        return true;
    }

    if (out_err) *out_err = "Not a recognized LTX-2.5 or MiniMax-H3 video model bundle: " + model_arg;
    return false;
}

} // namespace llmoo
