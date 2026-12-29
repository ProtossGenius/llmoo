#pragma once

#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/model/model.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::media {

#define LLMOO_HAS_OUTETTS_PIPELINE 1

// ============================================================================
// Persistent Speaker Voice Profile (Same-Character Consistency / Cloning / Gacha)
// ============================================================================
struct SpeakerWordEntry {
    std::string          word;          // lowercase ASCII / pinyin word matching OuteTTS-0.3 text processor
    float                duration = 0.0f; // seconds (quantized to 0.01s -> <|t_X.XX|>)
    std::vector<int32_t> codes;         // WavTokenizer-Large-75 discrete codes in [0..4095]
};

struct SpeakerProfile {
    int                           version = 1;
    std::string                   profile_id;            // e.g. "linxuan", "yanqingcheng", "cloned_...", "gacha_..."
    std::string                   name;                  // display name
    std::string                   description;           // voice description / prompt
    std::string                   gender = "male";       // "male" | "female"
    std::string                   voice_characteristic;  // optional OuteTTS voice characteristic tag
    std::string                   ref_text;              // reference transcript matching `words`
    std::vector<SpeakerWordEntry> words;                 // WavTokenizer-75 word-aligned code prompt
    float                         pitch_semitones      = 0.0f;    // post-vocoder pitch shift ([-6, +6])
    float                         formant_shift        = 1.0f;    // vocal-tract spectral tilt ([0.82, 1.22])
    float                         speaking_rate        = 1.0f;    // cadence multiplier ([0.7, 1.4])
    float                         energy_scale         = 1.0f;    // output RMS gain ([0.5, 1.6])
    float                         default_temperature  = 0.35f;   // recommended LLM sampling temperature
    uint64_t                      seed                 = 42;      // deterministic profile seed
    float                         f0_mean_hz           = 150.0f;  // analyzed/target mean pitch (Hz)
    float                         spectral_centroid_hz = 1600.0f; // analyzed/target spectral centroid (Hz)

    std::string to_json() const;
    static bool from_json(const std::string& json_str, SpeakerProfile& out, std::string* out_err = nullptr);
    bool        save_file(const std::string& path, std::string* out_err = nullptr) const;
    static bool load_file(const std::string& path, SpeakerProfile& out, std::string* out_err = nullptr);

    // Built-in diverse Chinese drama voice presets (8 characters + OpenAI voice aliases)
    static std::vector<std::string> builtin_preset_names();
    static bool                     get_builtin_preset(const std::string& name, SpeakerProfile& out);
};

// ============================================================================
// Zero-Dep Native C++ WavTokenizer-Large-75 Neural Vocoder Decoder
//
// Architecture (exact match to WavTokenizer-Large-75-F16.gguf):
//   token_embd [512, 4096] -> conv1d (k=7, 512->768)
//   -> PosNet (6 layers: ResNet x2, Full Self-Attn, ResNet x2, GroupNorm32)
//   -> LayerNorm (token_embd_norm)
//   -> 12x ConvNeXt1D (DWConv k=7 + LayerNorm + PW1 768->2304 + GELU + PW2 2304->768 + gamma + resid)
//   -> LayerNorm (output_norm) -> Linear (768 -> 1282 = 2 * (n_fft / 2 + 1))
//   -> ISTFTHead (n_fft=1280, hop=320, periodic Hann, padding="same") -> 24 kHz mono PCM float32
// Multi-threaded via llmoo::CpuThreadPool.
// ============================================================================
class WavTokenizerDecoder {
public:
    static constexpr int kSampleRate  = 24000;
    static constexpr int kVocabSize   = 4096;
    static constexpr int kDefaultNfft = 1280;
    static constexpr int kDefaultHop  = 320;

    bool load(const std::string& gguf_path, std::string* out_err = nullptr);
    void unload();
    bool is_loaded() const noexcept { return loaded_; }

    // Initialize tiny deterministic synthetic weights for fast unit tests (no 125 MB GGUF needed)
    bool init_synthetic(int      vocab_size = 64,
                        int      feat_dim   = 16,
                        int      hidden_dim = 32,
                        int      ff_dim     = 64,
                        int      n_posnet   = 6,
                        int      n_convnext = 2,
                        int      n_groups   = 4,
                        int      n_fft      = 64,
                        int      hop_len    = 16,
                        uint64_t seed       = 42);

    // Decode discrete audio codes [0..vocab_size-1] -> 24 kHz mono float32 waveform
    bool decode_codes(const std::vector<int32_t>& codes,
                      std::vector<float>&         out_pcm,
                      std::string*                out_err = nullptr) const;

    // Exact ISTFT with periodic Hann window & "same" padding (matches WavTokenizer ISTFTHead)
    static std::vector<float> istft_same_hann(const std::vector<float>& spec_mag_phase,
                                              int                       n_frames,
                                              int                       n_fft,
                                              int                       hop_length);

    int sample_rate() const noexcept { return sample_rate_; }
    int vocab_size()  const noexcept { return vocab_size_; }
    int hop_length()  const noexcept { return hop_length_; }
    int n_fft()       const noexcept { return n_fft_; }

private:
    struct PosNetResLayer {
        std::vector<float> norm1_w, norm1_b;
        std::vector<float> conv1_w, conv1_b; // [C_out, C_in, 3]
        std::vector<float> norm2_w, norm2_b;
        std::vector<float> conv2_w, conv2_b; // [C_out, C_in, 3]
    };
    struct PosNetAttnLayer {
        std::vector<float> norm_w, norm_b;
        std::vector<float> q_w, q_b; // [C, C]
        std::vector<float> k_w, k_b; // [C, C]
        std::vector<float> v_w, v_b; // [C, C]
        std::vector<float> o_w, o_b; // [C, C]
    };
    struct ConvNeXtLayer {
        std::vector<float> dw_w, dw_b;     // [C, 7], [C]
        std::vector<float> norm_w, norm_b; // [C]
        std::vector<float> pw1_w, pw1_b;   // [FF, C], [FF]
        std::vector<float> pw2_w, pw2_b;   // [C, FF], [C]
        std::vector<float> gamma;          // [C]
    };

    bool  loaded_      = false;
    int   sample_rate_ = kSampleRate;
    int   vocab_size_  = kVocabSize;
    int   feat_dim_    = 512;
    int   hidden_dim_  = 768;
    int   ff_dim_      = 2304;
    int   n_posnet_    = 6;
    int   n_convnext_  = 12;
    int   n_groups_    = 32;
    int   n_fft_       = kDefaultNfft;
    int   hop_length_  = kDefaultHop;
    float ln_eps_      = 1e-6f;
    float gn_eps_      = 1e-6f;

    std::vector<float>         token_embd_; // [vocab_size, feat_dim]
    std::vector<float>         conv1d_w_;   // [hidden_dim, feat_dim, 7]
    std::vector<float>         conv1d_b_;   // [hidden_dim]
    PosNetResLayer             posnet_res_[4]; // layers 0, 1, 3, 4
    PosNetAttnLayer            posnet_attn_;   // layer 2
    std::vector<float>         posnet_out_norm_w_, posnet_out_norm_b_; // layer 5
    std::vector<float>         tok_norm_w_, tok_norm_b_;
    std::vector<ConvNeXtLayer> convnext_;
    std::vector<float>         out_norm_w_, out_norm_b_;
    std::vector<float>         out_w_, out_b_; // [n_fft+2, hidden_dim], [n_fft+2]
};

// ============================================================================
// High-Level llmoo-Powered Multi-Family LLM-Codec TTS Pipeline
// (OuteTTS / CosyVoice2 / Spark-TTS / Llasa / Orpheus-TTS / Fish-Speech)
// ============================================================================
enum class LlmTtsFamily : uint8_t {
    OuteTts = 0, // outetts / llama_tts (WavTokenizer-75 <|0|>..<|4095|>)
    CosyVoice2,  // cosyvoice2 / cosyvoice (Qwen2.5 + FSQ 6561 speech tokens)
    SparkTts,    // spark_tts (Qwen2.5 + BiCodec global & semantic tokens)
    Llasa,       // llasa (Llama-3.2 + X-Codec2 single-layer VQ tokens)
    OrpheusTts,  // orpheus_tts (Llama-3.2 + 24 kHz SNAC 7-token hierarchical frames)
    FishSpeech,  // fish_speech / indextts (Qwen3/Llama DualAR + VQGAN/FireflyGAN semantic tokens)
};

struct TtsSynthesisRequest {
    std::string    text;
    SpeakerProfile speaker;                 // persistent character voice profile
    bool           use_speaker_profile = true;
    float          temperature         = 0.35f;
    int            top_k               = 40;
    float          top_p               = 0.90f;
    float          repetition_penalty  = 1.10f;
    uint64_t       seed                = 42;
    int            max_audio_tokens    = 1500; // up to ~20s @ 75 tok/s
    float          speed               = 1.0f; // extra speaking speed multiplier
};

struct TtsSynthesisStats {
    int         prompt_tokens       = 0;
    int         generated_tokens    = 0;
    int         audio_codes_count   = 0;
    double      llm_prefill_ms      = 0.0;
    double      llm_decode_ms       = 0.0;
    double      vocoder_ms          = 0.0;
    double      postprocess_ms      = 0.0;
    double      total_ms            = 0.0;
    double      audio_duration_sec  = 0.0;
    double      rtf                 = 0.0; // real-time factor = total_ms / (audio_duration_sec * 1000)
    float       rms                 = 0.0f;
    float       peak                = 0.0f;
    std::string backend_name;
    bool        used_neural_llm     = false;
    bool        used_neural_vocoder = false;
    std::string llm_arch;
};

struct TtsSynthesisResult {
    std::vector<float>   pcm;          // 24 kHz mono float32 [-1, 1]
    int                  sample_rate = WavTokenizerDecoder::kSampleRate;
    std::string          wav_bytes;    // RIFF/WAVE PCM16 encoded bytes
    std::vector<int32_t> audio_codes;  // discrete WavTokenizer codes [0..4095]
    TtsSynthesisStats    stats;
};

class OuteTtsPipeline {
public:
    OuteTtsPipeline();
    ~OuteTtsPipeline();

    // Load LLM-Codec TTS GGUF/Safetensors (OuteTTS / CosyVoice2 / Spark-TTS / Llasa / Orpheus-TTS / Fish-Speech)
    bool init_llm(const std::string& gguf_path,
                  int                max_ctx           = 4096,
                  const std::string& preferred_backend = "",
                  std::string*       out_err           = nullptr);

    // Attach an already-initialized llmoo::Model (supports synthetic init_empty & in-memory LLM-TTS models)
    bool init_llm_from_model(std::unique_ptr<Model> preloaded_model,
                             std::string*           out_err = nullptr);

    // Load WavTokenizer-Large-75-F16.gguf native C++ neural vocoder
    bool init_vocoder(const std::string& wavtokenizer_gguf_path,
                      std::string*       out_err = nullptr);

    // Optional explicit codec plugin overrides (plugin_id or path to .so/.dylib)
    void set_encoder_plugin(const std::string& plugin_id_or_path) { encoder_plugin_override_ = plugin_id_or_path; }
    void set_decoder_plugin(const std::string& plugin_id_or_path) { decoder_plugin_override_ = plugin_id_or_path; }
    const std::string& resolved_encoder_plugin_id() const noexcept { return resolved_encoder_plugin_id_; }
    const std::string& resolved_decoder_plugin_id() const noexcept { return resolved_decoder_plugin_id_; }

    bool         is_llm_loaded()     const noexcept { return llm_loaded_; }
    bool         is_vocoder_loaded() const noexcept { return vocoder_.is_loaded(); }
    std::string  backend_name()      const;
    std::string  llm_arch()          const;
    LlmTtsFamily llm_family()        const noexcept { return family_; }

    // Architecture recognition for OuteTTS & 2025-2026 LLM-Codec TTS foundation models
    static bool                     is_supported_llm_tts_arch(const std::string& arch) noexcept;
    static LlmTtsFamily             classify_llm_tts_family(const std::string& arch) noexcept;
    static const char*              llm_tts_family_name(LlmTtsFamily family) noexcept;
    static std::vector<std::string> supported_llm_tts_archs();

    // Full neural synthesis: Text + SpeakerProfile -> OuteTTS LLM audio tokens -> WavTokenizer -> 24 kHz WAV
    bool synthesize(const TtsSynthesisRequest& req,
                    TtsSynthesisResult&        out_result,
                    std::string*               out_err = nullptr);

    // Text normalization matching OuteTTS-0.3 v2 (CJK Hanzi -> lowercase ASCII Pinyin + punctuation tokens)
    struct ProcessedWord {
        std::string              word;
        std::vector<std::string> before_punct;
        std::vector<std::string> after_punct;
    };
    static std::string                romanize_cjk_to_ascii(const std::string& utf8_text);
    static std::vector<ProcessedWord> process_text(const std::string& utf8_text);

    // Persistent SpeakerProfile creation from WAV audio & prompt-driven voice gacha
    static bool extract_speaker_profile_from_wav(const std::string& wav_bytes,
                                                 SpeakerProfile&    out_profile,
                                                 const std::string& profile_name = "cloned_voice",
                                                 std::string*       out_err      = nullptr);
    static bool extract_speaker_profile_from_wav_file(const std::string& wav_path,
                                                      SpeakerProfile&    out_profile,
                                                      const std::string& profile_name = "cloned_voice",
                                                      std::string*       out_err      = nullptr);

    static SpeakerProfile sample_speaker_profile_from_prompt(const std::string& voice_desc,
                                                             uint64_t           seed        = 42,
                                                             float              temperature = 0.7f);

    // Duration-preserving pitch & vocal-tract formant shaping over 24 kHz mono float32 PCM
    static std::vector<float> apply_vocal_shaping(const std::vector<float>& pcm,
                                                  int                       sample_rate,
                                                  float                     pitch_semitones,
                                                  float                     formant_shift,
                                                  float                     energy_scale);

    // Runaway-tail token cap & trailing low-energy silence/hiss trimmer
    static int  compute_effective_max_audio_tokens(int req_max_audio_tokens,
                                                   int n_words_or_chars) noexcept;
    static bool trim_trailing_low_energy_tail(std::vector<float>& pcm,
                                              int                 sample_rate,
                                              float               rms_thresh  = 0.012f,
                                              int                 min_tail_ms = 220,
                                              int                 fade_out_ms = 100);

    WavTokenizerDecoder&       vocoder()       noexcept { return vocoder_; }
    const WavTokenizerDecoder& vocoder() const noexcept { return vocoder_; }

private:
    struct TokenIds {
        int32_t bos                    = -1;
        int32_t eos                    = -1;
        int32_t text_start             = -1;
        int32_t text_end               = -1;
        int32_t audio_start            = -1;
        int32_t audio_end              = -1;
        int32_t space                  = -1;
        int32_t vc_start               = -1;
        int32_t vc_end                 = -1;
        int32_t code_base              = -1; // <|0|> / <|s_0|> / <|bicodec_semantic_0|> / <custom_token_10> / <|semantic:0|>
        int32_t code_count             = 0;  // 4096..65536
        int32_t time_base              = -1; // <|t_0.00|>
        int32_t time_count             = 0;  // 1001
        int32_t global_start           = -1; // Spark-TTS <|start_global_token|>
        int32_t global_end             = -1; // Spark-TTS <|end_global_token|>
        int32_t global_code_base       = -1; // Spark-TTS <|bicodec_global_0|>
        int32_t global_code_count      = 0;  // 4096
        int32_t turn_end               = -1; // Orpheus <|eot_id|> / <|im_end|>
        int32_t ai_turn_start          = -1; // Orpheus <custom_token_5>
        int     snac_subframes         = 1;  // 7 for Orpheus 24 kHz SNAC, 1 otherwise
        int     subframe_codebook_size = 4096;
        bool    constrain_speech_tokens = false;
        bool    has_named_special_tokens = false;
        std::unordered_map<std::string, int32_t> punct;
    };

    bool                 resolve_special_tokens(std::string* out_err);
    std::vector<int32_t> build_prompt_tokens(const std::string&    text,
                                             const SpeakerProfile* speaker) const;
    int32_t              sample_logits(std::vector<float>&         logits,
                                       const std::vector<int32_t>& recent_tokens,
                                       float                       temperature,
                                       int                         top_k,
                                       float                       top_p,
                                       float                       repetition_penalty,
                                       uint64_t&                   rng_state) const;

    std::unique_ptr<Model> llm_;
    bool                   llm_loaded_ = false;
    LlmTtsFamily           family_     = LlmTtsFamily::OuteTts;
    TokenIds               tids_;
    WavTokenizerDecoder    vocoder_;
    std::string            vocoder_path_;
    std::string            encoder_plugin_override_;
    std::string            decoder_plugin_override_;
    std::string            resolved_encoder_plugin_id_;
    std::string            resolved_decoder_plugin_id_;
};

} // namespace llmoo::media
