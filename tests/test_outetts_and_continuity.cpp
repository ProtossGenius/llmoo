#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/media/image_io.hpp"
#include "llmoo/media/outetts_pipeline.hpp"
#include "llmoo/model/video_pipeline.hpp"

#ifdef LLMOO_HAS_HTTP_SERVER
#include "llmoo/core/json.hpp"
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"
#include <thread>
#endif

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

double frame_stddev(const std::vector<uint8_t>& rgb) {
    if (rgb.empty()) return 0.0;
    double sum = 0.0;
    for (uint8_t v : rgb) sum += static_cast<double>(v);
    const double mean = sum / static_cast<double>(rgb.size());
    double var = 0.0;
    for (uint8_t v : rgb) {
        const double d = static_cast<double>(v) - mean;
        var += d * d;
    }
    return std::sqrt(var / static_cast<double>(rgb.size()));
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

llmoo::ModelConfig make_tiny_wan_cfg() {
    llmoo::ModelConfig cfg;
    cfg.arch = "wan_t2v";
    cfg.set("n_embd", 32);
    cfg.set("n_layer", 1);
    cfg.set("n_head", 2);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 64);
    cfg.set("patch_in_dim", 64);
    cfg.set("patch_out_dim", 64);
    cfg.set("time_dim", 32);
    cfg.set("text_dim", 32);
    cfg.set("rope_base", 10000.0);
    return cfg;
}

llmoo::ModelConfig make_tiny_ltx_cfg() {
    llmoo::ModelConfig cfg;
    cfg.arch = "ltx_video";
    cfg.set("n_embd", 32);
    cfg.set("n_layer", 1);
    cfg.set("n_head", 2);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 64);
    cfg.set("patch_in_dim", 128);
    cfg.set("patch_out_dim", 128);
    cfg.set("time_dim", 32);
    cfg.set("text_dim", 32);
    cfg.set("rope_base", 10000.0);
    return cfg;
}

// Direct double-precision naive IDFT reference for ISTFTHead validation
std::vector<float> reference_istft_same_hann(const std::vector<float>& spec,
                                             int n_frames, int n_fft, int hop_length) {
    const int n_bins      = n_fft / 2 + 1;
    const int frame_vals  = 2 * n_bins;
    const int pad         = (n_fft - hop_length) / 2;
    const int output_size = (n_frames - 1) * hop_length + n_fft;

    std::vector<double> win(static_cast<size_t>(n_fft));
    for (int n = 0; n < n_fft; ++n) {
        win[static_cast<size_t>(n)] = 0.5 * (1.0 - std::cos(2.0 * kPi * n / n_fft));
    }

    std::vector<double> y(static_cast<size_t>(output_size), 0.0);
    std::vector<double> env(static_cast<size_t>(output_size), 0.0);

    for (int t = 0; t < n_frames; ++t) {
        const float* src = spec.data() + static_cast<size_t>(t) * static_cast<size_t>(frame_vals);
        std::vector<double> re(static_cast<size_t>(n_bins)), im(static_cast<size_t>(n_bins));
        for (int k = 0; k < n_bins; ++k) {
            double m = std::min(100.0, std::exp(std::min(static_cast<double>(src[k]), 20.0)));
            double p = static_cast<double>(src[n_bins + k]);
            re[static_cast<size_t>(k)] = m * std::cos(p);
            im[static_cast<size_t>(k)] = m * std::sin(p);
        }
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hop_length);
        for (int n = 0; n < n_fft; ++n) {
            double acc = re[0] + ((n & 1) ? -re[n_bins - 1] : re[n_bins - 1]);
            for (int k = 1; k < n_bins - 1; ++k) {
                const double ang = 2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(n_fft);
                acc += 2.0 * (re[static_cast<size_t>(k)] * std::cos(ang) - im[static_cast<size_t>(k)] * std::sin(ang));
            }
            const double td = acc / static_cast<double>(n_fft);
            const double w  = win[static_cast<size_t>(n)];
            y[base + static_cast<size_t>(n)]   += td * w;
            env[base + static_cast<size_t>(n)] += w * w;
        }
    }

    const int trimmed = output_size - 2 * pad;
    std::vector<float> out(static_cast<size_t>(trimmed));
    for (int i = 0; i < trimmed; ++i) {
        out[static_cast<size_t>(i)] = static_cast<float>(y[static_cast<size_t>(i + pad)] / env[static_cast<size_t>(i + pad)]);
    }
    return out;
}

std::string make_synthetic_tone_wav(float f0_hz, float bright_ratio, int sample_rate = 24000, float dur_sec = 0.8f) {
    const int n = static_cast<int>(sample_rate * dur_sec);
    std::vector<float> pcm(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        const double t   = static_cast<double>(i) / static_cast<double>(sample_rate);
        const double env = 0.55 + 0.45 * std::sin(2.0 * kPi * 4.0 * t); // 4 Hz syllable modulation
        double sig = 0.55 * std::sin(2.0 * kPi * f0_hz * t)
                   + 0.25 * std::sin(2.0 * kPi * (2.0 * f0_hz) * t)
                   + 0.15 * bright_ratio * std::sin(2.0 * kPi * (f0_hz * 8.0) * t)
                   + 0.10 * bright_ratio * std::sin(2.0 * kPi * (f0_hz * 14.0) * t);
        pcm[static_cast<size_t>(i)] = static_cast<float>(std::clamp(0.45 * env * sig, -0.95, 0.95));
    }
    return llmoo::media::write_wav_pcm16(pcm, sample_rate);
}

} // namespace

// ============================================================================
// Part A: Mathematical First/Last-Frame Boundary-Latent Continuity Tests
// ============================================================================

TEST(ContinuityAndOuteTtsTest, ShotToShotBoundaryLatentL2ContinuityWan21AndLtx) {
    // Test both Wan2.1 (4x8x8, 16ch) and LTX-Video (8x32x32, 128ch)
    for (bool is_ltx : {false, true}) {
        llmoo::VideoPipeline pipe(is_ltx ? llmoo::VideoArchSpec::ltx_video()
                                         : llmoo::VideoArchSpec::wan21_t2v());
        std::string err;
        ASSERT_TRUE(pipe.init_dit_synthetic(is_ltx ? make_tiny_ltx_cfg() : make_tiny_wan_cfg(),
                                            101, "cpu", &err)) << err;

        // Shot k
        llmoo::VideoGenerationRequest req_k;
        req_k.prompt = "Hero standing atop misty mountain peak, golden dawn light";
        req_k.width  = is_ltx ? 64 : 32;
        req_k.height = is_ltx ? 64 : 32;
        req_k.frames = is_ltx ? 17 : 9; // T_lat = 3
        req_k.steps  = 5;
        req_k.cfg_scale = 1.0f;
        req_k.teacache_threshold = 0.0f;
        req_k.seed   = 11;

        llmoo::VideoGenerationResult res_k;
        ASSERT_TRUE(pipe.generate(req_k, res_k, &err)) << err;
        ASSERT_EQ(res_k.latent_t, 3);
        ASSERT_FALSE(res_k.first_latent_slice.empty());
        ASSERT_FALSE(res_k.last_latent_slice.empty());
        EXPECT_TRUE(all_finite(res_k.first_latent_slice));
        EXPECT_TRUE(all_finite(res_k.last_latent_slice));
        ASSERT_FALSE(res_k.frames_rgb.empty());
        EXPECT_GT(frame_stddev(res_k.frames_rgb.front()), 1.0);
        EXPECT_GT(frame_stddev(res_k.frames_rgb.back()), 1.0);

        // Shot k+1 pinned to Shot k's tail latent
        llmoo::VideoGenerationRequest req_next = req_k;
        req_next.prompt            = "Hero strides through grand hall doorway, dramatic camera push";
        req_next.seed              = 22;
        req_next.init_first_latent = res_k.last_latent_slice;
        req_next.boundary_lock_strength    = 0.92f;
        req_next.boundary_feather_strength = 0.25f;

        llmoo::VideoGenerationResult res_next;
        ASSERT_TRUE(pipe.generate(req_next, res_next, &err)) << err;
        EXPECT_TRUE(res_next.stats.used_first_latent_lock);
        EXPECT_FALSE(res_next.stats.used_last_latent_lock);
        EXPECT_TRUE(all_finite(res_next.first_latent_slice));
        EXPECT_TRUE(all_finite(res_next.last_latent_slice));

        const double boundary_l2 = llmoo::VideoPipeline::latent_l2_distance(
            res_k.last_latent_slice, res_next.first_latent_slice);
        EXPECT_LT(boundary_l2, 1e-4) << "arch=" << (is_ltx ? "ltx" : "wan21");

        // Ensure Shot k+1 evolved away from Shot k's tail by its own end frame
        const double motion_l2 = llmoo::VideoPipeline::latent_l2_distance(
            res_next.first_latent_slice, res_next.last_latent_slice);
        EXPECT_GT(motion_l2, 1e-2);
        EXPECT_GT(frame_stddev(res_next.frames_rgb.front()), 1.0);
        EXPECT_GT(frame_stddev(res_next.frames_rgb.back()), 1.0);
    }
}

TEST(ContinuityAndOuteTtsTest, KeepEndsMiddleShotRegenerationPinsBothBoundaries) {
    llmoo::VideoPipeline pipe(llmoo::VideoArchSpec::ltx_video());
    std::string err;
    ASSERT_TRUE(pipe.init_dit_synthetic(make_tiny_ltx_cfg(), 202, "cpu", &err)) << err;

    llmoo::VideoGenerationRequest base;
    base.width  = 64;
    base.height = 64;
    base.frames = 17; // T_lat = 3
    base.steps  = 6;
    base.cfg_scale = 1.0f;
    base.teacache_threshold = 0.15f; // verify TeaCache + boundary locking coexist cleanly

    base.prompt = "Shot 1 before middle clip";
    base.seed   = 101;
    llmoo::VideoGenerationResult shot1;
    ASSERT_TRUE(pipe.generate(base, shot1, &err)) << err;

    base.prompt = "Shot 3 after middle clip";
    base.seed   = 303;
    llmoo::VideoGenerationResult shot3;
    ASSERT_TRUE(pipe.generate(base, shot3, &err)) << err;

    // Middle shot regenerated in "keep_ends" mode pinning BOTH head (shot1.tail) & tail (shot3.head)
    llmoo::VideoGenerationRequest mid = base;
    mid.prompt            = "Shot 2 middle action bridging shot 1 and shot 3 seamlessly";
    mid.seed              = 202;
    mid.init_first_latent = shot1.last_latent_slice;
    mid.init_last_latent  = shot3.first_latent_slice;
    mid.boundary_lock_strength    = 0.92f;
    mid.boundary_feather_strength = 0.25f;

    llmoo::VideoGenerationResult shot2;
    ASSERT_TRUE(pipe.generate(mid, shot2, &err)) << err;
    EXPECT_TRUE(shot2.stats.used_first_latent_lock);
    EXPECT_TRUE(shot2.stats.used_last_latent_lock);
    EXPECT_TRUE(all_finite(shot2.first_latent_slice));
    EXPECT_TRUE(all_finite(shot2.last_latent_slice));

    EXPECT_LT(llmoo::VideoPipeline::latent_l2_distance(shot1.last_latent_slice, shot2.first_latent_slice), 1e-4);
    EXPECT_LT(llmoo::VideoPipeline::latent_l2_distance(shot2.last_latent_slice, shot3.first_latent_slice), 1e-4);
    EXPECT_GT(frame_stddev(shot2.frames_rgb[shot2.frames_rgb.size() / 2]), 1.0);
}

TEST(ContinuityAndOuteTtsTest, LatentFilePersistenceAndRgbPngFallbackProjector) {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "llmoo_continuity_test";
    std::filesystem::create_directories(tmp_dir);

    // 1. .lat binary file round-trip
    std::vector<float> orig(2 * 2 * 16);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = std::sin(static_cast<float>(i) * 0.37f);
    const std::string lat_path = (tmp_dir / "tail.lat").string();
    std::string err;
    ASSERT_TRUE(llmoo::VideoPipeline::save_latent_slice_file(lat_path, orig, 2, 2, 16, &err)) << err;

    std::vector<float> loaded;
    int lh = 0, lw = 0, lc = 0;
    ASSERT_TRUE(llmoo::VideoPipeline::load_latent_slice_file(lat_path, loaded, &lh, &lw, &lc, &err)) << err;
    EXPECT_EQ(lh, 2);
    EXPECT_EQ(lw, 2);
    EXPECT_EQ(lc, 16);
    EXPECT_LT(llmoo::VideoPipeline::latent_l2_distance(orig, loaded), 1e-6);

    // 2. Stored PNG -> load_rgb_image_file -> encode_rgb_frame_to_latent_approx -> VideoPipeline
    const int W = 32, H = 32;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = (static_cast<size_t>(y) * W + x) * 3;
            rgb[idx + 0] = static_cast<uint8_t>((x * 255) / (W - 1));
            rgb[idx + 1] = static_cast<uint8_t>((y * 255) / (H - 1));
            rgb[idx + 2] = static_cast<uint8_t>(255 - ((x + y) * 127) / (W + H - 2));
        }
    }
    const std::string png_bytes = llmoo::media::encode_rgb_png(rgb, W, H);
    const std::string png_path  = (tmp_dir / "anchor.png").string();
    {
        std::ofstream ofs(png_path, std::ios::binary);
        ofs.write(png_bytes.data(), static_cast<std::streamsize>(png_bytes.size()));
    }
    std::vector<uint8_t> dec_rgb;
    int dw = 0, dh = 0;
    ASSERT_TRUE(llmoo::VideoPipeline::load_rgb_image_file(png_path, dec_rgb, dw, dh, &err)) << err;
    EXPECT_EQ(dw, W);
    EXPECT_EQ(dh, H);
    EXPECT_EQ(dec_rgb, rgb);

    auto approx_lat = llmoo::VideoPipeline::encode_rgb_frame_to_latent_approx(dec_rgb, dw, dh, 2, 2, 128);
    EXPECT_EQ(approx_lat.size(), 2u * 2u * 128u);
    EXPECT_TRUE(all_finite(approx_lat));

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

// ============================================================================
// Part B: WavTokenizer ISTFT, Neural Vocoder, CJK Pinyin & SpeakerProfile Tests
// ============================================================================

TEST(ContinuityAndOuteTtsTest, IstftMixedRadixExactnessMatchesReferenceDft) {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    // Verify BOTH power-of-2 (64/16) AND real WavTokenizer-Large-75 mixed-radix (1280=5*256 / 320)
    struct Case { int n_fft; int hop; int frames; };
    const Case cases[] = {{64, 16, 6}, {1280, 320, 4}};
    for (const auto& c : cases) {
        const int n_vals = c.n_fft + 2;
        std::vector<float> spec(static_cast<size_t>(c.frames) * n_vals);
        for (int t = 0; t < c.frames; ++t) {
            for (int k = 0; k < c.n_fft / 2 + 1; ++k) {
                spec[static_cast<size_t>(t) * n_vals + k] = -1.2f + 0.4f * nd(rng); // log mag
                spec[static_cast<size_t>(t) * n_vals + (c.n_fft / 2 + 1) + k] = nd(rng) * 3.0f; // phase
            }
        }
        const auto fast = llmoo::media::WavTokenizerDecoder::istft_same_hann(spec, c.frames, c.n_fft, c.hop);
        const auto ref  = reference_istft_same_hann(spec, c.frames, c.n_fft, c.hop);
        ASSERT_EQ(fast.size(), static_cast<size_t>(c.frames * c.hop));
        ASSERT_EQ(fast.size(), ref.size());

        double max_err = 0.0;
        for (size_t i = 0; i < fast.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(fast[i]) - static_cast<double>(ref[i])));
        }
        EXPECT_LT(max_err, 1e-4) << "n_fft=" << c.n_fft;
    }
}

TEST(ContinuityAndOuteTtsTest, WavTokenizerDecoderSyntheticForwardDeterministicAndFinite) {
    llmoo::media::WavTokenizerDecoder dec;
    ASSERT_TRUE(dec.init_synthetic(/*vocab=*/64, /*feat=*/16, /*hid=*/32, /*ff=*/64,
                                   /*posnet=*/6, /*convnext=*/2, /*groups=*/4,
                                   /*n_fft=*/64, /*hop=*/16, /*seed=*/99));
    EXPECT_TRUE(dec.is_loaded());

    std::vector<int32_t> codes = {3, 12, 41, 7, 55, 23, 19, 8, 60, 14, 2, 33};
    std::vector<float> pcm1, pcm2;
    std::string err;
    ASSERT_TRUE(dec.decode_codes(codes, pcm1, &err)) << err;
    ASSERT_TRUE(dec.decode_codes(codes, pcm2, &err)) << err;
    ASSERT_EQ(pcm1.size(), codes.size() * 16u);
    EXPECT_TRUE(all_finite(pcm1));
    EXPECT_EQ(pcm1, pcm2);

    double sq = 0.0;
    for (float x : pcm1) sq += static_cast<double>(x) * x;
    const double rms = std::sqrt(sq / static_cast<double>(pcm1.size()));
    EXPECT_GT(rms, 1e-4);
}

TEST(ContinuityAndOuteTtsTest, OuteTtsChinesePinyinAndPunctuationNormalization) {
    auto words = llmoo::media::OuteTtsPipeline::process_text("三年之期已到！江城燕家恭请龙王。");
    ASSERT_EQ(words.size(), 14u);
    EXPECT_EQ(words[0].word, "san");
    EXPECT_EQ(words[1].word, "nian");
    EXPECT_EQ(words[2].word, "zhi");
    EXPECT_EQ(words[3].word, "qi");
    EXPECT_EQ(words[4].word, "yi");
    EXPECT_EQ(words[5].word, "dao");
    ASSERT_FALSE(words[5].after_punct.empty());
    EXPECT_EQ(words[5].after_punct[0], "<|exclamation_mark|>");
    EXPECT_EQ(words[12].word, "long");
    EXPECT_EQ(words[13].word, "wang");
    ASSERT_FALSE(words[13].after_punct.empty());
    EXPECT_EQ(words[13].after_punct[0], "<|period|>");

    // Digits in Chinese context -> Mandarin pinyin words
    auto countdown = llmoo::media::OuteTtsPipeline::process_text("倒数 3、2、1！");
    ASSERT_GE(countdown.size(), 5u);
    EXPECT_EQ(countdown[2].word, "san");
    EXPECT_EQ(countdown[3].word, "er");
    EXPECT_EQ(countdown[4].word, "yi");
}

TEST(ContinuityAndOuteTtsTest, SpeakerProfilePresetsJsonCloningAndVoiceGacha) {
    // 1. All 8 Chinese drama presets exist, carry valid WavTokenizer-75 codes, and round-trip through JSON
    const auto names = llmoo::media::SpeakerProfile::builtin_preset_names();
    ASSERT_EQ(names.size(), 8u);
    for (const auto& name : names) {
        llmoo::media::SpeakerProfile sp;
        ASSERT_TRUE(llmoo::media::SpeakerProfile::get_builtin_preset(name, sp)) << name;
        EXPECT_FALSE(sp.words.empty()) << name;
        for (const auto& w : sp.words) {
            EXPECT_FALSE(w.word.empty());
            EXPECT_FALSE(w.codes.empty());
            for (int32_t c : w.codes) {
                EXPECT_GE(c, 0);
                EXPECT_LT(c, llmoo::media::WavTokenizerDecoder::kVocabSize);
            }
        }
        const std::string js = sp.to_json();
        llmoo::media::SpeakerProfile parsed;
        std::string err;
        ASSERT_TRUE(llmoo::media::SpeakerProfile::from_json(js, parsed, &err)) << err;
        EXPECT_EQ(parsed.profile_id, sp.profile_id);
        EXPECT_EQ(parsed.gender, sp.gender);
        EXPECT_NEAR(parsed.pitch_semitones, sp.pitch_semitones, 1e-3f);
        EXPECT_EQ(parsed.words.size(), sp.words.size());
    }

    // 2. WAV audio import speaker profile extraction (distinguishes deep male vs bright female F0)
    const std::string male_wav   = make_synthetic_tone_wav(112.0f, 0.4f);
    const std::string female_wav = make_synthetic_tone_wav(242.0f, 1.4f);
    llmoo::media::SpeakerProfile prof_m, prof_f;
    std::string err;
    ASSERT_TRUE(llmoo::media::OuteTtsPipeline::extract_speaker_profile_from_wav(male_wav, prof_m, "hero_ref", &err)) << err;
    ASSERT_TRUE(llmoo::media::OuteTtsPipeline::extract_speaker_profile_from_wav(female_wav, prof_f, "lady_ref", &err)) << err;
    EXPECT_EQ(prof_m.gender, "male");
    EXPECT_EQ(prof_f.gender, "female");
    EXPECT_NEAR(prof_m.f0_mean_hz, 112.0f, 15.0f);
    EXPECT_NEAR(prof_f.f0_mean_hz, 242.0f, 18.0f);
    EXPECT_GT(prof_f.f0_mean_hz, prof_m.f0_mean_hz + 80.0f);
    EXPECT_FALSE(prof_m.words.empty());
    EXPECT_FALSE(prof_f.words.empty());

    // 3. Prompt-driven voice gacha determinism + seed diversity + gender honoring
    auto g1 = llmoo::media::OuteTtsPipeline::sample_speaker_profile_from_prompt("霸气冷艳红礼服御姐女声", 42, 0.7f);
    auto g2 = llmoo::media::OuteTtsPipeline::sample_speaker_profile_from_prompt("霸气冷艳红礼服御姐女声", 42, 0.7f);
    auto g3 = llmoo::media::OuteTtsPipeline::sample_speaker_profile_from_prompt("霸气冷艳红礼服御姐女声", 99, 0.7f);
    auto gm = llmoo::media::OuteTtsPipeline::sample_speaker_profile_from_prompt("低沉浑厚沧桑老者男声", 42, 0.5f);
    EXPECT_EQ(g1.to_json(), g2.to_json());
    EXPECT_NE(g1.profile_id, g3.profile_id);
    EXPECT_EQ(g1.gender, "female");
    EXPECT_EQ(gm.gender, "male");
    EXPECT_LT(gm.pitch_semitones, g1.pitch_semitones + 2.5f);

    // 4. Vocal shaping preserves exact sample count, finite values, and non-zero RMS
    llmoo::media::WavAudio wav_dec;
    ASSERT_TRUE(llmoo::media::read_wav_bytes(male_wav, wav_dec, 24000));
    auto shaped = llmoo::media::OuteTtsPipeline::apply_vocal_shaping(wav_dec.samples, 24000, -2.0f, 0.92f, 1.05f);
    ASSERT_EQ(shaped.size(), wav_dec.samples.size());
    EXPECT_TRUE(all_finite(shaped));
    double sq = 0.0;
    for (float x : shaped) sq += static_cast<double>(x) * x;
    EXPECT_GT(std::sqrt(sq / static_cast<double>(shaped.size())), 0.05);
}

#ifdef LLMOO_HAS_HTTP_SERVER
TEST(ContinuityAndOuteTtsTest, HttpSpeakerProfileAndVideoContinuityEndpoints) {
    llmoo::ModelConfig cfg;
    cfg.arch = "llama2c";
    cfg.set("n_embd", 32);
    cfg.set("n_layer", 1);
    cfg.set("n_head", 2);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 64);
    cfg.set("n_vocab", 64);
    cfg.set("n_ctx", 64);

    llmoo::Model mdl;
    ASSERT_TRUE(mdl.init_empty(cfg, 42));
    std::mutex mu;
    llmoo::OpenAiServerContext ctx{mdl, mu, "test-model", nullptr};

    httplib::Server svr;
    llmoo::register_openai_routes(svr, ctx);
    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread th([&]() { svr.listen_after_bind(); });
    struct StopGuard {
        httplib::Server& s;
        std::thread&     t;
        ~StopGuard() {
            s.stop();
            if (t.joinable()) t.join();
        }
    } guard{svr, th};

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30, 0);

    // 1. GET /v1/audio/speaker_profile -> 8 drama presets
    auto r_list = cli.Get("/v1/audio/speaker_profile");
    ASSERT_TRUE(r_list && r_list->status == 200);
    auto j_list = llmoo::JsonValue::parse(r_list->body);
    ASSERT_TRUE(j_list["presets"].is_array());
    EXPECT_EQ(j_list["presets"].as_array().size(), 8u);

    // 2. POST /v1/audio/speaker_profile (gacha + WAV extraction)
    auto r_gacha = cli.Post("/v1/audio/speaker_profile",
                            "{\"action\":\"gacha\",\"voice_prompt\":\"霸气冷艳御姐女声\",\"seed\":77,\"temperature\":0.6}",
                            "application/json");
    ASSERT_TRUE(r_gacha && r_gacha->status == 200);
    llmoo::media::SpeakerProfile sp_gacha;
    ASSERT_TRUE(llmoo::media::SpeakerProfile::from_json(r_gacha->body, sp_gacha));
    EXPECT_EQ(sp_gacha.gender, "female");
    EXPECT_FALSE(sp_gacha.words.empty());

    const std::string ref_wav = make_synthetic_tone_wav(115.0f, 0.5f);
    const std::string ex_body = "{\"action\":\"extract\",\"name\":\"hero_clone\",\"wav_b64\":" +
                                llmoo::json_quote(llmoo::media::base64_encode(ref_wav)) + "}";
    auto r_ext = cli.Post("/v1/audio/speaker_profile", ex_body, "application/json");
    ASSERT_TRUE(r_ext && r_ext->status == 200);
    llmoo::media::SpeakerProfile sp_ext;
    ASSERT_TRUE(llmoo::media::SpeakerProfile::from_json(r_ext->body, sp_ext));
    EXPECT_EQ(sp_ext.gender, "male");
    EXPECT_NEAR(sp_ext.f0_mean_hz, 115.0f, 15.0f);

    // 3. POST /v1/videos/generations Shot 1 -> Shot 2 chained via last_latent_b64 -> init_first_latent_b64
    auto r_v1 = cli.Post("/v1/videos/generations",
                         "{\"prompt\":\"Shot 1\",\"arch\":\"ltx_video\",\"size\":\"64x64\",\"frames\":9,\"steps\":4,\"cfg\":1.0,\"seed\":1,\"return_latents\":true}",
                         "application/json");
    ASSERT_TRUE(r_v1 && r_v1->status == 200);
    auto j_v1 = llmoo::JsonValue::parse(r_v1->body);
    ASSERT_TRUE(j_v1["data"].is_array() && !j_v1["data"].as_array().empty());
    const std::string tail1_b64 = j_v1["data"].as_array()[0]["last_latent_b64"].as_string();
    ASSERT_FALSE(tail1_b64.empty());

    const std::string v2_req = "{\"prompt\":\"Shot 2\",\"arch\":\"ltx_video\",\"size\":\"64x64\",\"frames\":9,\"steps\":4,\"cfg\":1.0,\"seed\":2,\"return_latents\":true,\"init_first_latent_b64\":" +
                               llmoo::json_quote(tail1_b64) + "}";
    auto r_v2 = cli.Post("/v1/videos/generations", v2_req, "application/json");
    ASSERT_TRUE(r_v2 && r_v2->status == 200);
    auto j_v2 = llmoo::JsonValue::parse(r_v2->body);
    EXPECT_TRUE(j_v2["metrics"]["used_first_latent_lock"].as_bool(false));
    const std::string head2_b64 = j_v2["data"].as_array()[0]["first_latent_b64"].as_string();
    ASSERT_EQ(head2_b64, tail1_b64); // exact bit-identical boundary pin!
}
#endif
