#include "llmoo/llmoo.hpp"
#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/media/image_io.hpp"
#include "llmoo/server/chat_template.hpp"
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"

#include <gtest/gtest.h>
#include <cmath>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

TEST(MultimodalOomTest, AllFourMultimodalOomModelsCompileAndExecute) {
    // 1. whisper.oom (CONV1D + BIDIR_ATTENTION + CROSS_ATTENTION)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "whisper";
        cfg.set("n_mels", 16);
        cfg.set("n_embd", 32);
        cfg.set("n_ff", 64);
        cfg.set("n_layer", 1);
        cfg.set("n_head", 4);
        cfg.set("head_dim", 8);
        cfg.set("n_vocab", 24);

        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 101));
        std::vector<float> mel(8 * 16, 0.2f);
        std::vector<float> logits;
        ASSERT_TRUE(m.forward_batch(mel, 8, logits));
        ASSERT_FALSE(logits.empty());
        EXPECT_EQ(logits.size() % 24u, 0u);
        for (float v : logits) ASSERT_TRUE(std::isfinite(v));
    }

    // 2. embedding.oom (EMBEDDING + BIDIR_ATTENTION + MEAN_POOL + L2_NORM)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "embedding";
        cfg.set("n_embd", 32);
        cfg.set("n_ff", 64);
        cfg.set("n_layer", 1);
        cfg.set("n_head", 4);
        cfg.set("head_dim", 8);
        cfg.set("n_vocab", 64);
        cfg.set("n_ctx", 32);

        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 102));
        std::vector<float> emb;
        ASSERT_TRUE(m.forward_tokens({3, 7, 11, 15}, 0, emb));
        ASSERT_EQ(emb.size(), 32u);
        double norm2 = 0.0;
        for (float v : emb) {
            ASSERT_TRUE(std::isfinite(v));
            norm2 += static_cast<double>(v) * v;
        }
        EXPECT_NEAR(std::sqrt(norm2), 1.0, 1e-3);
    }

    // 3. codec_tts.oom (EMBEDDING + CONV1D + BIDIR_ATTENTION + SWIGLU)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "codec_tts";
        cfg.set("n_embd", 32);
        cfg.set("n_ff", 64);
        cfg.set("n_layer", 1);
        cfg.set("n_head", 4);
        cfg.set("head_dim", 8);
        cfg.set("n_mels", 16);
        cfg.set("n_vocab", 64);
        cfg.set("n_ctx", 32);

        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 103));
        std::vector<float> mel_out;
        ASSERT_TRUE(m.forward_tokens({1, 2, 3, 4}, 0, mel_out));
        ASSERT_FALSE(mel_out.empty());
        for (float v : mel_out) ASSERT_TRUE(std::isfinite(v));
    }

    // 4. image_gen.oom (DiT + LAYERNORM + SLICE_QKV + BIDIR_ATTENTION + SIGMOID)
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "image_gen";
        cfg.set("input_dim", 16);
        cfg.set("n_embd", 32);
        cfg.set("n_ff", 64);
        cfg.set("n_layer", 1);
        cfg.set("n_head", 4);
        cfg.set("head_dim", 8);
        cfg.set("patch_dim", 48);

        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 104));
        std::vector<float> patches(16 * 16, 0.1f);
        std::vector<float> rgb_out;
        ASSERT_TRUE(m.forward_batch(patches, 16, rgb_out));
        ASSERT_EQ(rgb_out.size(), 16u * 48u);
        for (float v : rgb_out) {
            ASSERT_TRUE(std::isfinite(v));
            EXPECT_GE(v, 0.0f);
            EXPECT_LE(v, 1.0f);
        }
    }
}

TEST(MediaDspIoTest, WavMelVoiceConversionAndPngRoundTrip) {
    // 1. WAV PCM16 + 80-bin Log-Mel + Voice Conversion
    std::vector<float> tone(3200, 0.0f); // 0.2s @ 16kHz 440Hz sine
    for (size_t i = 0; i < tone.size(); ++i) {
        tone[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    std::string wav_bytes = llmoo::media::write_wav_pcm16(tone, 16000);
    ASSERT_GT(wav_bytes.size(), 44u);
    EXPECT_EQ(wav_bytes.substr(0, 4), "RIFF");

    llmoo::media::WavAudio decoded;
    ASSERT_TRUE(llmoo::media::read_wav_bytes(wav_bytes, decoded, 16000));
    EXPECT_EQ(decoded.samples.size(), tone.size());

    int n_frames = 0;
    auto mel = llmoo::media::compute_log_mel_80(decoded.samples, n_frames, 16000);
    EXPECT_EQ(n_frames, 20);
    EXPECT_EQ(mel.size(), static_cast<size_t>(n_frames) * 80u);

    std::string vc_wav;
    ASSERT_TRUE(llmoo::media::convert_voice_wav(wav_bytes, 5.0f, 1.15f, vc_wav));
    EXPECT_EQ(vc_wav.substr(0, 4), "RIFF");
    EXPECT_EQ(vc_wav.size(), wav_bytes.size());

    // 2. PNG encode + Base64 + Header inspection
    std::vector<uint8_t> rgb(32 * 24 * 3, 200);
    std::string png = llmoo::media::encode_rgb_png(rgb, 32, 24);
    ASSERT_GT(png.size(), 64u);
    EXPECT_EQ(static_cast<uint8_t>(png[0]), 137u);
    EXPECT_EQ(png.substr(1, 3), "PNG");

    std::string b64 = llmoo::media::base64_encode(png);
    std::string raw;
    ASSERT_TRUE(llmoo::media::base64_decode(b64, raw));
    EXPECT_EQ(raw, png);

    llmoo::media::ImageInfo info;
    ASSERT_TRUE(llmoo::media::inspect_or_decode_image(raw, info));
    EXPECT_EQ(info.width, 32);
    EXPECT_EQ(info.height, 24);
    EXPECT_EQ(info.channels, 3);
}

TEST(OpenAiMultimodalHttpTest, LiveServerAllStandardMediaRoutes) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 32);
    cfg.set("n_ff", 64);
    cfg.set("n_layer", 1);
    cfg.set("n_head", 4);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 8);
    cfg.set("n_vocab", 64);
    cfg.set("n_ctx", 64);

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, 77));
    std::mutex mu;
    llmoo::OpenAiServerContext ctx{model, mu, "test-multimodal-model"};

    httplib::Server svr;
    llmoo::register_openai_routes(svr, ctx);
    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(10, 0);

    // 1. /v1/embeddings
    {
        auto r = cli.Post("/v1/embeddings",
                          R"({"model":"test","input":["hello","world"]})",
                          "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_EQ(j["object"].as_string(), "list");
        ASSERT_EQ(j["data"].as_array().size(), 2u);
        EXPECT_FALSE(j["data"].as_array()[0]["embedding"].as_array().empty());
    }

    // 2. /v1/audio/speech -> valid WAV
    std::string speech_wav;
    {
        auto r = cli.Post("/v1/audio/speech",
                          R"({"model":"tts","input":"Hello llmoo","voice":"nova","speed":1.0})",
                          "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
        EXPECT_EQ(r->body.substr(0, 4), "RIFF");
        speech_wav = r->body;
    }

    // 3. /v1/audio/transcriptions (multipart WAV)
    {
        httplib::UploadFormDataItems items = {
            {"file", speech_wav, "speech.wav", "audio/wav"},
            {"prompt", "test", "", ""}
        };
        auto r = cli.Post("/v1/audio/transcriptions", items);
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_FALSE(j["text"].as_string().empty());
        EXPECT_GT(j["mel_frames"].as_int(), 0);
    }

    // 4. /v1/audio/voice_conversion (JSON base64 -> WAV)
    {
        std::string payload = std::string(R"({"audio_b64":")") +
                              llmoo::media::base64_encode(speech_wav) +
                              R"(","pitch_semitones":4.0,"formant_shift":1.15})";
        auto r = cli.Post("/v1/audio/voice_conversion", payload, "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
        EXPECT_EQ(r->body.substr(0, 4), "RIFF");
    }

    // 5. /v1/images/generations -> valid PNG b64_json
    std::string png_b64;
    {
        auto r = cli.Post("/v1/images/generations",
                          R"({"model":"dit","prompt":"a sunset over mountains","size":"32x32","n":1})",
                          "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
        auto j = llmoo::JsonValue::parse(r->body);
        ASSERT_EQ(j["data"].as_array().size(), 1u);
        png_b64 = j["data"].as_array()[0]["b64_json"].as_string();
        std::string png_raw;
        ASSERT_TRUE(llmoo::media::base64_decode(png_b64, png_raw));
        llmoo::media::ImageInfo info;
        ASSERT_TRUE(llmoo::media::inspect_or_decode_image(png_raw, info));
        EXPECT_EQ(info.width, 32);
        EXPECT_EQ(info.height, 32);
    }

    // 6. Multimodal /v1/chat/completions (text + image_url + input_audio parts)
    {
        std::string payload = std::string(R"({"model":"test","max_tokens":4,"messages":[{"role":"user","content":[)") +
                              R"({"type":"text","text":"Describe: "},)" +
                              R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + png_b64 + R"("}},)" +
                              R"({"type":"input_audio","input_audio":{"data":")" + llmoo::media::base64_encode(speech_wav) + R"(","format":"wav"}})" +
                              R"(]}]})";
        auto r = cli.Post("/v1/chat/completions", payload, "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200);
    }

    svr.stop();
    srv_thread.join();
}

TEST(OpenAiMultimodalHttpTest, MuseGlimmerAtemChatAndResponsesToolCalling) {
    // 1. ATEM chat template & stop sequences
    std::vector<llmoo::ChatMessage> msgs = {
        {"system", "Be concise."},
        {"user", "What is 2+2?"}
    };
    std::string prompt = llmoo::format_model_chat_prompt("muse-glimmer", msgs, true);
    EXPECT_NE(prompt.find("<|begin_of_text|><|start|>system<|message|>"), std::string::npos);
    EXPECT_NE(prompt.find("Reasoning strength: 8."), std::string::npos);
    EXPECT_NE(prompt.find("<|start|>user<|message|>What is 2+2?<|eot|><|start|>assistant"), std::string::npos);
    auto stops = llmoo::default_chat_stop_sequences("muse-glimmer");
    ASSERT_FALSE(stops.empty());
    EXPECT_EQ(stops[0], "<|eot|>");

    // 2. ATEM multi-channel output parsing (to=self reasoning + to=commentary + to=shell tool call)
    const std::string raw =
        " to=self<|message|>Let me inspect uname -m first.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking host arch.<|eom|>"
        "<|start|>assistant to=shell<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"shell\">\n"
        "<atem:parameter name=\"command\">[\"bash\",\"-lc\",\"uname -m\"]</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    std::string clean_text;
    std::vector<llmoo::ParsedResponseToolCall> calls;
    llmoo::parse_responses_model_output(raw, {}, clean_text, calls);
    EXPECT_EQ(clean_text, "Checking host arch.");
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "shell");
    auto args = llmoo::JsonValue::parse(calls[0].arguments_json);
    ASSERT_TRUE(args["command"].is_array());
    ASSERT_EQ(args["command"].as_array().size(), 3u);
    EXPECT_EQ(args["command"].as_array()[2].as_string(), "uname -m");

    // 3. ATEM custom tool call (e.g., Codex apply_patch)
    const std::string raw_custom =
        " to=self<|message|>Patch file.<|eom|>"
        "<|start|>assistant to=apply_patch<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"apply_patch\">\n"
        "<atem:parameter name=\"input\">*** Begin Patch\n*** End Patch</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    clean_text.clear();
    calls.clear();
    llmoo::parse_responses_model_output(raw_custom, {"apply_patch"}, clean_text, calls);
    EXPECT_TRUE(clean_text.empty());
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_TRUE(calls[0].is_custom);
    EXPECT_EQ(calls[0].name, "apply_patch");
    EXPECT_NE(calls[0].custom_input.find("*** Begin Patch"), std::string::npos);

    // 4. ATEM single-quoted attributes & whitespace before '>'
    const std::string raw_sq =
        "<|start|>assistant to=shell<|message|><atem:function_calls>"
        "<atem:invoke name='shell' ><atem:parameter name='cmd' >ls -la</atem:parameter></atem:invoke>"
        "</atem:function_calls><|eot|>";
    clean_text.clear();
    calls.clear();
    llmoo::parse_responses_model_output(raw_sq, {}, clean_text, calls);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "shell");
    auto sq_args = llmoo::JsonValue::parse(calls[0].arguments_json);
    EXPECT_EQ(sq_args["cmd"].as_string(), "ls -la");

    // 5. Truncated parameter without closing tag must NOT emit a bogus empty `{}` tool call
    const std::string raw_trunc =
        "<|start|>assistant to=shell<|message|><atem:function_calls>"
        "<atem:invoke name=\"shell\"><atem:parameter name=\"cmd\">cat <<EOF";
    clean_text.clear();
    calls.clear();
    llmoo::parse_responses_model_output(raw_trunc, {}, clean_text, calls);
    EXPECT_TRUE(calls.empty());
}
