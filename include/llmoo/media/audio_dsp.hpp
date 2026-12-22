#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llmoo::media {

struct WavAudio {
    int                sample_rate = 16000;
    int                channels    = 1;
    std::vector<float> samples; // normalized mono [-1, 1]
};

// Decode PCM16 or IEEE-float WAV bytes into mono float32 waveform (resampled to target_sr if > 0)
bool read_wav_bytes(const std::string& bytes, WavAudio& out, int target_sr = 16000);

// Encode mono float32 waveform [-1, 1] into valid RIFF/WAVE PCM16 bytes
std::string write_wav_pcm16(const std::vector<float>& samples, int sample_rate = 16000);

// Extract Whisper-compatible 80-bin Log-Mel spectrogram [T_frames * 80] (25ms Hann, 10ms hop, 16kHz)
std::vector<float> compute_log_mel_80(const std::vector<float>& samples_16k,
                                      int&                      out_frames,
                                      int                       sample_rate = 16000);

// Synthesize speech-like harmonic+formant PCM16 WAV from text/acoustic frames
std::string synthesize_speech_wav(const std::string&        text,
                                  const std::vector<float>& mel_frames_opt,
                                  int                       n_frames,
                                  const std::string&        voice = "alloy",
                                  float                     speed = 1.0f,
                                  int                       sample_rate = 16000);

// Voice conversion: pitch-shift (semitones) + spectral formant scaling over input WAV bytes
bool convert_voice_wav(const std::string& input_wav_bytes,
                       float              pitch_semitones,
                       float              formant_shift,
                       std::string&       out_wav_bytes);

} // namespace llmoo::media
