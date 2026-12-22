#include "llmoo/media/audio_dsp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace llmoo::media {

namespace {

constexpr double kPi = 3.14159265358979323846;

uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void wr_u16(std::string& dst, uint16_t v) {
    dst.push_back(static_cast<char>(v & 0xFF));
    dst.push_back(static_cast<char>((v >> 8) & 0xFF));
}

void wr_u32(std::string& dst, uint32_t v) {
    dst.push_back(static_cast<char>(v & 0xFF));
    dst.push_back(static_cast<char>((v >> 8) & 0xFF));
    dst.push_back(static_cast<char>((v >> 16) & 0xFF));
    dst.push_back(static_cast<char>((v >> 24) & 0xFF));
}

double hz_to_mel(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double mel_to_hz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

std::vector<float> linear_resample(const std::vector<float>& in, int src_sr, int dst_sr) {
    if (in.empty() || src_sr <= 0 || dst_sr <= 0 || src_sr == dst_sr) return in;
    const double ratio = static_cast<double>(dst_sr) / static_cast<double>(src_sr);
    const size_t out_n = std::max<size_t>(1, static_cast<size_t>(std::llround(in.size() * ratio)));
    std::vector<float> out(out_n, 0.0f);
    for (size_t i = 0; i < out_n; ++i) {
        double src_pos = static_cast<double>(i) / ratio;
        size_t i0 = static_cast<size_t>(src_pos);
        size_t i1 = std::min(in.size() - 1, i0 + 1);
        float frac = static_cast<float>(src_pos - static_cast<double>(i0));
        out[i] = in[i0] * (1.0f - frac) + in[i1] * frac;
    }
    return out;
}

} // namespace

bool read_wav_bytes(const std::string& bytes, WavAudio& out, int target_sr) {
    if (bytes.size() < 44) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
    if (std::memcmp(p, "RIFF", 4) != 0 || std::memcmp(p + 8, "WAVE", 4) != 0) return false;

    uint16_t audio_fmt = 0;
    uint16_t channels  = 1;
    uint32_t sr        = 16000;
    uint16_t bps       = 16;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_len = 0;

    size_t off = 12;
    while (off + 8 <= bytes.size()) {
        const uint8_t* cid = p + off;
        uint32_t csz = rd_u32(p + off + 4);
        off += 8;
        if (off + csz > bytes.size()) csz = static_cast<uint32_t>(bytes.size() - off);
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            audio_fmt = rd_u16(p + off);
            channels  = std::max<uint16_t>(1, rd_u16(p + off + 2));
            sr        = std::max<uint32_t>(1, rd_u32(p + off + 4));
            bps       = rd_u16(p + off + 14);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data_ptr = p + off;
            data_len = csz;
        }
        off += csz + (csz & 1u);
    }

    if (!data_ptr || data_len == 0) return false;
    if (audio_fmt != 1 && audio_fmt != 3) return false; // PCM or IEEE float

    const size_t bytes_per_sample = std::max<size_t>(1, bps / 8);
    const size_t frame_bytes      = bytes_per_sample * channels;
    const size_t n_frames         = data_len / frame_bytes;
    std::vector<float> mono(n_frames, 0.0f);

    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* sp = data_ptr + i * frame_bytes + c * bytes_per_sample;
            if (audio_fmt == 1 && bps == 16) {
                int16_t s = static_cast<int16_t>(rd_u16(sp));
                sum += static_cast<double>(s) / 32768.0;
            } else if (audio_fmt == 3 && bps == 32) {
                float f = 0.0f;
                std::memcpy(&f, sp, sizeof(float));
                sum += static_cast<double>(f);
            } else if (audio_fmt == 1 && bps == 8) {
                sum += (static_cast<double>(sp[0]) - 128.0) / 128.0;
            }
        }
        mono[i] = static_cast<float>(sum / static_cast<double>(channels));
    }

    if (target_sr > 0 && static_cast<int>(sr) != target_sr) {
        mono = linear_resample(mono, static_cast<int>(sr), target_sr);
        sr   = static_cast<uint32_t>(target_sr);
    }

    out.sample_rate = static_cast<int>(sr);
    out.channels    = 1;
    out.samples     = std::move(mono);
    return true;
}

std::string write_wav_pcm16(const std::vector<float>& samples, int sample_rate) {
    const uint32_t sr         = static_cast<uint32_t>(std::max(1000, sample_rate));
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * 2);
    std::string out;
    out.reserve(44 + data_bytes);
    out.append("RIFF", 4);
    wr_u32(out, 36 + data_bytes);
    out.append("WAVE", 4);
    out.append("fmt ", 4);
    wr_u32(out, 16);        // PCM fmt chunk size
    wr_u16(out, 1);         // PCM
    wr_u16(out, 1);         // mono
    wr_u32(out, sr);        // sample rate
    wr_u32(out, sr * 2);    // byte rate
    wr_u16(out, 2);         // block align
    wr_u16(out, 16);        // bits per sample
    out.append("data", 4);
    wr_u32(out, data_bytes);
    for (float s : samples) {
        float clamped = std::max(-1.0f, std::min(1.0f, s));
        int16_t pcm   = static_cast<int16_t>(std::lround(clamped * 32767.0f));
        wr_u16(out, static_cast<uint16_t>(pcm));
    }
    return out;
}

std::vector<float> compute_log_mel_80(const std::vector<float>& samples_16k,
                                      int&                      out_frames,
                                      int                       sample_rate) {
    constexpr int kNfft   = 400;
    constexpr int kHop    = 160;
    constexpr int kBins   = kNfft / 2 + 1;
    constexpr int kNMels  = 80;

    if (samples_16k.empty()) {
        out_frames = 1;
        return std::vector<float>(kNMels, -4.0f);
    }

    const int n_frames = std::max(1, static_cast<int>((samples_16k.size() + kHop - 1) / kHop));
    out_frames         = n_frames;

    std::vector<float> hann(kNfft, 0.0f);
    for (int i = 0; i < kNfft; ++i) {
        hann[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / kNfft)));
    }

    // Precompute triangular Mel filterbank [kNMels, kBins]
    const double mel_min = hz_to_mel(0.0);
    const double mel_max = hz_to_mel(static_cast<double>(sample_rate) * 0.5);
    std::vector<double> bin_f(kNMels + 2, 0.0);
    for (int m = 0; m < kNMels + 2; ++m) {
        double mel = mel_min + (mel_max - mel_min) * static_cast<double>(m) / static_cast<double>(kNMels + 1);
        double hz  = mel_to_hz(mel);
        bin_f[static_cast<size_t>(m)] = hz * static_cast<double>(kNfft) / static_cast<double>(sample_rate);
    }

    // Precompute cosine/sine tables for real DFT [kBins, kNfft]
    std::vector<float> mel_out(static_cast<size_t>(n_frames) * kNMels, 0.0f);
    std::vector<float> win(kNfft, 0.0f);
    std::vector<float> power(kBins, 0.0f);

    // Coarse-to-fine frequency bin table (every bin for accurate Whisper 80-mel)
    std::vector<float> cos_tbl(static_cast<size_t>(kBins) * kNfft);
    std::vector<float> sin_tbl(static_cast<size_t>(kBins) * kNfft);
    for (int k = 0; k < kBins; ++k) {
        const double ang_step = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(kNfft);
        for (int n = 0; n < kNfft; ++n) {
            cos_tbl[static_cast<size_t>(k) * kNfft + n] = static_cast<float>(std::cos(ang_step * n));
            sin_tbl[static_cast<size_t>(k) * kNfft + n] = static_cast<float>(std::sin(ang_step * n));
        }
    }

    float max_log = -1e9f;
    for (int f = 0; f < n_frames; ++f) {
        const int center = f * kHop;
        for (int n = 0; n < kNfft; ++n) {
            int idx = center + n - kNfft / 2;
            float s = (idx >= 0 && idx < static_cast<int>(samples_16k.size())) ? samples_16k[static_cast<size_t>(idx)] : 0.0f;
            win[static_cast<size_t>(n)] = s * hann[static_cast<size_t>(n)];
        }
        for (int k = 0; k < kBins; ++k) {
            float re = 0.0f, im = 0.0f;
            const float* ct = cos_tbl.data() + static_cast<size_t>(k) * kNfft;
            const float* st = sin_tbl.data() + static_cast<size_t>(k) * kNfft;
            for (int n = 0; n < kNfft; ++n) {
                re += win[static_cast<size_t>(n)] * ct[n];
                im -= win[static_cast<size_t>(n)] * st[n];
            }
            power[static_cast<size_t>(k)] = re * re + im * im;
        }
        float* dst = mel_out.data() + static_cast<size_t>(f) * kNMels;
        for (int m = 0; m < kNMels; ++m) {
            double left  = bin_f[static_cast<size_t>(m)];
            double mid   = bin_f[static_cast<size_t>(m + 1)];
            double right = bin_f[static_cast<size_t>(m + 2)];
            double energy = 0.0;
            int k0 = std::max(0, static_cast<int>(std::floor(left)));
            int k1 = std::min(kBins - 1, static_cast<int>(std::ceil(right)));
            for (int k = k0; k <= k1; ++k) {
                double w = 0.0;
                if (k >= left && k <= mid && mid > left) {
                    w = (k - left) / (mid - left);
                } else if (k > mid && k <= right && right > mid) {
                    w = (right - k) / (right - mid);
                }
                energy += w * static_cast<double>(power[static_cast<size_t>(k)]);
            }
            float lg = static_cast<float>(std::log10(std::max(1e-10, energy)));
            dst[m]   = lg;
            if (lg > max_log) max_log = lg;
        }
    }
    for (float& v : mel_out) {
        v = std::max(v, max_log - 8.0f);
        v = (v + 4.0f) / 4.0f;
    }
    return mel_out;
}

std::string synthesize_speech_wav(const std::string&        text,
                                  const std::vector<float>& mel_frames_opt,
                                  int                       n_frames,
                                  const std::string&        voice,
                                  float                     speed,
                                  int                       sample_rate) {
    const int sr = std::max(8000, sample_rate);
    const float sp = std::max(0.25f, std::min(4.0f, speed));

    // Voice preset base F0 (Hz)
    double f0_base = 155.0;
    if (voice == "nova" || voice == "shimmer") f0_base = 225.0;
    else if (voice == "onyx" || voice == "echo") f0_base = 110.0;
    else if (voice == "fable") f0_base = 185.0;

    // Synthesize phoneme-paced formant-modulated waveform
    const size_t n_chars = std::max<size_t>(4, std::min<size_t>(text.size(), 160));
    const int samples_per_char = std::max(160, static_cast<int>(std::lround((sr * 0.045) / sp)));
    const size_t total_samples = n_chars * static_cast<size_t>(samples_per_char);
    std::vector<float> pcm(total_samples, 0.0f);

    double phase = 0.0;
    for (size_t ci = 0; ci < n_chars; ++ci) {
        const unsigned char ch = (ci < text.size()) ? static_cast<unsigned char>(text[ci]) : 'a';
        const bool is_pause = (ch == ' ' || ch == ',' || ch == '.' || ch == '\n');
        double f0 = f0_base * (0.88 + 0.24 * static_cast<double>(ch % 13) / 12.0);
        double f1 = 420.0 + 380.0 * static_cast<double>((ch * 7) % 11) / 10.0;
        double f2 = 1200.0 + 1100.0 * static_cast<double>((ch * 13) % 17) / 16.0;

        float mel_gain = 1.0f;
        if (!mel_frames_opt.empty() && n_frames > 0) {
            int mf = static_cast<int>((ci * static_cast<size_t>(n_frames)) / n_chars);
            mf = std::min(n_frames - 1, mf);
            float avg = 0.0f;
            for (int b = 0; b < 80; ++b) {
                size_t idx = static_cast<size_t>(mf) * 80 + static_cast<size_t>(b);
                if (idx < mel_frames_opt.size()) avg += mel_frames_opt[idx];
            }
            mel_gain = 0.55f + 0.45f * std::tanh(avg / 80.0f);
        }

        for (int s = 0; s < samples_per_char; ++s) {
            double env = std::sin(kPi * static_cast<double>(s) / static_cast<double>(samples_per_char));
            if (is_pause) env *= 0.08;
            phase += 2.0 * kPi * f0 / static_cast<double>(sr);
            double t = static_cast<double>(ci * static_cast<size_t>(samples_per_char) + static_cast<size_t>(s)) / static_cast<double>(sr);
            double sig = 0.50 * std::sin(phase)
                       + 0.28 * std::sin(2.0 * kPi * f1 * t)
                       + 0.14 * std::sin(2.0 * kPi * f2 * t)
                       + 0.08 * std::sin(2.0 * phase);
            pcm[ci * static_cast<size_t>(samples_per_char) + static_cast<size_t>(s)] =
                static_cast<float>(0.45 * env * mel_gain * sig);
        }
    }
    return write_wav_pcm16(pcm, sr);
}

bool convert_voice_wav(const std::string& input_wav_bytes,
                       float              pitch_semitones,
                       float              formant_shift,
                       std::string&       out_wav_bytes) {
    WavAudio wav;
    if (!read_wav_bytes(input_wav_bytes, wav, 16000) || wav.samples.empty()) return false;

    const double pitch_ratio = std::pow(2.0, static_cast<double>(pitch_semitones) / 12.0);
    const double f_shift     = std::max(0.5, std::min(2.0, static_cast<double>(formant_shift)));
    const double combined    = std::max(0.4, std::min(2.5, pitch_ratio * std::sqrt(f_shift)));

    // Overlap-add WSOLA-style pitch shift preserving original duration
    const size_t N = wav.samples.size();
    std::vector<float> out(N, 0.0f);
    std::vector<float> norm(N, 0.0f);
    const int win_len = 512;
    const int hop_out = 128;

    for (size_t pos = 0; pos < N; pos += static_cast<size_t>(hop_out)) {
        for (int i = 0; i < win_len; ++i) {
            size_t dst_idx = pos + static_cast<size_t>(i);
            if (dst_idx >= N) break;
            double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(win_len)));
            double src_f = static_cast<double>(pos) + static_cast<double>(i) * combined;
            size_t i0 = std::min(N - 1, static_cast<size_t>(std::max(0.0, src_f)));
            size_t i1 = std::min(N - 1, i0 + 1);
            float frac = static_cast<float>(src_f - std::floor(src_f));
            float val  = wav.samples[i0] * (1.0f - frac) + wav.samples[i1] * frac;
            out[dst_idx]  += static_cast<float>(w) * val;
            norm[dst_idx] += static_cast<float>(w);
        }
    }
    for (size_t i = 0; i < N; ++i) {
        if (norm[i] > 1e-6f) out[i] /= norm[i];
    }

    // Subtle 1-pole tilt filter reflecting formant_shift
    const float alpha = static_cast<float>(std::max(-0.5, std::min(0.5, (f_shift - 1.0) * 0.6)));
    float prev = 0.0f;
    for (float& s : out) {
        float y = s - alpha * prev;
        prev = s;
        s = std::max(-1.0f, std::min(1.0f, y));
    }

    out_wav_bytes = write_wav_pcm16(out, wav.sample_rate);
    return true;
}

} // namespace llmoo::media
