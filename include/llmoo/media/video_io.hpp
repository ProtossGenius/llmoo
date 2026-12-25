#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llmoo::media {

#define LLMOO_HAS_VIDEO_IO 1

enum class VideoFormat : uint8_t {
    Auto = 0,
    Mp4,  // H.264 MP4 via ffmpeg rawvideo pipe (auto-falls back to MJPEG AVI if ffmpeg absent)
    Avi,  // Zero-dependency playable RIFF MJPEG .avi
    Gif,  // Zero-dependency animated GIF89a .gif
    Y4m,  // Zero-dependency planar I420 YUV4MPEG2 .y4m
    Png,  // Single-frame RGB PNG (unified Text-to-Image mode)
};

struct VideoContainerInfo {
    VideoFormat format  = VideoFormat::Auto;
    int         width   = 0;
    int         height  = 0;
    int         fps     = 0;
    int         frames  = 0;
    bool        valid   = false;
};

// Pure C++20 baseline JFIF JPEG encoder for a single [H, W, 3] uint8 RGB frame (quality in [10..100])
std::string encode_rgb_jpeg(const std::vector<uint8_t>& rgb,
                            int                         width,
                            int                         height,
                            int                         quality = 88);

// Zero-dependency playable RIFF MJPEG .avi encoder (frames_rgb: T frames of W*H*3 uint8 RGB)
std::string encode_mjpeg_avi(const std::vector<std::vector<uint8_t>>& frames_rgb,
                             int                                      width,
                             int                                      height,
                             int                                      fps     = 16,
                             int                                      quality = 88);

// Zero-dependency animated GIF89a encoder (Bayer 4x4 dithering + 12-bit LZW)
std::string encode_animated_gif(const std::vector<std::vector<uint8_t>>& frames_rgb,
                                int                                      width,
                                int                                      height,
                                int                                      fps = 16);

// Zero-dependency YUV4MPEG2 (.y4m, planar 4:2:0) encoder
std::string encode_y4m(const std::vector<std::vector<uint8_t>>& frames_rgb,
                       int                                      width,
                       int                                      height,
                       int                                      fps = 16);

// Inspect encoded video container header bytes (.avi / .gif / .y4m / .mp4 / .png)
bool inspect_video_bytes(const std::string& bytes, VideoContainerInfo& out);

// Check whether `ffmpeg` is available on PATH (always false under Emscripten WASM)
bool        has_ffmpeg();
std::string find_ffmpeg_binary();

// Encode H.264 .mp4 directly by piping raw RGB24 frames to `ffmpeg` (zero shell invocation)
bool write_mp4_via_ffmpeg(const std::string&                       out_path,
                          const std::vector<std::vector<uint8_t>>& frames_rgb,
                          int                                      width,
                          int                                      height,
                          int                                      fps     = 16,
                          std::string*                             out_err = nullptr);

// High-level video/image saver dispatched by path extension (or explicit VideoFormat).
// When .mp4 is requested and ffmpeg is unavailable, falls back cleanly to MJPEG .avi
// and reports the actual written path via out_actual_path.
bool save_video_file(const std::string&                       path,
                     const std::vector<std::vector<uint8_t>>& frames_rgb,
                     int                                      width,
                     int                                      height,
                     int                                      fps             = 16,
                     VideoFormat                              fmt             = VideoFormat::Auto,
                     std::string*                             out_actual_path = nullptr,
                     std::string*                             out_status      = nullptr);

VideoFormat detect_video_format_from_path(const std::string& path);
const char* video_format_mime_type(VideoFormat fmt) noexcept;
const char* video_format_ext(VideoFormat fmt) noexcept;

} // namespace llmoo::media
