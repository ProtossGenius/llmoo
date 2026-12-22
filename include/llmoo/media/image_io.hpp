#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llmoo::media {

// RFC 4648 Base64 encode/decode
std::string base64_encode(const std::string& data);
bool        base64_decode(const std::string& b64, std::string& out);

// Zero-dependency RFC-compliant PNG encoder (8-bit RGB, zlib stored blocks + Adler32 + CRC32)
std::string encode_rgb_png(const std::vector<uint8_t>& rgb, int width, int height);

// Decode PNG header/dimensions (and stored-block RGB pixels when uncompressed) or raw PPM
struct ImageInfo {
    int                  width  = 0;
    int                  height = 0;
    int                  channels = 3;
    std::vector<uint8_t> rgb;
};
bool inspect_or_decode_image(const std::string& bytes, ImageInfo& out);

// Synthesize RGB image [width * height * 3] from DiT patch tensor or prompt-conditioned fallback
std::vector<uint8_t> patches_to_rgb_image(const std::vector<float>& patch_rgb,
                                          int                       grid_w,
                                          int                       grid_h,
                                          int                       patch_size,
                                          int                       out_w,
                                          int                       out_h);

} // namespace llmoo::media
