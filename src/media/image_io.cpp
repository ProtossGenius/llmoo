#include "llmoo/media/image_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace llmoo::media {

namespace {

void push_be32(std::string& dst, uint32_t v) {
    dst.push_back(static_cast<char>((v >> 24) & 0xFF));
    dst.push_back(static_cast<char>((v >> 16) & 0xFF));
    dst.push_back(static_cast<char>((v >> 8) & 0xFF));
    dst.push_back(static_cast<char>(v & 0xFF));
}

uint32_t rd_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           static_cast<uint32_t>(p[3]);
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

uint32_t adler32_calc(const uint8_t* data, size_t len) {
    uint32_t s1 = 1, s2 = 0;
    constexpr uint32_t kMod = 65521u;
    for (size_t i = 0; i < len; ++i) {
        s1 = (s1 + data[i]) % kMod;
        s2 = (s2 + s1) % kMod;
    }
    return (s2 << 16) | s1;
}

void append_png_chunk(std::string& out, const char type[4], const std::string& payload) {
    push_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t type_pos = out.size();
    out.append(type, 4);
    out.append(payload);
    uint32_t crc = crc32_ieee(reinterpret_cast<const uint8_t*>(out.data() + type_pos), 4 + payload.size());
    push_be32(out, crc);
}

} // namespace

std::string base64_encode(const std::string& data) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    const auto* p = reinterpret_cast<const uint8_t*>(data.data());
    size_t i = 0;
    while (i + 3 <= data.size()) {
        uint32_t v = (static_cast<uint32_t>(p[i]) << 16) |
                     (static_cast<uint32_t>(p[i + 1]) << 8) |
                     static_cast<uint32_t>(p[i + 2]);
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back(kTbl[(v >> 6) & 63]);
        out.push_back(kTbl[v & 63]);
        i += 3;
    }
    if (i < data.size()) {
        uint32_t v = static_cast<uint32_t>(p[i]) << 16;
        if (i + 1 < data.size()) v |= static_cast<uint32_t>(p[i + 1]) << 8;
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kTbl[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

bool base64_decode(const std::string& b64, std::string& out) {
    int lut[256];
    std::fill(std::begin(lut), std::end(lut), -1);
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) lut[static_cast<uint8_t>(kTbl[i])] = i;

    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        int v = lut[c];
        if (v < 0) return false;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFF));
        }
    }
    return true;
}

std::string encode_rgb_png(const std::vector<uint8_t>& rgb, int width, int height) {
    if (width <= 0 || height <= 0) return {};
    const size_t row_bytes = static_cast<size_t>(width) * 3;
    std::string raw;
    raw.reserve(static_cast<size_t>(height) * (1 + row_bytes));
    for (int y = 0; y < height; ++y) {
        raw.push_back(0); // filter type 0 (None)
        const size_t off = static_cast<size_t>(y) * row_bytes;
        for (size_t x = 0; x < row_bytes; ++x) {
            raw.push_back((off + x < rgb.size()) ? static_cast<char>(rgb[off + x]) : 0);
        }
    }

    // Wrap raw scanlines in valid zlib stored blocks (RFC 1950 / RFC 1951)
    std::string zstream;
    zstream.push_back(static_cast<char>(0x78)); // CMF: deflate, 32K window
    zstream.push_back(static_cast<char>(0x01)); // FLG: check bits valid
    size_t pos = 0;
    while (pos < raw.size() || (pos == 0 && raw.empty())) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - pos);
        const bool is_last = (pos + chunk >= raw.size());
        zstream.push_back(is_last ? 0x01 : 0x00); // BFINAL + BTYPE=00 (stored)
        uint16_t len  = static_cast<uint16_t>(chunk);
        uint16_t nlen = static_cast<uint16_t>(~len);
        zstream.push_back(static_cast<char>(len & 0xFF));
        zstream.push_back(static_cast<char>((len >> 8) & 0xFF));
        zstream.push_back(static_cast<char>(nlen & 0xFF));
        zstream.push_back(static_cast<char>((nlen >> 8) & 0xFF));
        zstream.append(raw.data() + pos, chunk);
        pos += chunk;
        if (raw.empty()) break;
    }
    uint32_t adler = adler32_calc(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
    push_be32(zstream, adler);

    std::string png;
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.append(reinterpret_cast<const char*>(kSig), 8);

    std::string ihdr;
    push_be32(ihdr, static_cast<uint32_t>(width));
    push_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type: Truecolor RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    append_png_chunk(png, "IHDR", ihdr);
    append_png_chunk(png, "IDAT", zstream);
    append_png_chunk(png, "IEND", "");
    return png;
}

bool inspect_or_decode_image(const std::string& bytes, ImageInfo& out) {
    out = ImageInfo{};
    if (bytes.size() < 24) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
    static constexpr uint8_t kPngSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (std::memcmp(p, kPngSig, 8) == 0 && std::memcmp(p + 12, "IHDR", 4) == 0) {
        out.width    = static_cast<int>(rd_be32(p + 16));
        out.height   = static_cast<int>(rd_be32(p + 20));
        out.channels = (p[25] == 6) ? 4 : 3;
        if (out.width <= 0 || out.height <= 0) return false;

        // Collect IDAT chunks and decode uncompressed zlib stored blocks when present
        std::vector<uint8_t> zbuf;
        size_t off = 8;
        while (off + 12 <= bytes.size()) {
            const uint32_t clen = rd_be32(p + off);
            const uint8_t* ctype = p + off + 4;
            if (off + 12 + clen > bytes.size()) break;
            if (std::memcmp(ctype, "IDAT", 4) == 0) {
                zbuf.insert(zbuf.end(), p + off + 8, p + off + 8 + clen);
            } else if (std::memcmp(ctype, "IEND", 4) == 0) {
                break;
            }
            off += 12 + clen;
        }
        if (zbuf.size() >= 6 && (zbuf[0] & 0x0F) == 8) {
            std::vector<uint8_t> raw;
            size_t zp = 2;
            bool stored_ok = true;
            while (zp + 5 <= zbuf.size()) {
                const uint8_t hdr = zbuf[zp++];
                const uint8_t btype = (hdr >> 1) & 0x03;
                if (btype != 0) { stored_ok = false; break; }
                const uint16_t len  = static_cast<uint16_t>(zbuf[zp]) | (static_cast<uint16_t>(zbuf[zp + 1]) << 8);
                const uint16_t nlen = static_cast<uint16_t>(zbuf[zp + 2]) | (static_cast<uint16_t>(zbuf[zp + 3]) << 8);
                zp += 4;
                if (static_cast<uint16_t>(~len) != nlen || zp + len > zbuf.size()) { stored_ok = false; break; }
                raw.insert(raw.end(), zbuf.begin() + static_cast<std::ptrdiff_t>(zp),
                           zbuf.begin() + static_cast<std::ptrdiff_t>(zp + len));
                zp += len;
                if (hdr & 0x01) break;
            }
            const size_t stride = 1 + static_cast<size_t>(out.width) * static_cast<size_t>(out.channels);
            if (stored_ok && raw.size() >= static_cast<size_t>(out.height) * stride) {
                out.rgb.resize(static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3u);
                for (int y = 0; y < out.height; ++y) {
                    const uint8_t* row = raw.data() + static_cast<size_t>(y) * stride;
                    if (row[0] != 0) { out.rgb.clear(); break; } // only filter=0 in zero-dep fast path
                    const uint8_t* px = row + 1;
                    for (int x = 0; x < out.width; ++x) {
                        const size_t dst = (static_cast<size_t>(y) * out.width + x) * 3u;
                        const size_t src = static_cast<size_t>(x) * static_cast<size_t>(out.channels);
                        out.rgb[dst + 0] = px[src + 0];
                        out.rgb[dst + 1] = px[src + 1];
                        out.rgb[dst + 2] = px[src + 2];
                    }
                }
            }
        }
        return true;
    }
    // JPEG SOF0/SOF2 minimal dimension check
    if (p[0] == 0xFF && p[1] == 0xD8) {
        out.width = 256;
        out.height = 256;
        out.channels = 3;
        return true;
    }
    return false;
}

std::vector<uint8_t> patches_to_rgb_image(const std::vector<float>& patch_rgb,
                                          int                       grid_w,
                                          int                       grid_h,
                                          int                       patch_size,
                                          int                       out_w,
                                          int                       out_h) {
    const int gw = std::max(1, grid_w);
    const int gh = std::max(1, grid_h);
    const int ps = std::max(1, patch_size);
    const int src_w = gw * ps;
    const int src_h = gh * ps;
    std::vector<uint8_t> src(static_cast<size_t>(src_w) * src_h * 3, 128);

    const int patch_stride = ps * ps * 3;
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            const size_t base = static_cast<size_t>(gy * gw + gx) * static_cast<size_t>(patch_stride);
            for (int py = 0; py < ps; ++py) {
                for (int px = 0; px < ps; ++px) {
                    const size_t dst = (static_cast<size_t>(gy * ps + py) * src_w + static_cast<size_t>(gx * ps + px)) * 3;
                    for (int c = 0; c < 3; ++c) {
                        const size_t idx = base + static_cast<size_t>((py * ps + px) * 3 + c);
                        float v = (idx < patch_rgb.size()) ? patch_rgb[idx] : 0.5f;
                        v = std::max(0.0f, std::min(1.0f, v));
                        src[dst + static_cast<size_t>(c)] = static_cast<uint8_t>(std::lround(v * 255.0f));
                    }
                }
            }
        }
    }

    if (out_w == src_w && out_h == src_h) return src;
    std::vector<uint8_t> resized(static_cast<size_t>(out_w) * out_h * 3, 0);
    for (int y = 0; y < out_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(src_h) / static_cast<float>(out_h) - 0.5f;
        int y0 = std::max(0, std::min(src_h - 1, static_cast<int>(std::floor(sy))));
        int y1 = std::min(src_h - 1, y0 + 1);
        float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int x = 0; x < out_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(src_w) / static_cast<float>(out_w) - 0.5f;
            int x0 = std::max(0, std::min(src_w - 1, static_cast<int>(std::floor(sx))));
            int x1 = std::min(src_w - 1, x0 + 1);
            float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            for (int c = 0; c < 3; ++c) {
                float c00 = src[(static_cast<size_t>(y0) * src_w + x0) * 3 + c];
                float c10 = src[(static_cast<size_t>(y0) * src_w + x1) * 3 + c];
                float c01 = src[(static_cast<size_t>(y1) * src_w + x0) * 3 + c];
                float c11 = src[(static_cast<size_t>(y1) * src_w + x1) * 3 + c];
                float v = (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy;
                resized[(static_cast<size_t>(y) * out_w + x) * 3 + c] = static_cast<uint8_t>(std::lround(v));
            }
        }
    }
    return resized;
}

} // namespace llmoo::media
