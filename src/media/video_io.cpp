#include "llmoo/media/video_io.hpp"
#include "llmoo/media/image_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#include <cerrno>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace llmoo::media {

namespace {

inline void push_le16(std::string& dst, uint16_t v) {
    dst.push_back(static_cast<char>(v & 0xFFu));
    dst.push_back(static_cast<char>((v >> 8) & 0xFFu));
}

inline void push_le32(std::string& dst, uint32_t v) {
    dst.push_back(static_cast<char>(v & 0xFFu));
    dst.push_back(static_cast<char>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<char>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<char>((v >> 24) & 0xFFu));
}

inline void patch_le32(std::string& dst, size_t offset, uint32_t v) {
    dst[offset + 0] = static_cast<char>(v & 0xFFu);
    dst[offset + 1] = static_cast<char>((v >> 8) & 0xFFu);
    dst[offset + 2] = static_cast<char>((v >> 16) & 0xFFu);
    dst[offset + 3] = static_cast<char>((v >> 24) & 0xFFu);
}

inline uint16_t rd_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint8_t clamp_u8(int v) noexcept {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// ============================================================================
// Pure C++20 ITU-T T.81 Baseline JPEG Encoder (YCbCr 4:4:4)
// ============================================================================

constexpr uint8_t kZigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

constexpr uint8_t kStdLumQuant[64] = {
    16, 11, 10, 16, 24,  40,  51,  61,
    12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,
    14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68, 109, 103,  77,
    24, 35, 55, 64, 81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99
};

constexpr uint8_t kStdChrQuant[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

// Standard Annex K Huffman tables
constexpr uint8_t kDcLumBits[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
constexpr uint8_t kDcLumVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

constexpr uint8_t kDcChrBits[16] = {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
constexpr uint8_t kDcChrVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

constexpr uint8_t kAcLumBits[16] = {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125};
constexpr uint8_t kAcLumVals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

constexpr uint8_t kAcChrBits[16] = {0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119};
constexpr uint8_t kAcChrVals[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

struct HuffTable {
    std::array<uint16_t, 256> code{};
    std::array<uint8_t, 256>  len{};
};

HuffTable build_huff_table(const uint8_t bits[16], const uint8_t* vals) {
    HuffTable tbl;
    uint32_t code = 0;
    int idx = 0;
    for (int l = 1; l <= 16; ++l) {
        for (int i = 0; i < bits[l - 1]; ++i) {
            uint8_t sym = vals[idx++];
            tbl.code[sym] = static_cast<uint16_t>(code);
            tbl.len[sym]  = static_cast<uint8_t>(l);
            ++code;
        }
        code <<= 1;
    }
    return tbl;
}

struct JpegStaticTables {
    HuffTable dc_lum;
    HuffTable ac_lum;
    HuffTable dc_chr;
    HuffTable ac_chr;
    float     dct_cos[8][8]{};

    JpegStaticTables() {
        dc_lum = build_huff_table(kDcLumBits, kDcLumVals);
        ac_lum = build_huff_table(kAcLumBits, kAcLumVals);
        dc_chr = build_huff_table(kDcChrBits, kDcChrVals);
        ac_chr = build_huff_table(kAcChrBits, kAcChrVals);
        constexpr double kPi = 3.14159265358979323846;
        for (int u = 0; u < 8; ++u) {
            const double alpha = (u == 0) ? (1.0 / std::sqrt(8.0)) : (std::sqrt(2.0 / 8.0));
            for (int x = 0; x < 8; ++x) {
                dct_cos[u][x] = static_cast<float>(alpha * std::cos(((2.0 * x + 1.0) * u * kPi) / 16.0));
            }
        }
    }
};

const JpegStaticTables& jpeg_tables() {
    static const JpegStaticTables kTbl;
    return kTbl;
}

struct JpegBitWriter {
    std::string& out;
    uint32_t     buf   = 0;
    int          nbits = 0;

    void put_bits(uint32_t bits, int count) {
        buf = (buf << count) | (bits & ((1u << count) - 1u));
        nbits += count;
        while (nbits >= 8) {
            nbits -= 8;
            uint8_t b = static_cast<uint8_t>((buf >> nbits) & 0xFFu);
            out.push_back(static_cast<char>(b));
            if (b == 0xFFu) out.push_back(0x00);
        }
    }

    void flush() {
        if (nbits > 0) {
            put_bits((1u << (8 - nbits)) - 1u, 8 - nbits);
        }
    }
};

inline int jpeg_bit_size(int v) noexcept {
    int a = v < 0 ? -v : v;
    int s = 0;
    while (a > 0) { ++s; a >>= 1; }
    return s;
}

void fdct_quant_8x8(const float block[64], const float inv_q[64], int out_zz[64]) {
    const auto& C = jpeg_tables().dct_cos;
    float tmp[64];
    for (int r = 0; r < 8; ++r) {
        const float* row = block + r * 8;
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int x = 0; x < 8; ++x) s += row[x] * C[u][x];
            tmp[r * 8 + u] = s;
        }
    }
    float coeff[64];
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float s = 0.0f;
            for (int y = 0; y < 8; ++y) s += tmp[y * 8 + u] * C[v][y];
            coeff[v * 8 + u] = s;
        }
    }
    for (int i = 0; i < 64; ++i) {
        const int idx = kZigzag[i];
        out_zz[i] = static_cast<int>(std::lround(coeff[idx] * inv_q[i]));
    }
}

void encode_jpeg_block(JpegBitWriter&   bw,
                       const int        zz[64],
                       int&             prev_dc,
                       const HuffTable& dc_ht,
                       const HuffTable& ac_ht) {
    const int diff = zz[0] - prev_dc;
    prev_dc = zz[0];
    const int dsz = jpeg_bit_size(diff);
    bw.put_bits(dc_ht.code[dsz], dc_ht.len[dsz]);
    if (dsz > 0) {
        const uint32_t vbits = (diff > 0) ? static_cast<uint32_t>(diff)
                                          : static_cast<uint32_t>(diff + (1 << dsz) - 1);
        bw.put_bits(vbits, dsz);
    }

    int last_nz = 63;
    while (last_nz > 0 && zz[last_nz] == 0) --last_nz;
    int zeros = 0;
    for (int i = 1; i <= last_nz; ++i) {
        const int v = zz[i];
        if (v == 0) {
            ++zeros;
            continue;
        }
        while (zeros >= 16) {
            bw.put_bits(ac_ht.code[0xF0], ac_ht.len[0xF0]);
            zeros -= 16;
        }
        const int sz = jpeg_bit_size(v);
        const uint8_t sym = static_cast<uint8_t>((zeros << 4) | sz);
        bw.put_bits(ac_ht.code[sym], ac_ht.len[sym]);
        const uint32_t vbits = (v > 0) ? static_cast<uint32_t>(v)
                                       : static_cast<uint32_t>(v + (1 << sz) - 1);
        bw.put_bits(vbits, sz);
        zeros = 0;
    }
    if (last_nz < 63) {
        bw.put_bits(ac_ht.code[0x00], ac_ht.len[0x00]); // EOB
    }
}

void write_jpeg_marker(std::string& out, uint8_t marker, const uint8_t* payload, size_t len) {
    out.push_back(static_cast<char>(0xFF));
    out.push_back(static_cast<char>(marker));
    const uint16_t seg_len = static_cast<uint16_t>(len + 2);
    out.push_back(static_cast<char>((seg_len >> 8) & 0xFF));
    out.push_back(static_cast<char>(seg_len & 0xFF));
    if (len > 0) out.append(reinterpret_cast<const char*>(payload), len);
}

void write_jpeg_dht(std::string& out, uint8_t tc_th, const uint8_t bits[16], const uint8_t* vals, size_t nvals) {
    std::vector<uint8_t> seg;
    seg.reserve(1 + 16 + nvals);
    seg.push_back(tc_th);
    seg.insert(seg.end(), bits, bits + 16);
    seg.insert(seg.end(), vals, vals + nvals);
    write_jpeg_marker(out, 0xC4, seg.data(), seg.size());
}

// ============================================================================
// Animated GIF89a 12-bit LZW Encoder + 6x7x6 Palette
// ============================================================================

struct GifPalette {
    uint8_t rgb[256 * 3]{};
    GifPalette() {
        int idx = 0;
        for (int r = 0; r < 6; ++r) {
            for (int g = 0; g < 7; ++g) {
                for (int b = 0; b < 6; ++b) {
                    rgb[idx * 3 + 0] = static_cast<uint8_t>(r * 255 / 5);
                    rgb[idx * 3 + 1] = static_cast<uint8_t>(g * 255 / 6);
                    rgb[idx * 3 + 2] = static_cast<uint8_t>(b * 255 / 5);
                    ++idx;
                }
            }
        }
        // Remaining 4 entries: fine grays
        constexpr uint8_t kGrays[4] = {32, 96, 160, 224};
        for (int k = 0; k < 4; ++k) {
            rgb[idx * 3 + 0] = kGrays[k];
            rgb[idx * 3 + 1] = kGrays[k];
            rgb[idx * 3 + 2] = kGrays[k];
            ++idx;
        }
    }
};

const GifPalette& gif_palette() {
    static const GifPalette kPal;
    return kPal;
}

constexpr int kBayer4x4[4][4] = {
    { 0,  8,  2, 10},
    {12,  4, 14,  6},
    { 3, 11,  1,  9},
    {15,  7, 13,  5}
};

inline uint8_t rgb_to_gif_idx(uint8_t r, uint8_t g, uint8_t b, int x, int y) noexcept {
    const int d = (kBayer4x4[y & 3][x & 3] - 8) * 3;
    const int rr = std::clamp(static_cast<int>(r) + d, 0, 255);
    const int gg = std::clamp(static_cast<int>(g) + d, 0, 255);
    const int bb = std::clamp(static_cast<int>(b) + d, 0, 255);
    const int ri = (rr * 5 + 127) / 255;
    const int gi = (gg * 6 + 127) / 255;
    const int bi = (bb * 5 + 127) / 255;
    return static_cast<uint8_t>((ri * 7 + gi) * 6 + bi);
}

void write_gif_lzw(std::string& out, const std::vector<uint8_t>& indices) {
    constexpr int kMinCodeSize = 8;
    constexpr int kClearCode   = 256;
    constexpr int kEoiCode     = 257;
    constexpr int kMaxCodes    = 4096;

    out.push_back(static_cast<char>(kMinCodeSize));

    std::vector<uint8_t> sub_block;
    sub_block.reserve(256);
    uint32_t bit_buf   = 0;
    int      bit_count = 0;

    auto flush_sub = [&]() {
        if (sub_block.empty()) return;
        out.push_back(static_cast<char>(sub_block.size()));
        out.append(reinterpret_cast<const char*>(sub_block.data()), sub_block.size());
        sub_block.clear();
    };
    auto emit_code = [&](int code, int width) {
        bit_buf |= (static_cast<uint32_t>(code) << bit_count);
        bit_count += width;
        while (bit_count >= 8) {
            sub_block.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf >>= 8;
            bit_count -= 8;
            if (sub_block.size() == 255u) flush_sub();
        }
    };

    // Open-addressed hash table for (prefix, byte) -> code (fixed size 8192)
    constexpr int kHashSize = 8192;
    std::array<int32_t, kHashSize> h_key;
    std::array<int16_t, kHashSize> h_val;
    h_key.fill(-1);

    int next_code = kEoiCode + 1;
    int code_bits = kMinCodeSize + 1;

    emit_code(kClearCode, code_bits);
    if (!indices.empty()) {
        int prefix = indices[0];
        for (size_t i = 1; i < indices.size(); ++i) {
            const int k   = indices[i];
            const int key = (prefix << 8) | k;
            int slot = ((prefix << 4) ^ k) & (kHashSize - 1);
            int found = -1;
            while (h_key[slot] != -1) {
                if (h_key[slot] == key) { found = h_val[slot]; break; }
                slot = (slot + 1) & (kHashSize - 1);
            }
            if (found >= 0) {
                prefix = found;
            } else {
                emit_code(prefix, code_bits);
                if (next_code < kMaxCodes) {
                    h_key[slot] = key;
                    h_val[slot] = static_cast<int16_t>(next_code);
                    if (next_code == (1 << code_bits) && code_bits < 12) {
                        ++code_bits;
                    }
                    ++next_code;
                } else {
                    emit_code(kClearCode, code_bits);
                    h_key.fill(-1);
                    next_code = kEoiCode + 1;
                    code_bits = kMinCodeSize + 1;
                }
                prefix = k;
            }
        }
        emit_code(prefix, code_bits);
    }
    emit_code(kEoiCode, code_bits);
    if (bit_count > 0) {
        sub_block.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
    }
    flush_sub();
    out.push_back(0x00); // Block terminator
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

} // namespace

std::string encode_rgb_jpeg(const std::vector<uint8_t>& rgb, int width, int height, int quality) {
    if (width <= 0 || height <= 0) return {};
    const int q = std::clamp(quality, 10, 100);
    const int scale = (q < 50) ? (5000 / q) : (200 - 2 * q);

    uint8_t q_lum_zz[64], q_chr_zz[64];
    float   inv_lum_zz[64], inv_chr_zz[64];
    for (int i = 0; i < 64; ++i) {
        const int idx = kZigzag[i];
        int lv = (static_cast<int>(kStdLumQuant[idx]) * scale + 50) / 100;
        int cv = (static_cast<int>(kStdChrQuant[idx]) * scale + 50) / 100;
        lv = std::clamp(lv, 1, 255);
        cv = std::clamp(cv, 1, 255);
        q_lum_zz[i]   = static_cast<uint8_t>(lv);
        q_chr_zz[i]   = static_cast<uint8_t>(cv);
        inv_lum_zz[i] = 1.0f / static_cast<float>(lv);
        inv_chr_zz[i] = 1.0f / static_cast<float>(cv);
    }

    std::string out;
    out.reserve(static_cast<size_t>(width) * static_cast<size_t>(height) / 2 + 1024);

    // SOI
    out.push_back(static_cast<char>(0xFF));
    out.push_back(static_cast<char>(0xD8));

    // APP0 JFIF
    constexpr uint8_t kJfif[14] = {'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    write_jpeg_marker(out, 0xE0, kJfif, sizeof(kJfif));

    // DQT (0 = lum, 1 = chr)
    {
        uint8_t dqt[65];
        dqt[0] = 0x00;
        std::memcpy(dqt + 1, q_lum_zz, 64);
        write_jpeg_marker(out, 0xDB, dqt, 65);
        dqt[0] = 0x01;
        std::memcpy(dqt + 1, q_chr_zz, 64);
        write_jpeg_marker(out, 0xDB, dqt, 65);
    }

    // SOF0 (Baseline DCT, 8-bit, 3 components 4:4:4)
    {
        uint8_t sof[15] = {
            8,
            static_cast<uint8_t>((height >> 8) & 0xFF), static_cast<uint8_t>(height & 0xFF),
            static_cast<uint8_t>((width >> 8) & 0xFF),  static_cast<uint8_t>(width & 0xFF),
            3,
            1, 0x11, 0, // Y:  1x1, Q0
            2, 0x11, 1, // Cb: 1x1, Q1
            3, 0x11, 1  // Cr: 1x1, Q1
        };
        write_jpeg_marker(out, 0xC0, sof, sizeof(sof));
    }

    // DHT (DC lum 0x00, AC lum 0x10, DC chr 0x01, AC chr 0x11)
    write_jpeg_dht(out, 0x00, kDcLumBits, kDcLumVals, sizeof(kDcLumVals));
    write_jpeg_dht(out, 0x10, kAcLumBits, kAcLumVals, sizeof(kAcLumVals));
    write_jpeg_dht(out, 0x01, kDcChrBits, kDcChrVals, sizeof(kDcChrVals));
    write_jpeg_dht(out, 0x11, kAcChrBits, kAcChrVals, sizeof(kAcChrVals));

    // SOS
    {
        uint8_t sos[10] = {
            3,
            1, 0x00, // Y:  DC0/AC0
            2, 0x11, // Cb: DC1/AC1
            3, 0x11, // Cr: DC1/AC1
            0, 63, 0
        };
        write_jpeg_marker(out, 0xDA, sos, sizeof(sos));
    }

    const auto& tbls = jpeg_tables();
    JpegBitWriter bw{out};
    int prev_y = 0, prev_cb = 0, prev_cr = 0;
    float blk_y[64], blk_cb[64], blk_cr[64];
    int   zz_y[64],  zz_cb[64],  zz_cr[64];

    const size_t rgb_size = rgb.size();
    for (int by = 0; by < height; by += 8) {
        for (int bx = 0; bx < width; bx += 8) {
            for (int dy = 0; dy < 8; ++dy) {
                const int py = std::min(by + dy, height - 1);
                for (int dx = 0; dx < 8; ++dx) {
                    const int px = std::min(bx + dx, width - 1);
                    const size_t idx = (static_cast<size_t>(py) * static_cast<size_t>(width) + static_cast<size_t>(px)) * 3u;
                    const float r = (idx + 0 < rgb_size) ? static_cast<float>(rgb[idx + 0]) : 0.0f;
                    const float g = (idx + 1 < rgb_size) ? static_cast<float>(rgb[idx + 1]) : 0.0f;
                    const float b = (idx + 2 < rgb_size) ? static_cast<float>(rgb[idx + 2]) : 0.0f;
                    const int bi = dy * 8 + dx;
                    blk_y[bi]  =  0.299000f * r + 0.587000f * g + 0.114000f * b - 128.0f;
                    blk_cb[bi] = -0.168736f * r - 0.331264f * g + 0.500000f * b;
                    blk_cr[bi] =  0.500000f * r - 0.418688f * g - 0.081312f * b;
                }
            }
            fdct_quant_8x8(blk_y,  inv_lum_zz, zz_y);
            fdct_quant_8x8(blk_cb, inv_chr_zz, zz_cb);
            fdct_quant_8x8(blk_cr, inv_chr_zz, zz_cr);
            encode_jpeg_block(bw, zz_y,  prev_y,  tbls.dc_lum, tbls.ac_lum);
            encode_jpeg_block(bw, zz_cb, prev_cb, tbls.dc_chr, tbls.ac_chr);
            encode_jpeg_block(bw, zz_cr, prev_cr, tbls.dc_chr, tbls.ac_chr);
        }
    }
    bw.flush();

    // EOI
    out.push_back(static_cast<char>(0xFF));
    out.push_back(static_cast<char>(0xD9));
    return out;
}

std::string encode_mjpeg_avi(const std::vector<std::vector<uint8_t>>& frames_rgb,
                             int                                      width,
                             int                                      height,
                             int                                      fps,
                             int                                      quality) {
    if (frames_rgb.empty() || width <= 0 || height <= 0) return {};
    const uint32_t eff_fps  = static_cast<uint32_t>(std::max(1, fps));
    const uint32_t n_frames = static_cast<uint32_t>(frames_rgb.size());

    std::vector<std::string> jpegs;
    jpegs.reserve(n_frames);
    uint32_t max_frame_bytes = 0;
    size_t   total_jpeg_bytes = 0;
    for (const auto& fr : frames_rgb) {
        std::string jpg = encode_rgb_jpeg(fr, width, height, quality);
        max_frame_bytes = std::max<uint32_t>(max_frame_bytes, static_cast<uint32_t>(jpg.size()));
        total_jpeg_bytes += jpg.size() + 10u;
        jpegs.push_back(std::move(jpg));
    }

    std::string out;
    out.reserve(total_jpeg_bytes + n_frames * 16u + 512u);

    // RIFF header
    out.append("RIFF", 4);
    const size_t riff_size_pos = out.size();
    push_le32(out, 0);
    out.append("AVI ", 4);

    // LIST hdrl
    out.append("LIST", 4);
    const size_t hdrl_size_pos = out.size();
    push_le32(out, 0);
    const size_t hdrl_start = out.size();
    out.append("hdrl", 4);

    // avih (56 bytes)
    out.append("avih", 4);
    push_le32(out, 56u);
    push_le32(out, 1000000u / eff_fps);                 // dwMicroSecPerFrame
    push_le32(out, max_frame_bytes * eff_fps);          // dwMaxBytesPerSec
    push_le32(out, 0u);                                 // dwPaddingGranularity
    push_le32(out, 0x00000010u);                        // dwFlags (AVIF_HASINDEX)
    push_le32(out, n_frames);                           // dwTotalFrames
    push_le32(out, 0u);                                 // dwInitialFrames
    push_le32(out, 1u);                                 // dwStreams
    push_le32(out, max_frame_bytes);                    // dwSuggestedBufferSize
    push_le32(out, static_cast<uint32_t>(width));       // dwWidth
    push_le32(out, static_cast<uint32_t>(height));      // dwHeight
    push_le32(out, 0u); push_le32(out, 0u); push_le32(out, 0u); push_le32(out, 0u);

    // LIST strl
    out.append("LIST", 4);
    const size_t strl_size_pos = out.size();
    push_le32(out, 0);
    const size_t strl_start = out.size();
    out.append("strl", 4);

    // strh (56 bytes)
    out.append("strh", 4);
    push_le32(out, 56u);
    out.append("vids", 4);                              // fccType
    out.append("MJPG", 4);                              // fccHandler
    push_le32(out, 0u);                                 // dwFlags
    push_le16(out, 0u); push_le16(out, 0u);             // wPriority, wLanguage
    push_le32(out, 0u);                                 // dwInitialFrames
    push_le32(out, 1u);                                 // dwScale
    push_le32(out, eff_fps);                            // dwRate
    push_le32(out, 0u);                                 // dwStart
    push_le32(out, n_frames);                           // dwLength
    push_le32(out, max_frame_bytes);                    // dwSuggestedBufferSize
    push_le32(out, 10000u);                             // dwQuality
    push_le32(out, 0u);                                 // dwSampleSize
    push_le16(out, 0u); push_le16(out, 0u);
    push_le16(out, static_cast<uint16_t>(width));
    push_le16(out, static_cast<uint16_t>(height));

    // strf (40 bytes BITMAPINFOHEADER)
    out.append("strf", 4);
    push_le32(out, 40u);
    push_le32(out, 40u);                                // biSize
    push_le32(out, static_cast<uint32_t>(width));       // biWidth
    push_le32(out, static_cast<uint32_t>(height));      // biHeight
    push_le16(out, 1u);                                 // biPlanes
    push_le16(out, 24u);                                // biBitCount
    out.append("MJPG", 4);                              // biCompression
    push_le32(out, static_cast<uint32_t>(width * height * 3));
    push_le32(out, 0u); push_le32(out, 0u); push_le32(out, 0u); push_le32(out, 0u);

    patch_le32(out, strl_size_pos, static_cast<uint32_t>(out.size() - strl_start));
    patch_le32(out, hdrl_size_pos, static_cast<uint32_t>(out.size() - hdrl_start));

    // LIST movi
    out.append("LIST", 4);
    const size_t movi_size_pos = out.size();
    push_le32(out, 0);
    const size_t movi_start = out.size();
    out.append("movi", 4);

    struct IdxEntry { uint32_t offset; uint32_t size; };
    std::vector<IdxEntry> idx;
    idx.reserve(n_frames);
    for (const auto& jpg : jpegs) {
        const uint32_t rel_off = static_cast<uint32_t>(out.size() - movi_start);
        const uint32_t jsz     = static_cast<uint32_t>(jpg.size());
        idx.push_back({rel_off, jsz});
        out.append("00dc", 4);
        push_le32(out, jsz);
        out.append(jpg);
        if (jsz & 1u) out.push_back(0x00);
    }
    patch_le32(out, movi_size_pos, static_cast<uint32_t>(out.size() - movi_start));

    // idx1
    out.append("idx1", 4);
    push_le32(out, static_cast<uint32_t>(idx.size() * 16u));
    for (const auto& e : idx) {
        out.append("00dc", 4);
        push_le32(out, 0x00000010u); // AVIIF_KEYFRAME
        push_le32(out, e.offset);
        push_le32(out, e.size);
    }

    patch_le32(out, riff_size_pos, static_cast<uint32_t>(out.size() - 8u));
    return out;
}

std::string encode_animated_gif(const std::vector<std::vector<uint8_t>>& frames_rgb,
                                int                                      width,
                                int                                      height,
                                int                                      fps) {
    if (frames_rgb.empty() || width <= 0 || height <= 0) return {};
    const uint16_t delay_cs = static_cast<uint16_t>(std::max(2, static_cast<int>(std::lround(100.0 / std::max(1, fps)))));

    std::string out;
    out.reserve(frames_rgb.size() * static_cast<size_t>(width) * static_cast<size_t>(height) / 2 + 1024);

    // Header + Logical Screen Descriptor
    out.append("GIF89a", 6);
    push_le16(out, static_cast<uint16_t>(width));
    push_le16(out, static_cast<uint16_t>(height));
    out.push_back(static_cast<char>(0xF7)); // GCT present, 8-bit color res, 256 colors (2^(7+1))
    out.push_back(0x00);                    // Background color index
    out.push_back(0x00);                    // Pixel aspect ratio

    // Global Color Table (256 * 3 bytes)
    out.append(reinterpret_cast<const char*>(gif_palette().rgb), 256 * 3);

    // NETSCAPE2.0 infinite loop application extension
    if (frames_rgb.size() > 1u) {
        constexpr uint8_t kNetscape[19] = {
            0x21, 0xFF, 0x0B,
            'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0',
            0x03, 0x01, 0x00, 0x00, 0x00
        };
        out.append(reinterpret_cast<const char*>(kNetscape), sizeof(kNetscape));
    }

    std::vector<uint8_t> indices(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (const auto& fr : frames_rgb) {
        // Graphic Control Extension
        out.push_back(static_cast<char>(0x21));
        out.push_back(static_cast<char>(0xF9));
        out.push_back(static_cast<char>(0x04));
        out.push_back(static_cast<char>(0x04)); // Disposal = do not dispose, no transparency
        push_le16(out, delay_cs);
        out.push_back(0x00);
        out.push_back(0x00);

        // Image Descriptor
        out.push_back(static_cast<char>(0x2C));
        push_le16(out, 0u);
        push_le16(out, 0u);
        push_le16(out, static_cast<uint16_t>(width));
        push_le16(out, static_cast<uint16_t>(height));
        out.push_back(0x00); // No local color table, non-interlaced

        const size_t fsz = fr.size();
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t pi = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
                const size_t ri = pi * 3u;
                const uint8_t r = (ri + 0 < fsz) ? fr[ri + 0] : 0;
                const uint8_t g = (ri + 1 < fsz) ? fr[ri + 1] : 0;
                const uint8_t b = (ri + 2 < fsz) ? fr[ri + 2] : 0;
                indices[pi] = rgb_to_gif_idx(r, g, b, x, y);
            }
        }
        write_gif_lzw(out, indices);
    }

    out.push_back(static_cast<char>(0x3B)); // GIF Trailer
    return out;
}

std::string encode_y4m(const std::vector<std::vector<uint8_t>>& frames_rgb,
                       int                                      width,
                       int                                      height,
                       int                                      fps) {
    if (frames_rgb.empty() || width <= 0 || height <= 0) return {};
    const int eff_fps = std::max(1, fps);
    const int w = (width & 1) ? (width + 1) : width;
    const int h = (height & 1) ? (height + 1) : height;
    const int cw = w / 2;
    const int ch = h / 2;

    std::ostringstream hdr;
    hdr << "YUV4MPEG2 W" << w << " H" << h << " F" << eff_fps << ":1 Ip C420jpeg\n";
    std::string out = hdr.str();
    const size_t y_bytes  = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t uv_bytes = static_cast<size_t>(cw) * static_cast<size_t>(ch);
    out.reserve(out.size() + frames_rgb.size() * (6u + y_bytes + 2u * uv_bytes));

    std::vector<uint8_t> y_plane(y_bytes);
    std::vector<uint8_t> cb_plane(uv_bytes);
    std::vector<uint8_t> cr_plane(uv_bytes);

    for (const auto& fr : frames_rgb) {
        const size_t fsz = fr.size();
        auto get_rgb = [&](int px, int py, float& r, float& g, float& b) {
            const int sx = std::min(px, width - 1);
            const int sy = std::min(py, height - 1);
            const size_t idx = (static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(sx)) * 3u;
            r = (idx + 0 < fsz) ? static_cast<float>(fr[idx + 0]) : 0.0f;
            g = (idx + 1 < fsz) ? static_cast<float>(fr[idx + 1]) : 0.0f;
            b = (idx + 2 < fsz) ? static_cast<float>(fr[idx + 2]) : 0.0f;
        };

        for (int py = 0; py < h; ++py) {
            for (int px = 0; px < w; ++px) {
                float r, g, b;
                get_rgb(px, py, r, g, b);
                y_plane[static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px)] =
                    clamp_u8(static_cast<int>(std::lround(0.299f * r + 0.587f * g + 0.114f * b)));
            }
        }
        for (int cy = 0; cy < ch; ++cy) {
            for (int cx = 0; cx < cw; ++cx) {
                float rsum = 0.0f, gsum = 0.0f, bsum = 0.0f;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        float r, g, b;
                        get_rgb(cx * 2 + dx, cy * 2 + dy, r, g, b);
                        rsum += r; gsum += g; bsum += b;
                    }
                }
                const float r = rsum * 0.25f, g = gsum * 0.25f, b = bsum * 0.25f;
                const size_t ci = static_cast<size_t>(cy) * static_cast<size_t>(cw) + static_cast<size_t>(cx);
                cb_plane[ci] = clamp_u8(static_cast<int>(std::lround(-0.168736f * r - 0.331264f * g + 0.500000f * b + 128.0f)));
                cr_plane[ci] = clamp_u8(static_cast<int>(std::lround( 0.500000f * r - 0.418688f * g - 0.081312f * b + 128.0f)));
            }
        }
        out.append("FRAME\n", 6);
        out.append(reinterpret_cast<const char*>(y_plane.data()), y_bytes);
        out.append(reinterpret_cast<const char*>(cb_plane.data()), uv_bytes);
        out.append(reinterpret_cast<const char*>(cr_plane.data()), uv_bytes);
    }
    return out;
}

bool inspect_video_bytes(const std::string& bytes, VideoContainerInfo& out) {
    out = VideoContainerInfo{};
    if (bytes.size() < 12u) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());

    // 1. RIFF AVI
    if (std::memcmp(p, "RIFF", 4) == 0 && std::memcmp(p + 8, "AVI ", 4) == 0 && bytes.size() >= 88u) {
        out.format = VideoFormat::Avi;
        size_t pos = bytes.find("avih");
        if (pos != std::string::npos && pos + 8 + 40 <= bytes.size()) {
            const uint8_t* a = p + pos + 8;
            const uint32_t us_per_frame = rd_le32(a + 0);
            out.fps    = (us_per_frame > 0) ? static_cast<int>(std::lround(1000000.0 / us_per_frame)) : 0;
            out.frames = static_cast<int>(rd_le32(a + 16));
            out.width  = static_cast<int>(rd_le32(a + 32));
            out.height = static_cast<int>(rd_le32(a + 36));
            out.valid  = (out.width > 0 && out.height > 0 && out.frames > 0);
            return out.valid;
        }
        return false;
    }

    // 2. GIF89a / GIF87a
    if ((std::memcmp(p, "GIF89a", 6) == 0 || std::memcmp(p, "GIF87a", 6) == 0) && bytes.size() >= 14u) {
        out.format = VideoFormat::Gif;
        out.width  = static_cast<int>(rd_le16(p + 6));
        out.height = static_cast<int>(rd_le16(p + 8));
        // Count GCE or image descriptors roughly by checking trailer 0x3B
        out.valid  = (out.width > 0 && out.height > 0 && static_cast<uint8_t>(bytes.back()) == 0x3Bu);
        return out.valid;
    }

    // 3. YUV4MPEG2 (.y4m)
    if (bytes.compare(0, 9, "YUV4MPEG2") == 0) {
        out.format = VideoFormat::Y4m;
        const size_t nl = bytes.find('\n');
        if (nl == std::string::npos) return false;
        const std::string hdr = bytes.substr(0, nl);
        auto parse_tag = [&](char tag) -> int {
            const std::string pat = std::string(" ") + tag;
            const size_t pos = hdr.find(pat);
            if (pos == std::string::npos) return 0;
            return std::atoi(hdr.c_str() + pos + 2);
        };
        out.width  = parse_tag('W');
        out.height = parse_tag('H');
        out.fps    = parse_tag('F');
        // Count FRAME markers
        int n_fr = 0;
        size_t fpos = nl + 1;
        const size_t frame_payload = static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3u / 2u;
        while (fpos + 6 <= bytes.size() && bytes.compare(fpos, 6, "FRAME\n") == 0) {
            ++n_fr;
            fpos += 6u + frame_payload;
        }
        out.frames = n_fr;
        out.valid  = (out.width > 0 && out.height > 0 && out.frames > 0);
        return out.valid;
    }

    // 4. ISO BMFF MP4 (ftyp box)
    if (bytes.size() >= 12u && std::memcmp(p + 4, "ftyp", 4) == 0) {
        out.format = VideoFormat::Mp4;
        out.valid  = true;
        return true;
    }

    // 5. PNG (single-frame Text-to-Image)
    ImageInfo img;
    if (inspect_or_decode_image(bytes, img)) {
        out.format = VideoFormat::Png;
        out.width  = img.width;
        out.height = img.height;
        out.frames = 1;
        out.fps    = 1;
        out.valid  = true;
        return true;
    }
    return false;
}

std::string find_ffmpeg_binary() {
#if defined(__EMSCRIPTEN__) || defined(_WIN32)
    return {};
#else
    auto check_exec = [](const std::string& p) -> bool {
        return !p.empty() && ::access(p.c_str(), X_OK) == 0;
    };
    if (const char* path_env = std::getenv("PATH")) {
        std::string raw(path_env);
        size_t pos = 0;
        while (pos <= raw.size()) {
            const size_t sep = raw.find(':', pos);
            std::string dir = (sep == std::string::npos) ? raw.substr(pos) : raw.substr(pos, sep - pos);
            if (!dir.empty()) {
                std::string cand = dir + "/ffmpeg";
                if (check_exec(cand)) return cand;
            }
            if (sep == std::string::npos) break;
            pos = sep + 1;
        }
    }
    for (const char* cand : {"/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"}) {
        if (check_exec(cand)) return cand;
    }
    return {};
#endif
}

bool has_ffmpeg() {
    return !find_ffmpeg_binary().empty();
}

bool write_mp4_via_ffmpeg(const std::string&                       out_path,
                          const std::vector<std::vector<uint8_t>>& frames_rgb,
                          int                                      width,
                          int                                      height,
                          int                                      fps,
                          std::string*                             out_err) {
#if defined(__EMSCRIPTEN__) || defined(_WIN32)
    (void)out_path; (void)frames_rgb; (void)width; (void)height; (void)fps;
    if (out_err) *out_err = "ffmpeg pipe is unavailable on this platform";
    return false;
#else
    if (frames_rgb.empty() || width <= 0 || height <= 0 || out_path.empty()) {
        if (out_err) *out_err = "Invalid video frames or output path for MP4 encoding";
        return false;
    }
    const std::string ffmpeg_bin = find_ffmpeg_binary();
    if (ffmpeg_bin.empty()) {
        if (out_err) *out_err = "ffmpeg binary not found on PATH";
        return false;
    }

    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        if (out_err) *out_err = "Failed to create pipe for ffmpeg";
        return false;
    }

    const std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
    const std::string fps_arg  = std::to_string(std::max(1, fps));
    const std::string vf_arg   = "pad=ceil(iw/2)*2:ceil(ih/2)*2";

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        if (out_err) *out_err = "fork() failed launching ffmpeg";
        return false;
    }
    if (pid == 0) {
        ::dup2(pipefd[0], STDIN_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        std::vector<char*> argv_exec = {
            const_cast<char*>(ffmpeg_bin.c_str()),
            const_cast<char*>("-y"),
            const_cast<char*>("-loglevel"), const_cast<char*>("error"),
            const_cast<char*>("-f"), const_cast<char*>("rawvideo"),
            const_cast<char*>("-pixel_format"), const_cast<char*>("rgb24"),
            const_cast<char*>("-video_size"), const_cast<char*>(size_arg.c_str()),
            const_cast<char*>("-framerate"), const_cast<char*>(fps_arg.c_str()),
            const_cast<char*>("-i"), const_cast<char*>("-"),
            const_cast<char*>("-vf"), const_cast<char*>(vf_arg.c_str()),
            const_cast<char*>("-c:v"), const_cast<char*>("libx264"),
            const_cast<char*>("-preset"), const_cast<char*>("fast"),
            const_cast<char*>("-crf"), const_cast<char*>("18"),
            const_cast<char*>("-pix_fmt"), const_cast<char*>("yuv420p"),
            const_cast<char*>("-movflags"), const_cast<char*>("+faststart"),
            const_cast<char*>(out_path.c_str()),
            nullptr
        };
        ::execvp(ffmpeg_bin.c_str(), argv_exec.data());
        ::_exit(127);
    }

    ::close(pipefd[0]);
    const size_t expected_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    std::vector<uint8_t> pad_buf;
    bool write_ok = true;
    for (const auto& fr : frames_rgb) {
        const uint8_t* ptr = fr.data();
        if (fr.size() < expected_bytes) {
            pad_buf.assign(expected_bytes, 0);
            std::memcpy(pad_buf.data(), fr.data(), fr.size());
            ptr = pad_buf.data();
        }
        size_t written = 0;
        while (written < expected_bytes) {
            ssize_t n = ::write(pipefd[1], ptr + written, expected_bytes - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                write_ok = false;
                break;
            }
            written += static_cast<size_t>(n);
        }
        if (!write_ok) break;
    }
    ::close(pipefd[1]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    const bool ok = write_ok && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!ok && out_err) {
        *out_err = "ffmpeg H.264 encoding failed (exit=" +
                   std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) + ")";
    }
    return ok;
#endif
}

VideoFormat detect_video_format_from_path(const std::string& path) {
    const std::string ext = to_lower_ascii(std::filesystem::path(path).extension().string());
    if (ext == ".mp4" || ext == ".m4v") return VideoFormat::Mp4;
    if (ext == ".avi")                  return VideoFormat::Avi;
    if (ext == ".gif")                  return VideoFormat::Gif;
    if (ext == ".y4m")                  return VideoFormat::Y4m;
    if (ext == ".png")                  return VideoFormat::Png;
    return VideoFormat::Mp4;
}

const char* video_format_mime_type(VideoFormat fmt) noexcept {
    switch (fmt) {
        case VideoFormat::Mp4: return "video/mp4";
        case VideoFormat::Avi: return "video/x-msvideo";
        case VideoFormat::Gif: return "image/gif";
        case VideoFormat::Y4m: return "video/x-yuv4mpeg";
        case VideoFormat::Png: return "image/png";
        default:               return "application/octet-stream";
    }
}

const char* video_format_ext(VideoFormat fmt) noexcept {
    switch (fmt) {
        case VideoFormat::Mp4: return ".mp4";
        case VideoFormat::Avi: return ".avi";
        case VideoFormat::Gif: return ".gif";
        case VideoFormat::Y4m: return ".y4m";
        case VideoFormat::Png: return ".png";
        default:               return ".avi";
    }
}

bool save_video_file(const std::string&                       path,
                     const std::vector<std::vector<uint8_t>>& frames_rgb,
                     int                                      width,
                     int                                      height,
                     int                                      fps,
                     VideoFormat                              fmt,
                     std::string*                             out_actual_path,
                     std::string*                             out_status) {
    if (frames_rgb.empty() || width <= 0 || height <= 0 || path.empty()) {
        if (out_status) *out_status = "Empty video frames or invalid path";
        return false;
    }

    VideoFormat target = (fmt == VideoFormat::Auto) ? detect_video_format_from_path(path) : fmt;
    std::string actual_path = path;

    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    if (target == VideoFormat::Mp4) {
        std::string ff_err;
        if (write_mp4_via_ffmpeg(path, frames_rgb, width, height, fps, &ff_err)) {
            if (out_actual_path) *out_actual_path = path;
            if (out_status) *out_status = "Encoded H.264 MP4 via ffmpeg";
            return true;
        }
        // Clean fallback to zero-dependency playable MJPEG .avi
        std::filesystem::path p(path);
        p.replace_extension(".avi");
        actual_path = p.string();
        std::string avi = encode_mjpeg_avi(frames_rgb, width, height, fps);
        std::ofstream ofs(actual_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (out_status) *out_status = "ffmpeg failed (" + ff_err + ") and failed to write fallback " + actual_path;
            return false;
        }
        ofs.write(avi.data(), static_cast<std::streamsize>(avi.size()));
        ofs.flush();
        if (out_actual_path) *out_actual_path = actual_path;
        if (out_status) *out_status = "Fallback to MJPEG AVI (" + ff_err + ")";
        return ofs.good();
    }

    std::string bytes;
    if (target == VideoFormat::Png) {
        bytes = encode_rgb_png(frames_rgb[0], width, height);
    } else if (target == VideoFormat::Avi) {
        bytes = encode_mjpeg_avi(frames_rgb, width, height, fps);
    } else if (target == VideoFormat::Gif) {
        bytes = encode_animated_gif(frames_rgb, width, height, fps);
    } else if (target == VideoFormat::Y4m) {
        bytes = encode_y4m(frames_rgb, width, height, fps);
    }
    if (bytes.empty()) {
        if (out_status) *out_status = "Failed to encode video payload";
        return false;
    }

    std::ofstream ofs(actual_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (out_status) *out_status = "Failed to open output file: " + actual_path;
        return false;
    }
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ofs.flush();
    if (out_actual_path) *out_actual_path = actual_path;
    if (out_status) *out_status = std::string("Encoded ") + video_format_ext(target) + " (" + std::to_string(bytes.size()) + " bytes)";
    return ofs.good();
}

} // namespace llmoo::media
