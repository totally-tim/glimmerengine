// Exact Muse Glimmer 1.5 Image Processor (ViT-G/14).
// Adapted from chonkengine-dual-sparks/src/text/image_processor.cpp and SGLang MuseGlimmerImageProcessor.
#include "text/image_processor.h"

#include <cstdlib>
#include <cstddef>

namespace {
constexpr std::size_t kMaxDecoderAllocation = 256ULL << 20;
constexpr std::size_t kMaxDecoderBytes      = 512ULL << 20;
thread_local std::size_t decoder_bytes      = 0;

struct alignas(std::max_align_t) ImageAllocation {
    std::size_t bytes;
};

void* image_realloc(void* ptr, std::size_t bytes) {
    if (bytes > kMaxDecoderAllocation || bytes > kMaxDecoderBytes - decoder_bytes) return nullptr;
    auto* old           = ptr ? static_cast<ImageAllocation*>(ptr) - 1 : nullptr;
    const auto previous = old ? old->bytes : 0;
    auto* next          = static_cast<ImageAllocation*>(std::realloc(old, sizeof(ImageAllocation) + bytes));
    if (!next) return nullptr;
    next->bytes   = bytes;
    decoder_bytes = decoder_bytes - previous + bytes;
    return next + 1;
}
void* image_malloc(std::size_t bytes) { return image_realloc(nullptr, bytes); }
void image_free(void* ptr) {
    if (!ptr) return;
    auto* allocation = static_cast<ImageAllocation*>(ptr) - 1;
    decoder_bytes -= allocation->bytes;
    std::free(allocation);
}
}  // namespace

#define STBI_MALLOC(n) image_malloc(n)
#define STBI_REALLOC(p, n) image_realloc(p, n)
#define STBI_FREE(p) image_free(p)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmerengine::text {
namespace {

inline std::uint16_t float_to_bf16_rn(float x) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t lsb           = (u >> 16) & 1u;
    const std::uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + rounding_bias) >> 16);
}

std::uint64_t hash_bytes_fnv1a(const std::uint8_t* data, std::size_t size) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<std::uint64_t>(size);
    h *= 1099511628211ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// Catmull-Rom / Keys cubic kernel (a = -0.5) matching PIL / Torchvision BICUBIC antialias=True.
inline float cubic_weight(float x) noexcept {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

std::vector<std::uint8_t> resize_rgb_bicubic_aa(const std::uint8_t* src,
                                                std::int32_t src_w, std::int32_t src_h,
                                                std::int32_t dst_w, std::int32_t dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<std::uint8_t>(src, src + static_cast<std::size_t>(src_w) * src_h * 3);
    }

    // Separable horizontal then vertical pass in FP32 with antialiased support scaling.
    std::vector<float> tmp(static_cast<std::size_t>(src_h) * dst_w * 3, 0.0f);
    {
        const float scale   = static_cast<float>(src_w) / static_cast<float>(dst_w);
        const float filter  = std::max(1.0f, scale);
        const float support = 2.0f * filter;
        const float inv_f   = 1.0f / filter;
        for (std::int32_t x = 0; x < dst_w; ++x) {
            const float center = (static_cast<float>(x) + 0.5f) * scale - 0.5f;
            const std::int32_t x0 = std::max<std::int32_t>(0, static_cast<std::int32_t>(std::floor(center - support)));
            const std::int32_t x1 = std::min<std::int32_t>(src_w - 1, static_cast<std::int32_t>(std::ceil(center + support)));
            std::vector<float> ws;
            ws.reserve(static_cast<std::size_t>(x1 - x0 + 1));
            float wsum = 0.0f;
            for (std::int32_t sx = x0; sx <= x1; ++sx) {
                const float w = cubic_weight((static_cast<float>(sx) - center) * inv_f);
                ws.push_back(w);
                wsum += w;
            }
            const float inv_wsum = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            for (float& w : ws) w *= inv_wsum;

            for (std::int32_t y = 0; y < src_h; ++y) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                const std::uint8_t* row = src + static_cast<std::size_t>(y) * src_w * 3;
                for (std::int32_t sx = x0; sx <= x1; ++sx) {
                    const float w = ws[static_cast<std::size_t>(sx - x0)];
                    r += w * static_cast<float>(row[sx * 3 + 0]);
                    g += w * static_cast<float>(row[sx * 3 + 1]);
                    b += w * static_cast<float>(row[sx * 3 + 2]);
                }
                float* out = tmp.data() + (static_cast<std::size_t>(y) * dst_w + x) * 3;
                out[0]     = r;
                out[1]     = g;
                out[2]     = b;
            }
        }
    }

    std::vector<std::uint8_t> dst(static_cast<std::size_t>(dst_h) * dst_w * 3, 0);
    {
        const float scale   = static_cast<float>(src_h) / static_cast<float>(dst_h);
        const float filter  = std::max(1.0f, scale);
        const float support = 2.0f * filter;
        const float inv_f   = 1.0f / filter;
        for (std::int32_t y = 0; y < dst_h; ++y) {
            const float center = (static_cast<float>(y) + 0.5f) * scale - 0.5f;
            const std::int32_t y0 = std::max<std::int32_t>(0, static_cast<std::int32_t>(std::floor(center - support)));
            const std::int32_t y1 = std::min<std::int32_t>(src_h - 1, static_cast<std::int32_t>(std::ceil(center + support)));
            std::vector<float> ws;
            ws.reserve(static_cast<std::size_t>(y1 - y0 + 1));
            float wsum = 0.0f;
            for (std::int32_t sy = y0; sy <= y1; ++sy) {
                const float w = cubic_weight((static_cast<float>(sy) - center) * inv_f);
                ws.push_back(w);
                wsum += w;
            }
            const float inv_wsum = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            for (float& w : ws) w *= inv_wsum;

            std::uint8_t* out_row = dst.data() + static_cast<std::size_t>(y) * dst_w * 3;
            for (std::int32_t x = 0; x < dst_w; ++x) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (std::int32_t sy = y0; sy <= y1; ++sy) {
                    const float w = ws[static_cast<std::size_t>(sy - y0)];
                    const float* p = tmp.data() + (static_cast<std::size_t>(sy) * dst_w + x) * 3;
                    r += w * p[0];
                    g += w * p[1];
                    b += w * p[2];
                }
                const auto clamp_u8 = [](float v) noexcept -> std::uint8_t {
                    const int iv = static_cast<int>(std::lround(v));
                    return static_cast<std::uint8_t>(std::clamp(iv, 0, 255));
                };
                out_row[x * 3 + 0] = clamp_u8(r);
                out_row[x * 3 + 1] = clamp_u8(g);
                out_row[x * 3 + 2] = clamp_u8(b);
            }
        }
    }
    return dst;
}

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    static constexpr std::array<std::int8_t, 256> kTable = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(52 + c - '0');
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('/')] = 63;
        return t;
    }();
    std::vector<std::uint8_t> out;
    out.reserve((encoded.size() * 3u) / 4u + 1u);
    std::uint32_t acc = 0;
    int bits          = 0;
    for (char ch : encoded) {
        if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ' || ch == '\t') continue;
        const std::int8_t v = kTable[static_cast<unsigned char>(ch)];
        if (v < 0) throw std::invalid_argument("invalid base64 in image data URI");
        acc = (acc << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

}  // namespace

GlimmerImageGrid glimmer_image_grid(std::int32_t height, std::int32_t width,
                                    std::int32_t patch_size, std::int32_t merge_size,
                                    std::int32_t max_tokens) {
    if (height <= 0 || width <= 0 || patch_size <= 0 || merge_size <= 0 || max_tokens <= 0) {
        throw std::invalid_argument("glimmer_image_grid: dimensions must be positive");
    }
    const std::int32_t unit = patch_size * merge_size;  // 28
    double ideal_h          = static_cast<double>(height) / static_cast<double>(unit);
    double ideal_w          = static_cast<double>(width) / static_cast<double>(unit);
    const double ratio      = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }

    const std::array<std::int32_t, 2> hs = {
        static_cast<std::int32_t>(std::floor(ideal_h)),
        static_cast<std::int32_t>(std::ceil(ideal_h)),
    };
    const std::array<std::int32_t, 2> ws = {
        static_cast<std::int32_t>(std::floor(ideal_w)),
        static_cast<std::int32_t>(std::ceil(ideal_w)),
    };

    const double target_ar = static_cast<double>(height) / static_cast<double>(width);
    bool found             = false;
    std::int32_t best_th   = 1;
    std::int32_t best_tw   = 1;
    double best_err        = std::numeric_limits<double>::infinity();

    for (std::int32_t th : hs) {
        for (std::int32_t tw : ws) {
            if (th < 1 || tw < 1) continue;
            if (static_cast<std::int64_t>(th) * tw > max_tokens) continue;
            const double err = std::fabs(static_cast<double>(th) / static_cast<double>(tw) - target_ar);
            if (!found || err < best_err) {
                found    = true;
                best_th  = th;
                best_tw  = tw;
                best_err = err;
            }
        }
    }
    if (!found) {
        best_th = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::llround(ideal_h)));
        best_tw = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::llround(ideal_w)));
    }

    GlimmerImageGrid out;
    out.resized_h = best_th * unit;
    out.resized_w = best_tw * unit;
    out.grid_h    = out.resized_h / patch_size;
    out.grid_w    = out.resized_w / patch_size;
    return out;
}

std::vector<std::uint16_t> replay_image_patches(const ProcessedImage& image) {
    // Pack resized_rgb [resized_h, resized_w, 3] into [grid_h * grid_w, 2 * 3 * 14 * 14] BF16.
    // MuseGlimmerImageProcessor normalizes (x / 255.0 - 0.5) / 0.5 = x * (2 / 255) - 1.0,
    // repeats frame 2x along temporal_patch_size=2, and permutes (t, gh, gw, tp, c, ph, pw).
    constexpr std::int32_t p  = dims::kVisionPatchSize;      // 14
    constexpr std::int32_t tp = dims::kVisionPatchTemporal;  // 2
    constexpr std::int32_t d  = dims::kVisionPatchDim;       // 1176
    const std::size_t n_patches = static_cast<std::size_t>(image.grid_h) * image.grid_w;
    std::vector<std::uint16_t> out(n_patches * static_cast<std::size_t>(d));

    const float scale = 2.0f / 255.0f;  // (x / 255 - 0.5) / 0.5
    for (std::int32_t gh = 0; gh < image.grid_h; ++gh) {
        for (std::int32_t gw = 0; gw < image.grid_w; ++gw) {
            const std::size_t patch_idx = static_cast<std::size_t>(gh) * image.grid_w + gw;
            std::uint16_t* dst = out.data() + patch_idx * static_cast<std::size_t>(d);
            // Frame 0 (first 3*14*14 = 588 elements), then repeated identically for temporal slot 1.
            std::size_t off = 0;
            for (std::int32_t c = 0; c < 3; ++c) {
                for (std::int32_t ph = 0; ph < p; ++ph) {
                    const std::int32_t y = gh * p + ph;
                    const std::uint8_t* row =
                        image.resized_rgb.data() + static_cast<std::size_t>(y) * image.resized_w * 3;
                    for (std::int32_t pw = 0; pw < p; ++pw) {
                        const std::int32_t x = gw * p + pw;
                        const float norm     = static_cast<float>(row[x * 3 + c]) * scale - 1.0f;
                        const std::uint16_t b = float_to_bf16_rn(norm);
                        dst[off]             = b;
                        dst[off + 3 * p * p] = b;  // temporal repeat tp=2
                        ++off;
                    }
                }
            }
        }
    }
    return out;
}

ProcessedImage process_rgb_image(const std::uint8_t* rgb, std::int32_t width,
                                 std::int32_t height, const ImageProcessOptions& options) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::invalid_argument("process_rgb_image: invalid RGB buffer");
    }
    const auto grid = glimmer_image_grid(height, width, options.patch_size,
                                         options.merge_size, options.max_image_tokens);
    ProcessedImage img;
    img.grid_t       = 1;
    img.grid_h       = grid.grid_h;
    img.grid_w       = grid.grid_w;
    img.resized_h    = grid.resized_h;
    img.resized_w    = grid.resized_w;
    img.resized_rgb  = resize_rgb_bicubic_aa(rgb, width, height, grid.resized_w, grid.resized_h);
    img.content_hash = hash_bytes_fnv1a(img.resized_rgb.data(), img.resized_rgb.size());
    img.patches_bf16 = replay_image_patches(img);
    return img;
}

ProcessedImage process_image_bytes(const std::uint8_t* data, std::size_t size,
                                   const ImageProcessOptions& options) {
    if (!data || size == 0 || size > options.max_encoded_bytes) {
        throw std::invalid_argument("process_image_bytes: invalid or oversized image payload");
    }
    int w = 0, h = 0, ch = 0;
    stbi_uc* pixels = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &ch, 3);
    if (!pixels) {
        throw std::invalid_argument(std::string("failed to decode image: ") +
                                    (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    }
    struct Guard {
        stbi_uc* p;
        ~Guard() { stbi_image_free(p); }
    } guard{pixels};
    return process_rgb_image(pixels, w, h, options);
}

ProcessedImage process_image_url(std::string_view url, const ImageProcessOptions& options) {
    constexpr std::string_view kPrefix = "data:image/";
    if (url.substr(0, kPrefix.size()) != kPrefix) {
        throw std::invalid_argument("only base64 data:image/... URIs are supported");
    }
    const auto comma = url.find(',');
    if (comma == std::string_view::npos) {
        throw std::invalid_argument("malformed image data URI (missing comma)");
    }
    const std::string_view meta = url.substr(0, comma);
    if (meta.find(";base64") == std::string_view::npos) {
        throw std::invalid_argument("image data URI must be base64-encoded");
    }
    const auto raw = decode_base64(url.substr(comma + 1));
    return process_image_bytes(raw.data(), raw.size(), options);
}

}  // namespace glimmerengine::text
