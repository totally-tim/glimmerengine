// Hardware Blackwell sm_120a / sm_121a NVFP4 (E2M1 + FP8 E4M3FN group-16) codecs.
// Adapted from cinference/src/ops/linear/nvfp4/nvfp4_codec.cuh and nvfp4_group16_codec.cuh. See NOTICE.
#pragma once

#include "kernels/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace glimmerengine::kernels {

// Hardware E2M1x2 -> FP16x2 (single Blackwell sm_120a instruction).
__device__ __forceinline__ __half2 decode_nvfp4_e2m1x2_f16(__uint8_t storage) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned r;
    const unsigned short h = static_cast<unsigned short>(storage);
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "mov.b16 {b0, b1}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(r)
        : "h"(h));
    return *reinterpret_cast<const __half2*>(&r);
#else
    __nv_fp4x2_e2m1 v;
    v.__x = storage;
    return static_cast<__half2>(v);
#endif
}

// Hardware E2M1x2 -> float2.
__device__ __forceinline__ float2 decode_nvfp4_e2m1x2_f32(std::uint8_t storage) {
    return __half22float2(decode_nvfp4_e2m1x2_f16(storage));
}

// Hardware E2M1x2 -> BF16x2 (Blackwell f16x2 decode + float2 -> bf16x2).
__device__ __forceinline__ __nv_bfloat162 decode_nvfp4_e2m1x2_bf16(std::uint8_t storage) {
    const float2 f = decode_nvfp4_e2m1x2_f32(storage);
    return __floats2bfloat162_rn(f.x, f.y);
}

// Hardware E4M3FN -> float.
__device__ __forceinline__ float decode_e4m3_f32(std::uint8_t storage) {
    __nv_fp8_e4m3 v;
    v.__x = storage;
    return static_cast<float>(v);
}

// Hardware E4M3FN -> __half.
__device__ __forceinline__ __half decode_e4m3_f16(std::uint8_t storage) {
    __nv_fp8_e4m3 v;
    v.__x = storage;
    return static_cast<__half>(v);
}

// Pack 2 floats into one E2M1x2 byte (low nibble = lo, high nibble = hi).
__device__ __forceinline__ std::uint8_t encode_nvfp4_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned result;
    asm("{\n"
        ".reg .b8 b0;\n"
        ".reg .b16 h0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "mov.b16 h0, {b0, b0};\n"
        "cvt.u32.u16 %0, h0;\n"
        "}\n"
        : "=r"(result)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(result & 0xFFu);
#else
    __nv_fp4x2_e2m1 v(make_float2(lo, hi));
    return v.__x;
#endif
}

// Pack 16 floats (8 float2 pairs) into 8 bytes of E2M1 nibbles (two uint32_t words).
__device__ __forceinline__ void encode_nvfp4_e2m1x16(const float2 (&v)[8],
                                                     std::uint32_t& codes_lo,
                                                     std::uint32_t& codes_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
        "mov.b32 %0, {b0,b1,b2,b3};\n"
        "mov.b32 %1, {b4,b5,b6,b7};\n"
        "}\n"
        : "=r"(codes_lo), "=r"(codes_hi)
        : "f"(v[0].x), "f"(v[0].y), "f"(v[1].x), "f"(v[1].y),
          "f"(v[2].x), "f"(v[2].y), "f"(v[3].x), "f"(v[3].y),
          "f"(v[4].x), "f"(v[4].y), "f"(v[5].x), "f"(v[5].y),
          "f"(v[6].x), "f"(v[6].y), "f"(v[7].x), "f"(v[7].y));
#else
    codes_lo = static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[0].x, v[0].y)) |
               (static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[1].x, v[1].y)) << 8) |
               (static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[2].x, v[2].y)) << 16) |
               (static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[3].x, v[3].y)) << 24);
    codes_hi = static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[4].x, v[4].y)) |
               (static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[5].x, v[5].y)) << 8) |
               (static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[6].x, v[6].y)) << 16) |
               (static_cast<std::uint32_t>(encode_nvfp4_e2m1x2(v[7].x, v[7].y)) << 24);
#endif
}

struct alignas(8) Nvfp4Group16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

// Quantize 16 floats with global scale `inv_scale_2` (= 2688.0 / row_amax for dynamic QAT,
// or 1.0 / input_scale for static ModelOpt, or 1.0 for unit-scale global KV cache).
// Dequantized value: E2M1(code) * E4M3(scale) / inv_scale_2.
__device__ __forceinline__ Nvfp4Group16 quantize_nvfp4_group16(const float2 (&vals)[8],
                                                               float inv_scale_2) {
    float max_abs = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        max_abs = fmaxf(max_abs, fmaxf(fabsf(vals[i].x), fabsf(vals[i].y)));
    }
    Nvfp4Group16 out{};
    if (max_abs == 0.0f) return out;

    const float raw_scale = __fdiv_rn(max_abs * inv_scale_2, 6.0f);
    // Clamp E4M3 block scale to [2^-9, 448.0] matching Muse Glimmer QAT spec.
    const float clamped = fminf(448.0f, fmaxf(0x1p-9f, raw_scale));
    out.scale           = __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
    const float dec_s   = decode_e4m3_f32(out.scale);
    if (dec_s == 0.0f) return Nvfp4Group16{};

    const float mul = __fdiv_rn(inv_scale_2, dec_s);
    float2 qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i].x = vals[i].x * mul;
        qv[i].y = vals[i].y * mul;
    }
    encode_nvfp4_e2m1x16(qv, out.codes_lo, out.codes_hi);
    return out;
}

// Unit-global-scale (1.0) NVFP4 KV cache quantization (exact Muse Glimmer 1.5 QAT global KV spec).
__device__ __forceinline__ Nvfp4Group16 quantize_kv_nvfp4_group16(const float2 (&vals)[8]) {
    return quantize_nvfp4_group16(vals, 1.0f);
}

// Fast BF16x2 raw bits -> float2 helper.
__device__ __forceinline__ float2 bf16x2_to_float2(std::uint32_t bits) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bits);
    return __bfloat1622float2(b);
}

}  // namespace glimmerengine::kernels
