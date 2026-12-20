// Standalone GPU kernel unit tests for glimmerengine (sm_120a Blackwell).
// Validates NVFP4 W4A16/W4A4 MMA, DFlash-2 grouped conv & selector, Vision 2x2 channel-major
// pixel shuffle, and Top-64 masked sampler against exact FP64 CPU reference oracles.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "kernels/nvfp4/nvfp4.h"
#include "kernels/vision/vision.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace glimmerengine;
using namespace glimmerengine::kernels;

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << msg << "\n"; \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float fp8_e4m3_to_f32(std::uint8_t b) {
    return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
}

struct SyntheticNvfp4 {
    std::int32_t N, K;
    float scale2;
    std::vector<std::uint8_t> h_codes;
    std::vector<std::uint8_t> h_scales;
    std::vector<float> h_dequant;
    DeviceBuffer d_codes;
    DeviceBuffer d_scales;

    Nvfp4Matrix view() const {
        return {static_cast<const std::uint8_t*>(d_codes.p),
                static_cast<const std::uint8_t*>(d_scales.p), scale2, 0.0f, N, K};
    }
};

SyntheticNvfp4 make_synthetic_nvfp4(std::int32_t N, std::int32_t K, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nib(0, 15);
    std::uniform_real_distribution<float> sc(0.25f, 4.0f);

    SyntheticNvfp4 out;
    out.N      = N;
    out.K      = K;
    out.scale2 = 0.015f;
    out.h_codes.resize(static_cast<std::size_t>(N) * (K / 2));
    out.h_scales.resize(static_cast<std::size_t>(N) * (K / 16));
    out.h_dequant.resize(static_cast<std::size_t>(N) * K);

    for (std::int32_t r = 0; r < N; ++r) {
        for (std::int32_t g = 0; g < K / 16; ++g) {
            const float sf        = sc(rng);
            const std::uint8_t sb = static_cast<std::uint8_t>(
                __nv_cvt_float_to_fp8(sf, __NV_SATFINITE, __NV_E4M3));
            out.h_scales[static_cast<std::size_t>(r) * (K / 16) + g] = sb;
            const float real_s = fp8_e4m3_to_f32(sb) * out.scale2;
            for (int i = 0; i < 8; ++i) {
                const int lo = nib(rng);
                const int hi = nib(rng);
                out.h_codes[static_cast<std::size_t>(r) * (K / 2) + g * 8 + i] =
                    static_cast<std::uint8_t>((hi << 4) | lo);
                out.h_dequant[static_cast<std::size_t>(r) * K + g * 16 + 2 * i] =
                    kE2M1Lut[lo] * real_s;
                out.h_dequant[static_cast<std::size_t>(r) * K + g * 16 + 2 * i + 1] =
                    kE2M1Lut[hi] * real_s;
            }
        }
    }
    out.d_codes = DeviceBuffer(out.h_codes.size());
    out.d_codes.copy_from_host(out.h_codes.data(), out.h_codes.size());
    out.d_scales = DeviceBuffer(out.h_scales.size());
    out.d_scales.copy_from_host(out.h_scales.data(), out.h_scales.size());
    return out;
}

void test_nvfp4_w4a16(cudaStream_t stream) {
    const std::int32_t N = 256, K = 512;
    auto W = make_synthetic_nvfp4(N, K, 123);
    std::mt19937 rng(456);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (std::int32_t T : {1, 4, 16, 48}) {
        std::vector<__nv_bfloat16> hx(static_cast<std::size_t>(T) * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));

        DeviceBuffer dx(hx.size() * 2);
        dx.copy_from_host(hx.data(), hx.size() * 2);
        DeviceBuffer dy(static_cast<std::size_t>(T) * N * 2);

        nvfp4_linear_w4a16(static_cast<const __nv_bfloat16*>(dx.p), W.view(),
                           static_cast<__nv_bfloat16*>(dy.p), T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hy(static_cast<std::size_t>(T) * N);
        dy.copy_to_host(hy.data(), hy.size() * 2);

        double max_rel = 0.0;
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (std::int32_t k = 0; k < K; ++k) {
                    ref += double(__bfloat162float(hx[t * K + k])) * double(W.h_dequant[n * K + k]);
                }
                const double got = double(__bfloat162float(hy[t * N + n]));
                max_rel          = std::max(max_rel, std::abs(got - ref) / std::max(1.0, std::abs(ref)));
            }
        }
        std::printf("[PASS/CHECK] W4A16 T=%d max_rel_err=%.6f\n", T, max_rel);
        CHECK_TRUE(max_rel < 0.02, "W4A16 max_rel_err >= 0.02 for T=" << T);
    }
}

void test_nvfp4_w4a4(cudaStream_t stream) {
    const std::int32_t N = 256, K = 512;
    auto W = make_synthetic_nvfp4(N, K, 777);
    std::mt19937 rng(888);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (std::int32_t T : {1, 8, 16, 48}) {
        std::vector<__nv_bfloat16> hx(static_cast<std::size_t>(T) * K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        DeviceBuffer dx(hx.size() * 2);
        dx.copy_from_host(hx.data(), hx.size() * 2);

        const std::int32_t t_pad = (T + 15) & ~15;
        DeviceBuffer d_ac(t_pad * (K / 2));
        DeviceBuffer d_as(t_pad * (K / 16));
        DeviceBuffer d_as2(t_pad * 4);
        Nvfp4Activation act{static_cast<std::uint8_t*>(d_ac.p),
                            static_cast<std::uint8_t*>(d_as.p),
                            static_cast<float*>(d_as2.p), 0.0f};
        nvfp4_quantize_activations(static_cast<const __nv_bfloat16*>(dx.p), act, T, K, 0.0f, stream);

        DeviceBuffer dy(static_cast<std::size_t>(T) * N * 2);
        nvfp4_linear_w4a4(act, W.view(), static_cast<__nv_bfloat16*>(dy.p), T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint8_t> hac(T * (K / 2)), has(T * (K / 16));
        std::vector<float> has2(T);
        d_ac.copy_to_host(hac.data(), hac.size());
        d_as.copy_to_host(has.data(), has.size());
        d_as2.copy_to_host(has2.data(), has2.size() * 4);

        std::vector<__nv_bfloat16> hy(static_cast<std::size_t>(T) * N);
        dy.copy_to_host(hy.data(), hy.size() * 2);

        double max_rel = 0.0;
        for (std::int32_t t = 0; t < T; ++t) {
            std::vector<float> ade(K);
            for (int g = 0; g < K / 16; ++g) {
                const float rs = fp8_e4m3_to_f32(has[t * (K / 16) + g]) * has2[t];
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t b = hac[t * (K / 2) + g * 8 + i];
                    ade[g * 16 + 2 * i]     = kE2M1Lut[b & 0xF] * rs;
                    ade[g * 16 + 2 * i + 1] = kE2M1Lut[b >> 4] * rs;
                }
            }
            for (std::int32_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += double(ade[k]) * double(W.h_dequant[n * K + k]);
                const double got = double(__bfloat162float(hy[t * N + n]));
                max_rel          = std::max(max_rel, std::abs(got - ref) / std::max(1.0, std::abs(ref)));
            }
        }
        std::printf("[PASS/CHECK] W4A4 MMA T=%d max_rel_err=%.6f\n", T, max_rel);
        CHECK_TRUE(max_rel < 0.025, "W4A4 MMA max_rel_err >= 0.025 for T=" << T);
    }
}

void test_top64_sampler(cudaStream_t stream) {
    const std::int32_t V = dims::kVocab;
    std::vector<float> hlogits(V, -5.0f);
    hlogits[12345]  = 10.0f;
    hlogits[199999] = 9.5f;

    DeviceBuffer d_logits(V * sizeof(float));
    d_logits.copy_from_host(hlogits.data(), V * sizeof(float));
    SamplingConfig cfg{};
    cfg.temperature = 0.0f;
    DeviceBuffer d_cfg(sizeof(cfg));
    d_cfg.copy_from_host(&cfg, sizeof(cfg));
    std::int32_t pos = 0;
    DeviceBuffer d_pos(4);
    d_pos.copy_from_host(&pos, 4);
    DeviceBuffer d_out(4);
    DeviceBuffer d_ws(sampling_workspace_bytes(4));

    sample_tokens(static_cast<const float*>(d_logits.p), 1, V, V,
                  static_cast<const SamplingConfig*>(d_cfg.p), false,
                  static_cast<const std::int32_t*>(d_pos.p), kSamplePurposeDecode,
                  static_cast<std::int32_t*>(d_out.p), d_ws.p, d_ws.bytes, stream, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::int32_t got = -1;
    d_out.copy_to_host(&got, 4);
    CHECK_TRUE(got == 12345, "Expected argmax 12345, got " << got);

    const int words = (V + 31) / 32;
    std::vector<std::uint32_t> hmask(words, 0xFFFFFFFFu);
    hmask[12345 >> 5] &= ~(1u << (12345 & 31));
    DeviceBuffer d_mask(words * 4);
    d_mask.copy_from_host(hmask.data(), words * 4);
    sample_tokens(static_cast<const float*>(d_logits.p), 1, V, V,
                  static_cast<const SamplingConfig*>(d_cfg.p), false,
                  static_cast<const std::int32_t*>(d_pos.p), kSamplePurposeDecode,
                  static_cast<std::int32_t*>(d_out.p), d_ws.p, d_ws.bytes, stream, false,
                  static_cast<const std::uint32_t*>(d_mask.p), nullptr, words);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_out.copy_to_host(&got, 4);
    CHECK_TRUE(got == 199999, "Expected masked argmax 199999, got " << got);
    std::printf("[PASS] Top-64 greedy & masked sampling\n");
}

void test_pixel_shuffle(cudaStream_t stream) {
    const int H = 4, W = 4, D = 16;
    std::vector<__nv_bfloat16> hin(H * W * D);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            for (int d = 0; d < D; ++d)
                hin[(r * W + c) * D + d] = __float2bfloat16(float(r * 100 + c * 10 + d));
    DeviceBuffer din(hin.size() * 2);
    din.copy_from_host(hin.data(), hin.size() * 2);
    DeviceBuffer dout((H / 2) * (W / 2) * (D * 4) * 2);

    vision_pixel_shuffle_2x2(static_cast<const __nv_bfloat16*>(din.p),
                             static_cast<__nv_bfloat16*>(dout.p), H, W, D, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> hout((H / 2) * (W / 2) * (D * 4));
    dout.copy_to_host(hout.data(), hout.size() * 2);

    const int off = (1 * (W / 2) + 0) * (D * 4) + 5 * 4;
    CHECK_TRUE(__bfloat162float(hout[off + 0]) == __bfloat162float(__float2bfloat16(205.0f)), "pixel_shuffle[0] mismatch");
    CHECK_TRUE(__bfloat162float(hout[off + 1]) == __bfloat162float(__float2bfloat16(215.0f)), "pixel_shuffle[1] mismatch");
    CHECK_TRUE(__bfloat162float(hout[off + 2]) == __bfloat162float(__float2bfloat16(305.0f)), "pixel_shuffle[2] mismatch");
    CHECK_TRUE(__bfloat162float(hout[off + 3]) == __bfloat162float(__float2bfloat16(315.0f)), "pixel_shuffle[3] mismatch");
    std::printf("[PASS] ViT-G/14 2x2 channel-major pixel_shuffle\n");
}

void test_dflash_grouped_conv(cudaStream_t stream) {
    const int B = dims::kDflashBlockSize;
    const int D = dims::kDflashHidden;
    const int G = dims::kDflashConvGroups;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__nv_bfloat16> hx(B * D), hproj(B * dims::kDflashConvProjRows), hbase(2 * D);
    for (auto& v : hx) v = __float2bfloat16(nd(rng));
    for (auto& v : hproj) v = __float2bfloat16(nd(rng) * 0.1f);
    for (int c = 0; c < D; ++c) {
        hbase[c]     = __float2bfloat16(1.0f);
        hbase[D + c] = __float2bfloat16(0.25f);
    }

    DeviceBuffer dx(hx.size() * 2), dp(hproj.size() * 2), db(hbase.size() * 2), dout(hx.size() * 2);
    dx.copy_from_host(hx.data(), hx.size() * 2);
    dp.copy_from_host(hproj.data(), hproj.size() * 2);
    db.copy_from_host(hbase.data(), hbase.size() * 2);

    dflash_grouped_conv(static_cast<const __nv_bfloat16*>(dx.p),
                        static_cast<const __nv_bfloat16*>(dp.p),
                        static_cast<const __nv_bfloat16*>(db.p),
                        static_cast<__nv_bfloat16*>(dout.p), B, B, 0, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> hy(B * D);
    dout.copy_to_host(hy.data(), hy.size() * 2);

    double max_err = 0.0;
    for (int t = 0; t < B; ++t) {
        for (int c = 0; c < D; ++c) {
            const int g = c / 16;
            const float c0 = __bfloat162float(hbase[c]) + __bfloat162float(hproj[t * dims::kDflashConvProjRows + g]);
            const float c1 = __bfloat162float(hbase[D + c]) + __bfloat162float(hproj[t * dims::kDflashConvProjRows + G + g]);
            float ref = c0 * __bfloat162float(hx[t * D + c]);
            if (t >= 1) ref += c1 * __bfloat162float(hx[(t - 1) * D + c]);
            max_err = std::max(max_err, std::abs(double(__bfloat162float(hy[t * D + c])) - double(ref)));
        }
    }
    std::printf("[PASS/CHECK] DFlash-2 grouped conv max_abs_err=%.6f\n", max_err);
    CHECK_TRUE(max_err < 0.02, "DFlash grouped conv err too large: " << max_err);
}

}  // namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_nvfp4_w4a16(stream);
    test_nvfp4_w4a4(stream);
    test_top64_sampler(stream);
    test_pixel_shuffle(stream);
    test_dflash_grouped_conv(stream);

    cudaStreamDestroy(stream);
    if (g_failures > 0) {
        std::cerr << g_failures << " kernel test(s) FAILED!\n";
        return 1;
    }
    std::printf("ALL GPU KERNEL TESTS PASSED!\n");
    return 0;
}
