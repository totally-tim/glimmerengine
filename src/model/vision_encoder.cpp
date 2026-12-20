#include "model/vision_encoder.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/nvfp4/nvfp4.h"
#include "kernels/vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace glimmerengine::model {
namespace {

// Exact port of SGLang `muse_glimmer_bilinear_pos_embed_lookup` (use_ij_pos_encoding=true):
// returns flat indices[4 * N] and weights[4 * N] for a single image (T=1, H, W).
void build_bilinear_pos_tables(std::int32_t H, std::int32_t W, std::int32_t side,
                               bool use_ij, std::vector<std::int32_t>& indices,
                               std::vector<float>& weights) {
    const std::int32_t h_dim = use_ij ? H : W;
    const std::int32_t w_dim = use_ij ? W : H;
    const std::int32_t N     = h_dim * w_dim;
    indices.assign(4 * N, 0);
    weights.assign(4 * N, 0.0f);

    std::vector<std::int32_t> hf(h_dim), hc(h_dim), wf(w_dim), wc(w_dim);
    std::vector<float> hfrac(h_dim), wfrac(w_dim);
    std::vector<std::uint8_t> hfv(h_dim), hcv(h_dim), wfv(w_dim), wcv(w_dim);

    for (std::int32_t i = 0; i < h_dim; ++i) {
        const float g = (static_cast<float>(i) + 0.5f) * (static_cast<float>(side) / static_cast<float>(h_dim)) - 0.5f;
        const std::int32_t fl = static_cast<std::int32_t>(std::floor(g));
        const std::int32_t cl = fl + 1;
        hfrac[i] = g - static_cast<float>(fl);
        hfv[i]   = (fl >= 0 && fl <= side - 1) ? 1 : 0;
        hcv[i]   = (cl >= 0 && cl <= side - 1) ? 1 : 0;
        hf[i]    = std::clamp(fl, 0, side - 1);
        hc[i]    = std::clamp(cl, 0, side - 1);
    }
    for (std::int32_t j = 0; j < w_dim; ++j) {
        const float g = (static_cast<float>(j) + 0.5f) * (static_cast<float>(side) / static_cast<float>(w_dim)) - 0.5f;
        const std::int32_t fl = static_cast<std::int32_t>(std::floor(g));
        const std::int32_t cl = fl + 1;
        wfrac[j] = g - static_cast<float>(fl);
        wfv[j]   = (fl >= 0 && fl <= side - 1) ? 1 : 0;
        wcv[j]   = (cl >= 0 && cl <= side - 1) ? 1 : 0;
        wf[j]    = std::clamp(fl, 0, side - 1);
        wc[j]    = std::clamp(cl, 0, side - 1);
    }

    for (std::int32_t i = 0; i < h_dim; ++i) {
        for (std::int32_t j = 0; j < w_dim; ++j) {
            const std::int32_t idx = i * w_dim + j;
            indices[0 * N + idx] = hf[i] * side + wf[j];
            indices[1 * N + idx] = hf[i] * side + wc[j];
            indices[2 * N + idx] = hc[i] * side + wf[j];
            indices[3 * N + idx] = hc[i] * side + wc[j];

            weights[0 * N + idx] = (hfv[i] && wfv[j]) ? (1.0f - hfrac[i]) * (1.0f - wfrac[j]) : 0.0f;
            weights[1 * N + idx] = (hfv[i] && wcv[j]) ? (1.0f - hfrac[i]) * wfrac[j] : 0.0f;
            weights[2 * N + idx] = (hcv[i] && wfv[j]) ? hfrac[i] * (1.0f - wfrac[j]) : 0.0f;
            weights[3 * N + idx] = (hcv[i] && wcv[j]) ? hfrac[i] * wfrac[j] : 0.0f;
        }
    }
}

// Exact port of HF `get_vision_window_index` for spatial_merge_size=1, window_patches=32 (448/14).
void build_window_index(std::int32_t H, std::int32_t W, std::int32_t window_patches,
                        std::vector<std::int32_t>& window_index,
                        std::vector<std::int32_t>& inv_window_index,
                        std::vector<std::int32_t>& cu_window_seqlens) {
    const std::int32_t N = H * W;
    window_index.clear();
    window_index.reserve(N);
    cu_window_seqlens.clear();
    cu_window_seqlens.push_back(0);

    for (std::int32_t wh = 0; wh < H; wh += window_patches) {
        const std::int32_t h_end = std::min(H, wh + window_patches);
        for (std::int32_t ww = 0; ww < W; ww += window_patches) {
            const std::int32_t w_end = std::min(W, ww + window_patches);
            for (std::int32_t r = wh; r < h_end; ++r) {
                for (std::int32_t c = ww; c < w_end; ++c) {
                    window_index.push_back(r * W + c);
                }
            }
            cu_window_seqlens.push_back(static_cast<std::int32_t>(window_index.size()));
        }
    }

    inv_window_index.assign(N, 0);
    for (std::int32_t i = 0; i < N; ++i) {
        inv_window_index[window_index[i]] = i;
    }
}

// Exact port of `MuseGlimmerVisionRotaryEmbedding` + `(position_ids.flip(-1) + 1)[window_index]`:
// produces `cos_48[N, 48]` and `sin_48[N, 48]` ordered in window-permuted order!
void build_vision_rope_2d(std::int32_t H, std::int32_t W,
                          const std::vector<std::int32_t>& window_index,
                          std::int32_t head_dim, float theta,
                          std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const std::int32_t N           = H * W;
    const std::int32_t half_dim    = head_dim / 2;  // 48
    const std::int32_t spatial_dim = half_dim;      // 48
    const std::int32_t num_freq    = spatial_dim / 2;  // 24

    std::vector<float> inv_freq(num_freq);
    for (std::int32_t k = 0; k < num_freq; ++k) {
        inv_freq[k] = 1.0f / std::pow(theta, static_cast<float>(2 * k) / static_cast<float>(spatial_dim));
    }

    cos_out.resize(static_cast<std::size_t>(N) * half_dim);
    sin_out.resize(static_cast<std::size_t>(N) * half_dim);

    for (std::int32_t out_idx = 0; out_idx < N; ++out_idx) {
        const std::int32_t orig = window_index[out_idx];
        const float h_pos = static_cast<float>(orig / W + 1);
        const float w_pos = static_cast<float>(orig % W + 1);
        float* cp         = cos_out.data() + static_cast<std::size_t>(out_idx) * half_dim;
        float* sp         = sin_out.data() + static_cast<std::size_t>(out_idx) * half_dim;
        // Reference orders (w + 1, h + 1) -> freq = cat([w_pos * inv_freq, h_pos * inv_freq]).
        for (std::int32_t k = 0; k < num_freq; ++k) {
            const float fw = w_pos * inv_freq[k];
            const float fh = h_pos * inv_freq[k];
            cp[k]            = std::cos(fw);
            sp[k]            = std::sin(fw);
            cp[num_freq + k] = std::cos(fh);
            sp[num_freq + k] = std::sin(fh);
        }
    }
}

}  // namespace

VisionEncoder::VisionEncoder(const VisionConfig& cfg, const VisionWeights& weights)
    : cfg_(cfg), w_(weights) {}

DeviceBuffer VisionEncoder::encode_image(const text::ProcessedImage& img, cudaStream_t stream) {
    if (!w_.loaded) {
        throw std::runtime_error("VisionEncoder::encode_image: vision weights not loaded");
    }
    const std::int32_t H = img.grid_h;
    const std::int32_t W = img.grid_w;
    const std::int32_t N = H * W;
    if (N <= 0 || (H & 1) != 0 || (W & 1) != 0) {
        throw std::invalid_argument("VisionEncoder::encode_image: invalid patch grid");
    }
    const std::int32_t D         = cfg_.hidden_size;        // 1536
    const std::int32_t inter     = cfg_.intermediate_size;  // 8960
    const std::int32_t out_toks  = (H / 2) * (W / 2);
    const std::int32_t out_dim   = cfg_.out_hidden_size;        // 6144
    const std::int32_t proj_dim  = cfg_.projector_hidden_size;  // 4096
    const std::int32_t llm_dim   = dims::kHidden;               // 6656
    const std::int32_t win_patch = cfg_.pos_emb_height;         // 32

    // Build host metadata tables (fast CPU O(N), ~0.1 ms).
    std::vector<std::int32_t> pos_indices;
    std::vector<float> pos_weights;
    build_bilinear_pos_tables(H, W, cfg_.pos_emb_height, cfg_.use_ij_pos_encoding,
                              pos_indices, pos_weights);

    std::vector<std::int32_t> win_idx, inv_win_idx, cu_win;
    build_window_index(H, W, win_patch, win_idx, inv_win_idx, cu_win);
    const std::vector<std::int32_t> cu_full = {0, N};

    std::vector<float> cos_48, sin_48;
    build_vision_rope_2d(H, W, win_idx, cfg_.head_dim, cfg_.rope_theta, cos_48, sin_48);

    // Allocate disposable vision activation arena (freed cleanly on return so VRAM returns to KV!).
    const std::size_t mx_ws_bytes =
        std::max(kernels::mxfp8_linear_workspace_bytes(D, N),
                 kernels::mxfp8_linear_workspace_bytes(inter, N));
    const std::size_t patch_bytes   = static_cast<std::size_t>(N) * dims::kVisionPatchDim * sizeof(__nv_bfloat16);
    const std::size_t hid_bytes     = static_cast<std::size_t>(N) * D * sizeof(__nv_bfloat16);
    const std::size_t qkv_bytes     = static_cast<std::size_t>(N) * 3 * D * sizeof(__nv_bfloat16);
    const std::size_t mlp_bytes     = static_cast<std::size_t>(N) * inter * sizeof(__nv_bfloat16);
    const std::size_t shuf_bytes    = static_cast<std::size_t>(out_toks) * out_dim * sizeof(__nv_bfloat16);
    const std::size_t adap_bytes    = static_cast<std::size_t>(out_toks) * proj_dim * sizeof(__nv_bfloat16);
    const std::size_t meta_bytes    =
        (pos_indices.size() + win_idx.size() + inv_win_idx.size() + cu_win.size() + 2) * sizeof(std::int32_t) +
        (pos_weights.size() + cos_48.size() + sin_48.size()) * sizeof(float) + 4096;

    DeviceArena arena(patch_bytes + 7 * hid_bytes + qkv_bytes + mlp_bytes +
                      shuf_bytes + 2 * adap_bytes + mx_ws_bytes + meta_bytes + (1u << 20));

    auto* d_pixels  = static_cast<__nv_bfloat16*>(arena.alloc_bytes(patch_bytes).data);
    auto* d_hid     = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_hid2    = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_norm    = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_qkv     = static_cast<__nv_bfloat16*>(arena.alloc_bytes(qkv_bytes).data);
    auto* d_q       = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_k       = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_v       = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_attn    = static_cast<__nv_bfloat16*>(arena.alloc_bytes(hid_bytes).data);
    auto* d_mlp     = static_cast<__nv_bfloat16*>(arena.alloc_bytes(mlp_bytes).data);
    auto* d_shuf    = static_cast<__nv_bfloat16*>(arena.alloc_bytes(shuf_bytes).data);
    auto* d_adap1   = static_cast<__nv_bfloat16*>(arena.alloc_bytes(adap_bytes).data);
    auto* d_adap2   = static_cast<__nv_bfloat16*>(arena.alloc_bytes(adap_bytes).data);
    void* d_mx_ws   = arena.alloc_bytes(mx_ws_bytes).data;

    auto* d_pos_idx = static_cast<std::int32_t*>(arena.alloc_bytes(pos_indices.size() * 4).data);
    auto* d_pos_wt  = static_cast<float*>(arena.alloc_bytes(pos_weights.size() * 4).data);
    auto* d_win_idx = static_cast<std::int32_t*>(arena.alloc_bytes(win_idx.size() * 4).data);
    auto* d_inv_idx = static_cast<std::int32_t*>(arena.alloc_bytes(inv_win_idx.size() * 4).data);
    auto* d_cu_win  = static_cast<std::int32_t*>(arena.alloc_bytes(cu_win.size() * 4).data);
    auto* d_cu_full = static_cast<std::int32_t*>(arena.alloc_bytes(cu_full.size() * 4).data);
    auto* d_cos48   = static_cast<float*>(arena.alloc_bytes(cos_48.size() * 4).data);
    auto* d_sin48   = static_cast<float*>(arena.alloc_bytes(sin_48.size() * 4).data);

    CUDA_CHECK(cudaMemcpyAsync(d_pixels, img.patches_bf16.data(), patch_bytes,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_idx, pos_indices.data(), pos_indices.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_wt, pos_weights.data(), pos_weights.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_win_idx, win_idx.data(), win_idx.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inv_idx, inv_win_idx.data(), inv_win_idx.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cu_win, cu_win.data(), cu_win.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cu_full, cu_full.data(), cu_full.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cos48, cos_48.data(), cos_48.size() * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sin48, sin_48.data(), sin_48.size() * 4,
                               cudaMemcpyHostToDevice, stream));

    // 1. Patch embed + bilinear 32x32 pos embed + ln_pre + window permutation
    kernels::vision_bf16_linear(d_pixels, w_.patch_embedding_w, nullptr, d_hid,
                                N, D, dims::kVisionPatchDim, stream);
    kernels::vision_add_bilinear_pos_embed(d_hid, w_.pos_embedding_table,
                                           d_pos_idx, d_pos_wt, N, D, stream);
    kernels::vision_layernorm(d_hid, w_.ln_pre_w, w_.ln_pre_b, d_hid, N, D,
                              cfg_.layer_norm_eps, stream);
    kernels::vision_gather_rows(d_hid, d_win_idx, d_hid2, N, D, stream);
    std::swap(d_hid, d_hid2);

    // 2. 50 ViT-G/14 Transformer blocks
    const std::int32_t num_win_segs = static_cast<std::int32_t>(cu_win.size()) - 1;
    for (std::int32_t l = 0; l < dims::kVisionLayers; ++l) {
        const auto& lw = w_.layers[l];

        // Attention block
        kernels::vision_layernorm(d_hid, lw.norm1_w, lw.norm1_b, d_norm, N, D,
                                  cfg_.layer_norm_eps, stream);
        kernels::mxfp8_linear_bf16(d_norm, lw.qkv_fused, d_qkv, N, d_mx_ws, mx_ws_bytes, stream);
        kernels::vision_qkv_split_rope2d(d_qkv, d_cos48, d_sin48, d_q, d_k, d_v, N, stream);

        if (dims::is_vision_full_layer(l)) {
            kernels::vision_varlen_attention(d_q, d_k, d_v, d_cu_full, 1, N, d_attn, stream);
        } else {
            kernels::vision_varlen_attention(d_q, d_k, d_v, d_cu_win, num_win_segs, N, d_attn, stream);
        }
        kernels::mxfp8_linear_bf16(d_attn, lw.proj, d_hid, N, d_mx_ws, mx_ws_bytes, stream,
                                   /*add_to_out=*/true);

        // MLP block (fc1 = W4A16_NVFP4 + bias -> GELU -> fc2 = MXFP8 + bias + residual add)
        kernels::vision_layernorm(d_hid, lw.norm2_w, lw.norm2_b, d_norm, N, D,
                                  cfg_.layer_norm_eps, stream);
        kernels::nvfp4_linear_w4a16(d_norm, lw.mlp_fc1, d_mlp, N, stream, lw.mlp_fc1_bias);
        kernels::vision_gelu_inplace(d_mlp, static_cast<std::int64_t>(N) * inter, stream);
        kernels::mxfp8_linear_bf16(d_mlp, lw.mlp_fc2, d_hid, N, d_mx_ws, mx_ws_bytes, stream,
                                   /*add_to_out=*/true);
    }

    // 3. Unpermute window order -> ln_post -> 2x2 channel-major pixel_shuffle
    kernels::vision_gather_rows(d_hid, d_inv_idx, d_hid2, N, D, stream);
    kernels::vision_layernorm(d_hid2, w_.ln_post_w, w_.ln_post_b, d_hid, N, D,
                              cfg_.layer_norm_eps, stream);
    kernels::vision_pixel_shuffle_2x2(d_hid, d_shuf, H, W, D, stream);

    // 4. vision_adapter (fc1 -> GELU -> fc2 -> GELU) -> vision_projection -> perception_emb_norm
    kernels::vision_bf16_linear(d_shuf, w_.adapter_fc1_w, nullptr, d_adap1,
                                out_toks, proj_dim, out_dim, stream);
    kernels::vision_gelu_inplace(d_adap1, static_cast<std::int64_t>(out_toks) * proj_dim, stream);
    kernels::vision_bf16_linear(d_adap1, w_.adapter_fc2_w, nullptr, d_adap2,
                                out_toks, proj_dim, proj_dim, stream);
    kernels::vision_gelu_inplace(d_adap2, static_cast<std::int64_t>(out_toks) * proj_dim, stream);

    DeviceBuffer output(static_cast<std::size_t>(out_toks) * llm_dim * sizeof(__nv_bfloat16));
    auto* d_out = static_cast<__nv_bfloat16*>(output.p);
    kernels::vision_bf16_linear(d_adap2, w_.vision_projection_w, nullptr, d_out,
                                out_toks, llm_dim, proj_dim, stream);
    kernels::rmsnorm_bf16(d_out, nullptr, d_out, out_toks, llm_dim, dims::kRmsEps,
                          /*unit_offset=*/false, stream);

    // Synchronize before freeing temporary `arena`!
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return output;
}

}  // namespace glimmerengine::model
