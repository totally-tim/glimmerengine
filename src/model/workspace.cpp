#include "model/workspace.h"

#include "kernels/common/math.h"

#include <algorithm>

namespace glimmerengine::model {
namespace {

struct WsLayout {
    std::size_t offset = 0;

    std::size_t add(std::size_t bytes) noexcept {
        const std::size_t at = offset;
        offset               = (offset + bytes + 255u) & ~std::size_t{255u};
        return at;
    }
};

struct Offsets {
    std::size_t hidden, normed, qkvg, q, k, v, gate, attn_out, proj_out, gate_up;
    std::size_t act_codes, act_scales, act_scale_2;
    std::size_t split_acc, split_m, split_l;
    std::size_t tree_k, tree_v;
    std::size_t logits, sampling_ws, sampling_ws_bytes;
    std::size_t token_ids, positions, seq_slots, sampled_out, sampling_cfgs;
    std::size_t logit_masks, mask_row_idx;
    std::int32_t mask_stride_words;
    // DFlash-2
    std::size_t df_taps, df_ctx_hidden, df_ctx_k, df_ctx_v;
    std::size_t df_blk_hidden, df_blk_residual, df_blk_conv, df_blk_proj;
    std::size_t df_blk_qkv, df_blk_q, df_blk_k, df_blk_v, df_blk_attn;
    std::size_t df_blk_gate_up, df_blk_mlp_mid, df_sel_proj_h;
    std::size_t df_blk_ids, df_blk_pos, df_cand_ids, df_unary_logits, df_lattice_scores;
    std::size_t total;
};

Offsets plan_layout(std::int32_t max_tokens, std::int32_t max_logit_rows, bool has_dflash) {
    WsLayout l;
    Offsets o{};
    const auto T  = static_cast<std::size_t>(max_tokens);
    const auto LR = static_cast<std::size_t>(max_logit_rows);

    o.hidden   = l.add(T * dims::kHidden * sizeof(__nv_bfloat16));
    o.normed   = l.add(T * dims::kHidden * sizeof(__nv_bfloat16));
    o.qkvg     = l.add(T * dims::kQkvgRows * sizeof(__nv_bfloat16));
    o.q        = l.add(T * dims::kQProjRows * sizeof(__nv_bfloat16));
    o.k        = l.add(T * dims::kKvProjRows * sizeof(__nv_bfloat16));
    o.v        = l.add(T * dims::kKvProjRows * sizeof(__nv_bfloat16));
    o.gate     = l.add(T * dims::kGateProjRows * sizeof(__nv_bfloat16));
    o.attn_out = l.add(T * dims::kQProjRows * sizeof(__nv_bfloat16));
    o.proj_out = l.add(T * dims::kHidden * sizeof(__nv_bfloat16));
    o.gate_up  = l.add(T * dims::kGateUpRows * sizeof(__nv_bfloat16));

    const std::size_t t_pad = (T + 15u) & ~std::size_t{15u};
    o.act_codes   = l.add(t_pad * (dims::kInter / 2));
    o.act_scales  = l.add(t_pad * (dims::kInter / dims::kNvfp4GroupSize));
    o.act_scale_2 = l.add(t_pad * sizeof(float));

    // Split-KV workspace for decode/verify (up to 64 tokens * 32 Q heads * 32 splits)
    constexpr std::size_t kMaxSplitQRows = 64u * dims::kQHeads;
    constexpr std::size_t kMaxSplits     = 32u;
    o.split_acc = l.add(kMaxSplitQRows * kMaxSplits * dims::kHeadDim * sizeof(float));
    o.split_m   = l.add(kMaxSplitQRows * kMaxSplits * sizeof(float));
    o.split_l   = l.add(kMaxSplitQRows * kMaxSplits * sizeof(float));

    const std::size_t tree_kv_bytes =
        std::size_t(dims::kLayers) * kernels::kSpecTreeMaxNodes * dims::kKvHeads * dims::kHeadDim *
        sizeof(__nv_bfloat16);
    o.tree_k = l.add(tree_kv_bytes);
    o.tree_v = l.add(tree_kv_bytes);

    o.logits            = l.add(LR * dims::kVocab * sizeof(float));
    o.sampling_ws_bytes = kernels::sampling_workspace_bytes(max_logit_rows);
    o.sampling_ws       = l.add(o.sampling_ws_bytes);

    o.token_ids     = l.add(T * sizeof(std::int32_t));
    o.positions     = l.add(T * sizeof(std::int32_t));
    o.seq_slots     = l.add(T * sizeof(std::int32_t));
    o.sampled_out   = l.add(LR * sizeof(std::int32_t));
    o.sampling_cfgs = l.add(LR * sizeof(kernels::SamplingConfig));

    o.mask_stride_words = (dims::kVocab + 31) / 32;
    o.logit_masks       = l.add(LR * static_cast<std::size_t>(o.mask_stride_words) * sizeof(std::uint32_t));
    o.mask_row_idx      = l.add(LR * sizeof(std::int32_t));

    if (has_dflash) {
        const std::size_t B = dims::kDflashBlockSize;   // 16
        const std::size_t S = dims::kDflashDraftSlots;  // 15
        const std::size_t K = dims::kDflashSelectorTopK;  // 16
        o.df_taps         = l.add(T * dims::kDflashFcInCols * sizeof(__nv_bfloat16));
        o.df_ctx_hidden   = l.add(T * dims::kDflashHidden * sizeof(__nv_bfloat16));
        o.df_ctx_k        = l.add(T * dims::kDflashKvHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_ctx_v        = l.add(T * dims::kDflashKvHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_blk_hidden   = l.add(B * dims::kDflashHidden * sizeof(__nv_bfloat16));
        o.df_blk_residual = l.add(B * dims::kDflashHidden * sizeof(__nv_bfloat16));
        o.df_blk_conv     = l.add(B * dims::kDflashHidden * sizeof(__nv_bfloat16));
        o.df_blk_proj     = l.add(B * dims::kDflashConvProjRows * sizeof(__nv_bfloat16));
        o.df_blk_qkv      = l.add(B * (dims::kDflashQHeads + 2 * dims::kDflashKvHeads) *
                                  dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_blk_q        = l.add(B * dims::kDflashQHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_blk_k        = l.add(B * dims::kDflashKvHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_blk_v        = l.add(B * dims::kDflashKvHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_blk_attn     = l.add(B * dims::kDflashQHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16));
        o.df_blk_gate_up  = l.add(B * (2 * dims::kDflashInter) * sizeof(__nv_bfloat16));
        o.df_blk_mlp_mid  = l.add(B * dims::kDflashInter * sizeof(__nv_bfloat16));
        o.df_sel_proj_h   = l.add(S * dims::kDflashSelectorRank * sizeof(__nv_bfloat16));
        o.df_blk_ids      = l.add(B * sizeof(std::int32_t));
        o.df_blk_pos      = l.add(B * sizeof(std::int32_t));
        o.df_cand_ids     = l.add(S * K * sizeof(std::int32_t));
        o.df_unary_logits = l.add(S * K * sizeof(float));
        o.df_lattice_scores = l.add(S * K * K * sizeof(float));
    }

    o.total = l.offset;
    return o;
}

}  // namespace

std::size_t ModelWorkspace::required_bytes(std::int32_t max_tokens, std::int32_t max_logit_rows,
                                           bool has_dflash) {
    return plan_layout(max_tokens, max_logit_rows, has_dflash).total;
}

ModelWorkspace ModelWorkspace::allocate(std::int32_t max_tokens, std::int32_t max_logit_rows,
                                        bool has_dflash) {
    const Offsets o = plan_layout(max_tokens, max_logit_rows, has_dflash);
    ModelWorkspace ws;
    ws.max_tokens        = max_tokens;
    ws.max_logit_rows    = max_logit_rows;
    ws.has_dflash        = has_dflash;
    ws.total_bytes       = o.total;
    ws.mask_stride_words = o.mask_stride_words;
    ws.sampling_ws_bytes = o.sampling_ws_bytes;
    ws.backing           = DeviceBuffer(o.total);

    auto* b = static_cast<std::byte*>(ws.backing.p);
    auto ptr = [&](std::size_t off) { return static_cast<void*>(b + off); };

    ws.hidden   = static_cast<__nv_bfloat16*>(ptr(o.hidden));
    ws.normed   = static_cast<__nv_bfloat16*>(ptr(o.normed));
    ws.qkvg     = static_cast<__nv_bfloat16*>(ptr(o.qkvg));
    ws.q        = static_cast<__nv_bfloat16*>(ptr(o.q));
    ws.k        = static_cast<__nv_bfloat16*>(ptr(o.k));
    ws.v        = static_cast<__nv_bfloat16*>(ptr(o.v));
    ws.gate     = static_cast<__nv_bfloat16*>(ptr(o.gate));
    ws.attn_out = static_cast<__nv_bfloat16*>(ptr(o.attn_out));
    ws.proj_out = static_cast<__nv_bfloat16*>(ptr(o.proj_out));
    ws.gate_up  = static_cast<__nv_bfloat16*>(ptr(o.gate_up));

    ws.act_nvfp4.codes       = static_cast<std::uint8_t*>(ptr(o.act_codes));
    ws.act_nvfp4.scales      = static_cast<std::uint8_t*>(ptr(o.act_scales));
    ws.act_nvfp4.act_scale_2 = static_cast<float*>(ptr(o.act_scale_2));

    ws.attn_split.partial_acc = static_cast<float*>(ptr(o.split_acc));
    ws.attn_split.partial_m   = static_cast<float*>(ptr(o.split_m));
    ws.attn_split.partial_l   = static_cast<float*>(ptr(o.split_l));
    ws.attn_split.max_splits  = 32;

    ws.tree_k      = static_cast<__nv_bfloat16*>(ptr(o.tree_k));
    ws.tree_v      = static_cast<__nv_bfloat16*>(ptr(o.tree_v));
    ws.logits      = static_cast<float*>(ptr(o.logits));
    ws.sampling_ws = ptr(o.sampling_ws);

    ws.token_ids     = static_cast<std::int32_t*>(ptr(o.token_ids));
    ws.positions     = static_cast<std::int32_t*>(ptr(o.positions));
    ws.seq_slots     = static_cast<std::int32_t*>(ptr(o.seq_slots));
    ws.sampled_out   = static_cast<std::int32_t*>(ptr(o.sampled_out));
    ws.sampling_cfgs = static_cast<kernels::SamplingConfig*>(ptr(o.sampling_cfgs));
    ws.logit_masks   = static_cast<std::uint32_t*>(ptr(o.logit_masks));
    ws.mask_row_idx  = static_cast<std::int32_t*>(ptr(o.mask_row_idx));

    if (has_dflash) {
        ws.df_taps         = static_cast<__nv_bfloat16*>(ptr(o.df_taps));
        ws.df_ctx_hidden   = static_cast<__nv_bfloat16*>(ptr(o.df_ctx_hidden));
        ws.df_ctx_k        = static_cast<__nv_bfloat16*>(ptr(o.df_ctx_k));
        ws.df_ctx_v        = static_cast<__nv_bfloat16*>(ptr(o.df_ctx_v));
        ws.df_blk_hidden   = static_cast<__nv_bfloat16*>(ptr(o.df_blk_hidden));
        ws.df_blk_residual = static_cast<__nv_bfloat16*>(ptr(o.df_blk_residual));
        ws.df_blk_conv     = static_cast<__nv_bfloat16*>(ptr(o.df_blk_conv));
        ws.df_blk_proj     = static_cast<__nv_bfloat16*>(ptr(o.df_blk_proj));
        ws.df_blk_qkv      = static_cast<__nv_bfloat16*>(ptr(o.df_blk_qkv));
        ws.df_blk_q        = static_cast<__nv_bfloat16*>(ptr(o.df_blk_q));
        ws.df_blk_k        = static_cast<__nv_bfloat16*>(ptr(o.df_blk_k));
        ws.df_blk_v        = static_cast<__nv_bfloat16*>(ptr(o.df_blk_v));
        ws.df_blk_attn     = static_cast<__nv_bfloat16*>(ptr(o.df_blk_attn));
        ws.df_blk_gate_up  = static_cast<__nv_bfloat16*>(ptr(o.df_blk_gate_up));
        ws.df_blk_mlp_mid  = static_cast<__nv_bfloat16*>(ptr(o.df_blk_mlp_mid));
        ws.df_sel_proj_h   = static_cast<__nv_bfloat16*>(ptr(o.df_sel_proj_h));
        ws.df_blk_ids      = static_cast<std::int32_t*>(ptr(o.df_blk_ids));
        ws.df_blk_pos      = static_cast<std::int32_t*>(ptr(o.df_blk_pos));
        ws.df_cand_ids     = static_cast<std::int32_t*>(ptr(o.df_cand_ids));
        ws.df_unary_logits = static_cast<float*>(ptr(o.df_unary_logits));
        ws.df_lattice_scores = static_cast<float*>(ptr(o.df_lattice_scores));
    }

    return ws;
}

}  // namespace glimmerengine::model
