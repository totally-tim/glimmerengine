#include "model/weights.h"

#include "core/device.h"
#include "core/safetensors.h"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmerengine::model {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

float read_scalar_f32(const SafetensorsModel& model, const std::string& name, float fallback) {
    auto ref = model.find(name);
    if (!ref) return fallback;
    auto bytes = model.read(name);
    if (ref->dtype == "F32" && bytes.size() >= 4) {
        float v = 0.0f;
        std::memcpy(&v, bytes.data(), 4);
        return v;
    }
    if (ref->dtype == "BF16" && bytes.size() >= 2) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, bytes.data(), 2);
        std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return v;
    }
    if (ref->dtype == "F16" && bytes.size() >= 2) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, bytes.data(), 2);
        __half h;
        std::memcpy(&h, &raw, 2);
        return __half2float(h);
    }
    throw std::runtime_error("unexpected scalar dtype " + ref->dtype + " for " + name);
}

float read_bf16_mean(const SafetensorsModel& model, const std::string& name) {
    auto ref = model.find(name);
    if (!ref || ref->dtype != "BF16") return 0.0f;
    auto bytes = model.read(name);
    const std::size_t n = bytes.size() / 2;
    if (n == 0) return 0.0f;
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, bytes.data() + i * 2, 2);
        std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        sum += static_cast<double>(v);
    }
    return static_cast<float>(sum / static_cast<double>(n));
}

struct PlannedUpload {
    SafetensorsRef ref;
    std::size_t offset = 0;
};

struct ArenaPlan {
    std::size_t total_bytes = 0;
    std::vector<PlannedUpload> uploads;

    std::size_t reserve(SafetensorsRef ref, std::size_t align = 256) {
        if (!ref) throw std::runtime_error("ArenaPlan::reserve: missing tensor");
        total_bytes        = (total_bytes + align - 1) & ~(align - 1);
        const std::size_t at = total_bytes;
        uploads.push_back({ref, at});
        total_bytes += ref->bytes;
        return at;
    }

    // Reserve a contiguous slice of multiple tensors back-to-back with ZERO padding between them
    // (used for row-fused [q, k, v, gate] and [gate, up] codes & scales!).
    std::size_t reserve_concat(const std::vector<SafetensorsRef>& refs, std::size_t align = 256) {
        total_bytes          = (total_bytes + align - 1) & ~(align - 1);
        const std::size_t at = total_bytes;
        for (const auto& r : refs) {
            if (!r) throw std::runtime_error("ArenaPlan::reserve_concat: missing tensor");
            uploads.push_back({r, total_bytes});
            total_bytes += r->bytes;
        }
        return at;
    }

    void execute(DeviceUploader& uploader, DeviceBuffer& dst_buf, cudaStream_t stream,
                 std::uint64_t& bytes_read_acc) const {
        dst_buf = DeviceBuffer(align256(total_bytes));
        std::vector<UploadRequest> reqs;
        reqs.reserve(uploads.size());
        auto* base = static_cast<std::byte*>(dst_buf.p);
        for (const auto& u : uploads) {
            reqs.push_back(upload_request(u.ref, base + u.offset));
        }
        auto stats = uploader.upload(reqs, stream);
        bytes_read_acc += stats.bytes;
    }
};

struct Nvfp4Pending {
    std::size_t codes_off  = 0;
    std::size_t scales_off = 0;
    float weight_scale_2   = 1.0f;
    float input_scale      = 0.0f;
    std::int32_t N         = 0;
    std::int32_t K         = 0;
    bool valid             = false;

    kernels::Nvfp4Matrix bind(const void* base) const noexcept {
        kernels::Nvfp4Matrix m;
        if (!valid) return m;
        const auto* b    = static_cast<const std::uint8_t*>(base);
        m.codes          = b + codes_off;
        m.scales         = b + scales_off;
        m.weight_scale_2 = weight_scale_2;
        m.input_scale    = input_scale;
        m.N              = N;
        m.K              = K;
        return m;
    }
};

Nvfp4Pending plan_nvfp4(const SafetensorsModel& model, ArenaPlan& plan,
                        const std::string& prefix) {
    auto w_ref = model.at(prefix + ".weight");
    auto s_ref = model.at(prefix + ".weight_scale");
    if (w_ref->shape.size() != 2 || s_ref->shape.size() != 2) {
        throw std::runtime_error("NVFP4 weight/scale must be 2D for " + prefix);
    }
    Nvfp4Pending p;
    p.N              = static_cast<std::int32_t>(w_ref->shape[0]);
    p.K              = static_cast<std::int32_t>(w_ref->shape[1] * 2);
    p.weight_scale_2 = read_scalar_f32(model, prefix + ".weight_scale_2", 1.0f);
    p.input_scale    = read_scalar_f32(model, prefix + ".input_scale", 0.0f);
    p.codes_off      = plan.reserve(w_ref);
    p.scales_off     = plan.reserve(s_ref);
    p.valid          = true;
    return p;
}

bool scales_equal(float a, float b) noexcept {
    return std::fabs(a - b) <= 1e-12f * std::max(1.0f, std::fabs(a));
}

// Try to fuse multiple NVFP4 projections along the N (row) dimension if all share weight_scale_2
// (and optionally input_scale).
bool can_fuse_nvfp4(const SafetensorsModel& model, const std::vector<std::string>& prefixes,
                    bool check_input_scale) {
    if (prefixes.empty()) return false;
    const float s2_0 = read_scalar_f32(model, prefixes[0] + ".weight_scale_2", 1.0f);
    const float is_0 = read_scalar_f32(model, prefixes[0] + ".input_scale", 0.0f);
    for (std::size_t i = 1; i < prefixes.size(); ++i) {
        const float s2 = read_scalar_f32(model, prefixes[i] + ".weight_scale_2", 1.0f);
        if (!scales_equal(s2_0, s2)) return false;
        if (check_input_scale) {
            const float is = read_scalar_f32(model, prefixes[i] + ".input_scale", 0.0f);
            if (!scales_equal(is_0, is)) return false;
        }
    }
    return true;
}

Nvfp4Pending plan_nvfp4_fused(const SafetensorsModel& model, ArenaPlan& plan,
                              const std::vector<std::string>& prefixes) {
    std::vector<SafetensorsRef> w_refs;
    std::vector<SafetensorsRef> s_refs;
    std::int32_t total_n = 0;
    std::int32_t k       = 0;
    for (const auto& pfx : prefixes) {
        auto wr = model.at(pfx + ".weight");
        auto sr = model.at(pfx + ".weight_scale");
        total_n += static_cast<std::int32_t>(wr->shape[0]);
        const std::int32_t wk = static_cast<std::int32_t>(wr->shape[1] * 2);
        if (k == 0) k = wk;
        else if (k != wk) throw std::runtime_error("mismatched K in fused NVFP4: " + pfx);
        w_refs.push_back(wr);
        s_refs.push_back(sr);
    }
    Nvfp4Pending out;
    out.N              = total_n;
    out.K              = k;
    out.weight_scale_2 = read_scalar_f32(model, prefixes[0] + ".weight_scale_2", 1.0f);
    out.input_scale    = read_scalar_f32(model, prefixes[0] + ".input_scale", 0.0f);
    out.codes_off      = plan.reserve_concat(w_refs);
    out.scales_off     = plan.reserve_concat(s_refs);
    out.valid          = true;
    return out;
}

struct Mxfp8Pending {
    std::size_t codes_off  = 0;
    std::size_t scales_off = 0;
    std::size_t bias_off   = 0;
    bool has_bias          = false;
    std::int32_t N         = 0;
    std::int32_t K         = 0;
    bool valid             = false;

    kernels::Mxfp8Matrix bind(const void* base) const noexcept {
        kernels::Mxfp8Matrix m;
        if (!valid) return m;
        const auto* b = static_cast<const std::uint8_t*>(base);
        m.codes       = b + codes_off;
        m.scales      = b + scales_off;
        m.bias        = has_bias ? reinterpret_cast<const __nv_bfloat16*>(b + bias_off) : nullptr;
        m.N           = N;
        m.K           = K;
        return m;
    }
};

Mxfp8Pending plan_mxfp8(const SafetensorsModel& model, ArenaPlan& plan, const std::string& prefix) {
    auto w_ref = model.at(prefix + ".weight");
    auto s_ref = model.find(prefix + ".weight_scale");
    if (!s_ref) s_ref = model.find(prefix + ".weight_scale_inv");
    if (!s_ref) throw std::runtime_error("missing MXFP8 scale tensor for " + prefix);

    Mxfp8Pending p;
    p.N          = static_cast<std::int32_t>(w_ref->shape[0]);
    p.K          = static_cast<std::int32_t>(w_ref->shape[1]);
    p.codes_off  = plan.reserve(w_ref);
    p.scales_off = plan.reserve(s_ref);
    if (auto b_ref = model.find(prefix + ".bias")) {
        p.bias_off = plan.reserve(b_ref);
        p.has_bias = true;
    }
    p.valid = true;
    return p;
}

Mxfp8Pending plan_mxfp8_fused(const SafetensorsModel& model, ArenaPlan& plan,
                              const std::vector<std::string>& prefixes) {
    std::vector<SafetensorsRef> w_refs, s_refs, b_refs;
    std::int32_t total_n = 0;
    std::int32_t k       = 0;
    bool all_bias        = true;
    for (const auto& pfx : prefixes) {
        auto wr = model.at(pfx + ".weight");
        auto sr = model.find(pfx + ".weight_scale");
        if (!sr) sr = model.find(pfx + ".weight_scale_inv");
        if (!sr) throw std::runtime_error("missing MXFP8 scale for " + pfx);
        total_n += static_cast<std::int32_t>(wr->shape[0]);
        k = static_cast<std::int32_t>(wr->shape[1]);
        w_refs.push_back(wr);
        s_refs.push_back(sr);
        if (auto br = model.find(pfx + ".bias")) b_refs.push_back(br);
        else all_bias = false;
    }
    Mxfp8Pending p;
    p.N          = total_n;
    p.K          = k;
    p.codes_off  = plan.reserve_concat(w_refs);
    p.scales_off = plan.reserve_concat(s_refs);
    if (all_bias && !b_refs.empty()) {
        p.bias_off = plan.reserve_concat(b_refs);
        p.has_bias = true;
    }
    p.valid = true;
    return p;
}

const __nv_bfloat16* bf16_at(const void* base, std::size_t off) noexcept {
    return reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::byte*>(base) + off);
}

}  // namespace

LoadedWeights LoadedWeights::load(const ModelConfig& cfg, bool load_vision, bool load_dflash,
                                  int read_threads, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    LoadedWeights out;

    UploadOptions up_opts;
    up_opts.reader_threads = std::max(1, read_threads);
    DeviceUploader uploader(up_opts);

    // -------------------------------------------------------------------------
    // 1. Target LLM weights
    // -------------------------------------------------------------------------
    SafetensorsModel st(cfg.model_dir);

    const std::string lm_pfx = st.contains("model.language_model.embed_tokens.weight")
                                   ? "model.language_model."
                                   : "model.";

    // Verify whether per-layer norms store offset (mean ~ 0) or absolute (mean ~ 1).
    const float l0_norm_mean = read_bf16_mean(st, lm_pfx + "layers.0.input_layernorm.weight");
    const float final_norm_mean = read_bf16_mean(st, lm_pfx + "norm.weight");
    out.target.per_layer_norms_are_offset = (std::fabs(l0_norm_mean) < 0.5f);
    spdlog::info("Loaded checkpoint prefix='{}', layer0 input_layernorm mean={:.4f} (offset={}), "
                 "final norm mean={:.4f}",
                 lm_pfx, l0_norm_mean, out.target.per_layer_norms_are_offset, final_norm_mean);

    ArenaPlan target_plan;
    const Nvfp4Pending embed_p = plan_nvfp4(st, target_plan, lm_pfx + "embed_tokens");
    const std::size_t final_norm_off = target_plan.reserve(st.at(lm_pfx + "norm.weight"));
    const Nvfp4Pending lm_head_p = plan_nvfp4(st, target_plan, "lm_head");

    struct PendingLayer {
        std::size_t in_ln = 0, post_attn_ln = 0, pre_ffn_ln = 0, post_ffn_ln = 0;
        bool qkvg_fused = false;
        Nvfp4Pending qkvg, q, k, v, gate, o;
        bool gate_up_fused = false;
        Nvfp4Pending gate_up, mlp_gate, mlp_up, mlp_down;
    };
    std::array<PendingLayer, dims::kLayers> pl;
    int num_fused_qkvg    = 0;
    int num_fused_gate_up = 0;

    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        const std::string lp = lm_pfx + "layers." + std::to_string(l) + ".";
        pl[l].in_ln        = target_plan.reserve(st.at(lp + "input_layernorm.weight"));
        pl[l].post_attn_ln = target_plan.reserve(st.at(lp + "post_attention_layernorm.weight"));
        pl[l].pre_ffn_ln   = target_plan.reserve(st.at(lp + "pre_feedforward_layernorm.weight"));
        pl[l].post_ffn_ln  = target_plan.reserve(st.at(lp + "post_feedforward_layernorm.weight"));

        const std::vector<std::string> qkvg_pfxs = {
            lp + "self_attn.q_proj",
            lp + "self_attn.k_proj",
            lp + "self_attn.v_proj",
            lp + "self_attn.gate_proj",
        };
        if (can_fuse_nvfp4(st, qkvg_pfxs, false)) {
            pl[l].qkvg_fused = true;
            pl[l].qkvg       = plan_nvfp4_fused(st, target_plan, qkvg_pfxs);
            ++num_fused_qkvg;
        } else {
            pl[l].q    = plan_nvfp4(st, target_plan, qkvg_pfxs[0]);
            pl[l].k    = plan_nvfp4(st, target_plan, qkvg_pfxs[1]);
            pl[l].v    = plan_nvfp4(st, target_plan, qkvg_pfxs[2]);
            pl[l].gate = plan_nvfp4(st, target_plan, qkvg_pfxs[3]);
        }
        pl[l].o = plan_nvfp4(st, target_plan, lp + "self_attn.o_proj");

        const std::vector<std::string> gu_pfxs = {
            lp + "mlp.gate_proj",
            lp + "mlp.up_proj",
        };
        if (can_fuse_nvfp4(st, gu_pfxs, true)) {
            pl[l].gate_up_fused = true;
            pl[l].gate_up       = plan_nvfp4_fused(st, target_plan, gu_pfxs);
            ++num_fused_gate_up;
        } else {
            pl[l].mlp_gate = plan_nvfp4(st, target_plan, gu_pfxs[0]);
            pl[l].mlp_up   = plan_nvfp4(st, target_plan, gu_pfxs[1]);
        }
        pl[l].mlp_down = plan_nvfp4(st, target_plan, lp + "mlp.down_proj");
    }

    target_plan.execute(uploader, out.target_arena, stream, out.bytes_read);
    out.target_bytes = out.target_arena.bytes;

    const void* tbase = out.target_arena.p;
    out.target.embed_tokens = embed_p.bind(tbase);
    out.target.final_norm_w = bf16_at(tbase, final_norm_off);
    out.target.lm_head      = lm_head_p.bind(tbase);
    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        auto& dst = out.target.layers[l];
        dst.input_layernorm_w            = bf16_at(tbase, pl[l].in_ln);
        dst.post_attention_layernorm_w   = bf16_at(tbase, pl[l].post_attn_ln);
        dst.pre_feedforward_layernorm_w  = bf16_at(tbase, pl[l].pre_ffn_ln);
        dst.post_feedforward_layernorm_w = bf16_at(tbase, pl[l].post_ffn_ln);
        dst.qkvg_is_fused                = pl[l].qkvg_fused;
        if (pl[l].qkvg_fused) {
            dst.qkvg_fused = pl[l].qkvg.bind(tbase);
        } else {
            dst.q_proj    = pl[l].q.bind(tbase);
            dst.k_proj    = pl[l].k.bind(tbase);
            dst.v_proj    = pl[l].v.bind(tbase);
            dst.gate_proj = pl[l].gate.bind(tbase);
        }
        dst.o_proj          = pl[l].o.bind(tbase);
        dst.gate_up_is_fused = pl[l].gate_up_fused;
        if (pl[l].gate_up_fused) {
            dst.gate_up_fused = pl[l].gate_up.bind(tbase);
        } else {
            dst.mlp_gate_proj = pl[l].mlp_gate.bind(tbase);
            dst.mlp_up_proj   = pl[l].mlp_up.bind(tbase);
        }
        dst.mlp_down_proj = pl[l].mlp_down.bind(tbase);
    }

    spdlog::info("Target weights uploaded: {:.2f} GiB (fused qkvg: {}/52, fused gate_up: {}/52)",
                 double(out.target_bytes) / double(1ull << 30), num_fused_qkvg, num_fused_gate_up);

    // -------------------------------------------------------------------------
    // 2. Optional Vision Encoder weights (ViT-G/14)
    // -------------------------------------------------------------------------
    const std::string vis_pfx =
        st.contains("model.vision_tower.patch_embedder.patch_embedding.weight") ? "model." : "";
    if (load_vision && cfg.vision.present &&
        st.contains(vis_pfx + "vision_tower.patch_embedder.patch_embedding.weight")) {
        ArenaPlan vp;
        const std::string vt = vis_pfx + "vision_tower.";
        const std::size_t pe_w     = vp.reserve(st.at(vt + "patch_embedder.patch_embedding.weight"));
        const std::size_t pos_t    = vp.reserve(st.at(vt + "patch_embedder.position_embedding_table.weight"));
        const std::size_t ln_pre_w = vp.reserve(st.at(vt + "ln_pre.weight"));
        const std::size_t ln_pre_b = vp.reserve(st.at(vt + "ln_pre.bias"));
        const std::size_t ln_post_w = vp.reserve(st.at(vt + "ln_post.weight"));
        const std::size_t ln_post_b = vp.reserve(st.at(vt + "ln_post.bias"));
        const std::size_t ad_fc1   = vp.reserve(st.at(vis_pfx + "vision_adapter.fc1.weight"));
        const std::size_t ad_fc2   = vp.reserve(st.at(vis_pfx + "vision_adapter.fc2.weight"));
        const std::size_t vproj    = vp.reserve(st.at(vis_pfx + "vision_projection.weight"));

        struct PendingVisLayer {
            std::size_t n1w = 0, n1b = 0, n2w = 0, n2b = 0;
            bool qkv_fused = false;
            Mxfp8Pending qkv, q, k, v, proj, fc2;
            Nvfp4Pending fc1;
            std::size_t fc1_b = 0;
            bool has_fc1_b    = false;
        };
        std::array<PendingVisLayer, dims::kVisionLayers> pvl;

        for (std::int32_t l = 0; l < dims::kVisionLayers; ++l) {
            const std::string lp = vt + "layers." + std::to_string(l) + ".";
            pvl[l].n1w = vp.reserve(st.at(lp + "norm1.weight"));
            pvl[l].n1b = vp.reserve(st.at(lp + "norm1.bias"));
            pvl[l].n2w = vp.reserve(st.at(lp + "norm2.weight"));
            pvl[l].n2b = vp.reserve(st.at(lp + "norm2.bias"));

            if (st.contains(lp + "attn.qkv.weight")) {
                pvl[l].qkv_fused = true;
                pvl[l].qkv       = plan_mxfp8(st, vp, lp + "attn.qkv");
            } else {
                // Fuse separate MXFP8 q_proj, k_proj, v_proj (exact block-32 scales concat cleanly!).
                const std::string qn = st.contains(lp + "attn.q_proj.weight") ? "q_proj" : "q";
                const std::string kn = st.contains(lp + "attn.k_proj.weight") ? "k_proj" : "k";
                const std::string vn = st.contains(lp + "attn.v_proj.weight") ? "v_proj" : "v";
                pvl[l].qkv_fused = true;
                pvl[l].qkv = plan_mxfp8_fused(st, vp, {lp + "attn." + qn, lp + "attn." + kn, lp + "attn." + vn});
            }
            const std::string proj_name = st.contains(lp + "attn.proj.weight") ? "proj" : "o_proj";
            pvl[l].proj = plan_mxfp8(st, vp, lp + "attn." + proj_name);
            pvl[l].fc1  = plan_nvfp4(st, vp, lp + "mlp.fc1");
            if (auto b = st.find(lp + "mlp.fc1.bias")) {
                pvl[l].fc1_b     = vp.reserve(b);
                pvl[l].has_fc1_b = true;
            }
            pvl[l].fc2 = plan_mxfp8(st, vp, lp + "mlp.fc2");
        }

        vp.execute(uploader, out.vision_arena, stream, out.bytes_read);
        out.vision_bytes  = out.vision_arena.bytes;
        out.vision.loaded = true;

        const void* vbase                = out.vision_arena.p;
        out.vision.patch_embedding_w     = bf16_at(vbase, pe_w);
        out.vision.pos_embedding_table   = bf16_at(vbase, pos_t);
        out.vision.ln_pre_w              = bf16_at(vbase, ln_pre_w);
        out.vision.ln_pre_b              = bf16_at(vbase, ln_pre_b);
        out.vision.ln_post_w             = bf16_at(vbase, ln_post_w);
        out.vision.ln_post_b             = bf16_at(vbase, ln_post_b);
        out.vision.adapter_fc1_w         = bf16_at(vbase, ad_fc1);
        out.vision.adapter_fc2_w         = bf16_at(vbase, ad_fc2);
        out.vision.vision_projection_w   = bf16_at(vbase, vproj);
        for (std::int32_t l = 0; l < dims::kVisionLayers; ++l) {
            auto& dst        = out.vision.layers[l];
            dst.norm1_w      = bf16_at(vbase, pvl[l].n1w);
            dst.norm1_b      = bf16_at(vbase, pvl[l].n1b);
            dst.norm2_w      = bf16_at(vbase, pvl[l].n2w);
            dst.norm2_b      = bf16_at(vbase, pvl[l].n2b);
            dst.qkv_is_fused = pvl[l].qkv_fused;
            dst.qkv_fused    = pvl[l].qkv.bind(vbase);
            dst.proj         = pvl[l].proj.bind(vbase);
            dst.mlp_fc1      = pvl[l].fc1.bind(vbase);
            dst.mlp_fc1_bias = pvl[l].has_fc1_b ? bf16_at(vbase, pvl[l].fc1_b) : nullptr;
            dst.mlp_fc2      = pvl[l].fc2.bind(vbase);
        }
        spdlog::info("Vision ViT-G/14 weights uploaded: {:.2f} GiB",
                     double(out.vision_bytes) / double(1ull << 30));
    }

    // -------------------------------------------------------------------------
    // 3. Optional DFlash-2 Assistant weights
    // -------------------------------------------------------------------------
    if (load_dflash && cfg.dflash.present) {
        SafetensorsModel df(cfg.dflash.dir);
        const std::string df_pfx = df.contains("model.fc.weight") ? "model." : "";
        const std::string lay_pfx =
            df.contains("model.layers.0.input_layernorm.weight") ? "model." : "";

        ArenaPlan dp;
        const Nvfp4Pending fc_p         = plan_nvfp4(df, dp, df_pfx + "fc");
        const std::size_t hidden_norm_o = dp.reserve(df.at(df_pfx + "hidden_norm.weight"));
        const std::size_t norm_o        = dp.reserve(df.at(lay_pfx + "norm.weight"));

        const std::string cs_pfx = df.contains("candidate_selector.predecessor_codebook")
                                       ? "candidate_selector."
                                       : "model.candidate_selector.";
        const std::size_t pred_cb_o = dp.reserve(df.at(cs_pfx + "predecessor_codebook"));
        const std::size_t succ_cb_o = dp.reserve(df.at(cs_pfx + "successor_codebook"));
        const std::size_t hproj_o   = dp.reserve(df.at(cs_pfx + "hidden_projection.weight"));

        struct PendingDfLayer {
            std::size_t in_ln = 0, post_ln = 0, qn = 0, kn = 0;
            bool qkv_fused = false;
            Nvfp4Pending qkv, q, k, v, o;
            bool gu_fused = false;
            Nvfp4Pending gu, mg, mu, md;
            std::size_t ac_base = 0, ac_proj = 0, mc_base = 0, mc_proj = 0;
        };
        std::array<PendingDfLayer, dims::kDflashLayers> pdl;

        for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
            const std::string lp = lay_pfx + "layers." + std::to_string(l) + ".";
            pdl[l].in_ln   = dp.reserve(df.at(lp + "input_layernorm.weight"));
            pdl[l].post_ln = dp.reserve(df.at(lp + "post_attention_layernorm.weight"));
            pdl[l].qn      = dp.reserve(df.at(lp + "self_attn.q_norm.weight"));
            pdl[l].kn      = dp.reserve(df.at(lp + "self_attn.k_norm.weight"));

            const std::vector<std::string> qkv_pfxs = {
                lp + "self_attn.q_proj",
                lp + "self_attn.k_proj",
                lp + "self_attn.v_proj",
            };
            if (can_fuse_nvfp4(df, qkv_pfxs, false)) {
                pdl[l].qkv_fused = true;
                pdl[l].qkv       = plan_nvfp4_fused(df, dp, qkv_pfxs);
            } else {
                pdl[l].q = plan_nvfp4(df, dp, qkv_pfxs[0]);
                pdl[l].k = plan_nvfp4(df, dp, qkv_pfxs[1]);
                pdl[l].v = plan_nvfp4(df, dp, qkv_pfxs[2]);
            }
            // Note: context KV ingestion always needs standalone k_proj and v_proj views!
            // Even when qkv is fused, k_proj and v_proj sit at exact contiguous row offsets inside qkv!
            pdl[l].o = plan_nvfp4(df, dp, lp + "self_attn.o_proj");

            const std::vector<std::string> gu_pfxs = {
                lp + "mlp.gate_proj",
                lp + "mlp.up_proj",
            };
            if (can_fuse_nvfp4(df, gu_pfxs, false)) {
                pdl[l].gu_fused = true;
                pdl[l].gu       = plan_nvfp4_fused(df, dp, gu_pfxs);
            } else {
                pdl[l].mg = plan_nvfp4(df, dp, gu_pfxs[0]);
                pdl[l].mu = plan_nvfp4(df, dp, gu_pfxs[1]);
            }
            pdl[l].md = plan_nvfp4(df, dp, lp + "mlp.down_proj");

            pdl[l].ac_base = dp.reserve(df.at(lp + "attention_conv.base_kernel"));
            pdl[l].ac_proj = dp.reserve(df.at(lp + "attention_conv.kernel_projection.weight"));
            pdl[l].mc_base = dp.reserve(df.at(lp + "mlp_conv.base_kernel"));
            pdl[l].mc_proj = dp.reserve(df.at(lp + "mlp_conv.kernel_projection.weight"));
        }

        dp.execute(uploader, out.dflash_arena, stream, out.bytes_read);
        out.dflash_bytes  = out.dflash_arena.bytes;
        out.dflash.loaded = true;

        const void* dbase            = out.dflash_arena.p;
        out.dflash.fc                = fc_p.bind(dbase);
        out.dflash.hidden_norm_w     = bf16_at(dbase, hidden_norm_o);
        out.dflash.norm_w            = bf16_at(dbase, norm_o);
        out.dflash.pred_codebook     = bf16_at(dbase, pred_cb_o);
        out.dflash.succ_codebook     = bf16_at(dbase, succ_cb_o);
        out.dflash.hidden_projection = bf16_at(dbase, hproj_o);

        for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
            auto& dst                    = out.dflash.layers[l];
            dst.input_layernorm_w        = bf16_at(dbase, pdl[l].in_ln);
            dst.post_attention_layernorm_w = bf16_at(dbase, pdl[l].post_ln);
            dst.q_norm_w                 = bf16_at(dbase, pdl[l].qn);
            dst.k_norm_w                 = bf16_at(dbase, pdl[l].kn);
            dst.qkv_is_fused             = pdl[l].qkv_fused;
            if (pdl[l].qkv_fused) {
                dst.qkv_fused = pdl[l].qkv.bind(dbase);
                // Slice exact K and V sub-views inside fused QKV for context-only KV ingestion!
                constexpr std::int32_t kQRows  = dims::kDflashQHeads * dims::kDflashHeadDim;   // 4096
                constexpr std::int32_t kKvRows = dims::kDflashKvHeads * dims::kDflashHeadDim;  // 1024
                constexpr std::int32_t kK      = dims::kDflashHidden;                          // 6656
                dst.k_proj                = dst.qkv_fused;
                dst.k_proj.N              = kKvRows;
                dst.k_proj.codes          += static_cast<std::size_t>(kQRows) * (kK / 2);
                dst.k_proj.scales         += static_cast<std::size_t>(kQRows) * (kK / 16);
                dst.v_proj                = dst.qkv_fused;
                dst.v_proj.N              = kKvRows;
                dst.v_proj.codes          += static_cast<std::size_t>(kQRows + kKvRows) * (kK / 2);
                dst.v_proj.scales         += static_cast<std::size_t>(kQRows + kKvRows) * (kK / 16);
            } else {
                dst.q_proj = pdl[l].q.bind(dbase);
                dst.k_proj = pdl[l].k.bind(dbase);
                dst.v_proj = pdl[l].v.bind(dbase);
            }
            dst.o_proj          = pdl[l].o.bind(dbase);
            dst.gate_up_is_fused = pdl[l].gu_fused;
            if (pdl[l].gu_fused) {
                dst.gate_up_fused = pdl[l].gu.bind(dbase);
            } else {
                dst.mlp_gate_proj = pdl[l].mg.bind(dbase);
                dst.mlp_up_proj   = pdl[l].mu.bind(dbase);
            }
            dst.mlp_down_proj                    = pdl[l].md.bind(dbase);
            dst.attention_conv.base_kernel       = bf16_at(dbase, pdl[l].ac_base);
            dst.attention_conv.kernel_projection = bf16_at(dbase, pdl[l].ac_proj);
            dst.mlp_conv.base_kernel             = bf16_at(dbase, pdl[l].mc_base);
            dst.mlp_conv.kernel_projection       = bf16_at(dbase, pdl[l].mc_proj);
        }
        spdlog::info("DFlash-2 assistant weights uploaded: {:.2f} GiB",
                     double(out.dflash_bytes) / double(1ull << 30));
    }

    const auto t1    = std::chrono::steady_clock::now();
    out.load_seconds = std::chrono::duration<double>(t1 - t0).count();
    return out;
}

}  // namespace glimmerengine::model
