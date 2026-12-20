#include "model/config.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace glimmerengine::model {
namespace {

nlohmann::json read_json_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("failed to open config file: " + path.string());
    nlohmann::json j;
    in >> j;
    return j;
}

std::filesystem::path discover_dflash_dir(const std::filesystem::path& model_dir,
                                          const std::filesystem::path& explicit_dir) {
    if (!explicit_dir.empty()) {
        if (!std::filesystem::exists(explicit_dir / "config.json")) {
            throw std::runtime_error("dflash_dir missing config.json: " + explicit_dir.string());
        }
        return explicit_dir;
    }
    const auto parent = model_dir.parent_path();
    const auto stem   = model_dir.filename().string();
    const std::filesystem::path candidates[] = {
        parent / (stem + "-assistant"),
        model_dir / "assistant",
        parent / "Muse-Glimmer-1.5-30B-NVFP4-assistant",
    };
    for (const auto& c : candidates) {
        if (!c.empty() && std::filesystem::exists(c / "config.json")) return c;
    }
    return {};
}

}  // namespace

ModelConfig ModelConfig::load(const std::filesystem::path& model_dir,
                              const std::filesystem::path& dflash_dir) {
    const auto cfg_path = model_dir / "config.json";
    const auto root     = read_json_file(cfg_path);

    ModelConfig out;
    out.model_dir  = model_dir;
    out.model_name = model_dir.filename().string();
    if (root.contains("architectures") && root["architectures"].is_array() &&
        !root["architectures"].empty()) {
        out.architecture = root["architectures"][0].get<std::string>();
    } else {
        out.architecture = "MuseGlimmerForConditionalGeneration";
    }

    const auto& tc = root.contains("text_config") ? root["text_config"] : root;
    out.text.hidden_size         = tc.value("hidden_size", dims::kHidden);
    out.text.intermediate_size   = tc.value("intermediate_size", dims::kInter);
    out.text.num_hidden_layers   = tc.value("num_hidden_layers", dims::kLayers);
    out.text.num_attention_heads = tc.value("num_attention_heads", dims::kQHeads);
    out.text.num_key_value_heads = tc.value("num_key_value_heads", dims::kKvHeads);
    out.text.head_dim            = tc.value("head_dim", dims::kHeadDim);
    out.text.vocab_size          = tc.value("vocab_size", dims::kVocab);
    out.text.max_position_embeddings = tc.value("max_position_embeddings", dims::kMaxPos);
    out.text.sliding_window      = tc.value("sliding_window", dims::kSlidingWindow);
    out.text.rms_norm_eps        = tc.value("rms_norm_eps", dims::kRmsEps);
    out.text.post_norm_eps       = tc.value("post_norm_eps", dims::kPostNormEps);
    out.text.qk_scale_factor     = tc.value("qk_scale_factor", dims::kQkScaleFactor);
    out.text.attn_scale          = out.text.qk_scale_factor / std::sqrt(static_cast<float>(out.text.head_dim));
    out.text.output_multiplier   = tc.value("output_multiplier", dims::kOutputMultiplier);
    out.text.final_logit_softcapping = tc.value("final_logit_softcapping", dims::kFinalLogitSoftcap);
    out.text.bos_token_id        = tc.value("bos_token_id", dims::kTokBos);
    out.text.pad_token_id        = tc.value("pad_token_id", dims::kTokPad);
    out.text.image_token_id      = root.value("image_token_id", dims::kTokPatch);

    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        out.text.rope_theta = tc["rope_parameters"].value("rope_theta", dims::kRopeTheta);
    } else {
        out.text.rope_theta = tc.value("rope_theta", dims::kRopeTheta);
    }

    if (tc.contains("eos_token_id")) {
        out.text.eos_token_ids.clear();
        if (tc["eos_token_id"].is_array()) {
            for (const auto& id : tc["eos_token_id"]) out.text.eos_token_ids.push_back(id.get<std::int32_t>());
        } else {
            out.text.eos_token_ids.push_back(tc["eos_token_id"].get<std::int32_t>());
        }
    }
    // Always include <|eot|> (200008) in EOS stops per Muse Glimmer generation_config.json.
    bool has_eot = false;
    for (auto id : out.text.eos_token_ids) {
        if (id == dims::kTokEot) has_eot = true;
    }
    if (!has_eot) out.text.eos_token_ids.push_back(dims::kTokEot);

    // Validate compiled dims match checkpoint exactly.
    if (out.text.hidden_size != dims::kHidden ||
        out.text.intermediate_size != dims::kInter ||
        out.text.num_hidden_layers != dims::kLayers ||
        out.text.num_attention_heads != dims::kQHeads ||
        out.text.num_key_value_heads != dims::kKvHeads ||
        out.text.head_dim != dims::kHeadDim ||
        out.text.vocab_size != dims::kVocab) {
        throw std::runtime_error(
            "config.json dimensions do not match compiled Muse Glimmer 1.5 30B constants");
    }

    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        const auto& vc = root["vision_config"];
        out.vision.present             = true;
        out.vision.hidden_size         = vc.value("hidden_size", dims::kVisionHidden);
        out.vision.intermediate_size   = vc.value("intermediate_size", dims::kVisionInter);
        out.vision.num_hidden_layers   = vc.value("num_hidden_layers", dims::kVisionLayers);
        out.vision.num_attention_heads = vc.value("num_attention_heads", dims::kVisionHeads);
        out.vision.head_dim            = out.vision.hidden_size / out.vision.num_attention_heads;
        out.vision.patch_size          = vc.value("patch_size", dims::kVisionPatchSize);
        out.vision.patch_temporal      = vc.value("patch_temporal", dims::kVisionPatchTemporal);
        out.vision.merge_size          = vc.value("merge_size", dims::kVisionMergeSize);
        out.vision.pos_emb_height      = vc.value("pos_emb_height", dims::kVisionPosEmbSide);
        out.vision.pos_emb_width       = vc.value("pos_emb_width", dims::kVisionPosEmbSide);
        out.vision.out_hidden_size     = root.value("out_hidden_size", dims::kVisionOutHidden);
        out.vision.projector_hidden_size = root.value("projector_hidden_size", dims::kVisionAdapterHidden);
        out.vision.layer_norm_eps      = vc.value("layer_norm_eps", dims::kVisionLayerNormEps);
        out.vision.use_ij_pos_encoding = vc.value("use_ij_pos_encoding", true);
        if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object()) {
            out.vision.rope_theta = vc["rope_parameters"].value("rope_theta", dims::kVisionRopeTheta);
        } else {
            out.vision.rope_theta = vc.value("rope_theta", dims::kVisionRopeTheta);
        }
    }

    const auto resolved_dflash = discover_dflash_dir(model_dir, dflash_dir);
    if (!resolved_dflash.empty()) {
        const auto dj = read_json_file(resolved_dflash / "config.json");
        out.dflash.present             = true;
        out.dflash.dir                 = resolved_dflash;
        out.dflash.hidden_size         = dj.value("hidden_size", dims::kDflashHidden);
        out.dflash.intermediate_size   = dj.value("intermediate_size", dims::kDflashInter);
        out.dflash.num_hidden_layers   = dj.value("num_hidden_layers", dims::kDflashLayers);
        out.dflash.num_attention_heads = dj.value("num_attention_heads", dims::kDflashQHeads);
        out.dflash.num_key_value_heads = dj.value("num_key_value_heads", dims::kDflashKvHeads);
        out.dflash.head_dim            = dj.value("head_dim", dims::kDflashHeadDim);
        out.dflash.sliding_window      = dj.value("sliding_window", dims::kDflashWindow);
        out.dflash.rms_norm_eps        = dj.value("rms_norm_eps", dims::kDflashRmsEps);
        if (dj.contains("rope_parameters") && dj["rope_parameters"].is_object()) {
            out.dflash.rope_theta = dj["rope_parameters"].value("rope_theta", dims::kDflashRopeTheta);
        } else {
            out.dflash.rope_theta = dj.value("rope_theta", dims::kDflashRopeTheta);
        }
        if (dj.contains("dflash_config") && dj["dflash_config"].is_object()) {
            const auto& dc = dj["dflash_config"];
            out.dflash.block_size       = dc.value("block_size", dims::kDflashBlockSize);
            out.dflash.mask_token_id    = dc.value("mask_token_id", dims::kDflashMaskTokenId);
            out.dflash.conv_kernel_size = dc.value("conv_kernel_size", dims::kDflashConvKernel);
            out.dflash.conv_group_size  = dc.value("conv_group_size", dims::kDflashConvGroup);
            out.dflash.selector_rank    = dc.value("selector_rank", dims::kDflashSelectorRank);
            out.dflash.selector_top_k   = dc.value("selector_top_k", dims::kDflashSelectorTopK);
            out.dflash.output_multiplier = dc.value("output_multiplier", 1.0f);
            if (dc.contains("final_logit_softcapping") && !dc["final_logit_softcapping"].is_null()) {
                out.dflash.final_logit_softcapping = dc["final_logit_softcapping"].get<float>();
            }
            if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                out.dflash.target_layer_ids.clear();
                for (const auto& id : dc["target_layer_ids"]) {
                    out.dflash.target_layer_ids.push_back(id.get<std::int32_t>());
                }
            }
        }
    }

    return out;
}

}  // namespace glimmerengine::model
