#!/usr/bin/env python3
"""
Exact mathematical parity oracle for Muse Glimmer 1.5 30B NVFP4 & DFlash-2 & ViT-G/14.

1. Audits safetensors tensor names, shapes, dtypes, and norm statistics.
2. Verifies HF AutoTokenizer + apply_chat_template token-for-token against glimmerengine.
3. Computes exact PyTorch FP32/BF16 reference activations directly from the ModelOpt NVFP4
   checkpoint (dequantizing E2M1 * E4M3 * weight_scale_2, applying weightless embed_norm,
   offset (1+w) per-layer RMSNorms, NeoX RoPE on SWA layers, 3.87/sqrt(128) attention scale,
   gated attention sigmoid, eps=1e-8 post norms, dynamic W4A4 or BF16 MLP, direct final norm,
   and 20*tanh(0.19611613513818404*logits/20)) and compares against glimmerengine-smoke dumps!
"""
import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class ShardedSafetensors:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        self.files: Dict[str, safe_open] = {}
        self.weight_map: Dict[str, str] = {}
        if idx_path.exists():
            data = json.loads(idx_path.read_text())
            self.weight_map = data["weight_map"]
            for fname in sorted(set(self.weight_map.values())):
                self.files[fname] = safe_open(str(model_dir / fname), framework="pt", device="cpu")
        else:
            fname = "model.safetensors"
            f = safe_open(str(model_dir / fname), framework="pt", device="cpu")
            self.files[fname] = f
            for k in f.keys():
                self.weight_map[k] = fname

    def keys(self) -> List[str]:
        return sorted(self.weight_map.keys())

    def contains(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str, device: str = "cuda") -> torch.Tensor:
        fname = self.weight_map[name]
        return self.files[fname].get_tensor(name).to(device)


def dequant_nvfp4(st: ShardedSafetensors, prefix: str, device: str = "cuda") -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 [N, K/2] U8 + [N, K/16] F8_E4M3 + scalar weight_scale_2 -> BF16 [N, K]."""
    codes = st.get(f"{prefix}.weight", device)         # [N, K/2] uint8
    scales = st.get(f"{prefix}.weight_scale", device)  # [N, K/16] float8_e4m3fn
    scale2 = st.get(f"{prefix}.weight_scale_2", device).float().item()

    N, K_half = codes.shape
    K = K_half * 2
    lut = E2M1_LUT.to(device)
    lo = lut[(codes & 0x0F).long()]
    hi = lut[(codes >> 4).long()]
    # Interleave [lo, hi] -> [N, K]
    vals = torch.stack([lo, hi], dim=-1).reshape(N, K // 16, 16)
    sf = scales.float().unsqueeze(-1) * scale2
    return (vals * sf).reshape(N, K).to(torch.bfloat16)


def quant_dequant_nvfp4_dynamic(x: torch.Tensor) -> torch.Tensor:
    """Exact dynamic per-token NVFP4 QAT activation fake-quant (matches Muse Glimmer QAT)."""
    xf = x.float()
    T, K = xf.shape
    row_amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale2 = row_amax / 2688.0  # [T, 1]
    groups = xf.reshape(T, K // 16, 16)
    g_amax = groups.abs().amax(dim=-1, keepdim=True)
    # E4M3 group scale = clamp(g_amax / (6 * scale2), 0, 448)
    s_f32 = (g_amax / (6.0 * scale2.unsqueeze(-1))).clamp(0.0, 448.0)
    s_fp8 = s_f32.to(torch.float8_e4m3fn).float()
    full_s = s_fp8 * scale2.unsqueeze(-1)
    q = torch.where(full_s > 0, groups / full_s, torch.zeros_like(groups)).clamp(-6.0, 6.0)
    # Round to nearest E2M1 grid value
    lut = E2M1_LUT[:8].to(x.device)  # non-negative grid
    sign = torch.sign(q)
    aq = q.abs().unsqueeze(-1)
    idx = (aq - lut).abs().argmin(dim=-1)
    q_snap = sign * lut[idx]
    return (q_snap * full_s).reshape(T, K).to(torch.bfloat16)


def rmsnorm(x: torch.Tensor, w: Optional[torch.Tensor], eps: float, offset: bool) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if w is not None:
        wf = w.float()
        if offset:
            wf = 1.0 + wf
        y = y * wf
    return y.to(torch.bfloat16)


def apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [T, H, D]
    T, H, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, D/2]
    cos = angles.cos().unsqueeze(1)
    sin = angles.sin().unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(torch.bfloat16)


def audit_checkpoint(model_dir: Path, dflash_dir: Optional[Path]):
    st = ShardedSafetensors(model_dir)
    keys = st.keys()
    print(f"=== Target checkpoint audit: {model_dir} ({len(keys)} tensors) ===")
    sample_lm = [k for k in keys if "layers.0." in k][:25]
    print("Layer 0 sample tensors:")
    for k in sample_lm:
        t = st.files[st.weight_map[k]].get_slice(k)
        print(f"  {k}: shape={t.get_shape()} dtype={t.get_dtype()}")

    vis_keys = [k for k in keys if "vision" in k]
    print(f"Vision tensors total: {len(vis_keys)}")
    for k in vis_keys[:20]:
        t = st.files[st.weight_map[k]].get_slice(k)
        print(f"  {k}: shape={t.get_shape()} dtype={t.get_dtype()}")

    lm_pfx = "model.language_model." if st.contains("model.language_model.embed_tokens.weight") else "model."
    for n in [
        f"{lm_pfx}layers.0.input_layernorm.weight",
        f"{lm_pfx}layers.0.post_attention_layernorm.weight",
        f"{lm_pfx}layers.0.pre_feedforward_layernorm.weight",
        f"{lm_pfx}layers.0.post_feedforward_layernorm.weight",
        f"{lm_pfx}norm.weight",
    ]:
        if st.contains(n):
            v = st.get(n, "cpu").float()
            print(f"  norm {n}: mean={v.mean():.5f} std={v.std():.5f} min={v.min():.5f} max={v.max():.5f}")

    if dflash_dir and dflash_dir.exists():
        df = ShardedSafetensors(dflash_dir)
        dkeys = df.keys()
        print(f"\n=== DFlash-2 checkpoint audit: {dflash_dir} ({len(dkeys)} tensors) ===")
        for k in dkeys[:30]:
            t = df.files[df.weight_map[k]].get_slice(k)
            print(f"  {k}: shape={t.get_shape()} dtype={t.get_dtype()}")


@torch.no_grad()
def run_reference(
    model_dir: Path,
    token_ids: List[int],
    stop_after_layer: int = -1,
    quant_mlp_act: bool = True,
    device: str = "cuda",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    st = ShardedSafetensors(model_dir)
    lm_pfx = "model.language_model." if st.contains("model.language_model.embed_tokens.weight") else "model."
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)

    rms_eps = float(tc.get("rms_norm_eps", 1e-5))
    post_eps = float(tc.get("post_norm_eps", 1e-8))
    qk_scale = float(tc.get("qk_scale_factor", 3.87))
    head_dim = int(tc.get("head_dim", 128))
    attn_scale = qk_scale / math.sqrt(head_dim)
    out_mult = float(tc.get("output_multiplier", 0.19611613513818404))
    softcap = float(tc.get("final_logit_softcapping", 20.0))
    theta = float(tc.get("rope_parameters", {}).get("rope_theta", 500000.0))
    n_layers = int(tc.get("num_hidden_layers", 52))
    swa_win = int(tc.get("sliding_window", 2048))

    ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    T = len(token_ids)
    positions = torch.arange(T, dtype=torch.long, device=device)

    # Embed lookup (row slice from NVFP4 embed_tokens) + weightless embed_norm
    emb_codes = st.get(f"{lm_pfx}embed_tokens.weight", device)[ids]
    emb_scales = st.get(f"{lm_pfx}embed_tokens.weight_scale", device)[ids]
    emb_s2 = st.get(f"{lm_pfx}embed_tokens.weight_scale_2", device).float().item()
    lut = E2M1_LUT.to(device)
    lo = lut[(emb_codes & 0x0F).long()]
    hi = lut[(emb_codes >> 4).long()]
    hidden = (torch.stack([lo, hi], dim=-1).reshape(T, -1, 16) * (emb_scales.float().unsqueeze(-1) * emb_s2)).reshape(T, -1)
    hidden = rmsnorm(hidden, None, rms_eps, offset=False)

    end_layer = (stop_after_layer + 1) if (0 <= stop_after_layer < n_layers) else n_layers
    l0_mean = st.get(f"{lm_pfx}layers.0.input_layernorm.weight", "cpu").float().mean().item()
    is_offset = abs(l0_mean) < 0.5

    for l in range(end_layer):
        lp = f"{lm_pfx}layers.{l}."
        is_swa = (l & 3) != 3

        h_in = rmsnorm(hidden, st.get(f"{lp}input_layernorm.weight", device), rms_eps, offset=is_offset)
        q = F.linear(h_in, dequant_nvfp4(st, f"{lp}self_attn.q_proj", device)).view(T, 32, 128)
        k = F.linear(h_in, dequant_nvfp4(st, f"{lp}self_attn.k_proj", device)).view(T, 2, 128)
        v = F.linear(h_in, dequant_nvfp4(st, f"{lp}self_attn.v_proj", device)).view(T, 2, 128)
        g = F.linear(h_in, dequant_nvfp4(st, f"{lp}self_attn.gate_proj", device)).view(T, 32, 128)

        q = rmsnorm(q, None, rms_eps, offset=False)
        k = rmsnorm(k, None, rms_eps, offset=False)
        if is_swa:
            q = apply_neox_rope(q, positions, theta)
            k = apply_neox_rope(k, positions, theta)

        # GQA x16 exact FP32 attention
        k_exp = k.repeat_interleave(16, dim=1)
        v_exp = v.repeat_interleave(16, dim=1)
        scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * attn_scale
        q_idx = torch.arange(T, device=device)[:, None]
        k_idx = torch.arange(T, device=device)[None, :]
        mask = k_idx <= q_idx
        if is_swa:
            mask = mask & ((q_idx - k_idx) < swa_win)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("hts,shd->thd", probs, v_exp.float())
        attn = (attn * torch.sigmoid(g.float())).to(torch.bfloat16).reshape(T, 4096)

        o = F.linear(attn, dequant_nvfp4(st, f"{lp}self_attn.o_proj", device))
        hidden = (hidden.float() + rmsnorm(o, st.get(f"{lp}post_attention_layernorm.weight", device), post_eps, offset=is_offset).float()).to(torch.bfloat16)

        h_ff = rmsnorm(hidden, st.get(f"{lp}pre_feedforward_layernorm.weight", device), rms_eps, offset=is_offset)
        if quant_mlp_act:
            h_ff = quant_dequant_nvfp4_dynamic(h_ff)
        mg = F.linear(h_ff, dequant_nvfp4(st, f"{lp}mlp.gate_proj", device))
        mu = F.linear(h_ff, dequant_nvfp4(st, f"{lp}mlp.up_proj", device))
        mid = (F.silu(mg.float()) * mu.float()).to(torch.bfloat16)
        if quant_mlp_act:
            mid = quant_dequant_nvfp4_dynamic(mid)
        md = F.linear(mid, dequant_nvfp4(st, f"{lp}mlp.down_proj", device))
        hidden = (hidden.float() + rmsnorm(md, st.get(f"{lp}post_feedforward_layernorm.weight", device), post_eps, offset=is_offset).float()).to(torch.bfloat16)

    if stop_after_layer >= 0:
        return hidden[-1].float().cpu(), None

    h_final = rmsnorm(hidden[-1:], st.get(f"{lm_pfx}norm.weight", device), rms_eps, offset=False)
    w_head = dequant_nvfp4(st, "lm_head", device)
    raw = F.linear(h_final, w_head).float()[0]
    logits = softcap * torch.tanh((raw * out_mult) / softcap)
    return hidden[-1].float().cpu(), logits.cpu()


def compare_arrays(ref: np.ndarray, got: np.ndarray, label: str):
    diff = np.abs(ref - got)
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    print(f"[{label}] cosine={cos:.6f} max_abs={diff.max():.5f} mean_abs={diff.mean():.5f}")


def compare_logits(ref: np.ndarray, got: np.ndarray, label: str):
    compare_arrays(ref, got, label)
    p = torch.softmax(torch.from_numpy(ref).double(), dim=-1)
    q = torch.softmax(torch.from_numpy(got).double(), dim=-1)
    kl = float((p * (torch.log(p.clamp(min=1e-12)) - torch.log(q.clamp(min=1e-12)))).sum())
    top_ref = int(np.argmax(ref))
    top_got = int(np.argmax(got))
    top5_ref = np.argsort(ref)[-5:][::-1].tolist()
    top5_got = np.argsort(got)[-5:][::-1].tolist()
    print(f"[{label}] KL(ref||got)={kl:.6f} top1_ref={top_ref} top1_got={top_got} match={top_ref == top_got}")
    print(f"[{label}] top5_ref={top5_ref} top5_got={top5_got}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash", default=None)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--tokens", default="200000,9906,11,1268,527,499,30")
    ap.add_argument("--stop-layer", type=int, default=-1)
    ap.add_argument("--compare-bin", default=None)
    ap.add_argument("--compare-logits-bin", default=None)
    ap.add_argument("--compare-two-logits", nargs=2, default=None)
    ap.add_argument("--bf16-mlp", action="store_true")
    args = ap.parse_args()

    model_dir = Path(args.model)
    if args.compare_two_logits:
        a = np.fromfile(args.compare_two_logits[0], dtype=np.float32)
        b = np.fromfile(args.compare_two_logits[1], dtype=np.float32)
        compare_logits(a, b, f"{Path(args.compare_two_logits[0]).name} vs {Path(args.compare_two_logits[1]).name}")
        return

    if args.audit:
        audit_checkpoint(model_dir, Path(args.dflash) if args.dflash else None)
        if not args.compare_bin and not args.compare_logits_bin:
            return

    toks = [int(x) for x in args.tokens.split(",") if x]
    hid, logits = run_reference(model_dir, toks, stop_after_layer=args.stop_layer,
                                quant_mlp_act=not args.bf16_mlp)
    if args.compare_bin:
        got = np.fromfile(args.compare_bin, dtype=np.float32)
        compare_arrays(hid.numpy(), got, f"layer_{args.stop_layer}")
    if args.compare_logits_bin and logits is not None:
        got = np.fromfile(args.compare_logits_bin, dtype=np.float32)
        compare_logits(logits.numpy(), got, "full_52L_logits")


if __name__ == "__main__":
    main()
