# glimmerengine

C++20 and CUDA inference engine targeting NVIDIA Blackwell (`sm_120a`, RTX 5090) for [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), its DFlash-2 draft model (`Muse-Glimmer-1.5-30B-NVFP4-assistant`), and its ViT-G/14 vision encoder.

## Architecture and Kernels

- **QAT-faithful NVFP4 execution (`src/kernels/nvfp4/`)**:
  - `W4A4` dynamic per-token FP4 (`E2M1` + `E4M3` block-16 scales) for MLP `gate_up` and `down` projections, with fused SMEM SwiGLU (`silu(gate) * up`) and `BK=256` cache-line-aligned `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` tensor core kernels.
  - `W4A16` exact BF16 activations with NVFP4 weights for attention `qkvg`, `o_proj`, and `lm_head`, using `BK=256` `cp.async` + `mma_bf16` for small batches (`T <= 16`) and L2-swizzled (`GroupM=8`) `BM=64` MMA for prefill.
- **Hybrid SWA + Global NoPE attention (`src/kernels/attention/`)**:
  - 39 Sliding-Window Attention layers (`W=1024`, RoPE, BF16 ring KV) and 13 Global NoPE layers with GQA-16 (`32 Q`, `2 KV`, `head_dim=128`).
  - Default QAT-native unit-scale NVFP4 global KV cache (`3.66 GiB` for `1,048,576` tokens), with optional `FP8` and `BF16` backends.
  - GQA-16 BF16 Tensor Core prefill kernels (`1` token x `16` Q heads per warp, zero SMEM round-trip for `P`).
- **DFlash-2 speculative decoding (`src/kernels/dflash/`, `src/model/dflash_runner.cpp`)**:
  - 5-layer block-diffusion drafter (`B=16`, conditioned on 5 target hidden layers `2, 14, 26, 38, 50`) with unary+pairwise 16-node speculative tree verification, exact rejection sampling at `T > 0`, and prompt n-gram lookup fallback.
  - Full CUDA Graph capture for single-step decode, target verify (`T=16`), and DFlash-2 draft rounds.
- **ViT-G/14 vision encoder (`src/kernels/vision/`, `src/model/vision_encoder.cpp`)**:
  - 40-layer MXFP8 + BF16 vision tower with 2D rotary embeddings and `2x2` spatial merger (`14x14` patches, `448x448 -> 256` tokens, `896x896 -> 1024` tokens).
- **Serving and frontend (`src/text/`, `src/cache/`, `src/serve/`)**:
  - Custom BPE tokenizer, Muse Glimmer chat template (`low`/`medium`/`high` reasoning effort), ATEM tool-call parser, thinking-safe `json_schema` grammar engine, TinyLFU radix prefix cache, continuous batching, OpenAI `/v1/chat/completions` (SSE streaming), and SGLang-compatible `/metrics`, `/get_server_info`, `/get_model_info`, and `/get_load`.

## Build

Requires CMake >= 3.28, Ninja, C++20 compiler, and CUDA Toolkit >= 12.8 (tested with CUDA 13.2.86, GCC 13.3.0 on RTX 5090).

```bash
# Blackwell sm_120a release + tests + benchmarks
cmake --preset blackwell-dev
cmake --build --preset blackwell-dev
ctest --preset blackwell-dev

# CPU-only frontend, tokenizer, image processor, and radix cache tests (macOS or Linux)
cmake --preset cpu-dev
cmake --build --preset cpu-dev
ctest --preset cpu-dev
```

## Usage

### OpenAI-Compatible Server

```bash
./build/apps/glimmerengine-serve \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --host 0.0.0.0 --port 8000 \
  --kv nvfp4 --spec auto --max-running 16
```

Defaults match the model card (`temperature=1.0`, `top_p=0.95`, `top_k=64`, dynamic QAT `W4A4` MLP, unit-scale `NVFP4` global KV, ViT-G/14 vision enabled). Pass `--no-tree` to force 15-token chain drafting, `--no-vision` to reclaim `1.61 GiB` VRAM, or `--kv fp8|bf16` to change global KV storage.

### Benchmarks and Parity Checks

```bash
# Throughput, concurrency, and long-context benchmark (JSON on stdout, logs on stderr)
./build/apps/glimmerengine-bench \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gen 512 --concurrency 1 --kv nvfp4 --spec dflash2

# Standalone smoke test, greedy parity check, logit dump, and ViT-G/14 encode timing
./build/apps/glimmerengine-smoke \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --prompt "What is 17 * 23?" --gen 64

# Numerical parity vs independent PyTorch FP32/BF16 dequant oracle
python3 scripts/verify_hf_parity.py --help

# Live HTTP capability eval (math, JSON schema, ATEM tools, radix cache, 32K needle, vision, B=4)
python3 scripts/quality_eval.py --url http://127.0.0.1:8000
```

## Measured RTX 5090 Results

All numbers below were measured on a single NVIDIA RTX 5090 (32 GB GDDR7, `sm_120a`, CUDA 13.2.86, GCC 13.3.0). Cold startup for Target (`14.59 GiB`) + ViT-G/14 (`1.61 GiB`) + DFlash-2 (`1.74 GiB`) + 1M-token NVFP4 global KV (`3.66 GiB`) + 29 SWA/DFlash slots (`3.34 GiB`) takes `1.23 s` (`~15.7 GiB/s`).

### Numerical Parity and Capability Checks

| Check | Result |
|---|---|
| `layer_0` SWA output vs PyTorch FP32 oracle (`T=64`) | `cosine = 0.999806`, `mean_abs = 0.00811` |
| `layer_3` Global NoPE output vs PyTorch FP32 oracle (`T=64`) | `cosine = 0.998263`, `mean_abs = 0.04016` |
| Full 52-layer logits (BF16 KV vs PyTorch FP32 oracle, `T=64`) | `cosine = 0.996034`, `KL = 0.001944`, top-5 `5/5` identical |
| Global KV NVFP4 vs BF16 (`T=64`) | `cosine = 0.995047`, `KL = 0.002989`, top-5 `5/5` identical |
| Dynamic QAT W4A4 vs static ModelOpt `--static-mlp` (7-tok prompt) | `KL = 0.058158` (confirms dynamic QAT is required) |
| Live HTTP `scripts/quality_eval.py` (NVFP4 KV + DFlash-2 + ViT-G/14) | `7/7` PASS (math, thinking-safe JSON schema, ATEM tool call, radix cache `2.6x`, 32K needle `28,188` tok, ViT-G/14 image Q&A, `B=4` sampling) |

### Single-Stream Decode (`B=1`, `gen=512`, NVFP4 Global KV)

| Domain | Plain (`T=0`) | Lookup (`T=0`) | DFlash-2 Chain (`T=0`) | DFlash-2 16-Tree (`T=0`) | DFlash-2 Auto (`T=1.0`) |
|---|---|---|---|---|---|
| C++20 coding (LRU cache) | `74.8 tok/s` | `87.0 tok/s` | **`348.8 tok/s`** (`accept=6.46`, `4.66x`) | `278.3 tok/s` (`accept=5.06`) | `229.4 tok/s` (`accept=4.15`) |
| Math proof (infinitely many primes) | `74.9 tok/s` | `83.7 tok/s` | `291.6 tok/s` (`accept=5.44`) | `330.9 tok/s` (`accept=6.16`, `4.42x`) | **`332.0 tok/s`** (`accept=6.22`, `4.43x`) |
| Technical prose (GPU memory hierarchy) | `74.7 tok/s` | `83.3 tok/s` | `153.3 tok/s` (`accept=2.82`) | **`197.2 tok/s`** (`accept=3.65`, `2.64x`) | `141.2 tok/s` (`accept=2.61`) |

Short arithmetic (`17 * 23`, `gen=64`, greedy): `356.3 tok/s` (`accept=7.88`, `0/63` parity diffs vs plain decode).

### KV Cache Capacity (`code`, `gen=256`, `--no-vision`, 32 GB RTX 5090)

| Global KV Format | Max KV Tokens (w/ DFlash-2) | Max KV Tokens (plain) | Decode (Tree) | Decode (Plain) |
|---|---|---|---|---|
| `nvfp4` (default) | **`2,684,160`** | **`3,145,728`** | `220.7 tok/s` | `79.7 tok/s` |
| `fp8` | `1,509,824` | `1,913,600` | `232.9 tok/s` | `79.8 tok/s` |
| `bf16` | `754,880` | `956,800` | `218.8 tok/s` | `79.7 tok/s` |

### Prefill, Long Context, Concurrency, and Vision

- **Prefill and long context (`NVFP4` 1M pool, `gen=64`)**:
  - `565` tok: `5,571 tok/s`, TTFT `101.5 ms`, decode `247.1 tok/s`
  - `2,065` tok: `5,909 tok/s`, TTFT `349.5 ms`, decode `106.1 tok/s`
  - `7,965` tok: **`6,207 tok/s`**, TTFT `1.28 s`, decode `76.6 tok/s`
  - `32,165` tok: `5,656 tok/s`, TTFT `5.69 s`, decode `66.3 tok/s`
  - `129,165` tok: `4,108 tok/s`, TTFT `31.44 s`, decode `31.2 tok/s`
- **Continuous batching (`code`, `gen=256`, `T=1.0`, NVFP4 KV)**:
  - `B=1`: `180.1 tok/s` agg (`180.1 tok/s/req`, TTFT `43.0 ms`, DFlash-2 active)
  - `B=4`: `270.2 tok/s` agg (`67.6 tok/s/req`, TTFT `108.2 ms`)
  - `B=8`: `507.8 tok/s` agg (`63.5 tok/s/req`, TTFT `194.5 ms`)
  - `B=16`: **`905.4 tok/s`** agg (`56.6 tok/s/req`, TTFT `368.1 ms`)
- **ViT-G/14 vision encoding**: `448x448` (`256` tokens) in `77.27 ms`; `896x896` (`1,024` tokens) in `423.02 ms`.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party attributions and scaffold origins.
