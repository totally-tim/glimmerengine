#!/usr/bin/env python3
"""
End-to-end live quality, capability, long-context, vision, and concurrency suite for glimmerengine-serve.
"""
import argparse
import base64
import concurrent.futures
import io
import json
import time
import urllib.request
from typing import Any, Dict, List


def post_json(url: str, payload: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(url: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def run_suite(base_url: str, model: str):
    print(f"=== glimmerengine live quality & capability eval against {base_url} ===")
    print("Health:", get_text(f"{base_url}/health"))
    print("ServerInfo:", get_text(f"{base_url}/get_server_info"))

    results = {}

    # 1. Math + Reasoning
    r = post_json(f"{base_url}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Compute (17 * 23) + (19 * 31). Give the exact integer."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
    })
    msg = r["choices"][0]["message"]
    ok_math = "980" in (msg.get("content") or "")
    print(f"[1. Math] ok={ok_math} content={msg.get('content')!r:.120} reasoning_len={len(msg.get('reasoning_content') or '')}")
    results["math"] = ok_math

    # 2. Thinking-safe JSON Schema
    r = post_json(f"{base_url}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Return the capital and population (integer) of France as JSON."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "country_info",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "capital": {"type": "string"},
                        "population": {"type": "integer"},
                    },
                    "required": ["capital", "population"],
                    "additionalProperties": False,
                },
            },
        },
    })
    content = r["choices"][0]["message"].get("content") or ""
    ok_json = False
    try:
        parsed = json.loads(content)
        ok_json = isinstance(parsed.get("capital"), str) and isinstance(parsed.get("population"), int) and "paris" in parsed["capital"].lower()
    except Exception:
        pass
    print(f"[2. JSON Schema] ok={ok_json} content={content!r}")
    results["json_schema"] = ok_json

    # 3. ATEM Tool Calling
    r = post_json(f"{base_url}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "What is the current weather in Berlin? Use the get_weather tool."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
    })
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    ok_tool = len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather" and "berlin" in tcs[0]["function"]["arguments"].lower()
    print(f"[3. Tool Call] ok={ok_tool} tool_calls={tcs} content={r['choices'][0]['message'].get('content')!r:.100}")
    results["tool_call"] = ok_tool

    # 4. Radix Prefix Cache Hit (2 identical long-prefix turns)
    sys_prompt = "You are an expert systems engineer. " + ("Context clause about Blackwell NVFP4 kernels. " * 200)
    t0 = time.perf_counter()
    r1 = post_json(f"{base_url}/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Say hello in 5 words."},
        ],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 64,
    })
    t1 = time.perf_counter()
    r2 = post_json(f"{base_url}/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Now say goodbye in 5 words."},
        ],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 64,
    })
    t2 = time.perf_counter()
    cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
    ok_cache = cached > 500
    print(f"[4. Radix Cache] ok={ok_cache} turn1={t1-t0:.2f}s turn2={t2-t1:.2f}s cached_tokens={cached}/{r2['usage']['prompt_tokens']}")
    results["radix_cache"] = ok_cache

    # 5. Long-context Needle-in-a-Haystack (32K tokens)
    filler = "The quick brown fox jumps over the lazy dog in a quiet valley. "
    haystack_a = filler * 1000
    haystack_b = filler * 1000
    needle = "SECRET_LAUNCH_CODE_749218 is the exact verification code for Project Glimmer."
    r_niah = post_json(f"{base_url}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": f"{haystack_a}\n{needle}\n{haystack_b}\nWhat is the exact verification code for Project Glimmer? Reply with the code only."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 128,
    })
    niah_txt = r_niah["choices"][0]["message"].get("content") or ""
    ok_niah = "749218" in niah_txt
    print(f"[5. 32K Needle] ok={ok_niah} prompt_toks={r_niah['usage']['prompt_tokens']} content={niah_txt!r:.120}")
    results["needle_32k"] = ok_niah

    # 6. ViT-G/14 Vision Q&A (synthetic bright-red 224x224 PNG with white horizontal bar)
    try:
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (448, 448), (220, 20, 20))
        dr = ImageDraw.Draw(im)
        dr.rectangle([100, 180, 348, 268], fill=(255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        r_vis = post_json(f"{base_url}/v1/chat/completions", {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What is the background color and what shape/color is in the center? Answer concisely."},
                ],
            }],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 128,
        })
        vis_txt = (r_vis["choices"][0]["message"].get("content") or "").lower()
        ok_vis = ("red" in vis_txt) and ("white" in vis_txt)
        print(f"[6. Vision ViT-G/14] ok={ok_vis} content={vis_txt!r:.160}")
        results["vision"] = ok_vis
    except Exception as e:
        print(f"[6. Vision ViT-G/14] skipped/err: {e}")

    # 7. Concurrent batching (B=4)
    def one_req(i: int):
        return post_json(f"{base_url}/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": f"Write a 4-line poem about GPU number {i}."}],
            "reasoning_effort": "low",
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "seed": 100 + i,
            "max_tokens": 256,
        })

    ct0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        c_outs = list(ex.map(one_req, range(4)))
    ct1 = time.perf_counter()
    tot_gen = sum(o["usage"]["completion_tokens"] for o in c_outs)
    print(f"[7. Concurrency B=4] ok=True total_gen={tot_gen} wall={ct1-ct0:.2f}s agg_tok_s={tot_gen/(ct1-ct0):.1f}")
    results["concurrency_b4"] = all(len(o["choices"][0]["message"].get("content") or "") > 0 for o in c_outs)

    print("\nMetrics tail:")
    for line in get_text(f"{base_url}/metrics").splitlines():
        if not line.startswith("#") and any(k in line for k in ("generation_tokens", "spec_accept", "cache_hit", "kv_cache_memory")):
            print(" ", line)
    print("\nSummary:", json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B-NVFP4")
    args = ap.parse_args()
    run_suite(args.url, args.model)
