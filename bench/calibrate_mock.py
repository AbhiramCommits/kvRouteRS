#!/usr/bin/env python3
"""Measure one idle vLLM worker's TTFT against prompt length and cached
fraction, and fit the constants `mocks/mock_vllm.py` uses.

    ttft = base + per_token * uncached_tokens + cached_per_token * cached_tokens

    python bench/calibrate_mock.py --worker http://127.0.0.1:8001 \
        --output bench/results/vllm/calibration.json
"""

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

from engines import model_name, reset_prefix_cache
from runner import has_content, parse_event
from tracegen import TraceGenerator

LENGTHS = (1000, 4000, 12000, 24000)  # characters
CACHED = (0.0, 0.25, 0.5, 0.75, 1.0)


async def complete(client, worker, model, text, max_tokens):
    body = {
        "model": model, "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens, "stream": True, "temperature": 0, "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first, last, usage = None, None, None
    async with client.stream("POST", f"{worker}/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            event = parse_event(line)
            if event is None:
                continue
            if has_content(event):
                last = time.perf_counter() - start
                first = first if first is not None else last
            usage = event.get("usage") or usage
    return first, last, usage


def solve(rows, targets):
    """Ordinary least squares through the normal equations."""
    size = len(rows[0])
    matrix = [
        [sum(r[i] * r[j] for r in rows) for j in range(size)]
        + [sum(r[i] * t for r, t in zip(rows, targets))]
        for i in range(size)
    ]
    for i in range(size):
        pivot = max(range(i, size), key=lambda k: abs(matrix[k][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        matrix[i] = [v / matrix[i][i] for v in matrix[i]]
        for k in range(size):
            if k != i:
                matrix[k] = [a - matrix[k][i] * b for a, b in zip(matrix[k], matrix[i])]
    return [row[size] for row in matrix]


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = await model_name(args.worker)
    text = TraceGenerator(args.seed)._text_exact
    order = [(n, c) for n in LENGTHS for c in CACHED] * args.repeats
    random.Random(args.seed).shuffle(order)
    samples, decode_steps = [], []
    async with httpx.AsyncClient(timeout=120.0) as client:
        for _ in range(3):
            await complete(client, args.worker, model, text(2000), 16)
        for length, cached in order:
            await reset_prefix_cache(client, args.worker)
            prompt = text(length)
            if cached:
                await complete(client, args.worker, model, prompt[: int(length * cached)], 1)
            first, last, usage = await complete(client, args.worker, model, prompt, 16)
            hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            samples.append({
                "chars": length, "words": len(prompt.split()), "asked_cached": cached,
                "prompt_tokens": usage["prompt_tokens"], "cached_tokens": hit, "ttft": first,
            })
            decode_steps.append((last - first) / (usage["completion_tokens"] - 1))

    rows = [(1.0, s["prompt_tokens"] - s["cached_tokens"], s["cached_tokens"]) for s in samples]
    base, per_token, cached_per_token = solve(rows, [s["ttft"] for s in samples])
    predicted = [base + per_token * r[1] + cached_per_token * r[2] for r in rows]
    errors = [abs(p - s["ttft"]) / s["ttft"] for p, s in zip(predicted, samples)]
    tokens_per_word = sum(s["prompt_tokens"] for s in samples) / sum(s["words"] for s in samples)
    result = {
        "model": model,
        "fit": {
            "base_seconds": base,
            "seconds_per_uncached_token": per_token,
            "seconds_per_cached_token": cached_per_token,
            "median_abs_relative_error": statistics.median(errors),
            "max_abs_relative_error": max(errors),
        },
        "tokens_per_word": tokens_per_word,
        "mock_environment": {
            "MOCK_BASE_TTFT_SECONDS": round(max(base, 0.0), 6),
            "MOCK_PREFILL_SECONDS_PER_TOKEN": round(per_token * tokens_per_word, 9),
            "MOCK_PREFIX_HIT_SPEEDUP": round(min(1.0, 1 - cached_per_token / per_token), 4),
            "MOCK_INTER_TOKEN_SECONDS": round(statistics.median(decode_steps), 6),
        },
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
