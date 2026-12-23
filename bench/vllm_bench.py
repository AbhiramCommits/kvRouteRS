#!/usr/bin/env python3
"""Compare routing policies on real vLLM workers.

Every run starts with empty engine caches and a fresh router. Within a repeat
all policies replay the same trace with the same arrival times, and the policy
order rotates between repeats so drift does not favour one of them.

The hit rate comes from vLLM's own prefix-cache counters (tokens), not from the
router's prediction, which is reported next to it.

    python bench/vllm_bench.py --router-binary target/release/router-server \
        --workers http://127.0.0.1:8001 http://127.0.0.1:8002 \
        --label pressured --outdir bench/results/vllm
"""

import argparse
import asyncio
import json
import statistics
from pathlib import Path

import httpx

from engines import POLICIES, cache_counters, model_name, reset_prefix_cache, router_process
from runner import percentile, run_trace
from tracegen import TraceGenerator

ROUTER_PORT = 19400


def build_trace(workload, args, seed):
    generator = TraceGenerator(seed)
    if workload == "rag":
        return generator.rag(args.requests, args.documents, args.document_chars, 120)
    if workload == "multi_turn":
        turns = max(1, round(args.requests / args.conversations))
        return generator.multi_turn(turns * args.conversations, args.conversations, args.turn_chars)
    return generator.random(args.requests, args.document_chars)


async def measure(url, workers, model, trace, rate, seed, max_tokens):
    async with httpx.AsyncClient(timeout=60.0) as client:
        for worker in workers:
            await reset_prefix_cache(client, worker)
        before = [await cache_counters(client, worker) for worker in workers]
        run = await run_trace(
            url, trace, rate, seed, model=model, max_tokens=max_tokens,
            extra_body={
                "temperature": 0,
                "ignore_eos": True,
                "stream_options": {"include_usage": True},
            },
        )
        after = [await cache_counters(client, worker) for worker in workers]

    ok = [r for r in run["records"] if r["status"] == 200 and r["usage"]]
    ttft = [r["ttft_token"] for r in ok]
    hits = sum(a[0] - b[0] for a, b in zip(after, before))
    queries = sum(a[1] - b[1] for a, b in zip(after, before))
    served = [sum(r["worker"] == worker for r in ok) for worker in workers]
    return {
        "requests": len(trace),
        "ok": len(ok),
        "ttft_p50": percentile(ttft, 0.50),
        "ttft_p99": percentile(ttft, 0.99),
        "ttft_mean": statistics.fmean(ttft) if ttft else float("nan"),
        "e2e_p50": percentile([r["e2e"] for r in ok], 0.50),
        "requests_per_s": len(ok) / run["wall_seconds"],
        "output_tokens_per_s": sum(r["usage"]["completion_tokens"] for r in ok) / run["wall_seconds"],
        "prompt_tokens_mean": statistics.fmean(r["usage"]["prompt_tokens"] for r in ok) if ok else 0,
        "vllm_hit_rate": hits / queries if queries else 0.0,
        "router_predicted_hit_rate": run["hit_rate_router"],
        "served_per_worker": served,
        "ttft_samples": [round(value, 5) for value in ttft],
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", nargs="+", required=True)
    parser.add_argument("--router-binary", required=True)
    parser.add_argument("--label", required=True, help="names this worker setup in the results")
    parser.add_argument("--workloads", nargs="+", default=["rag", "multi_turn", "random"])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    parser.add_argument("--requests", type=int, default=240)
    parser.add_argument("--documents", type=int, default=24)
    parser.add_argument("--document-chars", type=int, default=12000)
    # Odd, so round-robin over an even worker count cannot pin a conversation.
    parser.add_argument("--conversations", type=int, default=31)
    parser.add_argument("--turn-chars", type=int, default=3000)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--note", default="", help="free text stored with the results")
    parser.add_argument("--outdir", type=Path, default=Path("bench/results/vllm"))
    args = parser.parse_args()

    model = await model_name(args.workers[0])
    args.outdir.mkdir(parents=True, exist_ok=True)
    output = args.outdir / f"{args.label}.json"
    runs = []
    for workload in args.workloads:
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            trace = build_trace(workload, args, seed)
            shift = repeat % len(args.policies)
            for policy in args.policies[shift:] + args.policies[:shift]:
                with router_process(args.router_binary, args.workers, policy, ROUTER_PORT) as url:
                    result = await measure(
                        url, args.workers, model, trace, args.rate, seed, args.max_tokens
                    )
                runs.append({"workload": workload, "policy": policy, "repeat": repeat, **result})
                print(
                    f"{args.label} {workload:<10} r{repeat} {policy:<12} "
                    f"ok={result['ok']}/{result['requests']} "
                    f"p50={result['ttft_p50'] * 1000:.0f}ms p99={result['ttft_p99'] * 1000:.0f}ms "
                    f"hit={result['vllm_hit_rate']:.3f} req/s={result['requests_per_s']:.2f} "
                    f"served={result['served_per_worker']}",
                    flush=True,
                )
                config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                output.write_text(json.dumps({"model": model, "config": config, "runs": runs}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
