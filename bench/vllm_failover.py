#!/usr/bin/env python3
"""Kill one vLLM worker in the middle of a benchmark, restart it, and record
what clients see.

The worker is started, killed and restarted by this script from `--launch`, so
`{port}` in that command is filled in from `--victim`. The remaining workers
must already be running.

    python bench/vllm_failover.py --router-binary target/release/router-server \
        --workers http://127.0.0.1:8001 http://127.0.0.1:8002 \
        --victim http://127.0.0.1:8001 \
        --launch 'deploy/vllm/serve.sh' --outdir bench/results/vllm
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from engines import POLICIES, model_name, reset_prefix_cache, router_process
from runner import metric_by_label, parse_metrics, percentile, run_trace
from tracegen import TraceGenerator

ROUTER_PORT = 19450


def launch(command, port, log_path):
    log = open(log_path, "a")
    env = dict(os.environ, PORT=str(port), VLLM_SERVER_DEV_MODE="1")
    return subprocess.Popen(
        command, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )


def kill(process):
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()


async def wait_healthy(worker, timeout):
    async with httpx.AsyncClient(timeout=5.0) as client:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if (await client.get(f"{worker}/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"{worker} not healthy after {timeout}s")


async def watch_health(url, victim, transitions, start):
    """Record when the router's view of the victim changes."""
    last = None
    async with httpx.AsyncClient(timeout=5.0) as client:
        while True:
            metrics = parse_metrics((await client.get(f"{url}/metrics")).text)
            for labels, value in metric_by_label(metrics, "kvrouter_worker_up").items():
                if dict(labels).get("worker") == victim and value != last:
                    transitions.append({"at": time.monotonic() - start, "up": bool(value)})
                    last = value
            await asyncio.sleep(0.1)


def summarize(records, victim, start, end):
    window = [r for r in records if start <= r["sent_at"] < end]
    ok = [r for r in window if r["status"] == 200 and r["usage"]]
    cached = sum((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for r in ok)
    prompt = sum(r["usage"]["prompt_tokens"] for r in ok)
    return {
        "from_s": round(start, 2),
        "to_s": round(end, 2),
        "requests": len(window),
        "failed": len(window) - len(ok),
        "served_by_victim": sum(r["worker"] == victim for r in ok),
        "vllm_hit_rate": cached / prompt if prompt else None,
        "ttft_p50": percentile([r["ttft_token"] for r in ok], 0.50),
        "ttft_p99": percentile([r["ttft_token"] for r in ok], 0.99),
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", nargs="+", required=True)
    parser.add_argument("--victim", required=True)
    parser.add_argument("--launch", required=True)
    parser.add_argument("--router-binary", required=True)
    parser.add_argument("--policy", default="cache_aware", choices=list(POLICIES))
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--duration", type=float, default=240.0)
    parser.add_argument("--kill-at", type=float, default=45.0)
    parser.add_argument("--restart-after", type=float, default=15.0)
    parser.add_argument("--documents", type=int, default=24)
    parser.add_argument("--document-chars", type=int, default=12000)
    parser.add_argument("--new-document-every", type=int, default=0,
                        help="replace the oldest document every N requests (0: never)")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--startup-timeout", type=float, default=400.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="failover")
    parser.add_argument("--outdir", type=Path, default=Path("bench/results/vllm"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    port = urlparse(args.victim).port
    log_path = args.outdir / f"{args.label}-worker.log"
    process = launch(args.launch, port, log_path)
    try:
        await wait_healthy(args.victim, args.startup_timeout)
        async with httpx.AsyncClient(timeout=60.0) as client:
            for worker in args.workers:
                await reset_prefix_cache(client, worker)
        trace = TraceGenerator(args.seed).rag(
            int(args.rate * args.duration), args.documents, args.document_chars, 120,
            new_document_every=args.new_document_every,
        )
        model = await model_name(args.victim)
        with router_process(
            args.router_binary, args.workers, args.policy, ROUTER_PORT,
            args.outdir / f"{args.label}-router.log",
        ) as url:
            await wait_healthy(url, 30)
            await asyncio.sleep(3)
            start = time.monotonic()
            transitions, times = [], {}
            watcher = asyncio.create_task(watch_health(url, args.victim, transitions, start))

            async def fault():
                nonlocal process
                await asyncio.sleep(args.kill_at)
                times["killed"] = time.monotonic() - start
                await asyncio.to_thread(kill, process)
                await asyncio.sleep(args.restart_after)
                times["restarted"] = time.monotonic() - start
                process = launch(args.launch, port, log_path)

            fault_task = asyncio.create_task(fault())
            run = await run_trace(
                url, trace, args.rate, args.seed, model=model, max_tokens=args.max_tokens,
                extra_body={
                    "temperature": 0, "ignore_eos": True,
                    "stream_options": {"include_usage": True},
                },
            )
            await fault_task
            watcher.cancel()
    finally:
        kill(process)

    records = run["records"]
    end = max(r["sent_at"] for r in records) + 0.001
    down = next((t["at"] for t in transitions if not t["up"]), None)
    up = next((t["at"] for t in transitions if t["up"] and down and t["at"] > down), None)
    edges = [("before_kill", 0.0, times["killed"])]
    if down is not None:
        edges += [("undetected", times["killed"], down), ("one_worker", down, up or end)]
    if up is not None:
        edges.append(("after_return", up, end))
    result = {
        "model": model,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "killed_at_s": times["killed"],
        "restarted_at_s": times["restarted"],
        "router_saw_down_after_s": down - times["killed"] if down else None,
        "router_saw_up_after_restart_s": up - times["restarted"] if up else None,
        "phases": {name: summarize(records, args.victim, a, b) for name, a, b in edges},
        "statuses": run["statuses"],
        "failed_requests": [
            {"sent_at": round(r["sent_at"], 3), "status": r["status"], "worker": r["worker"]}
            for r in records if r["status"] != 200 or not r["usage"]
        ],
        "timeline": [
            [round(r["sent_at"], 3), args.workers.index(r["worker"]) if r["worker"] in args.workers else None,
             round(r["ttft_token"], 4) if r["ttft_token"] == r["ttft_token"] else None]
            for r in records
        ],
    }
    (args.outdir / f"{args.label}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("timeline", "failed_requests")}, indent=1))
    print("failed:", len(result["failed_requests"]))


if __name__ == "__main__":
    asyncio.run(main())
