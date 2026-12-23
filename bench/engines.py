"""Talking to vLLM workers and local router processes from the benchmarks."""

import asyncio
import contextlib
import os
import subprocess
import tempfile
from pathlib import Path

import httpx

from runner import counter_sum, parse_metrics

# name -> (routing_policy, cache_weight, load_weight). Least-loaded is the
# cache-aware score with the cache term switched off.
POLICIES = {
    "round_robin": ("round_robin", 1.0, 0.5),
    "least_loaded": ("cache_aware", 0.0, 1.0),
    "cache_aware": ("cache_aware", 1.0, 0.5),
}


async def cache_counters(client, worker):
    """vLLM's cumulative prefix-cache (hit tokens, queried tokens)."""
    text = (await client.get(f"{worker}/metrics")).text
    metrics = parse_metrics(text)
    return (
        counter_sum(metrics, "vllm:prefix_cache_hits_total"),
        counter_sum(metrics, "vllm:prefix_cache_queries_total"),
    )


async def reset_prefix_cache(client, worker):
    """Empty a worker's prefix cache. Needs VLLM_SERVER_DEV_MODE=1 and an idle
    engine; raises instead of letting a warm cache leak into the next run."""
    for _ in range(20):
        response = await client.post(f"{worker}/reset_prefix_cache")
        response.raise_for_status()
        body = response.json() if response.content else None
        if not isinstance(body, dict) or body.get("success", True):
            return
        await asyncio.sleep(0.5)
    raise RuntimeError(f"{worker} would not reset its prefix cache")


@contextlib.contextmanager
def router_process(binary, workers, policy, port, log_path=None):
    """Run a fresh router (empty prefix index) for the length of the block."""
    routing_policy, cache_weight, load_weight = POLICIES[policy]
    config = (
        f"routing_policy: {routing_policy}\n"
        "health_check_interval_secs: 2\n"
        "prompt_block_chars: 512\n"
        f"cache_weight: {cache_weight}\n"
        f"load_weight: {load_weight}\n"
        "workers:\n"
        + "".join(f"  - url: {worker}\n    pool: both\n" for worker in workers)
    )
    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / "router.yaml"
        config_path.write_text(config)
        env = dict(os.environ, ROUTER_CONFIG=str(config_path), ROUTER_BIND=f"127.0.0.1:{port}")
        log = open(log_path, "w") if log_path else subprocess.DEVNULL
        process = subprocess.Popen([binary], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            if log_path:
                log.close()


async def model_name(worker):
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(f"{worker}/v1/models")
        response.raise_for_status()
        return response.json()["data"][0]["id"]
