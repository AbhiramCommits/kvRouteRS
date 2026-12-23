#!/usr/bin/env python3
"""Replay a real vLLM benchmark against mocks fitted by `calibrate_mock.py`.

Starts one mock per worker with the fitted constants and the same cache size,
runs `vllm_bench.py` with the settings stored in the real result file, and
writes the two sets of medians next to each other.

    python bench/compare_mock.py --router-binary target/release/router-server \
        --real bench/results/vllm/tight-rag.json --cache-tokens 45312
"""

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
BLOCK_CHARS = 512
MOCK_PORT = 18101
METRICS = ("ttft_p50", "ttft_p99", "vllm_hit_rate", "requests_per_s")


@contextlib.contextmanager
def mocks(count, capacity_blocks, environment):
    ports = [MOCK_PORT + i for i in range(count)]
    processes = [
        subprocess.Popen(
            [sys.executable, str(HERE.parent / "mocks" / "mock_vllm.py"), str(port), str(capacity_blocks)],
            env={**os.environ, **{k: str(v) for k, v in environment.items()}},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for port in ports
    ]
    try:
        urls = [f"http://127.0.0.1:{port}" for port in ports]
        for url in urls:
            wait_healthy(url)
        yield urls
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()


def wait_healthy(url):
    for _ in range(100):
        with contextlib.suppress(httpx.TransportError):
            if httpx.get(f"{url}/health").status_code == 200:
                return
        time.sleep(0.1)
    raise RuntimeError(f"{url} did not start")


def medians(result):
    """Median over repeats of each metric, per workload and policy."""
    table = {}
    for run in result["runs"]:
        table.setdefault(f"{run['workload']}/{run['policy']}", []).append(run)
    return {
        key: {metric: statistics.median(run[metric] for run in runs) for metric in METRICS}
        for key, runs in table.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--router-binary", required=True)
    parser.add_argument("--cache-tokens", type=int, required=True, help="KV cache size of one real worker")
    parser.add_argument("--calibration", type=Path, default=Path("bench/results/vllm/calibration.json"))
    parser.add_argument("--outdir", type=Path, default=Path("bench/results/mock_calibrated"))
    args = parser.parse_args()

    real = json.loads(args.real.read_text())
    calibration = json.loads(args.calibration.read_text())
    samples = calibration["samples"]
    chars_per_token = sum(s["chars"] for s in samples) / sum(s["prompt_tokens"] for s in samples)
    capacity = round(args.cache_tokens * chars_per_token / BLOCK_CHARS)

    config = real["config"]
    command = [sys.executable, str(HERE / "vllm_bench.py"), "--router-binary", args.router_binary]
    command += ["--outdir", str(args.outdir), "--label", config["label"], "--note", "calibrated mock"]
    for key in ("requests", "documents", "document_chars", "conversations", "turn_chars",
                "rate", "max_tokens", "repeats", "seed"):
        command += [f"--{key.replace('_', '-')}", str(config[key])]
    command += ["--workloads", *config["workloads"], "--policies", *config["policies"]]
    with mocks(len(config["workers"]), capacity, calibration["mock_environment"]) as urls:
        subprocess.run([*command, "--workers", *urls], check=True)

    mock = json.loads((args.outdir / f"{config['label']}.json").read_text())
    comparison = {"mock_cache_blocks": capacity, "real": medians(real), "mock": medians(mock)}
    output = args.outdir / f"{config['label']}-comparison.json"
    output.write_text(json.dumps(comparison, indent=1) + "\n")
    for key in comparison["real"]:
        for side in ("real", "mock"):
            row = comparison[side][key]
            print(f"{key:<26} {side} p50={row['ttft_p50'] * 1000:.0f}ms p99={row['ttft_p99'] * 1000:.0f}ms "
                  f"hit={row['vllm_hit_rate']:.3f} req/s={row['requests_per_s']:.2f}")


if __name__ == "__main__":
    main()
