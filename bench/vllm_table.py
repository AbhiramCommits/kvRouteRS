#!/usr/bin/env python3
"""Print the Markdown tables in docs/BENCHMARKS.md from bench/results/vllm/*.json.

Each cell is the median of the repeats, followed by the lowest and highest.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def cell(values: list[float], scale: float, digits: int) -> str:
    scaled = [value * scale for value in values]
    middle, low, high = (
        f"{value:.{digits}f}"
        for value in (statistics.median(scaled), min(scaled), max(scaled))
    )
    return f"{middle} ({low}–{high})"


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "bench/results/vllm")
    for path in sorted(directory.glob("*.json")):
        runs = json.loads(path.read_text()).get("runs")
        if not runs:
            continue
        print(f"\n### {path.stem}\n")
        print("| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |")
        print("|---|---|---|---|---|---|---|")
        cells: dict[tuple[str, str], list[dict]] = {}
        for run in runs:
            cells.setdefault((run["workload"], run["policy"]), []).append(run)
        for (workload, policy), group in sorted(cells.items(), reverse=True):
            print(
                f"| {workload} | {policy} "
                f"| {cell([r['ttft_p50'] for r in group], 1000, 0)} "
                f"| {cell([r['ttft_p99'] for r in group], 1000, 0)} "
                f"| {cell([r['vllm_hit_rate'] for r in group], 1, 2)} "
                f"| {cell([r['requests_per_s'] for r in group], 1, 1)} "
                f"| {sum(r['requests'] - r['ok'] for r in group)} |"
            )


if __name__ == "__main__":
    main()
