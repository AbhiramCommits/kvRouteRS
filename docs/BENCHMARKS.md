# Benchmarks

Two sets of numbers, not comparable with each other: routing policies on real
vLLM workers, and an older comparison on simulated workers.

## Real vLLM workers

### Setup

| Item | Value |
|---|---|
| GPU | one RTX 4090 (24 GB), shared by both workers |
| Workers | 2 × vLLM 0.35.0, `Qwen/Qwen2.5-1.5B-Instruct`, prefix caching on |
| KV cache | 45,312 tokens per worker ("tight") or 5 GB per worker ("roomy") |
| Router | `prompt_block_chars: 512`; cache-aware uses `cache_weight: 1.0`, `load_weight: 0.5`; least-loaded is the same score with `cache_weight: 0` |
| `rag` | 600 requests over 36 documents of 12,000 characters, Poisson at 20 req/s |
| `multi_turn` | 31 conversations × 8 turns, Poisson at 12 req/s |
| `random` | 300 requests with no shared prefix, Poisson at 20 req/s |
| Response | 32 tokens, streamed, temperature 0 |
| Repeats | 3 seeds; policies share each trace, and their order rotates |

Caches are emptied and the router restarted before every run. The hit rate comes
from vLLM's `vllm:prefix_cache_{hits,queries}_total` counters. TTFT is measured
by the client from the scheduled send to the first token. Cells are the median
of the repeats with the lowest and highest in brackets.

#### roomy-multi_turn

| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |
|---|---|---|---|---|---|---|
| multi_turn | round_robin | 83 (80–85) | 131 (128–185) | 0.56 (0.56–0.56) | 11.9 (11.4–13.0) | 0 |
| multi_turn | least_loaded | 73 (69–78) | 204 (189–227) | 0.58 (0.58–0.59) | 11.9 (11.4–13.0) | 0 |
| multi_turn | cache_aware | 57 (57–60) | 100 (89–102) | 0.76 (0.76–0.76) | 11.9 (11.4–13.1) | 0 |

#### roomy-rag

| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |
|---|---|---|---|---|---|---|
| rag | round_robin | 49 (48–49) | 352 (285–398) | 0.86 (0.86–0.86) | 20.7 (19.3–20.8) | 0 |
| rag | least_loaded | 49 (48–49) | 359 (327–461) | 0.86 (0.86–0.86) | 20.7 (19.2–20.9) | 0 |
| rag | cache_aware | 48 (47–48) | 277 (218–283) | 0.92 (0.91–0.92) | 20.7 (19.3–20.8) | 0 |

#### tight-multi_turn

| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |
|---|---|---|---|---|---|---|
| multi_turn | round_robin | 122 (116–131) | 1761 (1069–2123) | 0.06 (0.06–0.08) | 11.0 (10.9–11.8) | 0 |
| multi_turn | least_loaded | 82 (81–89) | 1376 (1107–1587) | 0.26 (0.24–0.27) | 11.2 (10.9–12.1) | 0 |
| multi_turn | cache_aware | 58 (57–59) | 1544 (1090–1650) | 0.48 (0.48–0.48) | 11.2 (10.9–12.3) | 0 |

#### tight-rag-saturated

| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |
|---|---|---|---|---|---|---|
| rag | round_robin | 12449 (12022–13096) | 20585 (20067–20676) | 0.55 (0.54–0.56) | 27.0 (26.9–27.2) | 0 |
| rag | least_loaded | 12410 (12249–13144) | 20356 (19896–20877) | 0.54 (0.54–0.56) | 26.9 (26.5–27.6) | 0 |
| rag | cache_aware | 9308 (9224–10060) | 12590 (12531–14292) | 0.91 (0.84–0.91) | 41.8 (37.2–41.8) | 0 |

#### tight-rag

| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |
|---|---|---|---|---|---|---|
| rag | round_robin | 121 (120–121) | 384 (320–421) | 0.56 (0.55–0.56) | 20.7 (19.2–20.8) | 0 |
| rag | least_loaded | 124 (121–129) | 383 (378–471) | 0.54 (0.53–0.57) | 20.6 (19.2–20.8) | 0 |
| rag | cache_aware | 49 (48–50) | 267 (218–285) | 0.92 (0.91–0.92) | 20.7 (19.3–20.8) | 0 |

#### tight-random

| workload | policy | TTFT p50 ms | TTFT p99 ms | vLLM hit rate | req/s | failed |
|---|---|---|---|---|---|---|
| random | round_robin | 648 (448–1241) | 1436 (996–2560) | 0.00 (0.00–0.00) | 18.3 (18.2–18.4) | 0 |
| random | least_loaded | 659 (450–1251) | 1472 (1001–2539) | 0.00 (0.00–0.00) | 18.2 (18.1–18.4) | 0 |
| random | cache_aware | 707 (446–1191) | 1533 (951–2467) | 0.00 (0.00–0.00) | 18.2 (18.1–18.5) | 0 |

### What the numbers show

- When the documents do not fit in one worker's cache, cache-aware routing splits
  them between the workers and more than halves RAG p50 TTFT. Round-robin and
  least-loaded make each worker cycle through all 36.
- With every request sent at once (`tight-rag-saturated`), cache-aware routing
  finishes 1.5× as many requests per second. TTFT there is queueing time.
- On chat, p50 improves but p99 does not: the ranges overlap.
- On random prompts no policy wins. Those runs are close to the GPU's capacity,
  and TTFT varies more between repeats than between policies.
- With 174,336 cached tokens per worker (`roomy-*`) every document fits on both
  workers. RAG p50 is then the same for all policies (48–49 ms) and only p99
  still favours cache-aware (277 against 352 and 359 ms). Chat keeps a gain at
  p50 (57 against 83 and 73 ms) and at p99.
- The router's own prediction can be far off. For round-robin on `tight-rag` it
  expected a hit rate of 0.84; vLLM measured 0.55.

### Worker failure

`bench/vllm_failover.py` kills one worker 45 s into a RAG run at 20 req/s and
restarts it 15 s later. Results are in `bench/results/vllm/failover.json`.

| phase | requests | failed | sent to the restarted worker | hit rate | TTFT p50 |
|---|---|---|---|---|---|
| before the kill | 861 | 4 | 444 | 0.93 | 46 ms |
| killed, not yet detected (2.1 s) | 42 | 17 | 0 | 0.89 | 47 ms |
| one worker | 1394 | 0 | 0 | 0.57 | 63 ms |
| worker routable again | 1903 | 0 | 0 | 0.59 | 61 ms |

The four failures counted before the kill were streams in flight when it
happened. The restarted worker was healthy and routable but received nothing: by
then the other worker had served every document, so each request scored higher
there. Affinity recovers only when new prefixes arrive or load builds up.

The router now sends a prompt that no worker knows to the one holding the fewest
blocks, when load is equal. `bench/results/mock_return/summary.json` compares this with the
earlier rule (lowest id) on two calibrated mock workers: the second is killed after
15 s and restarted 5 s later, and a new document replaces the oldest every 40
requests (`--new-document-every 40`). After its return the worker served 93 of 267
requests instead of 38 at 5 req/s, and 403 of 1,111 instead of 383 at 20 req/s.
It has not been repeated on vLLM.

### Reproduction

```bash
cargo build --release -p router-server
PORT=8101 KV_CACHE_BYTES=1300000000 GPU_MEMORY_UTILIZATION=0.42 \
  VLLM_SERVER_DEV_MODE=1 deploy/vllm/serve.sh &   # and again with PORT=8102
R="--router-binary target/release/router-server --workers http://127.0.0.1:8101 http://127.0.0.1:8102"
python bench/vllm_bench.py $R --label tight-rag --workloads rag --documents 36 --requests 600 --rate 20
python bench/vllm_bench.py $R --label tight-multi_turn --workloads multi_turn --requests 248 --rate 12
python bench/vllm_failover.py $R --victim http://127.0.0.1:8101 --launch deploy/vllm/serve.sh \
  --documents 36 --rate 20 --duration 210
python bench/vllm_table.py
```

`VLLM_SERVER_DEV_MODE=1` enables `/reset_prefix_cache`. The exact arguments of
each run are stored in its result file.

### Limits

One GPU, one small model, two workers, short answers, synthetic text. The workers
compete for the same GPU, so a saturated worker also slows the other one;
separate GPUs would behave differently.

## How close is the mock?

`bench/calibrate_mock.py` fits the mock's constants to single requests on an idle
vLLM worker (median error of the fit: 6%). `bench/compare_mock.py` then replays
the benchmark traces above on the calibrated mock:

| workload | policy | hit rate, vLLM | hit rate, mock | TTFT p50, vLLM | TTFT p50, mock | TTFT p99, vLLM | TTFT p99, mock |
|---|---|---|---|---|---|---|---|
| rag | round_robin | 0.56 | 0.55 | 121 ms | 34 ms | 384 ms | 76 ms |
| rag | least_loaded | 0.54 | 0.56 | 124 ms | 33 ms | 383 ms | 74 ms |
| rag | cache_aware | 0.92 | 0.89 | 49 ms | 31 ms | 267 ms | 72 ms |
| multi_turn | round_robin | 0.06 | 0.06 | 122 ms | 58 ms | 1761 ms | 113 ms |
| multi_turn | least_loaded | 0.26 | 0.28 | 82 ms | 45 ms | 1376 ms | 112 ms |
| multi_turn | cache_aware | 0.48 | 0.51 | 58 ms | 41 ms | 1544 ms | 113 ms |

Hit rates agree closely. Latency under load does not: the mock treats requests as
independent, while real requests queue for the GPU, so it reports TTFT that is
too low and differences between policies that are too small. **Treat the mock as
approximate: use it for hit rates, not for TTFT.**

## Simulated workers

Everything below comes from `mocks/mock_vllm.py` with invented latency constants,
older than the calibration above. **Its latencies are not real.** It is the only
comparison that covers the disaggregated policy and more than two workers.

### What is measured

The benchmark replays **the same seeded trace** against three router policies
and compares:

- **hit rate (router)** — `Δkvrouter_cache_hit_blocks /
  Δkvrouter_prompt_blocks_total`, i.e. the router's belief about cache
  residency, over the run.
- **hit rate (engine)** — per-request `x-kv-prefix-hit` header from the mock
  (matched blocks / prompt blocks), i.e. what the *engine's own LRU* actually
  served. This is the number that matters for TTFT.
- **TTFT p50/p95/p99** — client-side time from scheduled send to the first
  streamed chunk.
- **e2e p50/p95** — client-side time to stream completion.
- **req/s, tok/s** — throughput over the whole run.
- **imbalance** — max/mean of per-worker in-flight samples polled during the
  run (1.0 = perfectly balanced).

### Configuration

| Item | Value |
|---|---|
| Host | Apple Silicon MacBook Pro (M-series), macOS |
| Container runtime | Docker Desktop |
| Backends | `mocks/mock_vllm.py` — **no GPU**. TTFT is *simulated*: `50ms +
  5ms/token × (1 − 0.8 × hit_fraction)` prefill, 30ms inter-token decode |
| Engine cache | In-process LRU of 512-char block hashes, capacity **80 blocks** per mock |
| Replicas | 4 mocks per policy router |
| Router | `router-server` in Docker (round_robin :18080, cache_aware :18081,
  disaggregated :18082), `prompt_block_chars: 512`, `cache_weight: 1.0`,
  `load_weight: 0.5` |
| Traces | `shared_prefix`: 59 distinct 1536-char system prompts × 8 repeats
  (472 requests) · `multi_turn`: 31 conversations × 8 turns (248) ·
  `random`: 256 fully random prompts |
| Arrival process | Poisson, 8 req/s, seed 42 (deterministic) |
| Response length | 32 tokens per request, streaming |
| Cache state | Cold start per run: mocks and routers restarted before every
  (policy, shape) run |

### Reproduction

```bash
docker compose up -d --build                      # 4 mocks + 3 routers
python3 -m venv bench/.venv && bench/.venv/bin/pip install -r bench/requirements.txt
bench/.venv/bin/python bench/ab.py --reset --outdir bench/results
```

`--reset` restarts mocks and routers before the run for cold caches. The
replica-count sweep (chart #2) needs a local router binary
(`--router-binary target/release/router-server`); skip it with
`--skip-sweep`. See `python bench/ab.py --help` for the trace knobs.

CI runs a reduced version on every PR and **fails if the cache-aware
shared_prefix hit rate drops below 0.55** (`.github/workflows/bench.yml`) —
the routing win is an enforced invariant, not a one-time claim.

### Raw numbers

From one run with seed 42:

#### shared_prefix

| policy | hit rate (router) | hit rate (engine) | ttft p50 | ttft p95 | ttft p99 | e2e p50 | e2e p95 | req/s | tok/s | imbalance |
|---|---|---|---|---|---|---|---|---|---|---|
| round_robin | 0.375 | 0.003 | 1.282 | 1.326 | 1.347 | 2.317 | 2.368 | 7.8 | 250.8 | 1.01 |
| cache_aware | 0.656 | 0.656 | 0.548 | 1.292 | 1.322 | 1.585 | 2.340 | 7.9 | 253.6 | 1.08 |
| disaggregated | 0.656 | 0.000 | 1.307 | 1.352 | 1.371 | 2.349 | 2.409 | 7.8 | 250.6 | 1.15 |

#### multi_turn

| policy | hit rate (router) | hit rate (engine) | ttft p50 | ttft p95 | ttft p99 | e2e p50 | e2e p95 | req/s | tok/s | imbalance |
|---|---|---|---|---|---|---|---|---|---|---|
| round_robin | 0.070 | 0.046 | 0.534 | 0.936 | 0.941 | 1.586 | 1.973 | 6.9 | 221.4 | 1.00 |
| cache_aware | 0.299 | 0.218 | 0.499 | 0.712 | 0.934 | 1.524 | 1.758 | 7.0 | 223.1 | 1.04 |
| disaggregated | 0.325 | 0.241 | 0.454 | 0.728 | 0.734 | 1.507 | 1.757 | 6.9 | 222.1 | 1.47 |

#### random (control)

| policy | hit rate (router) | hit rate (engine) | ttft p50 | ttft p95 | ttft p99 | e2e p50 | e2e p95 | req/s | tok/s | imbalance |
|---|---|---|---|---|---|---|---|---|---|---|
| round_robin | 0.000 | 0.000 | 0.198 | 0.217 | 0.373 | 1.249 | 1.326 | 9.1 | 291.2 | 1.00 |
| cache_aware | 0.000 | 0.000 | 0.199 | 0.206 | 0.294 | 1.258 | 1.305 | 9.1 | 291.6 | 1.11 |
| disaggregated | 0.000 | 0.000 | 0.226 | 0.235 | 0.254 | 1.291 | 1.338 | 9.1 | 291.1 | 1.74 |

`bench/ab.py` writes the per-request samples to `bench/results/ab_results.json`,
which is not committed.

### Caveats

- **No GPU.** The mock simulates prefill/decode latency and cache hits; it
  does not model GPU contention, batching, or real memory pressure. Neither the
  latencies nor their ratios transfer to a real engine.
- **Single host.** Everything ran in one Docker daemon on one host.
  Network jitter is loopback-scale; multi-node deployments will add transfer
  and health-probe variance.
- **Fixed workload shape.** 59 prefixes / 31 conversations / seed 42. The hit
  rates move with the ratio of working-set size to per-replica cache
  capacity (the replica sweep charts this explicitly). Re-tune for your mix.
- **The disaggregated numbers are a floor, not a ceiling.** The simulated
  KV transfer is a flat 15–20ms sleep, and the prefill pool (2 replicas)
  cannot hold the 177-block working set, so its engine hit rate is ~0 by
  construction. A real transfer has not been tried.
- **Cold-start per run.** First-visit prefixes are always misses; hit rates
  include the warm-up ramp. Long-running production numbers would be higher.
