# kvrouters

**A KV-cache-aware inference router for distributed LLM serving, in Rust with a Python SDK.**

Round-robin load balancers destroy prefix-cache locality. When a gateway
spreads requests evenly across vLLM or SGLang replicas, every replica ends up
pre-filling the same long system prompts, RAG documents and tool schemas.
`kvrouters` sits in front of the replicas, remembers which prompt prefixes it
sent where, and scores each worker by
`cache_hit_blocks × cache_weight − in_flight × load_weight`.

On two real vLLM workers sharing one RTX 4090 (Qwen2.5-1.5B-Instruct), a RAG
workload whose documents do not all fit in one worker's cache:

| policy | TTFT p50 | TTFT p99 | vLLM prefix-cache hit rate | max throughput |
|---|---|---|---|---|
| round-robin | 121 ms | 384 ms | 0.56 | 27.0 req/s |
| least-loaded | 124 ms | 383 ms | 0.54 | 26.9 req/s |
| **cache-aware** | **49 ms** | **267 ms** | **0.92** | **41.8 req/s** |

```mermaid
flowchart LR
    C[Client] -->|OpenAI API, SSE| R[Router<br/>axum + tokio]
    R --> PI[(Prefix index<br/>sharded, TTL + LRU)]
    R -->|prefill phase| P[Prefill pool<br/>vLLM / SGLang]
    R -->|KV transfer| KV[KvTransfer<br/>mock or NIXL]
    KV --> D[Decode pool]
    R -->|proxied stream| D
    C -.->|decoded tokens| R
    R --> M[metrics crate]
    M --> PM[/metrics<br/>Prometheus]
    R -->|health + engine metric scrape| P
    R -->|health + engine metric scrape| D
    K8s[Kubernetes<br/>EndpointSlices] -.->|worker discovery| R
```

## Benchmark results

Medians of 3 repeats. The hit rate is vLLM's own counter, not the router's
prediction. TTFT is at 20 requests/s for RAG and 12 for chat; the throughput
column above comes from a separate run where all requests arrive at once.

| workload | policy | TTFT p50 | TTFT p99 | hit rate |
|---|---|---|---|---|
| multi-turn chat | round-robin | 122 ms | 1761 ms | 0.06 |
| multi-turn chat | least-loaded | 82 ms | 1376 ms | 0.26 |
| multi-turn chat | **cache-aware** | **58 ms** | 1544 ms | **0.48** |
| random prompts | round-robin | 648 ms | 1436 ms | 0.00 |
| random prompts | least-loaded | 659 ms | 1472 ms | 0.00 |
| random prompts | cache-aware | 707 ms | 1533 ms | 0.00 |

- **Chat p99 does not improve.** The ranges of the three policies overlap.
- **Random prompts gain nothing.** The differences are far smaller than the
  spread between repeats (446–1251 ms).
- **The RAG gain depends on cache pressure.** With almost four times the cache per
  worker, all three policies reach a RAG p50 of 48–49 ms.

[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) has the ranges, the setup and the
commands.

### Failure test

One of the two vLLM workers was killed under load and restarted 15 s later. The
router stopped sending to it after 2.1 s; 21 of 4,200 requests failed, all
around the kill. The worker was routable again 57 s after the restart, which is
mostly vLLM's own startup. **It then received none of the next 1,903 requests**:
the surviving worker held every cached prefix, so cache affinity kept all
traffic there and the hit rate stayed at 0.59 instead of 0.93.

That run was before the router had retries. If a worker does not answer, the router
now sends the request once to the next-best worker, as long as no response has started.
Timeouts and streams that break midway are not retried. `kvrouter_retries_total`
counts these. I tested this with stand-in workers, not again on vLLM.

The router now also breaks ties by the fewest blocks held, so a prompt that no
worker knows goes to the emptiest one. Before, it went to the lowest worker id. On
the mock workers, with the second worker killed and restarted while new documents
keep arriving, that worker got:

| Load | Lowest id | Fewest blocks held |
|---|---:|---:|
| 5 requests/s | 38 of 267 | 93 of 267 |
| 20 requests/s | 383 of 1,111 | 403 of 1,111 |

At 20 requests/s it hardly matters, because the difference in load already
decides. This is one run per cell. It would not have changed the vLLM run above:
every document there was already known, and known prompts stay with the worker that
has them cached.

## The simulator is approximate

`mocks/mock_vllm.py` and `kvrouters_sdk.simulate()` need no GPU. After fitting
the mock's constants to single requests on an idle vLLM worker, it reproduces the
hit rates but not latency under load, because it does not model requests
competing for the GPU:

| RAG workload | hit rate, vLLM | hit rate, mock | TTFT p50, vLLM | TTFT p50, mock |
|---|---|---|---|---|
| round-robin | 0.56 | 0.55 | 121 ms | 34 ms |
| least-loaded | 0.54 | 0.56 | 124 ms | 33 ms |
| cache-aware | 0.92 | 0.89 | 49 ms | 31 ms |

Use it to compare hit rates and tune weights, not to predict TTFT.

## Validated and not validated

- **Validated on vLLM 0.35.0:** streaming and non-streaming requests, engine
  errors, hit-rate scraping, the three policies above, worker death and return.
- **Simulated only:** the disaggregated prefill/decode policy (KV transfer is a
  sleep) and scaling beyond two workers.
- **Not run:** SGLang and the Kubernetes manifests.

## Limitations

- A worker that rejoins the pool gets new prompts first, but it can still stay idle,
  as in the failure test, while every prompt that arrives is already cached elsewhere.
- A request is retried once at most, and never after its response has started.
- Images and other non-text parts reach the worker unchanged, but for routing they
  count as one short marker, not as the tokens they use.
- Affinity trades against balance. Set `load_weight` too low and one worker
  becomes a hot spot; too high and the cache is wasted.
- If an engine evicts prefixes sooner than the router expects, predicted hits
  become misses. Watch `kvrouter_hit_rate_prediction_error`.
- Each router replica keeps its own index, so hit rates fall as replicas are added.

## Quickstart

Three commands to a working request (Docker required):

```bash
docker compose up -d --build     # 4 mock workers + router (+ Prometheus/Grafana)
curl -s http://127.0.0.1:18081/ready   # cache-aware router on 18081
curl -s http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-vllm","messages":[{"role":"user","content":"Explain prefix caching"}],"max_tokens":16}'
```

Three routers come up, one per policy: round-robin on `:18080`, cache-aware
on `:18081`, disaggregated on `:18082`. Prometheus is on `:19090`, Grafana
(with a provisioned dashboard) on `:13000`. The mocks simulate prefill
latency and prefix hits without a GPU.

For real engines, see [`deploy/vllm/`](deploy/vllm/) and
[`deploy/sglang/`](deploy/sglang/), and set `metrics_scrape: true` in the router
config to compare predicted and actual hit rates. Kubernetes manifests with live
worker discovery are in [`deploy/k8s/`](deploy/k8s/).

## Design decisions

**Chain hashing instead of a radix tree.** A rolling hash
(`h_i = hash(h_{i-1} ‖ block_i)`) over 512-character blocks answers "which worker
has the longest prefix of this prompt?" with `k` map lookups and no tokenizer. A
radix tree would add suffix queries and LRU ordering that the current index does
not need.

**Sharded locks instead of a lock-free map.** The index is read and written on
every request, so it is split into 64 shards, and an operation holds at most one
shard lock. The index is not the bottleneck: a request spends milliseconds on
the network for every microsecond there.

**An index that may be wrong.** The engine can evict blocks the router still
credits, and traffic can bypass the router. Both make a request slower, never
incorrect. TTL, LRU and purging on worker death keep the index bounded.

**KV transfer is a trait with a mock.** The disaggregated policy sleeps for
`kv_transfer_cost_ms`. A real connector would need a block-table handoff on the
vLLM side and backpressure on the transfer queue; see
[`docs/ROADMAP.md`](docs/ROADMAP.md).

## Repository layout

| Path | What it is |
|---|---|
| `crates/router-core` | Routing logic, prefix index, worker registry (no I/O deps) |
| `crates/router-server` | axum HTTP server: OpenAI API, metrics, health, discovery |
| `crates/router-py` | PyO3 bindings (`kvrouters`), built with maturin |
| `python/kvrouters_sdk` | Async client + in-process `simulate()` |
| `bench/` | Trace generator, vLLM policy benchmark, failover test, mock A/B driver |
| `mocks/` | FastAPI fake vLLM with a block-based prefix LRU |
| `deploy/k8s`, `deploy/vllm`, `deploy/sglang` | Kubernetes, vLLM, SGLang deployment |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [benchmarks](docs/BENCHMARKS.md), [roadmap](docs/ROADMAP.md), [upstream](docs/UPSTREAM.md) |

## What I learned

- **Cache-aware routing pays off only under cache pressure.** On the RAG workload it cut the median time to first token from 121
  to 49 ms. With almost four times the cache per worker, all three policies performed the same.
- **Medians can hide what doesn't improve.** Chat got faster at the median, but its p99 did not change measurably.
- **Affinity can starve a healthy worker.** After I killed and restarted a worker, it got none of the next 1,903 requests, because
  the other one held every cached prefix. Sending unknown prompts to the emptiest worker helps only when new prompts arrive.
- **A mock can be right about one thing and wrong about another.** Mine reproduces the cache hit rates but not latency under load,
  so I use it only for hit rates.
- **Real engines find integration bugs.** Running vLLM showed that a metric I read no longer existed, that my token counts were
  wrong, and that streams cut off by a dying worker were never counted as errors.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.
Licensed under [Apache-2.0](LICENSE).
