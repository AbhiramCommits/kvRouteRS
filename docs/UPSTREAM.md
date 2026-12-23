# Upstream observations

Three concrete gaps worth filing as issues or discussions against vLLM or
SGLang, each with what this repository found. Feel free to take these upstream.

## 1. vLLM: cached tokens are per request, but not attributable to blocks

**What we found.** vLLM 0.35.0 exports two process-wide counters in tokens,
`vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total` (older
releases had a gauge, `vllm:gpu_prefix_cache_hit_rate`), and can return
`usage.prompt_tokens_details.cached_tokens` per request. Neither says which
prefix blocks were resident, so a router can tell that a prediction was wrong but
not which entries to drop.

**In this repository.**
- Under round-robin on a RAG workload the router predicted a hit rate of 0.84
  while vLLM measured 0.55 (`bench/results/vllm/tight-rag.json`): the engines had
  evicted documents the router still credited.
- `crates/router-server/tests/vllm_e2e.rs` allows a 0.30 gap between the router's
  rate over 512-character blocks and vLLM's rate over tokens.

**Suggestion.** Return the hash of the last cached block with each response, or
publish evictions, so that a router can correct its index.

## 2. SGLang: radix-cache hit-rate metrics are not stable or documented

**What we found.** While vLLM has one documented series, SGLang's `/metrics`
radix-cache series names vary by build, and we could not pin a stable name.

**In this repository.**
- `deploy/sglang/README.md` says "the exact series names vary by
  build. Check `/metrics` on your build and point the router at the hit-rate
  metric" — which is why `engine_cache_hit_metric` is configurable
  (`crates/router-core/src/config.rs`), an indirection that exists only
  because of this gap.

**Suggestion.** Stabilize and document a radix-cache hit-rate metric (e.g.
`sglang:radix_cache_hit_rate`) with a type/help string, plus per-request
radix-hit metadata mirroring item 1.

## 3. Neither engine exposes cache *content* — routers must keep shadow belief indexes that go stale

**What we found.** There is no API to ask "which KV blocks are currently
resident in engine E?" — prefix caching is entirely passive. Routers
therefore maintain a shadow belief index that can only be corrected by
timeout (TTL), by observation (the aggregate gauge), or by proxy (purging on
pod death). Every stale belief costs a redundant prefill, and the router
cannot distinguish engine-side eviction from a cold cache.

**In this repository.**
- The disaggregated benchmark row: the router predicted 0.656 hit rate
  against the prefill pool while the engines actually served 0.000 — the
  2-replica prefill pool could not hold the 177-block working set, and the
  router had no way to know until the engine metric said so
  (simulated workers; `docs/BENCHMARKS.md`, disaggregated row).
- The router's entire stale-entry machinery — TTL (300s default), LRU cap,
  purge-on-worker-death, and `kvrouter_hit_rate_prediction_error` — exists as
  compensation for this missing API (`docs/ARCHITECTURE.md`, "Failure modes").

**Suggestion.** Expose lightweight KV-cache residency metadata: per-engine
block occupancy (or an eviction event stream / monotonic eviction counter),
so routers can invalidate beliefs instead of guessing. This is exactly the
information a NIXL-style transfer protocol already needs, and it would let
Dynamo-style routers drop their TTL heuristics.
