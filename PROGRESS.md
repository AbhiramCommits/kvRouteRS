# Progress

Branch: `fix/kvrouters`

## Done

- **Real vLLM workers.** Two vLLM 0.35.0 workers behind the router. Fixed on the way:
  - The hit-rate gauge the router scraped no longer exists; vLLM now exports hit
    and query counters. Both are supported.
  - Token counts included vLLM's empty first chunk, and were 0 for non-streaming
    responses.
  - An engine's 4xx reached the client as a 502 without the engine's message.
  - A stream broken by a dying worker was never counted as an error.
  - Health probes ran one after another with a 120 s timeout, so one hung worker
    could hide another's death.
- **Policy benchmark.** Three policies, three workloads, three repeats, plus a
  saturated run and a run with a larger cache.
- **Simulator.** Calibrated against vLLM and labelled approximate: hit rates match,
  latency under load does not.
- **Failure handling.** `crates/router-server/tests/failover.rs` covers it without a
  GPU; `bench/vllm_failover.py` killed and restarted a real vLLM worker under load.
- **README.** Rewritten around the measured results.

Numbers and commands are in `docs/BENCHMARKS.md`; result files are in
`bench/results/vllm/` and `bench/results/mock_calibrated/`.

GPU time: RTX 4090 on RunPod, last pod 38 minutes, about $0.57.

## Blocked

Nothing.

## Open questions

- After a worker returns, cache affinity can leave it idle: it received none of the
  next 1,903 requests. Fixing this means changing the scoring or the tie-break.
- Requests sent to a dead worker before the next health probe fail with 502; the
  router does not retry them elsewhere.
- `ChatMessage` accepts plain-text `content` only: content parts are rejected and
  `tool_calls` / `name` on a message are dropped when proxied.
