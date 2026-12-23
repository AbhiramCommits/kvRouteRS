# Progress

Branch: `fix/kvrouters`

## Done

- Failure handling, without a GPU: `crates/router-server/tests/failover.rs` kills
  a worker mid-stream, then checks detection, rerouting, and affinity after it
  returns. The run against real vLLM is still to do.

## In progress

- **Real vLLM workers.** Problems found by reading the code against vLLM 0.35.0,
  fixed and covered by tests that need no GPU:
  - The hit-rate gauge the router scraped no longer exists; vLLM now exports hit
    and query counters. Both are supported.
  - Token counts included vLLM's empty first chunk, and were 0 for non-streaming
    responses.
  - An engine's 4xx reached the client as a 502 without the engine's message.
  - A stream broken by a dying worker was never counted as an error.
  - Health probes ran one after another with a 120 s timeout, so one hung worker
    could hide another's death.
- **Policy benchmark, simulator calibration, failover on vLLM.** Scripts are
  written (`bench/vllm_bench.py`, `bench/calibrate_mock.py`,
  `bench/vllm_failover.py`) and have been exercised only against a local
  stand-in. No real measurements yet.

## Waiting

- A 24 GB Community Cloud GPU (RTX A5000 or RTX 4090) with CUDA 13.0 or newer.

## Not started

- README restructure, which needs the real results.

## Known limits, not changed

- `ChatMessage` accepts plain-text `content` only: content parts are rejected
  and `tool_calls` / `name` on a message are dropped when proxied.
- Requests sent to a dead worker before the next health probe fail with 502;
  the router does not retry them elsewhere.
