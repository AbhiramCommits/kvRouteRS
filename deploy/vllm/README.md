# vLLM backend for kvRouteRS

Serve a vLLM OpenAI-compatible endpoint with block-level prefix caching:

```bash
PORT=8000 deploy/vllm/serve.sh
```

The script needs `vllm` on the `PATH` (`pip install vllm`). Several workers can
share one GPU if each gets its own `PORT` and a fixed `KV_CACHE_BYTES`.

Check a running server against the router's hit-rate prediction:

```bash
KVROUTERS_E2E=1 VLLM_URL=http://127.0.0.1:8000 \
  cargo test -p router-server --test vllm_e2e -- --ignored
```

## Cache hit metric

Current vLLM exports two counters on `/metrics`, in tokens:

```
vllm:prefix_cache_queries_total{engine="0",model_name="..."} 51200.0
vllm:prefix_cache_hits_total{engine="0",model_name="..."} 38400.0
```

Older releases exported a gauge, `vllm:gpu_prefix_cache_hit_rate`. The router
reads the gauge named by `engine_cache_hit_metric` if the server has it, and
otherwise divides the two counters, so one config works for both:

```yaml
metrics_scrape: true
engine_cache_hit_metric: "vllm:gpu_prefix_cache_hit_rate"
```

That produces `kvrouter_engine_cache_hit_rate`, `kvrouter_predicted_cache_hit_rate`,
and `kvrouter_hit_rate_prediction_error` per worker.
