//! Minimal Prometheus text-exposition parsing for engine metrics scraping.
//!
//! Deliberately not a full parser: we need exactly one gauge per worker (the
//! engine's reported prefix cache hit rate), and hand-rolled line matching
//! keeps the router free of another parsing dependency.

/// vLLM's cumulative prefix-cache counters, in tokens. Releases since the V1
/// engine export these instead of the `vllm:gpu_prefix_cache_hit_rate` gauge.
const VLLM_CACHE_HITS: &str = "vllm:prefix_cache_hits_total";
const VLLM_CACHE_QUERIES: &str = "vllm:prefix_cache_queries_total";

/// The engine's prefix-cache hit rate: the gauge called `metric` if the engine
/// exports one, otherwise the ratio of vLLM's hit and query counters. `None`
/// when neither is present or nothing has been queried yet.
pub fn find_cache_hit_rate(text: &str, metric: &str) -> Option<f64> {
    if let Some(rate) = find_metric(text, metric) {
        return Some(rate);
    }
    let (hits, queries) = find_cache_counters(text)?;
    (queries > 0.0).then_some(hits / queries)
}

/// vLLM's cumulative `(hit tokens, queried tokens)`, summed over engines.
pub fn find_cache_counters(text: &str) -> Option<(f64, f64)> {
    let hits = series_values(text, VLLM_CACHE_HITS);
    let queries = series_values(text, VLLM_CACHE_QUERIES);
    (!hits.is_empty() && !queries.is_empty()).then(|| (hits.iter().sum(), queries.iter().sum()))
}

/// Look up a metric by name in Prometheus text exposition and return the mean
/// value across all of its series. Returns `None` when the metric is absent.
pub fn find_metric(text: &str, name: &str) -> Option<f64> {
    let values = series_values(text, name);
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn series_values(text: &str, name: &str) -> Vec<f64> {
    let mut values = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let name_end = line.find(['{', ' ', '\t']).unwrap_or(line.len());
        if &line[..name_end] != name {
            continue;
        }
        let rest = &line[name_end..];
        let Some(separator) = rest.rfind([' ', '\t']) else {
            continue;
        };
        if let Ok(value) = rest[separator + 1..].parse::<f64>() {
            values.push(value);
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"# HELP vllm:gpu_prefix_cache_hit_rate GPU prefix cache hit rate.
# TYPE vllm:gpu_prefix_cache_hit_rate gauge
vllm:gpu_prefix_cache_hit_rate{model_name="Qwen/Qwen2.5-0.5B-Instruct"} 0.625
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 2
"#;

    #[test]
    fn finds_labeled_metric() {
        assert_eq!(
            find_metric(SAMPLE, "vllm:gpu_prefix_cache_hit_rate"),
            Some(0.625)
        );
    }

    #[test]
    fn averages_multiple_series() {
        let text = "m{a=\"1\"} 0.2\nm{a=\"2\"} 0.4\n";
        let value = find_metric(text, "m").unwrap();
        assert!((value - 0.3).abs() < f64::EPSILON, "got {value}");
    }

    #[test]
    fn returns_none_for_absent_metric() {
        assert_eq!(find_metric(SAMPLE, "nope"), None);
    }

    #[test]
    fn hit_rate_prefers_the_configured_gauge() {
        assert_eq!(
            find_cache_hit_rate(SAMPLE, "vllm:gpu_prefix_cache_hit_rate"),
            Some(0.625)
        );
    }

    #[test]
    fn hit_rate_falls_back_to_vllm_counters() {
        let text = "vllm:prefix_cache_queries_total{engine=\"0\"} 100.0\n\
                    vllm:prefix_cache_queries_total{engine=\"1\"} 300.0\n\
                    vllm:prefix_cache_hits_total{engine=\"0\"} 80.0\n\
                    vllm:prefix_cache_hits_total{engine=\"1\"} 120.0\n";
        assert_eq!(find_cache_counters(text), Some((200.0, 400.0)));
        assert_eq!(
            find_cache_hit_rate(text, "vllm:gpu_prefix_cache_hit_rate"),
            Some(0.5)
        );
    }

    #[test]
    fn hit_rate_is_unknown_before_any_query() {
        let text = "vllm:prefix_cache_queries_total 0.0\nvllm:prefix_cache_hits_total 0.0\n";
        assert_eq!(find_cache_hit_rate(text, "absent"), None);
    }

    #[test]
    fn skips_comments_and_blank_lines() {
        assert_eq!(find_metric("# m 1\n\n", "m"), None);
    }
}
