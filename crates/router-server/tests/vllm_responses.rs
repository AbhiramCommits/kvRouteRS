//! The proxy against responses shaped like vLLM's: no `x-completion-tokens`
//! header, an empty role chunk at the start of a stream, and OpenAI-style 4xx.

mod common;

use common::{send, start_router, FakeWorker, KNOWN_MODEL};
use router_server::prometheus_text::find_metric;

#[tokio::test(flavor = "multi_thread")]
async fn counts_tokens_and_passes_client_errors_through() {
    let worker = FakeWorker::start("127.0.0.1:0".parse().unwrap());
    let (_state, router) = start_router(&[&worker]).await;

    let response = send(&router, "missing-model", "hi", false, 4).await;
    assert_eq!(response.status(), 404);
    let body = response.text().await.expect("error body");
    assert!(body.contains("The model does not exist."), "got {body}");

    for (stream, max_tokens) in [(false, 16), (true, 5)] {
        let response = send(&router, KNOWN_MODEL, "hi", stream, max_tokens).await;
        assert_eq!(response.status(), 200);
        response.bytes().await.expect("complete body");
    }
    let metrics = reqwest::get(format!("{router}/metrics"))
        .await
        .expect("metrics")
        .text()
        .await
        .expect("metrics body");
    assert_eq!(
        find_metric(&metrics, "kvrouter_tokens_generated_total"),
        Some(21.0)
    );
}
