//! A worker that dies between health probes must not cost the client a 502.

mod common;

use std::net::SocketAddr;

use common::{send, start_router, FakeWorker, KNOWN_MODEL};

#[tokio::test(flavor = "multi_thread")]
async fn a_request_to_a_dead_worker_is_retried_once_elsewhere() {
    let any_port: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let first = FakeWorker::start(any_port);
    let second = FakeWorker::start(any_port);
    let (state, router) = start_router(&[&first, &second]).await;
    let prompt = "alpha ".repeat(400);

    let served = send(&router, KNOWN_MODEL, &prompt, false, 4).await;
    let victim_url = served.headers()["x-router-worker"]
        .to_str()
        .unwrap()
        .to_string();
    let (victim, survivor) = if victim_url == first.url() {
        (first, second)
    } else {
        (second, first)
    };
    let victim_id = state
        .registry
        .all_workers()
        .iter()
        .find(|worker| worker.url == victim_url)
        .expect("worker")
        .id;
    drop(victim);

    // Affinity still points at the dead worker, which the poller may not have
    // noticed yet. Marking it healthy again keeps the test on that path.
    for stream in [false, true] {
        state.registry.set_healthy(victim_id, true);
        let response = send(&router, KNOWN_MODEL, &prompt, stream, 2).await;
        assert_eq!(response.status(), 200);
        assert_eq!(
            response.headers()["x-router-worker"],
            survivor.url().as_str()
        );
        response.bytes().await.expect("complete body");
    }
    assert_eq!(state.router.inflight().count(victim_id), 0);
    let retried = format!("kvrouter_retries_total{{worker=\"{victim_url}\"}}");
    assert!(state.prometheus.render().contains(&retried));

    // With nowhere left to go, the client is told which worker failed.
    drop(survivor);
    for worker in state.registry.all_workers() {
        state.registry.set_healthy(worker.id, true);
    }
    let response = send(&router, KNOWN_MODEL, &prompt, false, 2).await;
    assert_eq!(response.status(), 502);
}
