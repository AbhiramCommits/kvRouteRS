//! Kill a worker mid-stream, bring it back, and check that the router detects
//! it, reroutes, and rebuilds cache affinity for the returned worker.

mod common;

use std::net::SocketAddr;

use common::{send, start_router, wait_until, FakeWorker, KNOWN_MODEL};
use router_core::{chain_hash, InflightGuard};

const BLOCK_CHARS: usize = 512;

fn prompt(topic: &str) -> String {
    format!("{topic} ").repeat(400)
}

/// Send `prompt` and return the worker that served it.
async fn served_by(router: &str, prompt: &str) -> String {
    let response = send(router, KNOWN_MODEL, prompt, false, 4).await;
    assert_eq!(response.status(), 200);
    let worker = response.headers()["x-router-worker"]
        .to_str()
        .expect("worker header")
        .to_string();
    response.bytes().await.expect("complete body");
    worker
}

#[tokio::test(flavor = "multi_thread")]
async fn killed_worker_is_detected_rerouted_and_regains_affinity() {
    let any_port: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let first = FakeWorker::start(any_port);
    let second = FakeWorker::start(any_port);
    let (state, router) = start_router(&[&first, &second]).await;

    let known = prompt("alpha");
    let victim_url = served_by(&router, &known).await;
    assert_eq!(served_by(&router, &known).await, victim_url, "affinity");
    let (victim, survivor) = if victim_url == first.url() {
        (first, second)
    } else {
        (second, first)
    };
    let survivor_url = survivor.url();
    let worker_id = |url: &str| {
        let workers = state.registry.all_workers();
        workers.iter().find(|w| w.url == url).expect("worker").id
    };
    let (victim_id, survivor_id) = (worker_id(&victim_url), worker_id(&survivor_url));

    // Die in the middle of a stream: the client must see a broken body.
    let mut streaming = send(&router, KNOWN_MODEL, &known, true, 1000).await;
    streaming.chunk().await.expect("first chunk");
    let address = victim.addr;
    drop(victim);
    let broken = loop {
        match streaming.chunk().await {
            Ok(Some(_)) => continue,
            Ok(None) => break false,
            Err(_) => break true,
        }
    };
    assert!(broken, "a truncated stream must not look complete");

    // Detected, forgotten, and rerouted.
    wait_until("the dead worker is marked down", || {
        !state.registry.is_healthy(victim_id)
    })
    .await;
    let known_chain = chain_hash(&format!("user: {known}"), BLOCK_CHARS);
    let index = state.router.prefix_index();
    wait_until("the dead worker's prefixes are dropped", || {
        index.longest_match(victim_id, &known_chain) == 0
    })
    .await;
    for _ in 0..5 {
        assert_eq!(served_by(&router, &known).await, survivor_url);
    }

    // Back with an empty cache: known prefixes stay where they are now cached.
    let restarted = FakeWorker::start(address);
    assert_eq!(restarted.url(), victim_url);
    wait_until("the restarted worker is healthy", || {
        state.registry.is_healthy(victim_id)
    })
    .await;
    assert_eq!(served_by(&router, &known).await, survivor_url);

    // A new prefix arriving while the survivor is busy lands on the returned
    // worker, and sticks to it once the load is gone.
    let fresh = prompt("omega");
    let busy = InflightGuard::acquire(&state.router.inflight(), survivor_id);
    assert_eq!(served_by(&router, &fresh).await, victim_url);
    drop(busy);
    for _ in 0..5 {
        assert_eq!(served_by(&router, &fresh).await, victim_url);
    }
}
