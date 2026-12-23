use std::time::Duration;

use futures_util::future::join_all;
use router_core::Worker;
use tracing::{info, warn};

use crate::state::AppState;

/// Upper bound on one probe, so a hung worker is reported down instead of
/// waiting out the much longer proxy timeout.
const MAX_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Background task that probes each worker's `/health` endpoint every
/// `health_check_interval_secs` and mirrors the result into the shared
/// registry. Requests consult the registry on every selection, so a failed
/// probe immediately removes the worker from rotation. A worker marked down
/// also loses its prefix-index entries: its KV cache died with it.
///
/// Workers are probed concurrently, so one that hangs does not delay noticing
/// that another has died.
pub fn spawn_health_poller(state: AppState) {
    tokio::spawn(async move {
        let interval = Duration::from_secs(state.config.health_check_interval_secs.max(1));
        let timeout = interval.min(MAX_PROBE_TIMEOUT);
        loop {
            let workers = state.registry.all_workers();
            join_all(
                workers
                    .iter()
                    .map(|worker| check_worker(&state, worker, timeout)),
            )
            .await;
            tokio::time::sleep(interval).await;
        }
    });
}

async fn check_worker(state: &AppState, worker: &Worker, timeout: Duration) {
    let healthy = probe(state, worker, timeout).await;
    if state.registry.set_healthy(worker.id, healthy) {
        info!(worker = %worker.url, healthy, "worker health state changed");
        if !healthy {
            state.router.prefix_index().remove_worker(worker.id);
        }
    }
}

async fn probe(state: &AppState, worker: &Worker, timeout: Duration) -> bool {
    let probe_url = format!("{}/health", worker.url.trim_end_matches('/'));
    match state.client.get(&probe_url).timeout(timeout).send().await {
        Ok(response) if response.status().is_success() => true,
        Ok(response) => {
            warn!(
                worker = %worker.url,
                status = response.status().as_u16(),
                "health probe failed"
            );
            false
        }
        Err(error) => {
            warn!(worker = %worker.url, %error, "health probe error");
            false
        }
    }
}
