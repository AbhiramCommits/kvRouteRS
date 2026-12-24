//! Token accounting for proxied completions.
//!
//! The proxy forwards bytes untouched; [`CompletionMeter`] watches them go past.
//! Network chunks do not line up with SSE events, so partial lines are carried
//! over to the next chunk.

use serde_json::Value;

/// Non-streaming bodies above this size are forwarded but not parsed for usage.
const MAX_BUFFERED_BODY: usize = 4 * 1024 * 1024;

#[derive(Debug)]
pub struct CompletionMeter {
    streaming: bool,
    /// Streaming: the current partial line. Non-streaming: the body so far.
    pending: Vec<u8>,
    overflowed: bool,
    content_events: u64,
    reported_tokens: Option<u64>,
    done_seen: bool,
}

impl CompletionMeter {
    pub fn new(streaming: bool) -> Self {
        Self {
            streaming,
            pending: Vec::new(),
            overflowed: false,
            content_events: 0,
            reported_tokens: None,
            done_seen: false,
        }
    }

    pub fn observe(&mut self, chunk: &[u8]) {
        if !self.streaming {
            if self.pending.len() + chunk.len() > MAX_BUFFERED_BODY {
                self.overflowed = true;
                self.pending = Vec::new();
            }
            if !self.overflowed {
                self.pending.extend_from_slice(chunk);
            }
            return;
        }
        let mut rest = chunk;
        while let Some(end) = rest.iter().position(|byte| *byte == b'\n') {
            self.pending.extend_from_slice(&rest[..end]);
            let line = std::mem::take(&mut self.pending);
            self.observe_line(&line);
            rest = &rest[end + 1..];
        }
        self.pending.extend_from_slice(rest);
    }

    fn observe_line(&mut self, line: &[u8]) {
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.trim_ascii();
        if data == b"[DONE]" {
            self.done_seen = true;
            return;
        }
        let Ok(event) = serde_json::from_slice::<Value>(data) else {
            return;
        };
        if let Some(tokens) = completion_tokens(&event) {
            self.reported_tokens = Some(tokens);
        }
        // vLLM opens every stream with a role chunk whose content is empty.
        let has_content = event["choices"].as_array().is_some_and(|choices| {
            choices.iter().any(|choice| {
                choice["delta"]["content"]
                    .as_str()
                    .is_some_and(|content| !content.is_empty())
            })
        });
        self.content_events += u64::from(has_content);
    }

    /// Whether the upstream sent its own `data: [DONE]`.
    pub fn done_seen(&self) -> bool {
        self.done_seen
    }

    /// Completion tokens: the engine's own `usage` when it sent one, otherwise
    /// the number of streamed content events (an engine may put more than one
    /// token in an event, so that count is a lower bound).
    pub fn tokens(&self) -> Option<u64> {
        if self.reported_tokens.is_some() {
            return self.reported_tokens;
        }
        if self.streaming {
            return Some(self.content_events);
        }
        completion_tokens(&serde_json::from_slice(&self.pending).ok()?)
    }
}

fn completion_tokens(body: &Value) -> Option<u64> {
    body["usage"]["completion_tokens"].as_u64()
}

#[cfg(test)]
mod tests {
    use super::*;

    const VLLM_STREAM: &str = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" there\"}}]}\n\n",
    );

    #[test]
    fn empty_role_chunk_is_not_a_token() {
        let mut meter = CompletionMeter::new(true);
        meter.observe(VLLM_STREAM.as_bytes());
        assert_eq!(meter.tokens(), Some(2));
        assert!(!meter.done_seen());
    }

    #[test]
    fn events_split_across_network_chunks_are_counted_once() {
        let stream = format!("{VLLM_STREAM}data: [DONE]\n\n");
        for size in 1..stream.len() {
            let mut meter = CompletionMeter::new(true);
            for chunk in stream.as_bytes().chunks(size) {
                meter.observe(chunk);
            }
            assert_eq!(meter.tokens(), Some(2), "chunk size {size}");
            assert!(meter.done_seen(), "chunk size {size}");
        }
    }

    #[test]
    fn done_inside_generated_text_does_not_end_the_stream() {
        let mut meter = CompletionMeter::new(true);
        meter.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"data: [DONE]\"}}]}\n\n");
        assert!(!meter.done_seen());
    }

    #[test]
    fn streamed_usage_wins_over_event_count() {
        let mut meter = CompletionMeter::new(true);
        meter.observe(VLLM_STREAM.as_bytes());
        meter.observe(b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":7}}\n\n");
        assert_eq!(meter.tokens(), Some(7));
    }

    #[test]
    fn non_streaming_tokens_come_from_usage() {
        let mut meter = CompletionMeter::new(false);
        meter.observe(b"{\"choices\":[],\"usage\":{\"comple");
        meter.observe(b"tion_tokens\":16}}");
        assert_eq!(meter.tokens(), Some(16));
    }
}
