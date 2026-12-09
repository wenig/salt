//! The speed of a server over all its requests.

use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use super::Finish;

/// Average speeds since the server started, as `GET /stats` reports them.
///
/// They are total tokens over total time, so a short prompt, whose speed says little,
/// hardly counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    /// Finished requests.
    pub requests: u64,
    /// Prompt tokens read per second, those from the prompt cache excluded.
    pub prefill_tps: Option<f64>,
    /// Tokens written per second.
    pub decode_tps: Option<f64>,
}

/// Tokens and the time they took.
#[derive(Debug, Clone, Copy, Default)]
struct Total {
    /// Tokens.
    tokens: usize,
    /// Seconds.
    secs: f64,
}

impl Total {
    /// Counts `tokens` that took `secs`.
    fn add(&mut self, tokens: usize, secs: f64) {
        self.tokens += tokens;
        self.secs += secs;
    }

    /// Tokens per second; `None` before the first token.
    fn tps(self) -> Option<f64> {
        (self.tokens > 0 && self.secs > 0.0).then(|| self.tokens as f64 / self.secs)
    }
}

/// The counts behind [`Stats`].
#[derive(Debug, Default)]
struct Counts {
    /// Finished requests.
    requests: u64,
    /// Reading prompts.
    prefill: Total,
    /// Writing answers.
    decode: Total,
}

/// Collects the speeds of finished requests; clones share the counts.
#[derive(Debug, Clone, Default)]
pub struct Collector(Arc<Mutex<Counts>>);

impl Collector {
    /// Counts a finished request.
    pub fn record(&self, finish: &Finish) {
        let mut counts = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        counts.requests += 1;
        counts.prefill.add(
            finish.prompt_tokens - finish.cached_tokens,
            finish.prefill_secs,
        );
        counts
            .decode
            .add(finish.completion_tokens, finish.decode_secs);
    }

    /// The speeds so far.
    pub fn stats(&self) -> Stats {
        let counts = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        Stats {
            requests: counts.requests,
            prefill_tps: counts.prefill.tps(),
            decode_tps: counts.decode.tps(),
        }
    }
}
