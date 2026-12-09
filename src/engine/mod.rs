//! The inference thread: owns the model (MLX arrays are not `Send`) and runs one
//! generation at a time, streaming tokens back to the async server.

pub mod prompt_cache;
pub mod sampler;
pub mod stats;

#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use mlx_rs::{Array, memory, ops::indexing::IndexOp, transforms::eval};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, error, info, warn};

use self::prompt_cache::PromptCache;
use self::sampler::{SamplingParams, only, sample};
use self::stats::{Collector, Stats};
use crate::error::{Error, Result};
use crate::grammar::Constraint;
use crate::models::{self, LanguageModel, LoadOptions};

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was produced.
    Stop,
    /// `max_tokens` was reached.
    Length,
}

/// Counts and timings of a finished generation.
#[derive(Debug, Clone, Copy)]
pub struct Finish {
    /// Why it ended.
    pub reason: FinishReason,
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Prompt tokens whose state came from the prompt cache.
    pub cached_tokens: usize,
    /// Generated tokens, the stop token excluded.
    pub completion_tokens: usize,
    /// Seconds to the first token.
    pub prefill_secs: f64,
    /// Seconds after the first token.
    pub decode_secs: f64,
    /// Draft tokens tried.
    pub drafted: usize,
    /// Draft tokens that were right.
    pub accepted: usize,
}

/// What the engine reports while generating.
#[derive(Debug, Clone)]
pub enum Event {
    /// One generated token.
    Token(u32),
    /// The generation ended normally.
    Finished(Finish),
    /// The generation failed.
    Failed(String),
}

/// A generation job.
pub struct GenerateRequest {
    /// Prompt token ids.
    pub prompt: Vec<u32>,
    /// Sampling settings.
    pub sampling: SamplingParams,
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Tokens that end the generation.
    pub stop_tokens: Vec<u32>,
    /// The grammar the text must follow, if any.
    pub constraint: Option<Constraint>,
    /// Where events go; dropping the receiver cancels the job.
    pub events: mpsc::UnboundedSender<Event>,
}

/// A cloneable handle to the inference thread.
#[derive(Clone)]
pub struct Engine {
    /// The job queue.
    jobs: std_mpsc::Sender<GenerateRequest>,
    /// The speeds of finished jobs.
    speeds: Collector,
}

impl Engine {
    /// Starts the inference thread, loads the model in `dir` on it and waits until it is
    /// ready. States of past prompts may take up to `prompt_cache_bytes`.
    pub async fn start(
        dir: PathBuf,
        options: LoadOptions,
        prompt_cache_bytes: usize,
    ) -> Result<Self> {
        let (jobs, queue) = std_mpsc::channel::<GenerateRequest>();
        let speeds = Collector::default();
        let collector = speeds.clone();
        let (ready_tx, ready_rx) = oneshot::channel::<Result<()>>();
        std::thread::Builder::new()
            .name("inference".into())
            .spawn(move || {
                let started = Instant::now();
                let model = models::load_model(&dir, options).and_then(|mut m| {
                    // Pinning the weights takes a second or more on the next GPU work, so
                    // the warm-up comes after it.
                    limit_memory(prompt_cache_bytes)?;
                    warm_up(m.as_mut())?;
                    Ok(m)
                });
                match model {
                    Ok(mut model) => {
                        info!(secs = started.elapsed().as_secs_f64(), "model ready");
                        // The receiver only goes away if the server gave up waiting.
                        let _ = ready_tx.send(Ok(()));
                        let cache = PromptCache::new(prompt_cache_bytes);
                        run(model.as_mut(), cache, queue, &collector);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })?;
        ready_rx
            .await
            .map_err(|_| Error::Config("inference thread died while loading".into()))??;
        Ok(Self { jobs, speeds })
    }

    /// The average speeds of all finished jobs.
    pub fn stats(&self) -> Stats {
        self.speeds.stats()
    }

    /// Queues `request`; events arrive on its channel.
    pub fn submit(&self, request: GenerateRequest) -> Result<()> {
        self.jobs
            .send(request)
            .map_err(|_| Error::Config("inference thread has stopped".into()))
    }
}

/// Free buffers MLX may keep for reuse.
const BUFFER_CACHE: usize = 2_000_000_000;

/// Keeps the loaded model in memory between steps and stops free buffers from piling up.
fn limit_memory(prompt_cache_bytes: usize) -> Result<()> {
    let weights = memory::active_memory()?;
    memory::set_cache_limit(BUFFER_CACHE)?;
    let wired = weights + prompt_cache_bytes + BUFFER_CACHE;
    match memory::set_wired_limit(wired) {
        Ok(_) => info!(
            weights_mb = weights / 1_000_000,
            wired_limit_mb = wired / 1_000_000,
            "memory limits set"
        ),
        // Slower under memory pressure, but it works.
        Err(e) => warn!(error = %e, "macOS may page the model out"),
    }
    Ok(())
}

/// Runs a short prompt and a decode step so the weights are read and the kernels compiled
/// before the first request.
fn warm_up(model: &mut dyn LanguageModel) -> Result<()> {
    let logits = model.forward(&[0; 64])?;
    let state = model.state_arrays();
    eval(std::iter::once(&logits).chain(state.iter()))?;
    step(model, 0, &SamplingParams::default(), None)?;
    model.reset()
}

/// Serves jobs until every [`Engine`] handle is dropped, and counts them in `speeds`.
fn run(
    model: &mut dyn LanguageModel,
    mut cache: PromptCache,
    queue: std_mpsc::Receiver<GenerateRequest>,
    speeds: &Collector,
) {
    while let Ok(mut job) = queue.recv() {
        let events = job.events.clone();
        if let Err(e) = memory::reset_peak_memory() {
            warn!(error = %e, "resetting the peak memory counter failed");
        }
        match generate(model, &mut cache, &mut job) {
            Ok(Some(finish)) => {
                info!(
                    context = model.position(),
                    prompt = finish.prompt_tokens,
                    completion = finish.completion_tokens,
                    cached = finish.cached_tokens,
                    prefill_secs = finish.prefill_secs,
                    prefill_tps = (finish.prompt_tokens - finish.cached_tokens) as f64
                        / finish.prefill_secs.max(1e-9),
                    decode_tps = finish.completion_tokens as f64 / finish.decode_secs.max(1e-9),
                    drafted = finish.drafted,
                    accepted = finish.accepted,
                    prompt_cache_mb = cache.bytes() / 1_000_000,
                    active_mb = memory::active_memory().unwrap_or(0) / 1_000_000,
                    peak_mb = memory::peak_memory().unwrap_or(0) / 1_000_000,
                    "generation finished"
                );
                speeds.record(&finish);
                let _ = events.send(Event::Finished(finish));
            }
            Ok(None) => debug!("generation cancelled by the client"),
            Err(e) => {
                error!(error = %e, "generation failed");
                let _ = events.send(Event::Failed(e.to_string()));
            }
        }
        if let Err(e) = model.reset() {
            error!(error = %e, "cache reset failed");
        }
        if let Err(e) = memory::clear_cache() {
            error!(error = %e, "clearing the MLX buffer cache failed");
        }
    }
    info!("inference thread stopping");
}

/// Runs one job. `Ok(None)` when the client went away.
fn generate(
    model: &mut dyn LanguageModel,
    cache: &mut PromptCache,
    job: &mut GenerateRequest,
) -> Result<Option<Finish>> {
    if job.prompt.is_empty() {
        return Err(Error::InvalidRequest("empty prompt".into()));
    }
    let started = Instant::now();
    model.reset()?;
    let chunk = model.prefill_chunk().max(1);
    let (head, last) = job.prompt.split_at(job.prompt.len() - 1);
    let mut fed = 0;
    if let Some((snapshot, len)) = cache.find(head) {
        model.restore(snapshot)?;
        fed = len;
    }
    let cached = fed;
    // Stop for a snapshot where this prompt leaves an earlier one, and at its end.
    for stop in [cache.shared_prefix(head), head.len()] {
        while fed < stop {
            let end = stop.min(fed + chunk);
            model.forward(&head[fed..end])?;
            let state = model.state_arrays();
            eval(state.iter())?;
            fed = end;
            if job.events.is_closed() {
                return Ok(None);
            }
        }
        if fed == stop && cache.wants(&head[..fed]) {
            cache.insert(&head[..fed], model.snapshot()?);
        }
    }
    let logits = model.forward(last)?;
    let allowed = job.constraint.as_mut().map(Constraint::allowed);
    let token = sample_allowed(&logits, allowed.transpose()?, &job.sampling)?;
    let state = model.state_arrays();
    eval(std::iter::once(&token).chain(state.iter()))?;
    // Tokens sampled but not reported yet, oldest first. The newest is not fed yet.
    let mut ready = vec![token.item_exact::<u32>()];
    if let Some(constraint) = &mut job.constraint {
        constraint.accept(ready[0])?;
    }
    let mut text = job.prompt.clone();
    text.extend_from_slice(&ready);
    let first = Instant::now();
    let (mut completion, mut drafted, mut accepted) = (0, 0, 0);
    let reason = 'decode: loop {
        let mut newest = None;
        for token in ready.drain(..) {
            if job.stop_tokens.contains(&token) {
                break 'decode FinishReason::Stop;
            }
            if job.events.send(Event::Token(token)).is_err() {
                return Ok(None);
            }
            completion += 1;
            if completion >= job.max_tokens {
                break 'decode FinishReason::Length;
            }
            newest = Some(token);
        }
        let newest = newest.ok_or_else(|| Error::Config("decode step without a token".into()))?;
        ready = step(model, newest, &job.sampling, job.constraint.as_mut())?;
        text.extend_from_slice(&ready);
        if model.speculative().is_some() {
            drafted += 1;
            accepted += ready.len() - 1;
        }
    };
    let decode_secs = first.elapsed().as_secs_f64();
    // The next turn continues from here if the client sends the whole answer back.
    let fed = text.get(..model.position()).unwrap_or_default();
    if cache.wants(fed) {
        let state = model.state_arrays();
        eval(state.iter())?;
        cache.insert(fed, model.snapshot()?);
    }
    Ok(Some(Finish {
        reason,
        prompt_tokens: job.prompt.len(),
        cached_tokens: cached,
        completion_tokens: completion,
        prefill_secs: (first - started).as_secs_f64(),
        decode_secs,
        drafted,
        accepted,
    }))
}

/// Samples from `logits`, only among the `allowed` tokens if given.
fn sample_allowed(
    logits: &Array,
    allowed: Option<Vec<bool>>,
    sampling: &SamplingParams,
) -> Result<Array> {
    match allowed {
        Some(allowed) => sample(&only(logits, allowed)?, sampling),
        None => sample(logits, sampling),
    }
}

/// Feeds `newest` and samples what follows: one token, or two if the model has a draft
/// head and its guess was right. `constraint` has accepted the text up to `newest` and
/// accepts what is sampled.
///
/// A guess counts only if it equals the token sampled from the model itself, so the
/// output distribution does not depend on the draft head.
fn step(
    model: &mut dyn LanguageModel,
    newest: u32,
    sampling: &SamplingParams,
    mut constraint: Option<&mut Constraint>,
) -> Result<Vec<u32>> {
    let allowed = constraint.as_deref_mut().map(Constraint::allowed);
    let allowed = allowed.transpose()?;
    let Some(spec) = model.speculative() else {
        let logits = model.forward(&[newest])?;
        let token = sample_allowed(&logits, allowed, sampling)?;
        let state = model.state_arrays();
        eval(std::iter::once(&token).chain(state.iter()))?;
        let token = token.item_exact::<u32>();
        if let Some(constraint) = constraint {
            constraint.accept(token)?;
        }
        return Ok(vec![token]);
    };
    let draft = spec.draft(newest)?;
    eval([&draft])?;
    let draft = draft.item_exact::<u32>();
    // `None` if the draft is not allowed: it is never sampled then, nor what follows it.
    let allowed_after = match constraint.as_deref_mut() {
        Some(constraint) => constraint.allowed_after(draft)?,
        None => None,
    };
    let logits = spec.verify(&[newest, draft])?;
    let after_newest = sample_allowed(&logits.index(0), allowed, sampling)?;
    let after_draft = sample_allowed(&logits.index(1), allowed_after, sampling)?;
    let state = spec.state_arrays();
    eval(
        [&after_newest, &after_draft]
            .into_iter()
            .chain(state.iter()),
    )?;
    let token = after_newest.item_exact::<u32>();
    let tokens = if token == draft {
        spec.keep(2)?;
        vec![token, after_draft.item_exact::<u32>()]
    } else {
        spec.keep(1)?;
        vec![token]
    };
    if let Some(constraint) = constraint {
        for &token in &tokens {
            constraint.accept(token)?;
        }
    }
    Ok(tokens)
}
