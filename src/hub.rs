//! Resolving a model argument to a local directory, downloading from the Hub if needed.

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use hf_hub::api::tokio::{Api, ApiBuilder, ApiError, Progress};
use tokio::time::Instant;
use tracing::{info, warn};

use crate::error::{Error, Result};

/// A transfer without new data for this long is started again.
const STALL: Duration = Duration::from_secs(30);

/// Attempts in a row that may fail without new data.
const ATTEMPTS: u32 = 6;

/// Time between progress lines in the log.
const REPORT: Duration = Duration::from_secs(30);

/// 10 MB parts fetched at the same time.
const PARALLEL: usize = 8;

/// Bytes received by one download attempt, counting those resumed from disk.
#[derive(Clone, Default)]
struct Received {
    /// Bytes so far.
    bytes: Arc<AtomicUsize>,
    /// Size of the file.
    total: Arc<AtomicUsize>,
}

impl Progress for Received {
    async fn init(&mut self, size: usize, _filename: &str) {
        self.total.store(size, Ordering::Relaxed);
    }

    async fn update(&mut self, size: usize) {
        self.bytes.fetch_add(size, Ordering::Relaxed);
    }

    async fn finish(&mut self) {}
}

/// Waits for `task`; `None` once `received` has not changed for `stall`.
async fn watch<T>(
    task: impl Future<Output = T>,
    received: &Received,
    stall: Duration,
    file: &str,
) -> Option<T> {
    tokio::pin!(task);
    let (mut last, mut changed) = (0, Instant::now());
    let mut reported = Instant::now();
    loop {
        tokio::select! {
            out = &mut task => return Some(out),
            () = tokio::time::sleep(stall / 30) => {}
        }
        let now = received.bytes.load(Ordering::Relaxed);
        if now != last {
            (last, changed) = (now, Instant::now());
        } else if changed.elapsed() >= stall {
            return None;
        }
        if reported.elapsed() >= REPORT {
            reported = Instant::now();
            let total_mb = received.total.load(Ordering::Relaxed) / 1_000_000;
            info!(file, mb = now / 1_000_000, total_mb, "downloading");
        }
    }
}

/// Whether trying again cannot help: the Hub refused the request itself.
fn is_final(e: &ApiError) -> bool {
    match e {
        ApiError::RequestError(e) => e
            .status()
            .is_some_and(|s| s.is_client_error() && !matches!(s.as_u16(), 408 | 429)),
        _ => false,
    }
}

/// A Hub client configured from the environment.
fn api() -> std::result::Result<Api, ApiError> {
    ApiBuilder::from_env()
        .with_progress(false)
        .with_max_files(PARALLEL)
        .build()
}

/// Downloads `file` into the cache, resuming after dropped or stalled connections.
async fn download(repo: &hf_hub::Repo, file: &str) -> Result<PathBuf> {
    let mut failures = 0;
    loop {
        let received = Received::default();
        // hf-hub leaves its part downloads running when a call fails or is dropped; they
        // end with the runtime they run on.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let (repo, name, progress) = (repo.clone(), file.to_owned(), received.clone());
        let task = runtime.spawn(async move {
            api()?
                .repo(repo)
                .download_with_progress(&name, progress)
                .await
        });
        let started = Instant::now();
        let outcome = watch(task, &received, STALL, file).await;
        runtime.shutdown_background();
        let reason = match outcome {
            Some(Ok(Ok(path))) => return Ok(path),
            Some(Ok(Err(e))) if is_final(&e) => return Err(Error::Hub(format!("{file}: {e}"))),
            Some(Ok(Err(e))) => e.to_string(),
            Some(Err(e)) => e.to_string(),
            None => format!("no data for {} s", STALL.as_secs()),
        };
        // An attempt that ran longer than a stall was getting data.
        failures = if started.elapsed() > STALL * 2 {
            1
        } else {
            failures + 1
        };
        if failures >= ATTEMPTS {
            return Err(Error::Hub(format!("{file}: {reason}")));
        }
        warn!(file, reason, "download interrupted, resuming");
        tokio::time::sleep(Duration::from_secs(1 << failures)).await;
    }
}

/// Whether a repository file is needed to serve the model.
pub fn wanted(file: &str) -> bool {
    let name = file.rsplit('/').next().unwrap_or(file);
    name.ends_with(".safetensors")
        || matches!(
            name,
            "config.json"
                | "generation_config.json"
                | "model.safetensors.index.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "tiktoken.model"
                | "special_tokens_map.json"
                | "chat_template.jinja"
        )
}

/// Whether `dir` holds everything needed to serve a model: its config, every weight
/// shard, and a tokenizer.
fn complete(dir: &Path) -> bool {
    let has = |name: &str| dir.join(name).is_file();
    let weights = match std::fs::read(dir.join("model.safetensors.index.json")) {
        Ok(index) => shards(&index).is_some_and(|s| !s.is_empty() && s.iter().all(|f| has(f))),
        Err(_) => has("model.safetensors"),
    };
    has("config.json")
        && weights
        && has("tokenizer_config.json")
        && (has("tokenizer.json") || has("tiktoken.model"))
}

/// The shard files named by a `model.safetensors.index.json`.
fn shards(index: &[u8]) -> Option<BTreeSet<String>> {
    let index: serde_json::Value = serde_json::from_slice(index).ok()?;
    index
        .get("weight_map")?
        .as_object()?
        .values()
        .map(|file| file.as_str().map(str::to_owned))
        .collect()
}

/// The snapshot directory of a repository in the cache, if it holds a complete model.
fn cached(cache: &hf_hub::CacheRepo) -> Option<PathBuf> {
    let dir = cache.get("config.json")?.parent()?.to_path_buf();
    complete(&dir).then_some(dir)
}

/// Returns `model` if it is a local directory; otherwise the snapshot directory of the
/// Hub repository `model` (`owner/name`, optionally `@revision`) in the Hugging Face
/// cache. A complete snapshot is used without asking the Hub, so a cached model starts
/// offline and does not pick up changes to the repository; anything else is downloaded.
/// Honors `HF_HOME` and `HF_TOKEN`.
pub async fn resolve(model: &str) -> Result<PathBuf> {
    let local = Path::new(model);
    if local.is_dir() {
        return Ok(local.to_path_buf());
    }
    let (repo_id, revision) = match model.split_once('@') {
        Some((r, rev)) => (r, rev.to_owned()),
        None => (model, "main".to_owned()),
    };
    if repo_id.split('/').count() != 2 {
        return Err(Error::Hub(format!(
            "{model:?} is neither a directory nor owner/name"
        )));
    }
    let repo = hf_hub::Repo::with_revision(repo_id.to_owned(), hf_hub::RepoType::Model, revision);
    let cache = hf_hub::Cache::from_env().repo(repo.clone());
    if let Some(dir) = cached(&cache) {
        info!(repo = repo_id, dir = %dir.display(), "using cached model");
        return Ok(dir);
    }
    let api = api().map_err(|e| Error::Hub(e.to_string()))?;
    let info = api
        .repo(repo.clone())
        .info()
        .await
        .map_err(|e| Error::Hub(e.to_string()))?;
    let files: Vec<_> = info
        .siblings
        .iter()
        .map(|s| s.rfilename.as_str())
        .filter(|f| wanted(f))
        .collect();
    info!(repo = repo_id, sha = %info.sha, files = files.len(), "fetching model");
    let mut dir = None;
    for file in files {
        let path = match cache.get(file) {
            Some(path) => path,
            None => download(&repo, file).await?,
        };
        if file == "config.json" {
            dir = path.parent().map(Path::to_path_buf);
        }
    }
    dir.ok_or_else(|| Error::Hub(format!("{repo_id} has no config.json")))
}
