//! The API server: loads one model and serves it until stopped.

#[cfg(test)]
mod tests;

use std::io::Read;
use std::net::SocketAddr;
use std::sync::Arc;

use clap::Args;
use tokio::sync::oneshot;
use tracing::info;

use crate::engine::Engine;
use crate::grammar::Grammars;
use crate::models::LoadOptions;
use crate::routers::AppState;
use crate::{hub, models, routers};

/// The port the server listens on unless told otherwise.
pub const DEFAULT_PORT: u16 = 8080;

/// Options of the server.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Hugging Face repo (`owner/name[@revision]`) or local model directory.
    #[arg(
        long,
        env = "SALT_MODEL",
        default_value = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    )]
    pub model: String,
    /// Address to listen on.
    #[arg(long, env = "SALT_HOST", default_value = "127.0.0.1")]
    pub host: String,
    /// Port to listen on.
    #[arg(long, env = "SALT_PORT", default_value_t = DEFAULT_PORT)]
    pub port: u16,
    /// Model name reported to clients (defaults to `--model`).
    #[arg(long)]
    pub served_name: Option<String>,
    /// `max_tokens` for requests that give none.
    #[arg(long, default_value_t = 8192)]
    pub default_max_tokens: usize,
    /// Decode without the model's draft head (MTP).
    #[arg(long)]
    pub no_mtp: bool,
    /// Memory for the states of past prompts, in GB (0 turns reuse off).
    #[arg(long, default_value_t = 4.0)]
    pub prompt_cache_gb: f64,
    /// Exit when standard input closes. The menu bar app holds the other end, so the
    /// server never outlives it, even if the app crashes.
    #[arg(long, hide = true)]
    pub exit_with_stdin: bool,
}

/// Serves until Ctrl-C, or until standard input closes if `args` ask for that.
pub async fn run(args: ServeArgs) -> anyhow::Result<()> {
    if !args.exit_with_stdin {
        return serve(args).await;
    }
    let closed = closed(std::io::stdin())?;
    tokio::select! {
        result = serve(args) => result,
        _ = closed => {
            info!("the app that started this server is gone, exiting");
            Ok(())
        }
    }
}

/// Resolves and loads the model, then serves the API until Ctrl-C.
async fn serve(args: ServeArgs) -> anyhow::Result<()> {
    let dir = hub::resolve(&args.model).await?;
    info!(dir = %dir.display(), "model files ready");
    let tokenizer = models::load_tokenizer(&dir)?;
    let grammars = Grammars::new(tokenizer.as_ref())?;
    let defaults = models::read_generation_defaults(&dir);
    let engine = Engine::start(
        dir,
        LoadOptions {
            speculative: !args.no_mtp,
        },
        (args.prompt_cache_gb * 1e9) as usize,
    )
    .await?;
    let state = Arc::new(AppState {
        engine,
        tokenizer,
        grammars,
        model_id: args.served_name.unwrap_or_else(|| args.model.clone()),
        defaults,
        default_max_tokens: args.default_max_tokens,
        started: routers::unix_now(),
    });
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, "listening");
    axum::serve(listener, routers::router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            info!("shutting down");
        })
        .await?;
    Ok(())
}

/// Resolves once `input` reaches its end or fails; what it delivers is ignored.
///
/// Reads on a plain thread: a blocked read on a tokio thread would keep the runtime from
/// shutting down.
fn closed(mut input: impl Read + Send + 'static) -> std::io::Result<oneshot::Receiver<()>> {
    let (tx, rx) = oneshot::channel();
    std::thread::Builder::new()
        .name("stdin-watch".into())
        .spawn(move || {
            let _ = std::io::copy(&mut input, &mut std::io::sink());
            let _ = tx.send(());
        })?;
    Ok(rx)
}
