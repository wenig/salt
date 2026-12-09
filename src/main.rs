//! salt: an OpenAI-compatible server for Hugging Face models on Apple Silicon,
//! running them with MLX on the Metal GPU, and a menu bar app to switch it on and off.

mod engine;
mod error;
mod grammar;
mod hub;
mod install;
mod models;
mod nn;
mod routers;
mod server;
mod text;
mod ui;

#[cfg(test)]
mod tests;

use std::fs::{File, OpenOptions};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use tracing::error;
use tracing_subscriber::EnvFilter;

use crate::server::ServeArgs;

/// The command line: without a command, it starts the server.
#[derive(Debug, Parser)]
#[command(version, about, args_conflicts_with_subcommands = true)]
struct Cli {
    /// What to run instead of the server.
    #[command(subcommand)]
    command: Option<Command>,
    /// Options of the server.
    #[command(flatten)]
    serve: ServeArgs,
}

/// What to run instead of the server.
#[derive(Debug, Subcommand)]
enum Command {
    /// Show the menu bar app, which starts and stops the server for a model.
    Ui,
    /// Install salt as an app in ~/Applications, to start it from Spotlight.
    Install(install::InstallArgs),
}

/// Runs the server or the menu bar app.
fn main() -> ExitCode {
    let program = std::env::current_exe().ok();
    let in_app = program.as_deref().is_some_and(in_app_bundle);
    // Started from Spotlight or Finder, the app gets no arguments and means the menu.
    let menu = in_app && std::env::args_os().len() <= 1;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let log = (in_app && !std::io::stdout().is_terminal())
        .then(|| open_log(menu))
        .flatten();
    let logger = tracing_subscriber::fmt().with_env_filter(filter);
    match log {
        Some(file) => logger.with_writer(file).with_ansi(false).init(),
        None => logger.init(),
    }
    let cli = if menu {
        Cli {
            command: Some(Command::Ui),
            serve: Cli::parse_from(["salt"]).serve,
        }
    } else {
        Cli::parse()
    };
    let result = match cli.command {
        // AppKit needs the main thread for itself.
        Some(Command::Ui) => ui::run(),
        Some(Command::Install(args)) => install::run(args),
        None => serve(cli.serve),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!(error = %e, "salt failed");
            ExitCode::FAILURE
        }
    }
}

/// Whether `program` is the executable of a macOS app bundle.
fn in_app_bundle(program: &Path) -> bool {
    let dir = program.parent();
    dir.is_some_and(|d| d.ends_with("Contents/MacOS"))
        && dir
            .and_then(|d| d.parent()?.parent()?.extension())
            .is_some_and(|ext| ext == "app")
}

/// Where the app logs, as nobody sees its terminal output.
fn log_path() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("HOME")?).join("Library/Logs/salt.log"))
}

/// Opens the log; the menu starts it afresh, its servers add to it.
fn open_log(fresh: bool) -> Option<File> {
    let path = log_path()?;
    std::fs::create_dir_all(path.parent()?).ok()?;
    let mut options = OpenOptions::new();
    if fresh {
        options.write(true).create(true).truncate(true);
    } else {
        options.append(true).create(true);
    }
    options.open(path).ok()
}

/// Runs the server on a new tokio runtime.
#[tokio::main]
async fn serve(args: ServeArgs) -> anyhow::Result<()> {
    server::run(args).await
}
