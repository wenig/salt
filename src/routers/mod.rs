//! The axum routers of the OpenAI-compatible API.

pub mod chat;
pub mod error;
pub mod health;
pub mod models;
pub mod shape;
pub mod stats;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use axum::Router;

use crate::engine::Engine;
use crate::grammar::Grammars;
use crate::models::{ChatTokenizer, GenerationDefaults};

/// State shared by all handlers.
pub struct AppState {
    /// The inference thread.
    pub engine: Engine,
    /// Tokenizer and chat protocol of the served model.
    pub tokenizer: Arc<dyn ChatTokenizer>,
    /// Compiler for the grammars that answers must follow.
    pub grammars: Grammars,
    /// The name clients use for the model.
    pub model_id: String,
    /// Sampling defaults of the model.
    pub defaults: GenerationDefaults,
    /// `max_tokens` when a request gives none.
    pub default_max_tokens: usize,
    /// Unix time the server started (the model's `created`).
    pub started: u64,
}

/// All routes.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .merge(health::router())
        .merge(models::router())
        .merge(chat::router())
        .merge(stats::router())
        .with_state(state)
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
