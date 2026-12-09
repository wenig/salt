//! `GET /health`.

use std::sync::Arc;

use axum::{Router, routing::get};

use super::AppState;

/// The health route.
pub fn router() -> Router<Arc<AppState>> {
    Router::new().route("/health", get(health))
}

/// Answers once the model is loaded (the server only listens after that).
async fn health() -> &'static str {
    "ok"
}
