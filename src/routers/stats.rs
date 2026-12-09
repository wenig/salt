//! `GET /stats`.

use std::sync::Arc;

use axum::{Json, Router, extract::State, routing::get};

use super::AppState;
use crate::engine::stats::Stats;

/// The stats route.
pub fn router() -> Router<Arc<AppState>> {
    Router::new().route("/stats", get(stats))
}

/// The average speeds since the server started.
async fn stats(State(state): State<Arc<AppState>>) -> Json<Stats> {
    Json(state.engine.stats())
}
