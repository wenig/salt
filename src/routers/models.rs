//! `GET /v1/models`.

use std::sync::Arc;

use axum::{Json, Router, extract::State, routing::get};
use serde_json::{Value, json};

use super::AppState;

/// The model listing route.
pub fn router() -> Router<Arc<AppState>> {
    Router::new().route("/v1/models", get(list))
}

/// Lists the one served model.
async fn list(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": state.started,
            "owned_by": "salt",
        }],
    }))
}
