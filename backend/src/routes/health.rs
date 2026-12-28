use crate::models::HealthResponse;
use crate::routes::{extract_qdrant_override, validate_request_overrides};
use crate::services::embedding::DENSE_MODEL_NAME;
use crate::services::reranker::RERANK_MODEL_NAME;
use crate::services::vector_store::VectorStoreService;
use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde_json::{json, Value};

pub async fn health_check(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<HealthResponse>, (StatusCode, Json<Value>)> {
    let qdrant_override = extract_qdrant_override(&headers);
    if let Err(msg) = validate_request_overrides(
        None,
        qdrant_override.as_ref(),
        state.config.allow_private_override_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))));
    }
    let (connected, points_count, active_url) = state
        .vector_store
        .health_stats(qdrant_override.as_ref())
        .await;
    let docs_count = state.vector_store.list_documents().await.len();
    let mode = if VectorStoreService::is_cloud_url(&active_url) {
        "cloud".to_string()
    } else {
        "local".to_string()
    };

    Ok(Json(HealthResponse {
        status: if connected { "ok" } else { "degraded" }.to_string(),
        backend: "rust-axum".to_string(),
        qdrant_connected: connected,
        qdrant_mode: mode,
        qdrant_url: active_url,
        collection: state.vector_store.collection_name().to_string(),
        points_count,
        documents_count: docs_count,
        dense_model: DENSE_MODEL_NAME.to_string(),
        sparse_model: "rust-bm25-idf".to_string(),
        rerank_model: RERANK_MODEL_NAME.to_string(),
    }))
}
