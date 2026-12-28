use crate::models::{ChatRequest, ChatResponse, RetrieveRequest, RetrieveResponse};
use crate::routes::{extract_byok_config, extract_qdrant_override};
use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde_json::{json, Value};

pub async fn retrieve(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<RetrieveRequest>,
) -> Result<Json<RetrieveResponse>, (StatusCode, Json<Value>)> {
    let query = req.query.trim();
    if query.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "query must not be empty" })),
        ));
    }

    let top_k = req.top_k.unwrap_or(state.config.default_top_k);
    let qdrant_override = extract_qdrant_override(&headers);

    let (chunks, trace) = state
        .orchestrator
        .retrieve_only(query, top_k, &req.doc_ids, qdrant_override.as_ref())
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("Retrieval failed: {}", e) })),
            )
        })?;

    Ok(Json(RetrieveResponse {
        query: query.to_string(),
        chunks,
        trace,
    }))
}

pub async fn chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, (StatusCode, Json<Value>)> {
    let query = req.query.trim();
    if query.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "query must not be empty" })),
        ));
    }

    let byok = extract_byok_config(&headers);
    if byok.api_key.as_deref().is_none_or(|k| k.trim().is_empty()) {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "error": "No LLM API key provided. Configure your BYOK key in Settings or switch to Retrieval Sandbox mode."
            })),
        ));
    }

    let top_k = req.top_k.unwrap_or(state.config.default_top_k);
    let qdrant_override = extract_qdrant_override(&headers);

    let response = state
        .orchestrator
        .chat(
            query,
            &req.history,
            top_k,
            &req.doc_ids,
            &req.orchestrator_mode,
            &byok,
            qdrant_override.as_ref(),
        )
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("{}", e) })),
            )
        })?;

    Ok(Json(response))
}
