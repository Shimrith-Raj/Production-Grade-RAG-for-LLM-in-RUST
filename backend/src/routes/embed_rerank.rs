use crate::models::{EmbedRequest, EmbedResponse, RerankItem, RerankRequest, RerankResponse, SparseVectorJson};
use crate::services::embedding::DENSE_MODEL_NAME;
use crate::services::reranker::RERANK_MODEL_NAME;
use crate::services::sparse::encode_document_sparse;
use crate::state::AppState;
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde_json::{json, Value};
use std::time::Instant;

pub async fn embed_texts(
    State(state): State<AppState>,
    Json(req): Json<EmbedRequest>,
) -> Result<Json<EmbedResponse>, (StatusCode, Json<Value>)> {
    if req.texts.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "texts must not be empty" })),
        ));
    }
    let start = Instant::now();

    let dense_vectors = if req.include_dense {
        Some(
            state
                .embeddings
                .embed_batch(req.texts.clone(), Some(64))
                .await
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": e.to_string() })),
                    )
                })?,
        )
    } else {
        None
    };

    let sparse_vectors = if req.include_sparse {
        Some(
            req.texts
                .iter()
                .map(|t| {
                    let s = encode_document_sparse(t);
                    SparseVectorJson {
                        indices: s.indices,
                        values: s.values,
                    }
                })
                .collect(),
        )
    } else {
        None
    };

    Ok(Json(EmbedResponse {
        dense_model: DENSE_MODEL_NAME.to_string(),
        sparse_model: "rust-bm25-idf".to_string(),
        dense_vectors,
        sparse_vectors,
        duration_ms: (start.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
    }))
}

pub async fn rerank_documents(
    State(state): State<AppState>,
    Json(req): Json<RerankRequest>,
) -> Result<Json<RerankResponse>, (StatusCode, Json<Value>)> {
    if req.query.trim().is_empty() || req.documents.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "query and documents must not be empty" })),
        ));
    }
    let start = Instant::now();
    let ranked = state
        .reranker
        .rerank(req.query, req.documents.clone(), req.top_k)
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?;

    let results = ranked
        .into_iter()
        .map(|r| RerankItem {
            index: r.index,
            score: r.score,
            document: req.documents.get(r.index).cloned().unwrap_or_default(),
        })
        .collect();

    Ok(Json(RerankResponse {
        model: RERANK_MODEL_NAME.to_string(),
        results,
        duration_ms: (start.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
    }))
}
