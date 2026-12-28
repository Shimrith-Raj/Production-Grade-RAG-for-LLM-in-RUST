use crate::models::{DocumentInfo, IngestionJob};
use crate::routes::{extract_byok_config, extract_qdrant_override, validate_request_overrides};
use crate::services::document_parser::is_supported_document;
use crate::state::AppState;
use axum::extract::{Multipart, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde_json::{json, Value};
use uuid::Uuid;

pub async fn list_documents(State(state): State<AppState>) -> Json<Vec<DocumentInfo>> {
    Json(state.vector_store.list_documents().await)
}

pub async fn upload_document(
    State(state): State<AppState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<IngestionJob>), (StatusCode, Json<Value>)> {
    let mut filename = String::new();
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut enrich_with_llm = false;

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("Invalid multipart upload: {}", e) })),
        )
    })? {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            filename = field
                .file_name()
                .unwrap_or("uploaded.pdf")
                .to_string();
            let data = field.bytes().await.map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("Failed to read uploaded file: {}", e) })),
                )
            })?;
            file_bytes = Some(data.to_vec());
        } else if name == "enrich_with_llm" {
            let text = field.text().await.unwrap_or_default();
            enrich_with_llm = text.eq_ignore_ascii_case("true") || text == "1";
        }
    }

    let bytes = file_bytes.ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Missing file field named 'file'." })),
        )
    })?;

    if !is_supported_document(&filename, &bytes) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Unsupported file type. Supported formats: PDF, Markdown (.md/.markdown), TXT (.txt), DOCX (.docx)." })),
        ));
    }

    let byok = if enrich_with_llm {
        Some(extract_byok_config(&headers))
    } else {
        None
    };
    let qdrant_override = extract_qdrant_override(&headers);
    if let Err(msg) = validate_request_overrides(
        byok.as_ref(),
        qdrant_override.as_ref(),
        state.config.allow_private_override_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))));
    }

    let doc_id = Uuid::new_v5(
        &Uuid::NAMESPACE_URL,
        format!("vectorforge://doc/{}", filename).as_bytes(),
    )
    .to_string();

    let job = state.ingestion.create_job(doc_id.clone(), filename.clone()).await;

    state.ingestion.spawn_bytes_ingestion(
        job.job_id.clone(),
        doc_id,
        filename,
        bytes,
        enrich_with_llm,
        byok,
        qdrant_override,
    );

    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub async fn get_job_status(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<IngestionJob>, (StatusCode, Json<Value>)> {
    state
        .ingestion
        .get_job(&job_id)
        .await
        .map(Json)
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": "Ingestion job not found" })),
            )
        })
}

pub async fn delete_document(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(doc_id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let qdrant_override = extract_qdrant_override(&headers);
    if let Err(msg) = validate_request_overrides(
        None,
        qdrant_override.as_ref(),
        state.config.allow_private_override_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))));
    }
    let removed = state
        .vector_store
        .delete_document(&doc_id, qdrant_override.as_ref())
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("Failed to delete document: {}", e) })),
            )
        })?;

    if removed {
        state.orchestrator.invalidate_cache().await;
        Ok(Json(json!({ "deleted": true, "doc_id": doc_id })))
    } else {
        Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Document not found" })),
        ))
    }
}
