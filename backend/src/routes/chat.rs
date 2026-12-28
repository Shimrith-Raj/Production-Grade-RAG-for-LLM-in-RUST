use crate::models::{ChatRequest, ChatResponse, RetrieveRequest, RetrieveResponse, StageTiming};
use crate::routes::{extract_byok_config, extract_qdrant_override, validate_request_overrides};
use crate::services::orchestrator::{elapsed_ms, PreparedChatOutcome, SYSTEM_PROMPT};
use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::Json;
use futures_util::stream::{self, Stream};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::time::Instant;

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
    if let Err(msg) = validate_request_overrides(
        None,
        qdrant_override.as_ref(),
        state.config.allow_private_override_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))));
    }

    let (chunks, trace) = state
        .orchestrator
        .retrieve_with_options(
            query,
            top_k,
            &req.doc_ids,
            &req.retrieval_options,
            qdrant_override.as_ref(),
        )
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
    if let Err(msg) = validate_request_overrides(
        Some(&byok),
        qdrant_override.as_ref(),
        state.config.allow_private_override_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))));
    }

    let response = state
        .orchestrator
        .chat(
            query,
            &req.history,
            top_k,
            &req.doc_ids,
            &req.orchestrator_mode,
            &req.retrieval_options,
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

/// True end-to-end SSE streaming endpoint (`POST /api/chat/stream`).
/// Immediately emits `event: trace` once retrieval finishes, then streams `event: delta` tokens.
pub async fn chat_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, (StatusCode, Json<Value>)> {
    let query = req.query.trim().to_string();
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

    let wall_start = Instant::now();
    let top_k = req.top_k.unwrap_or(state.config.default_top_k);
    let qdrant_override = extract_qdrant_override(&headers);
    if let Err(msg) = validate_request_overrides(
        Some(&byok),
        qdrant_override.as_ref(),
        state.config.allow_private_override_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))));
    }

    let outcome = state
        .orchestrator
        .prepare_chat_context(
            &query,
            &req.history,
            top_k,
            &req.doc_ids,
            &req.orchestrator_mode,
            &req.retrieval_options,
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

    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(64);
    let provider = byok.provider.clone();
    let model = byok.model.clone();

    match outcome {
        PreparedChatOutcome::DirectAnswer { answer, trace } => {
            tokio::spawn(async move {
                let trace_json = json!({
                    "provider": provider,
                    "model": model,
                    "trace": trace,
                });
                let _ = tx.send(Event::default().event("trace").data(trace_json.to_string())).await;
                let _ = tx.send(Event::default().event("delta").data(json!({ "token": answer }).to_string())).await;
                let _ = tx.send(Event::default().event("done").data(json!({ "total_duration_ms": elapsed_ms(wall_start), "generation_ms": 0.0 }).to_string())).await;
            });
        }
        PreparedChatOutcome::ReadyToStream {
            context_block,
            mut trace,
            ..
        } => {
            let mut llm_rx = state.orchestrator.llm_client().generate_grounded_answer_stream(
                byok,
                SYSTEM_PROMPT.to_string(),
                req.history,
                query,
                context_block,
            );
            tokio::spawn(async move {
                let trace_json = json!({
                    "provider": provider,
                    "model": model,
                    "trace": trace,
                });
                let _ = tx.send(Event::default().event("trace").data(trace_json.to_string())).await;

                let t_gen = Instant::now();
                while let Some(item) = llm_rx.recv().await {
                    match item {
                        Ok(token) => {
                            let ev = Event::default()
                                .event("delta")
                                .data(json!({ "token": token }).to_string());
                            if tx.send(ev).await.is_err() {
                                return;
                            }
                        }
                        Err(err) => {
                            let ev = Event::default()
                                .event("error")
                                .data(json!({ "error": err.to_string() }).to_string());
                            let _ = tx.send(ev).await;
                            return;
                        }
                    }
                }
                let gen_ms = elapsed_ms(t_gen);
                trace.timings.push(StageTiming {
                    stage: "LLM Generation".to_string(),
                    duration_ms: gen_ms,
                });
                trace.total_duration_ms = elapsed_ms(wall_start);
                let _ = tx
                    .send(
                        Event::default()
                            .event("done")
                            .data(json!({ "trace": trace, "generation_ms": gen_ms, "total_duration_ms": trace.total_duration_ms }).to_string()),
                    )
                    .await;
            });
        }
    }

    let sse_stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|ev| (Ok::<Event, Infallible>(ev), rx))
    });

    Ok(Sse::new(sse_stream).keep_alive(KeepAlive::default()))
}
