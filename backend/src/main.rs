use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderName, HeaderValue, Method};
use axum::routing::{delete, get, post};
use axum::Router;
use std::net::SocketAddr;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::info;
use tracing_subscriber::EnvFilter;
use vectorforge_rag::config::AppConfig;
use vectorforge_rag::routes::{chat, documents, embed_rerank, health};
use vectorforge_rag::state::AppState;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,vectorforge_rag=debug")),
        )
        .init();

    let config = AppConfig::from_env();
    let bind_addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    let cors_origins: Vec<HeaderValue> = config
        .cors_origins
        .iter()
        .filter_map(|o| HeaderValue::from_str(o).ok())
        .collect();

    let state = AppState::new(config)?;

    // Ensure Qdrant collection exists on startup if Qdrant is already reachable
    if let Err(err) = state.vector_store.ensure_collection(None).await {
        tracing::warn!(error = %err, "Qdrant not reachable at boot; will retry per request");
    }

    // Warm up both ONNX models in the background so the first user query incurs zero cold-load delay
    let warmup_embeddings = state.embeddings.clone();
    let warmup_reranker = state.reranker.clone();
    tokio::spawn(async move {
        let t0 = std::time::Instant::now();
        info!("Starting background ONNX model warmup (BAAI/bge-small-en-v1.5 + BAAI/bge-reranker-base)");
        let (e_res, r_res) = tokio::join!(warmup_embeddings.warmup(), warmup_reranker.warmup());
        if let Err(err) = e_res {
            tracing::warn!(error = %err, "Dense embedding warmup failed");
        }
        if let Err(err) = r_res {
            tracing::warn!(error = %err, "Cross-encoder reranker warmup failed");
        }
        info!(elapsed_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0), "Warmup complete");
    });

    let cors = CorsLayer::new()
        .allow_origin(cors_origins)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            HeaderName::from_static("x-llm-api-key"),
            HeaderName::from_static("x-llm-provider"),
            HeaderName::from_static("x-llm-model"),
            HeaderName::from_static("x-llm-base-url"),
            HeaderName::from_static("x-qdrant-url"),
            HeaderName::from_static("x-qdrant-api-key"),
        ]);

    let app = Router::new()
        .route("/api/health", get(health::health_check))
        .route("/api/documents", get(documents::list_documents))
        .route("/api/documents/upload", post(documents::upload_document))
        .route(
            "/api/documents/jobs/{job_id}",
            get(documents::get_job_status),
        )
        .route("/api/documents/{doc_id}", delete(documents::delete_document))
        .route("/api/embed", post(embed_rerank::embed_texts))
        .route("/api/rerank", post(embed_rerank::rerank_documents))
        .route("/api/retrieve", post(chat::retrieve))
        .route("/api/chat", post(chat::chat))
        .route("/api/chat/stream", post(chat::chat_stream))
        .layer(DefaultBodyLimit::max(100 * 1024 * 1024)) // 100 MB PDF limit
        .layer(TraceLayer::new_for_http())
        .layer(cors)
        .with_state(state);

    info!(addr = %bind_addr, "VectorForge RAG Rust backend listening");
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
