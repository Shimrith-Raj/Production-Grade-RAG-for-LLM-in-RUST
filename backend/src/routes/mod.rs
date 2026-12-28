pub mod chat;
pub mod documents;
pub mod embed_rerank;
pub mod health;

use crate::models::{ByokConfig, QdrantOverride};
use crate::services::llm_provider::LlmProviderClient;
use axum::http::HeaderMap;

pub fn extract_header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn extract_byok_config(headers: &HeaderMap) -> ByokConfig {
    let provider = extract_header_str(headers, "x-llm-provider")
        .unwrap_or_else(|| "openai".to_string())
        .to_lowercase();
    let api_key = extract_header_str(headers, "x-llm-api-key");
    let model = extract_header_str(headers, "x-llm-model")
        .unwrap_or_else(|| LlmProviderClient::default_model(&provider).to_string());
    let base_url = extract_header_str(headers, "x-llm-base-url");

    ByokConfig {
        provider,
        api_key,
        model,
        base_url,
    }
}

pub fn extract_qdrant_override(headers: &HeaderMap) -> Option<QdrantOverride> {
    let url = extract_header_str(headers, "x-qdrant-url");
    let api_key = extract_header_str(headers, "x-qdrant-api-key");
    if url.is_some() || api_key.is_some() {
        Some(QdrantOverride { url, api_key })
    } else {
        None
    }
}
