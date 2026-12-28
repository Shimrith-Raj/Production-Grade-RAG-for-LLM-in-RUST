use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentInfo {
    pub doc_id: String,
    pub filename: String,
    pub pages: usize,
    pub sections: usize,
    pub chunks: usize,
    pub file_size_bytes: u64,
    pub ingested_at: String,
    pub llm_enriched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Pending,
    Extracting,
    Chunking,
    Enriching,
    Embedding,
    Storing,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionJob {
    pub job_id: String,
    pub doc_id: String,
    pub filename: String,
    pub status: JobStatus,
    pub stage_label: String,
    pub progress_pct: u8,
    pub pages_total: usize,
    pub pages_processed: usize,
    pub sections_detected: usize,
    pub chunks_created: usize,
    pub chunks_stored: usize,
    pub error: Option<String>,
    pub document: Option<DocumentInfo>,
    pub started_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_name: String,
    pub text: String,
    pub section_title: String,
    pub page_number: usize,
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub prev_chunk_id: Option<String>,
    pub next_chunk_id: Option<String>,
    pub word_count: usize,
    pub keywords: Vec<String>,
    pub llm_summary: Option<String>,
    pub llm_tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub citation_index: usize,
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_name: String,
    pub text: String,
    pub section_title: String,
    pub page_number: usize,
    pub chunk_index: usize,
    pub origin: String, // "rrf" or "adjacent"
    pub rrf_score: Option<f32>,
    pub rerank_score: f32,
    pub normalized_score: f32, // 0..100 for UI display
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTiming {
    pub stage: String,
    pub duration_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalOptions {
    #[serde(default = "default_search_mode")]
    pub search_mode: String, // "hybrid" | "dense" | "sparse"
    #[serde(default = "default_true")]
    pub enable_adjacent: bool,
    #[serde(default = "default_true")]
    pub enable_rerank: bool,
    #[serde(default)]
    pub min_rerank_score: f32, // 0.0..=100.0 normalized threshold
}

fn default_search_mode() -> String {
    "hybrid".to_string()
}

impl Default for RetrievalOptions {
    fn default() -> Self {
        Self {
            search_mode: default_search_mode(),
            enable_adjacent: true,
            enable_rerank: true,
            min_rerank_score: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineTrace {
    pub query: String,
    pub tool_query: Option<String>,
    pub tool_invoked: bool,
    pub orchestrator_mode: String,
    pub search_mode: String,
    pub adjacent_enabled: bool,
    pub rerank_enabled: bool,
    pub min_rerank_score: f32,
    pub filtered_out_count: usize,
    pub abstained: bool,
    pub dense_model: String,
    pub sparse_model: String,
    pub rerank_model: String,
    pub top_k: usize,
    pub rrf_candidates_count: usize,
    pub adjacent_added_count: usize,
    pub total_reranked_input: usize,
    pub final_chunks_count: usize,
    pub timings: Vec<StageTiming>,
    pub total_duration_ms: f64,
    pub chunks: Vec<RetrievedChunk>,
    pub rrf_preview: Vec<RetrievedChunkSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunkSummary {
    pub chunk_id: String,
    pub doc_name: String,
    pub section_title: String,
    pub page_number: usize,
    pub origin: String,
    pub rrf_score: Option<f32>,
    pub preview: String,
}

#[derive(Debug, Clone)]
pub struct ByokConfig {
    pub provider: String,
    pub api_key: Option<String>,
    pub model: String,
    pub base_url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct QdrantOverride {
    pub url: Option<String>,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    pub query: String,
    #[serde(default)]
    pub history: Vec<ChatMessageInput>,
    pub top_k: Option<usize>,
    #[serde(default)]
    pub doc_ids: Vec<String>,
    #[serde(default = "default_orchestrator_mode")]
    pub orchestrator_mode: String, // "agentic" or "always_retrieve"
    #[serde(default)]
    pub retrieval_options: RetrievalOptions,
}

fn default_orchestrator_mode() -> String {
    "agentic".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResponse {
    pub answer: String,
    pub provider: String,
    pub model: String,
    pub citations: Vec<RetrievedChunk>,
    pub trace: PipelineTrace,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RetrieveRequest {
    pub query: String,
    pub top_k: Option<usize>,
    #[serde(default)]
    pub doc_ids: Vec<String>,
    #[serde(default)]
    pub retrieval_options: RetrievalOptions,
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrieveResponse {
    pub query: String,
    pub chunks: Vec<RetrievedChunk>,
    pub trace: PipelineTrace,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbedRequest {
    pub texts: Vec<String>,
    #[serde(default = "default_true")]
    pub include_dense: bool,
    #[serde(default = "default_true")]
    pub include_sparse: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct SparseVectorJson {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbedResponse {
    pub dense_model: String,
    pub sparse_model: String,
    pub dense_vectors: Option<Vec<Vec<f32>>>,
    pub sparse_vectors: Option<Vec<SparseVectorJson>>,
    pub duration_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    pub query: String,
    pub documents: Vec<String>,
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankItem {
    pub index: usize,
    pub score: f32,
    pub document: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankResponse {
    pub model: String,
    pub results: Vec<RerankItem>,
    pub duration_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub backend: String,
    pub qdrant_connected: bool,
    pub qdrant_mode: String,
    pub qdrant_url: String,
    pub collection: String,
    pub points_count: u64,
    pub documents_count: usize,
    pub dense_model: String,
    pub sparse_model: String,
    pub rerank_model: String,
}
