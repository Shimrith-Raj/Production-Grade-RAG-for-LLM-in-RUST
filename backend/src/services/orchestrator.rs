use crate::models::{
    ByokConfig, ChatMessageInput, ChatResponse, PipelineTrace, QdrantOverride, RetrievedChunk,
    StageTiming,
};
use crate::services::embedding::{EmbeddingService, DENSE_MODEL_NAME};
use crate::services::llm_provider::{LlmProviderClient, ToolDecision};
use crate::services::reranker::{RerankerService, RERANK_MODEL_NAME};
use crate::services::sparse::encode_query_sparse;
use crate::services::vector_store::VectorStoreService;
use anyhow::Result;
use std::time::Instant;
use tracing::warn;

const SYSTEM_PROMPT: &str = "You are VectorForge RAG, a precise production-grade policy and document assistant. \
When answering questions about the uploaded documents or policies, use the `search_knowledge_base` tool first. \
Always ground your answer strictly in the retrieved context and cite sources inline using bracketed numbers like [1], [2]. \
If the retrieved context does not contain enough information, state that clearly instead of guessing.";

#[derive(Clone)]
pub struct OrchestratorService {
    embeddings: EmbeddingService,
    reranker: RerankerService,
    vector_store: VectorStoreService,
    llm: LlmProviderClient,
}

impl OrchestratorService {
    pub fn new(
        embeddings: EmbeddingService,
        reranker: RerankerService,
        vector_store: VectorStoreService,
        llm: LlmProviderClient,
    ) -> Self {
        Self {
            embeddings,
            reranker,
            vector_store,
            llm,
        }
    }

    /// Execute the full retrieval pipeline matching the architecture diagram:
    /// Query -> Dense (BGE) + Sparse (BM25/TF-IDF) -> Qdrant Hybrid RRF (Top k*2)
    ///       -> Query Adjacent Chunks -> Reranking (BAAI/bge-reranker-base) -> Top k + JSON Metadata
    pub async fn retrieve_only(
        &self,
        query: &str,
        top_k: usize,
        doc_ids: &[String],
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<(Vec<RetrievedChunk>, PipelineTrace)> {
        let total_start = Instant::now();
        let mut timings = Vec::new();
        let safe_top_k = top_k.clamp(1, 20);

        // 1. Dense + Sparse Query Embedding
        let t_embed = Instant::now();
        let sparse_query = encode_query_sparse(query);
        let dense_vecs = self
            .embeddings
            .embed_batch(vec![query.to_string()], Some(1))
            .await?;
        let dense_query = dense_vecs
            .into_iter()
            .next()
            .unwrap_or_else(|| vec![0.0; 384]);
        timings.push(StageTiming {
            stage: "Dense + Sparse Embed".to_string(),
            duration_ms: elapsed_ms(t_embed),
        });

        // 2. Qdrant Hybrid Search + RRF Fusion (Top k * 2)
        let t_rrf = Instant::now();
        let rrf_hits = self
            .vector_store
            .hybrid_search_rrf(dense_query, sparse_query, safe_top_k, doc_ids, qdrant_override)
            .await?;
        timings.push(StageTiming {
            stage: "Qdrant Hybrid RRF".to_string(),
            duration_ms: elapsed_ms(t_rrf),
        });

        let rrf_candidates_count = rrf_hits.len();
        let rrf_preview = rrf_hits.iter().map(|c| c.to_summary()).collect();

        // 3. Query Adjacent Chunks (prev/next neighbors)
        let t_adj = Instant::now();
        let adjacent_hits = self
            .vector_store
            .fetch_adjacent_chunks(&rrf_hits, qdrant_override)
            .await?;
        timings.push(StageTiming {
            stage: "Adjacent Expansion".to_string(),
            duration_ms: elapsed_ms(t_adj),
        });

        let adjacent_added_count = adjacent_hits.len();
        let mut combined = rrf_hits;
        combined.extend(adjacent_hits);
        let total_reranked_input = combined.len();

        // 4. Cross-Encoder Reranking (`BAAI/bge-reranker-base`) -> Top k
        let t_rerank = Instant::now();
        let docs_for_rerank: Vec<String> = combined.iter().map(|c| c.text.clone()).collect();
        let reranked = if !docs_for_rerank.is_empty() {
            self.reranker
                .rerank(query.to_string(), docs_for_rerank, Some(safe_top_k))
                .await?
        } else {
            Vec::new()
        };
        timings.push(StageTiming {
            stage: "BGE Reranker".to_string(),
            duration_ms: elapsed_ms(t_rerank),
        });

        let final_chunks: Vec<RetrievedChunk> = reranked
            .into_iter()
            .enumerate()
            .filter_map(|(rank, item)| {
                let candidate = combined.get(item.index)?;
                let normalized = normalize_logit_score(item.score);
                Some(RetrievedChunk {
                    citation_index: rank + 1,
                    chunk_id: candidate.chunk_id.clone(),
                    doc_id: candidate.doc_id.clone(),
                    doc_name: candidate.doc_name.clone(),
                    text: candidate.text.clone(),
                    section_title: candidate.section_title.clone(),
                    page_number: candidate.page_number,
                    chunk_index: candidate.chunk_index,
                    origin: candidate.origin.clone(),
                    rrf_score: candidate.rrf_score,
                    rerank_score: item.score,
                    normalized_score: normalized,
                    metadata: candidate.metadata.clone(),
                })
            })
            .collect();

        let trace = PipelineTrace {
            query: query.to_string(),
            tool_query: None,
            tool_invoked: false,
            orchestrator_mode: "retrieval_only".to_string(),
            dense_model: DENSE_MODEL_NAME.to_string(),
            sparse_model: "rust-bm25-idf".to_string(),
            rerank_model: RERANK_MODEL_NAME.to_string(),
            top_k: safe_top_k,
            rrf_candidates_count,
            adjacent_added_count,
            total_reranked_input,
            final_chunks_count: final_chunks.len(),
            timings,
            total_duration_ms: elapsed_ms(total_start),
            chunks: final_chunks.clone(),
            rrf_preview,
        };

        Ok((final_chunks, trace))
    }

    /// Run the Orchestrator + Tool Plugin + BYOK LLM end-to-end.
    pub async fn chat(
        &self,
        user_query: &str,
        history: &[ChatMessageInput],
        top_k: usize,
        doc_ids: &[String],
        orchestrator_mode: &str,
        byok: &ByokConfig,
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<ChatResponse> {
        let wall_start = Instant::now();
        let effective_mode = if orchestrator_mode == "always_retrieve" {
            "always_retrieve"
        } else {
            "agentic"
        };

        let (tool_invoked, tool_query, search_query) = if effective_mode == "agentic" {
            match self
                .llm
                .decide_tool_call(byok, SYSTEM_PROMPT, history, user_query)
                .await
            {
                Ok(ToolDecision::CallSearch { query }) => (true, Some(query.clone()), query),
                Ok(ToolDecision::DirectAnswer { text }) => {
                    // For greeting/meta questions the model may reply directly without searching
                    let empty_trace = PipelineTrace {
                        query: user_query.to_string(),
                        tool_query: None,
                        tool_invoked: false,
                        orchestrator_mode: effective_mode.to_string(),
                        dense_model: DENSE_MODEL_NAME.to_string(),
                        sparse_model: "rust-bm25-idf".to_string(),
                        rerank_model: RERANK_MODEL_NAME.to_string(),
                        top_k,
                        rrf_candidates_count: 0,
                        adjacent_added_count: 0,
                        total_reranked_input: 0,
                        final_chunks_count: 0,
                        timings: vec![StageTiming {
                            stage: "LLM Direct Reply".to_string(),
                            duration_ms: elapsed_ms(wall_start),
                        }],
                        total_duration_ms: elapsed_ms(wall_start),
                        chunks: Vec::new(),
                        rrf_preview: Vec::new(),
                    };
                    return Ok(ChatResponse {
                        answer: text,
                        provider: byok.provider.clone(),
                        model: byok.model.clone(),
                        citations: Vec::new(),
                        trace: empty_trace,
                    });
                }
                Err(err) => {
                    warn!(error = %err, "Agentic tool decision failed; falling back to direct retrieval");
                    (true, Some(user_query.to_string()), user_query.to_string())
                }
            }
        } else {
            (true, Some(user_query.to_string()), user_query.to_string())
        };

        let (chunks, mut trace) = self
            .retrieve_only(&search_query, top_k, doc_ids, qdrant_override)
            .await?;

        trace.query = user_query.to_string();
        trace.tool_query = tool_query;
        trace.tool_invoked = tool_invoked;
        trace.orchestrator_mode = effective_mode.to_string();

        let context_block = if chunks.is_empty() {
            "No relevant chunks were found in the indexed documents.".to_string()
        } else {
            chunks
                .iter()
                .map(|c| {
                    format!(
                        "[{}] Source: {} | Section: {} | Page: {} | Origin: {} | Rerank Score: {:.2}\n{}",
                        c.citation_index,
                        c.doc_name,
                        c.section_title,
                        c.page_number,
                        c.origin,
                        c.rerank_score,
                        c.text
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n---\n\n")
        };

        let t_gen = Instant::now();
        let answer = self
            .llm
            .generate_grounded_answer(byok, SYSTEM_PROMPT, history, user_query, &context_block)
            .await?;
        trace.timings.push(StageTiming {
            stage: "LLM Generation".to_string(),
            duration_ms: elapsed_ms(t_gen),
        });
        trace.total_duration_ms = elapsed_ms(wall_start);

        Ok(ChatResponse {
            answer,
            provider: byok.provider.clone(),
            model: byok.model.clone(),
            citations: chunks,
            trace,
        })
    }
}

#[inline]
fn elapsed_ms(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 10000.0).round() / 10.0
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Map a cross-encoder logit score `x ∈ ℝ` smoothly onto `[0.0, 100.0]` via sigmoid,
/// rounded to 1 decimal place for UI display.
pub fn normalize_logit_score(logit: f32) -> f32 {
    let raw = sigmoid(logit) * 100.0;
    (raw * 10.0).round() / 10.0
}

/// Exact Reciprocal Rank Fusion (RRF) formula:
/// `RRF(d) = Σ_{r ∈ ranks} 1 / (k + r)` for 1-indexed ranks `r ≥ 1` and constant `k > 0`.
pub fn compute_rrf_score(ranks_1_indexed: &[usize], k: f32) -> f32 {
    ranks_1_indexed
        .iter()
        .filter(|&&r| r >= 1)
        .map(|&r| 1.0_f32 / (k + r as f32))
        .sum()
}
