use crate::models::{
    ByokConfig, ChatMessageInput, ChatResponse, PipelineTrace, QdrantOverride, RetrievedChunk,
    StageTiming,
};
use crate::services::embedding::{EmbeddingService, DENSE_MODEL_NAME};
use crate::services::llm_provider::{LlmProviderClient, ToolDecision};
use crate::services::reranker::{RerankerService, RERANK_MODEL_NAME};
use crate::services::sparse::{encode_query_sparse, tokenize};
use crate::services::vector_store::{CandidateChunk, VectorStoreService};
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;
use tracing::warn;

pub const SYSTEM_PROMPT: &str = "You are VectorForge RAG, a precise production-grade policy and document assistant. \
When answering questions about the uploaded documents or policies, use the `search_knowledge_base` tool first. \
Always ground your answer strictly in the retrieved context and cite sources inline using bracketed numbers like [1], [2]. \
If the retrieved context does not contain enough information, state that clearly instead of guessing.";

/// Maximum characters of chunk body fed into the cross-encoder reranker (~110 tokens).
/// Keeps Transformer self-attention O(L^2) cost low while full text goes to the LLM & UI.
pub const RERANK_PASSAGE_MAX_CHARS: usize = 480;

/// Maximum number of entries retained in the in-memory retrieval cache.
const MAX_CACHE_ENTRIES: usize = 128;

/// Minimum token Jaccard overlap required to reuse a speculatively retrieved result.
const SPECULATIVE_JACCARD_THRESHOLD: f32 = 0.45;

pub type RetrievalCache = Arc<RwLock<HashMap<String, (Vec<RetrievedChunk>, PipelineTrace)>>>;

pub fn new_retrieval_cache() -> RetrievalCache {
    Arc::new(RwLock::new(HashMap::new()))
}

pub enum PreparedChatOutcome {
    DirectAnswer {
        answer: String,
        trace: PipelineTrace,
    },
    ReadyToStream {
        context_block: String,
        citations: Vec<RetrievedChunk>,
        trace: PipelineTrace,
    },
}

#[derive(Clone)]
pub struct OrchestratorService {
    embeddings: EmbeddingService,
    reranker: RerankerService,
    vector_store: VectorStoreService,
    llm: LlmProviderClient,
    cache: RetrievalCache,
}

impl OrchestratorService {
    pub fn new(
        embeddings: EmbeddingService,
        reranker: RerankerService,
        vector_store: VectorStoreService,
        llm: LlmProviderClient,
        cache: RetrievalCache,
    ) -> Self {
        Self {
            embeddings,
            reranker,
            vector_store,
            llm,
            cache,
        }
    }

    pub fn llm_client(&self) -> &LlmProviderClient {
        &self.llm
    }

    pub async fn invalidate_cache(&self) {
        self.cache.write().await.clear();
    }

    fn cache_key(query: &str, top_k: usize, doc_ids: &[String]) -> String {
        let mut sorted_docs: Vec<&str> = doc_ids.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
        sorted_docs.sort_unstable();
        format!(
            "{}|{}|{}",
            query.trim().to_lowercase(),
            top_k,
            sorted_docs.join(",")
        )
    }

    /// Execute the optimized retrieval pipeline matching the architecture diagram:
    /// Query -> Cache lookup -> Dense (BGE) + Sparse (BM25/TF-IDF) -> Qdrant Hybrid RRF (Top k*2)
    ///       -> Targeted Adjacent Chunks (Top 3 RRF seeds) -> Candidate Pruning (<= top_k+5)
    ///       -> Trimmed Cross-Encoder Reranking (BAAI/bge-reranker-base) -> Full Top k + JSON Metadata
    pub async fn retrieve_only(
        &self,
        query: &str,
        top_k: usize,
        doc_ids: &[String],
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<(Vec<RetrievedChunk>, PipelineTrace)> {
        let total_start = Instant::now();
        let safe_top_k = top_k.clamp(1, 20);
        let use_cache = qdrant_override.is_none();
        let key = Self::cache_key(query, safe_top_k, doc_ids);

        if use_cache {
            if let Some((cached_chunks, mut cached_trace)) = self.cache.read().await.get(&key).cloned() {
                cached_trace.timings = vec![StageTiming {
                    stage: "Cache Hit".to_string(),
                    duration_ms: elapsed_ms(total_start),
                }];
                cached_trace.total_duration_ms = elapsed_ms(total_start);
                return Ok((cached_chunks, cached_trace));
            }
        }

        let mut timings = Vec::new();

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

        // 3. Targeted Adjacent Chunks (prev/next neighbors for top 3 RRF hits)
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
        let combined = prune_rerank_candidates(rrf_hits, adjacent_hits, safe_top_k);
        let total_reranked_input = combined.len();

        // 4. Trimmed Cross-Encoder Reranking (`BAAI/bge-reranker-base`) -> Full Top k
        let t_rerank = Instant::now();
        let docs_for_rerank: Vec<String> = combined
            .iter()
            .map(|c| build_rerank_passage(&c.section_title, &c.text, RERANK_PASSAGE_MAX_CHARS))
            .collect();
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

        if use_cache {
            let mut guard = self.cache.write().await;
            if guard.len() >= MAX_CACHE_ENTRIES {
                guard.clear();
            }
            guard.insert(key, (final_chunks.clone(), trace.clone()));
        }

        Ok((final_chunks, trace))
    }

    /// Prepare retrieval context for both buffered (`/api/chat`) and SSE streaming (`/api/chat/stream`).
    /// Uses speculative parallel execution (`tokio::join!`) in `agentic` mode to eliminate
    /// the sequential double LLM round-trip on document queries.
    pub async fn prepare_chat_context(
        &self,
        user_query: &str,
        history: &[ChatMessageInput],
        top_k: usize,
        doc_ids: &[String],
        orchestrator_mode: &str,
        byok: &ByokConfig,
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<PreparedChatOutcome> {
        let wall_start = Instant::now();
        let effective_mode = if orchestrator_mode == "always_retrieve" {
            "always_retrieve"
        } else {
            "agentic"
        };

        let (tool_invoked, tool_query, chunks, mut trace) = if effective_mode == "agentic" {
            if is_trivial_greeting(user_query) {
                match self
                    .llm
                    .decide_tool_call(byok, SYSTEM_PROMPT, history, user_query)
                    .await
                {
                    Ok(ToolDecision::DirectAnswer { text }) => {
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
                        return Ok(PreparedChatOutcome::DirectAnswer {
                            answer: text,
                            trace: empty_trace,
                        });
                    }
                    Ok(ToolDecision::CallSearch { query }) => {
                        let (c, t) = self
                            .retrieve_only(&query, top_k, doc_ids, qdrant_override)
                            .await?;
                        (true, Some(query), c, t)
                    }
                    Err(err) => {
                        warn!(error = %err, "Agentic tool decision failed; falling back to direct retrieval");
                        let (c, t) = self
                            .retrieve_only(user_query, top_k, doc_ids, qdrant_override)
                            .await?;
                        (true, Some(user_query.to_string()), c, t)
                    }
                }
            } else {
                // Run LLM tool-routing decision and retrieval CONCURRENTLY
                let (decision_res, speculative_res) = tokio::join!(
                    self.llm.decide_tool_call(byok, SYSTEM_PROMPT, history, user_query),
                    self.retrieve_only(user_query, top_k, doc_ids, qdrant_override)
                );

                match decision_res {
                    Ok(ToolDecision::DirectAnswer { text }) => {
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
                        return Ok(PreparedChatOutcome::DirectAnswer {
                            answer: text,
                            trace: empty_trace,
                        });
                    }
                    Ok(ToolDecision::CallSearch { query }) => {
                        let overlap = query_token_jaccard(user_query, &query);
                        if overlap >= SPECULATIVE_JACCARD_THRESHOLD {
                            if let Ok((c, mut t)) = speculative_res {
                                t.timings.insert(
                                    0,
                                    StageTiming {
                                        stage: "Speculative Parallel".to_string(),
                                        duration_ms: elapsed_ms(wall_start),
                                    },
                                );
                                (true, Some(query), c, t)
                            } else {
                                let (c, t) = self
                                    .retrieve_only(&query, top_k, doc_ids, qdrant_override)
                                    .await?;
                                (true, Some(query), c, t)
                            }
                        } else {
                            let (c, t) = self
                                .retrieve_only(&query, top_k, doc_ids, qdrant_override)
                                .await?;
                            (true, Some(query), c, t)
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "Agentic tool decision failed; reusing speculative retrieval");
                        let (c, t) = speculative_res?;
                        (true, Some(user_query.to_string()), c, t)
                    }
                }
            }
        } else {
            let (c, t) = self
                .retrieve_only(user_query, top_k, doc_ids, qdrant_override)
                .await?;
            (true, Some(user_query.to_string()), c, t)
        };

        trace.query = user_query.to_string();
        trace.tool_query = tool_query;
        trace.tool_invoked = tool_invoked;
        trace.orchestrator_mode = effective_mode.to_string();
        trace.total_duration_ms = elapsed_ms(wall_start);

        let context_block = format_compact_context(&chunks);
        Ok(PreparedChatOutcome::ReadyToStream {
            context_block,
            citations: chunks,
            trace,
        })
    }

    /// Buffered chat endpoint (`POST /api/chat`).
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
        match self
            .prepare_chat_context(
                user_query,
                history,
                top_k,
                doc_ids,
                orchestrator_mode,
                byok,
                qdrant_override,
            )
            .await?
        {
            PreparedChatOutcome::DirectAnswer { answer, trace } => Ok(ChatResponse {
                answer,
                provider: byok.provider.clone(),
                model: byok.model.clone(),
                citations: Vec::new(),
                trace,
            }),
            PreparedChatOutcome::ReadyToStream {
                context_block,
                citations,
                mut trace,
            } => {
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
                    citations,
                    trace,
                })
            }
        }
    }
}

fn format_compact_context(chunks: &[RetrievedChunk]) -> String {
    if chunks.is_empty() {
        return "No relevant chunks were found in the indexed documents.".to_string();
    }
    chunks
        .iter()
        .map(|c| {
            let compact = c
                .text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            format!(
                "[{}] {} | {} (p.{}, {}): {}",
                c.citation_index, c.doc_name, c.section_title, c.page_number, c.origin, compact
            )
        })
        .collect::<Vec<_>>()
        .join("\n---\n")
}

fn is_trivial_greeting(query: &str) -> bool {
    let cleaned = query
        .trim()
        .to_lowercase()
        .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
        .to_string();
    matches!(
        cleaned.as_str(),
        "hi" | "hello" | "hey" | "thanks" | "thank you" | "ok" | "okay" | "bye" | "help"
    )
}

#[inline]
pub fn elapsed_ms(start: Instant) -> f64 {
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

/// Construct a compact, UTF-8 char-boundary-safe passage for cross-encoder reranking.
/// Prepends `section_title` and trims `text` to at most `max_chars` Unicode scalar values
/// on a word boundary when possible.
pub fn build_rerank_passage(section_title: &str, text: &str, max_chars: usize) -> String {
    let trimmed_text = text.trim();
    let snippet: String = if trimmed_text.chars().count() <= max_chars {
        trimmed_text.to_string()
    } else {
        let mut collected: String = trimmed_text.chars().take(max_chars).collect();
        if let Some(last_space) = collected.rfind(' ') {
            if last_space > collected.len() / 2 {
                collected.truncate(last_space);
            }
        }
        collected.trim_end().to_string()
    };

    let title = section_title.trim();
    if title.is_empty() {
        snippet
    } else {
        format!("{}: {}", title, snippet)
    }
}

/// Cap the cross-encoder candidate pool at `(top_k + 5).clamp(6, 14)` while preserving
/// the highest-ranked RRF hits first and deduplicating by `chunk_id`.
pub fn prune_rerank_candidates(
    rrf_hits: Vec<CandidateChunk>,
    adjacent_hits: Vec<CandidateChunk>,
    top_k: usize,
) -> Vec<CandidateChunk> {
    let max_pool = (top_k.saturating_add(5)).clamp(6, 14);
    let mut seen: HashSet<String> = HashSet::with_capacity(max_pool);
    let mut out: Vec<CandidateChunk> = Vec::with_capacity(max_pool);

    for candidate in rrf_hits.into_iter().chain(adjacent_hits.into_iter()) {
        if out.len() >= max_pool {
            break;
        }
        if seen.insert(candidate.chunk_id.clone()) {
            out.push(candidate);
        }
    }
    out
}

/// Compute token Jaccard similarity `|A ∩ B| / |A ∪ B|` in `[0.0, 1.0]` using the
/// normalized BM25 tokenizer.
pub fn query_token_jaccard(a: &str, b: &str) -> f32 {
    let set_a: HashSet<String> = tokenize(a).into_iter().collect();
    let set_b: HashSet<String> = tokenize(b).into_iter().collect();
    if set_a.is_empty() && set_b.is_empty() {
        return 1.0;
    }
    let union = set_a.union(&set_b).count();
    if union == 0 {
        return 0.0;
    }
    let inter = set_a.intersection(&set_b).count();
    inter as f32 / union as f32
}
