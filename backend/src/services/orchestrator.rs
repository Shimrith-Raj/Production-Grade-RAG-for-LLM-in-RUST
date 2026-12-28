use crate::models::{
    ByokConfig, ChatMessageInput, ChatResponse, PipelineTrace, QdrantOverride, RetrievalOptions,
    RetrievedChunk, StageTiming,
};
use crate::services::embedding::{EmbeddingService, DENSE_MODEL_NAME};
use crate::services::llm_provider::{LlmProviderClient, ToolDecision};
use crate::services::reranker::{RerankerService, RERANK_MODEL_NAME};
use crate::services::sparse::{encode_query_sparse, tokenize};
use crate::services::vector_store::{CandidateChunk, VectorStoreService};
use anyhow::Result;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::warn;

pub const SYSTEM_PROMPT: &str = "You are VectorForge RAG, a precise production-grade policy and document assistant. \
When answering questions about the uploaded documents or policies, use the `search_knowledge_base` tool first. \
Always ground your answer strictly in the retrieved context and cite sources inline using bracketed numbers like [1], [2]. \
If the retrieved context does not contain enough information, state that clearly instead of guessing.";

/// Maximum characters of chunk body fed into the cross-encoder reranker (~110 tokens).
/// Keeps Transformer self-attention O(L^2) cost low while full text goes to the LLM & UI.
pub const RERANK_PASSAGE_MAX_CHARS: usize = 480;

/// Maximum number of entries retained in the in-memory LRU retrieval cache.
const MAX_CACHE_ENTRIES: usize = 128;

/// TTL for cached retrieval entries (30 minutes).
const CACHE_TTL: Duration = Duration::from_secs(1800);

/// Cosine similarity threshold for semantic cache hits within the same scope.
const SEMANTIC_CACHE_THRESHOLD: f32 = 0.96;

/// Minimum token Jaccard overlap required to reuse a speculatively retrieved result.
const SPECULATIVE_JACCARD_THRESHOLD: f32 = 0.45;

#[derive(Clone)]
pub struct CacheEntry {
    pub key: String,
    pub query_vec: Vec<f32>,
    pub scope_key: String,
    pub chunks: Vec<RetrievedChunk>,
    pub trace: PipelineTrace,
    pub inserted_at: Instant,
    pub last_used: Instant,
}

pub type RetrievalCache = Arc<RwLock<Vec<CacheEntry>>>;

pub fn new_retrieval_cache() -> RetrievalCache {
    Arc::new(RwLock::new(Vec::new()))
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

    fn normalize_search_mode(mode: &str) -> &'static str {
        match mode.trim().to_lowercase().as_str() {
            "dense" => "dense",
            "sparse" => "sparse",
            _ => "hybrid",
        }
    }

    fn scope_key(top_k: usize, doc_ids: &[String], options: &RetrievalOptions) -> String {
        let mut sorted_docs: Vec<&str> = doc_ids
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        sorted_docs.sort_unstable();
        let mode = Self::normalize_search_mode(&options.search_mode);
        let min_score = options.min_rerank_score.clamp(0.0, 100.0);
        format!(
            "{}|{}|{}|{}|{}|{:.2}",
            top_k,
            sorted_docs.join(","),
            mode,
            options.enable_adjacent,
            options.enable_rerank,
            min_score
        )
    }

    fn cache_key(
        query: &str,
        top_k: usize,
        doc_ids: &[String],
        options: &RetrievalOptions,
    ) -> String {
        format!(
            "{}|{}",
            query.trim().to_lowercase(),
            Self::scope_key(top_k, doc_ids, options)
        )
    }

    /// Execute the default hybrid retrieval pipeline (`hybrid` + adjacent + rerank).
    pub async fn retrieve_only(
        &self,
        query: &str,
        top_k: usize,
        doc_ids: &[String],
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<(Vec<RetrievedChunk>, PipelineTrace)> {
        let defaults = RetrievalOptions::default();
        self.retrieve_with_options(query, top_k, doc_ids, &defaults, qdrant_override)
            .await
    }

    /// Execute the configurable retrieval pipeline:
    /// Query -> Exact Cache -> Dense + Sparse Embed -> Semantic Cache -> Qdrant Search (hybrid/dense/sparse)
    ///       -> Optional Adjacent Expansion -> Optional Cross-Encoder Rerank -> Confidence Gate -> Full Top k
    pub async fn retrieve_with_options(
        &self,
        query: &str,
        top_k: usize,
        doc_ids: &[String],
        options: &RetrievalOptions,
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<(Vec<RetrievedChunk>, PipelineTrace)> {
        let total_start = Instant::now();
        let safe_top_k = top_k.clamp(1, 20);
        let search_mode = Self::normalize_search_mode(&options.search_mode);
        let min_score = options.min_rerank_score.clamp(0.0, 100.0);
        let use_cache = qdrant_override.is_none();
        let scope = Self::scope_key(safe_top_k, doc_ids, options);
        let key = Self::cache_key(query, safe_top_k, doc_ids, options);

        if use_cache {
            if let Some((cached_chunks, mut cached_trace)) =
                cache_lookup_exact(&self.cache, &key, CACHE_TTL).await
            {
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
        let dense_query = if search_mode == "sparse" {
            vec![0.0; 384]
        } else {
            let dense_vecs = self
                .embeddings
                .embed_batch(vec![query.to_string()], Some(1))
                .await?;
            dense_vecs
                .into_iter()
                .next()
                .unwrap_or_else(|| vec![0.0; 384])
        };
        timings.push(StageTiming {
            stage: "Dense + Sparse Embed".to_string(),
            duration_ms: elapsed_ms(t_embed),
        });

        // Semantic cache lookup using dense cosine similarity inside matching scope
        if use_cache && search_mode != "sparse" {
            if let Some((cached_chunks, mut cached_trace, sim)) = cache_lookup_semantic(
                &self.cache,
                &scope,
                &dense_query,
                SEMANTIC_CACHE_THRESHOLD,
                CACHE_TTL,
            )
            .await
            {
                cached_trace.query = query.to_string();
                cached_trace.timings = vec![
                    timings[0].clone(),
                    StageTiming {
                        stage: format!("Semantic Cache Hit ({:.2})", sim),
                        duration_ms: elapsed_ms(total_start),
                    },
                ];
                cached_trace.total_duration_ms = elapsed_ms(total_start);
                return Ok((cached_chunks, cached_trace));
            }
        }

        // 2. Qdrant Search (`hybrid` RRF / `dense` / `sparse`)
        let t_rrf = Instant::now();
        let rrf_hits = self
            .vector_store
            .search_with_mode(
                dense_query.clone(),
                sparse_query,
                safe_top_k,
                doc_ids,
                search_mode,
                qdrant_override,
            )
            .await?;
        let search_stage_label = match search_mode {
            "dense" => "Qdrant Dense Search",
            "sparse" => "Qdrant Sparse BM25",
            _ => "Qdrant Hybrid RRF",
        };
        timings.push(StageTiming {
            stage: search_stage_label.to_string(),
            duration_ms: elapsed_ms(t_rrf),
        });

        let rrf_candidates_count = rrf_hits.len();
        let rrf_preview = rrf_hits.iter().map(|c| c.to_summary()).collect();

        // 3. Optional Targeted Adjacent Chunks (prev/next neighbors for top 3 hits)
        let adjacent_hits = if options.enable_adjacent {
            let t_adj = Instant::now();
            let hits = self
                .vector_store
                .fetch_adjacent_chunks(&rrf_hits, qdrant_override)
                .await?;
            timings.push(StageTiming {
                stage: "Adjacent Expansion".to_string(),
                duration_ms: elapsed_ms(t_adj),
            });
            hits
        } else {
            Vec::new()
        };

        let adjacent_added_count = adjacent_hits.len();
        let combined = prune_rerank_candidates(rrf_hits, adjacent_hits, safe_top_k);
        let total_reranked_input = combined.len();

        // 4. Optional Trimmed Cross-Encoder Reranking (`BAAI/bge-reranker-base`)
        let raw_final_chunks: Vec<RetrievedChunk> = if options.enable_rerank {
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

            reranked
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
                .collect()
        } else {
            combined
                .into_iter()
                .take(safe_top_k)
                .enumerate()
                .map(|(rank, candidate)| {
                    let score = candidate.rrf_score.unwrap_or(0.0);
                    let normalized = (score.clamp(0.0, 1.0) * 1000.0).round() / 10.0;
                    RetrievedChunk {
                        citation_index: rank + 1,
                        chunk_id: candidate.chunk_id,
                        doc_id: candidate.doc_id,
                        doc_name: candidate.doc_name,
                        text: candidate.text,
                        section_title: candidate.section_title,
                        page_number: candidate.page_number,
                        chunk_index: candidate.chunk_index,
                        origin: candidate.origin,
                        rrf_score: candidate.rrf_score,
                        rerank_score: score,
                        normalized_score: normalized,
                        metadata: candidate.metadata,
                    }
                })
                .collect()
        };

        // 5. Confidence threshold gate & abstention
        let (final_chunks, filtered_out_count, abstained) =
            apply_confidence_threshold(raw_final_chunks, min_score);

        let trace = PipelineTrace {
            query: query.to_string(),
            tool_query: None,
            tool_invoked: false,
            orchestrator_mode: "retrieval_only".to_string(),
            search_mode: search_mode.to_string(),
            adjacent_enabled: options.enable_adjacent,
            rerank_enabled: options.enable_rerank,
            min_rerank_score: min_score,
            filtered_out_count,
            abstained,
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
            cache_insert(
                &self.cache,
                CacheEntry {
                    key,
                    query_vec: dense_query,
                    scope_key: scope,
                    chunks: final_chunks.clone(),
                    trace: trace.clone(),
                    inserted_at: Instant::now(),
                    last_used: Instant::now(),
                },
                MAX_CACHE_ENTRIES,
                CACHE_TTL,
            )
            .await;
        }

        Ok((final_chunks, trace))
    }

    /// Prepare retrieval context for both buffered (`/api/chat`) and SSE streaming (`/api/chat/stream`).
    /// Uses speculative parallel execution (`tokio::join!`) in `agentic` mode and history-aware
    /// follow-up contextualization to eliminate sequential round-trips.
    #[allow(clippy::too_many_arguments)]
    pub async fn prepare_chat_context(
        &self,
        user_query: &str,
        history: &[ChatMessageInput],
        top_k: usize,
        doc_ids: &[String],
        orchestrator_mode: &str,
        options: &RetrievalOptions,
        byok: &ByokConfig,
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<PreparedChatOutcome> {
        let wall_start = Instant::now();
        let effective_mode = if orchestrator_mode == "always_retrieve" {
            "always_retrieve"
        } else {
            "agentic"
        };
        let search_mode = Self::normalize_search_mode(&options.search_mode);
        let min_score = options.min_rerank_score.clamp(0.0, 100.0);
        let speculative_query = contextualize_followup_query(user_query, history);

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
                            search_mode: search_mode.to_string(),
                            adjacent_enabled: options.enable_adjacent,
                            rerank_enabled: options.enable_rerank,
                            min_rerank_score: min_score,
                            filtered_out_count: 0,
                            abstained: false,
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
                            .retrieve_with_options(&query, top_k, doc_ids, options, qdrant_override)
                            .await?;
                        (true, Some(query), c, t)
                    }
                    Err(err) => {
                        warn!(error = %err, "Agentic tool decision failed; falling back to direct retrieval");
                        let (c, t) = self
                            .retrieve_with_options(
                                &speculative_query,
                                top_k,
                                doc_ids,
                                options,
                                qdrant_override,
                            )
                            .await?;
                        (true, Some(speculative_query.clone()), c, t)
                    }
                }
            } else {
                // Run LLM tool-routing decision and speculative contextualized retrieval CONCURRENTLY
                let (decision_res, speculative_res) = tokio::join!(
                    self.llm.decide_tool_call(byok, SYSTEM_PROMPT, history, user_query),
                    self.retrieve_with_options(
                        &speculative_query,
                        top_k,
                        doc_ids,
                        options,
                        qdrant_override
                    )
                );

                match decision_res {
                    Ok(ToolDecision::DirectAnswer { text }) => {
                        let empty_trace = PipelineTrace {
                            query: user_query.to_string(),
                            tool_query: None,
                            tool_invoked: false,
                            orchestrator_mode: effective_mode.to_string(),
                            search_mode: search_mode.to_string(),
                            adjacent_enabled: options.enable_adjacent,
                            rerank_enabled: options.enable_rerank,
                            min_rerank_score: min_score,
                            filtered_out_count: 0,
                            abstained: false,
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
                        let overlap = query_token_jaccard(&speculative_query, &query)
                            .max(query_token_jaccard(user_query, &query));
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
                                    .retrieve_with_options(
                                        &query,
                                        top_k,
                                        doc_ids,
                                        options,
                                        qdrant_override,
                                    )
                                    .await?;
                                (true, Some(query), c, t)
                            }
                        } else {
                            let (c, t) = self
                                .retrieve_with_options(
                                    &query,
                                    top_k,
                                    doc_ids,
                                    options,
                                    qdrant_override,
                                )
                                .await?;
                            (true, Some(query), c, t)
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "Agentic tool decision failed; reusing speculative retrieval");
                        let (c, t) = speculative_res?;
                        (true, Some(speculative_query.clone()), c, t)
                    }
                }
            }
        } else {
            let (c, t) = self
                .retrieve_with_options(
                    &speculative_query,
                    top_k,
                    doc_ids,
                    options,
                    qdrant_override,
                )
                .await?;
            (true, Some(speculative_query.clone()), c, t)
        };

        trace.query = user_query.to_string();
        trace.tool_query = tool_query;
        trace.tool_invoked = tool_invoked;
        trace.orchestrator_mode = effective_mode.to_string();
        trace.total_duration_ms = elapsed_ms(wall_start);

        if trace.abstained {
            let abstention = format!(
                "I abstained from answering because no retrieved chunks met the minimum confidence threshold ({:.0}%). {} Try lowering the Min Confidence slider in the Pipeline Inspector or rephrasing your question.",
                min_score,
                if trace.filtered_out_count > 0 {
                    format!("{} candidate chunk(s) were filtered out.", trace.filtered_out_count)
                } else {
                    "No matching chunks were found.".to_string()
                }
            );
            return Ok(PreparedChatOutcome::DirectAnswer {
                answer: abstention,
                trace,
            });
        }

        let context_block = format_compact_context(&chunks);
        Ok(PreparedChatOutcome::ReadyToStream {
            context_block,
            citations: chunks,
            trace,
        })
    }

    /// Buffered chat endpoint (`POST /api/chat`).
    #[allow(clippy::too_many_arguments)]
    pub async fn chat(
        &self,
        user_query: &str,
        history: &[ChatMessageInput],
        top_k: usize,
        doc_ids: &[String],
        orchestrator_mode: &str,
        options: &RetrievalOptions,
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
                options,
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

/// Filter retrieved chunks against `min_score` (0..=100), re-index citations 1..=N,
/// and return `(kept_chunks, filtered_out_count, abstained)`.
pub fn apply_confidence_threshold(
    chunks: Vec<RetrievedChunk>,
    min_score: f32,
) -> (Vec<RetrievedChunk>, usize, bool) {
    let clamped = min_score.clamp(0.0, 100.0);
    if clamped <= 0.0 {
        return (chunks, 0, false);
    }
    let original_len = chunks.len();
    let mut kept: Vec<RetrievedChunk> = chunks
        .into_iter()
        .filter(|c| c.normalized_score >= clamped)
        .collect();
    for (idx, chunk) in kept.iter_mut().enumerate() {
        chunk.citation_index = idx + 1;
    }
    let filtered_out = original_len.saturating_sub(kept.len());
    let abstained = kept.is_empty();
    (kept, filtered_out, abstained)
}

/// Combine a short/pronoun follow-up question with the most recent prior user message
/// so speculative retrieval captures the conversation topic.
pub fn contextualize_followup_query(user_query: &str, history: &[ChatMessageInput]) -> String {
    let trimmed = user_query.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let last_user = history
        .iter()
        .rev()
        .find(|m| m.role.eq_ignore_ascii_case("user") && !m.content.trim().is_empty());
    let Some(prev) = last_user else {
        return trimmed.to_string();
    };

    let lower = trimmed.to_lowercase();
    let word_count = trimmed.split_whitespace().count();
    let padded = format!(" {} ", lower);
    let has_marker = [
        " it ",
        " that ",
        " this ",
        " they ",
        " those ",
        " them ",
        " what about ",
        " how about ",
    ]
    .iter()
    .any(|m| padded.contains(m))
        || lower.starts_with("and ");

    if word_count <= 8 || has_marker {
        let prev_topic: String = prev.content.trim().chars().take(120).collect();
        format!("{} {}", prev_topic, trimmed)
    } else {
        trimmed.to_string()
    }
}

/// Cosine similarity between two equal-length dense vectors. Returns 0.0 for zero/mismatched vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f32::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

async fn cache_lookup_exact(
    cache: &RetrievalCache,
    key: &str,
    ttl: Duration,
) -> Option<(Vec<RetrievedChunk>, PipelineTrace)> {
    let mut guard = cache.write().await;
    let now = Instant::now();
    guard.retain(|e| now.duration_since(e.inserted_at) < ttl);
    if let Some(entry) = guard.iter_mut().find(|e| e.key == key) {
        entry.last_used = now;
        return Some((entry.chunks.clone(), entry.trace.clone()));
    }
    None
}

async fn cache_lookup_semantic(
    cache: &RetrievalCache,
    scope_key: &str,
    query_vec: &[f32],
    threshold: f32,
    ttl: Duration,
) -> Option<(Vec<RetrievedChunk>, PipelineTrace, f32)> {
    let mut guard = cache.write().await;
    let now = Instant::now();
    guard.retain(|e| now.duration_since(e.inserted_at) < ttl);

    let mut best_idx: Option<usize> = None;
    let mut best_sim: f32 = -1.0;
    for (idx, entry) in guard.iter().enumerate() {
        if entry.scope_key != scope_key {
            continue;
        }
        let sim = cosine_similarity(query_vec, &entry.query_vec);
        if sim >= threshold && sim > best_sim {
            best_sim = sim;
            best_idx = Some(idx);
        }
    }

    if let Some(idx) = best_idx {
        let entry = &mut guard[idx];
        entry.last_used = now;
        return Some((entry.chunks.clone(), entry.trace.clone(), best_sim));
    }
    None
}

async fn cache_insert(
    cache: &RetrievalCache,
    entry: CacheEntry,
    max_entries: usize,
    ttl: Duration,
) {
    let mut guard = cache.write().await;
    let now = Instant::now();
    guard.retain(|e| now.duration_since(e.inserted_at) < ttl);
    if let Some(existing) = guard.iter_mut().find(|e| e.key == entry.key) {
        *existing = entry;
        return;
    }
    if guard.len() >= max_entries {
        if let Some((lru_idx, _)) = guard
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
        {
            guard.remove(lru_idx);
        }
    }
    guard.push(entry);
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_chunk(id: &str, idx: usize, score: f32) -> RetrievedChunk {
        RetrievedChunk {
            citation_index: idx,
            chunk_id: id.to_string(),
            doc_id: "d1".to_string(),
            doc_name: "policy.pdf".to_string(),
            text: "Policy text".to_string(),
            section_title: "512 Annual Leave".to_string(),
            page_number: 10,
            chunk_index: idx,
            origin: "rrf".to_string(),
            rrf_score: Some(0.5),
            rerank_score: 0.0,
            normalized_score: score,
            metadata: json!({}),
        }
    }

    fn sample_trace() -> PipelineTrace {
        PipelineTrace {
            query: "annual leave carryover".to_string(),
            tool_query: None,
            tool_invoked: false,
            orchestrator_mode: "retrieval_only".to_string(),
            search_mode: "hybrid".to_string(),
            adjacent_enabled: true,
            rerank_enabled: true,
            min_rerank_score: 0.0,
            filtered_out_count: 0,
            abstained: false,
            dense_model: DENSE_MODEL_NAME.to_string(),
            sparse_model: "rust-bm25-idf".to_string(),
            rerank_model: RERANK_MODEL_NAME.to_string(),
            top_k: 5,
            rrf_candidates_count: 1,
            adjacent_added_count: 0,
            total_reranked_input: 1,
            final_chunks_count: 1,
            timings: Vec::new(),
            total_duration_ms: 1.0,
            chunks: Vec::new(),
            rrf_preview: Vec::new(),
        }
    }

    #[test]
    fn cosine_similarity_basic_axioms() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-5);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-5);
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn confidence_threshold_filters_and_abstains() {
        let chunks = vec![sample_chunk("c1", 1, 82.0), sample_chunk("c2", 2, 35.0)];
        let (kept, filtered, abstained) = apply_confidence_threshold(chunks.clone(), 50.0);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].chunk_id, "c1");
        assert_eq!(kept[0].citation_index, 1);
        assert_eq!(filtered, 1);
        assert!(!abstained);

        let (kept2, filtered2, abstained2) = apply_confidence_threshold(chunks, 95.0);
        assert!(kept2.is_empty());
        assert_eq!(filtered2, 2);
        assert!(abstained2);
    }

    #[test]
    fn contextualize_followup_combines_prior_topic() {
        let history = vec![ChatMessageInput {
            role: "user".to_string(),
            content: "What is the annual leave carryover limit?".to_string(),
        }];
        let rewritten = contextualize_followup_query("Does that apply to part-time staff?", &history);
        assert!(rewritten.contains("annual leave carryover"));
        assert!(rewritten.contains("part-time staff"));

        let standalone = contextualize_followup_query(
            "Explain the grievance arbitration filing timeline requirements for regional offices",
            &history,
        );
        assert!(!standalone.contains("annual leave carryover"));
    }

    #[tokio::test]
    async fn lru_and_semantic_cache_behave_correctly() {
        let cache = new_retrieval_cache();
        let ttl = Duration::from_secs(60);

        cache_insert(
            &cache,
            CacheEntry {
                key: "k1".to_string(),
                query_vec: vec![1.0, 0.0, 0.0],
                scope_key: "scopeA".to_string(),
                chunks: vec![sample_chunk("c1", 1, 90.0)],
                trace: sample_trace(),
                inserted_at: Instant::now(),
                last_used: Instant::now(),
            },
            2,
            ttl,
        )
        .await;
        cache_insert(
            &cache,
            CacheEntry {
                key: "k2".to_string(),
                query_vec: vec![0.0, 1.0, 0.0],
                scope_key: "scopeA".to_string(),
                chunks: vec![sample_chunk("c2", 1, 88.0)],
                trace: sample_trace(),
                inserted_at: Instant::now(),
                last_used: Instant::now(),
            },
            2,
            ttl,
        )
        .await;

        // Touch k1 via semantic lookup so k2 becomes LRU
        let sem_hit = cache_lookup_semantic(&cache, "scopeA", &[0.99, 0.05, 0.0], 0.96, ttl).await;
        assert!(sem_hit.is_some());
        assert_eq!(sem_hit.unwrap().0[0].chunk_id, "c1");

        // Wrong scope must miss
        assert!(cache_lookup_semantic(&cache, "scopeB", &[1.0, 0.0, 0.0], 0.96, ttl)
            .await
            .is_none());

        // Inserting k3 should evict k2 (LRU), keeping k1 and k3
        cache_insert(
            &cache,
            CacheEntry {
                key: "k3".to_string(),
                query_vec: vec![0.0, 0.0, 1.0],
                scope_key: "scopeA".to_string(),
                chunks: vec![sample_chunk("c3", 1, 85.0)],
                trace: sample_trace(),
                inserted_at: Instant::now(),
                last_used: Instant::now(),
            },
            2,
            ttl,
        )
        .await;

        assert!(cache_lookup_exact(&cache, "k1", ttl).await.is_some());
        assert!(cache_lookup_exact(&cache, "k2", ttl).await.is_none());
        assert!(cache_lookup_exact(&cache, "k3", ttl).await.is_some());
    }
}
