use crate::models::{ChunkRecord, DocumentInfo, QdrantOverride, RetrievedChunkSummary};
use crate::services::embedding::DENSE_VECTOR_DIM;
use crate::services::sparse::SparseEmbedding;
use anyhow::{Context, Result};
use qdrant_client::qdrant::{
    value::Kind as QdrantValueKind, Condition, CreateCollectionBuilder,
    CreateFieldIndexCollectionBuilder, DeletePointsBuilder, Distance, FieldType, Filter, Fusion,
    GetPointsBuilder, Modifier, PointId, PointStruct, PrefetchQueryBuilder, Query,
    QueryPointsBuilder, SparseVectorParamsBuilder, SparseVectorsConfigBuilder,
    UpsertPointsBuilder, Vector, VectorInput, VectorParamsBuilder, VectorsConfigBuilder,
};
use qdrant_client::{Payload, Qdrant};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{info, warn};

#[derive(Debug, Clone)]
pub struct CandidateChunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_name: String,
    pub text: String,
    pub section_title: String,
    pub page_number: usize,
    pub chunk_index: usize,
    pub prev_chunk_id: Option<String>,
    pub next_chunk_id: Option<String>,
    pub origin: String, // "rrf" or "adjacent"
    pub rrf_score: Option<f32>,
    pub metadata: Value,
}

impl CandidateChunk {
    pub fn to_summary(&self) -> RetrievedChunkSummary {
        let preview = if self.text.chars().count() > 220 {
            let truncated: String = self.text.chars().take(220).collect();
            format!("{}...", truncated)
        } else {
            self.text.clone()
        };
        RetrievedChunkSummary {
            chunk_id: self.chunk_id.clone(),
            doc_name: self.doc_name.clone(),
            section_title: self.section_title.clone(),
            page_number: self.page_number,
            origin: self.origin.clone(),
            rrf_score: self.rrf_score,
            preview,
        }
    }
}

#[derive(Clone)]
pub struct VectorStoreService {
    default_url: String,
    default_api_key: Option<String>,
    collection_name: String,
    registry_path: PathBuf,
    default_client: Arc<Qdrant>,
    registry: Arc<RwLock<Vec<DocumentInfo>>>,
}

impl VectorStoreService {
    pub fn new(
        default_url: String,
        default_api_key: Option<String>,
        collection_name: String,
        registry_path: PathBuf,
    ) -> Result<Self> {
        let default_client = build_qdrant_client(&default_url, default_api_key.as_deref())?;
        let docs = load_registry(&registry_path);

        Ok(Self {
            default_url,
            default_api_key,
            collection_name,
            registry_path,
            default_client: Arc::new(default_client),
            registry: Arc::new(RwLock::new(docs)),
        })
    }

    pub fn collection_name(&self) -> &str {
        &self.collection_name
    }

    pub fn default_url(&self) -> &str {
        &self.default_url
    }

    pub fn is_cloud_url(url: &str) -> bool {
        let lower = url.to_lowercase();
        !lower.contains("127.0.0.1") && !lower.contains("localhost") && !lower.contains("://qdrant:")
    }

    fn resolve_client(&self, override_cfg: Option<&QdrantOverride>) -> Result<(Arc<Qdrant>, String)> {
        if let Some(cfg) = override_cfg {
            if let Some(url) = cfg.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let api_key = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or(self.default_api_key.as_deref());
                let client = build_qdrant_client(url, api_key)?;
                return Ok((Arc::new(client), url.to_string()));
            }
        }
        Ok((self.default_client.clone(), self.default_url.clone()))
    }

    /// Ensure the hybrid collection exists with named `"dense"` (Cosine, 384) and
    /// named `"sparse"` (BM25/TF-IDF with server-side IDF modifier).
    pub async fn ensure_collection(&self, override_cfg: Option<&QdrantOverride>) -> Result<()> {
        let (client, url) = self.resolve_client(override_cfg)?;
        let exists = client
            .collection_exists(&self.collection_name)
            .await
            .with_context(|| format!("Failed to reach Qdrant at {}", url))?;

        if !exists {
            info!(
                collection = %self.collection_name,
                url = %url,
                "Creating Qdrant hybrid collection (dense 384 Cosine + sparse IDF)"
            );
            let mut vectors_cfg = VectorsConfigBuilder::default();
            vectors_cfg.add_named_vector_params(
                "dense",
                VectorParamsBuilder::new(DENSE_VECTOR_DIM, Distance::Cosine),
            );

            let mut sparse_cfg = SparseVectorsConfigBuilder::default();
            sparse_cfg.add_named_vector_params(
                "sparse",
                SparseVectorParamsBuilder::default().modifier(Modifier::Idf),
            );

            client
                .create_collection(
                    CreateCollectionBuilder::new(&self.collection_name)
                        .vectors_config(vectors_cfg)
                        .sparse_vectors_config(sparse_cfg),
                )
                .await
                .context("Failed to create Qdrant hybrid collection")?;
        }

        // Ensure payload indexes exist for fast filtered search (idempotent).
        let indexes = [
            ("doc_id", FieldType::Keyword),
            ("page_number", FieldType::Integer),
            ("section_title", FieldType::Text),
            ("keywords", FieldType::Keyword),
        ];
        for (field, field_type) in indexes {
            if let Err(err) = client
                .create_field_index(CreateFieldIndexCollectionBuilder::new(
                    &self.collection_name,
                    field,
                    field_type,
                ))
                .await
            {
                tracing::debug!(field, error = %err, "Skipping payload index creation (may already exist)");
            }
        }
        Ok(())
    }

    pub async fn health_stats(&self, override_cfg: Option<&QdrantOverride>) -> (bool, u64, String) {
        let Ok((client, url)) = self.resolve_client(override_cfg) else {
            return (false, 0, self.default_url.clone());
        };
        match client.collection_info(&self.collection_name).await {
            Ok(info) => {
                let count = info
                    .result
                    .and_then(|r| r.points_count)
                    .unwrap_or(0);
                (true, count, url)
            }
            Err(_) => match client.health_check().await {
                Ok(_) => (true, 0, url),
                Err(_) => (false, 0, url),
            },
        }
    }

    /// Batch upsert chunks with both dense and sparse named vectors and full JSON metadata.
    pub async fn upsert_chunks(
        &self,
        chunks: &[ChunkRecord],
        dense_vectors: &[Vec<f32>],
        sparse_vectors: &[SparseEmbedding],
        override_cfg: Option<&QdrantOverride>,
    ) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let (client, _) = self.resolve_client(override_cfg)?;

        let mut points = Vec::with_capacity(chunks.len());
        for ((chunk, dense), sparse) in chunks
            .iter()
            .zip(dense_vectors.iter())
            .zip(sparse_vectors.iter())
        {
            let mut vectors: HashMap<String, Vector> = HashMap::with_capacity(2);
            vectors.insert("dense".to_string(), Vector::from(dense.clone()));
            vectors.insert(
                "sparse".to_string(),
                Vector::new_sparse(sparse.indices.clone(), sparse.values.clone()),
            );

            let payload_json = json!({
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "doc_name": chunk.doc_name,
                "text": chunk.text,
                "section_title": chunk.section_title,
                "page_number": chunk.page_number as i64,
                "chunk_index": chunk.chunk_index as i64,
                "total_chunks": chunk.total_chunks as i64,
                "prev_chunk_id": chunk.prev_chunk_id,
                "next_chunk_id": chunk.next_chunk_id,
                "word_count": chunk.word_count as i64,
                "keywords": chunk.keywords,
                "llm_summary": chunk.llm_summary,
                "llm_tags": chunk.llm_tags,
            });
            let payload: Payload = Payload::try_from(payload_json)
                .context("Failed to serialize chunk payload for Qdrant")?;

            points.push(PointStruct::new(chunk.chunk_id.clone(), vectors, payload));
        }

        client
            .upsert_points(
                UpsertPointsBuilder::new(&self.collection_name, points).wait(true),
            )
            .await
            .context("Failed to upsert points into Qdrant")?;

        Ok(())
    }

    /// Perform Qdrant search in `"hybrid"` (RRF), `"dense"`, or `"sparse"` mode.
    /// Returns up to `top_k * 2` candidate chunks.
    pub async fn search_with_mode(
        &self,
        dense_query: Vec<f32>,
        sparse_query: SparseEmbedding,
        top_k: usize,
        doc_ids: &[String],
        search_mode: &str,
        override_cfg: Option<&QdrantOverride>,
    ) -> Result<Vec<CandidateChunk>> {
        let (client, _) = self.resolve_client(override_cfg)?;
        let prefetch_limit = (top_k.max(1) * 4) as u64;
        let result_limit = (top_k.max(1) * 2) as u64;
        let filter = build_doc_filter(doc_ids);

        let query_builder = match search_mode {
            "dense" => {
                let mut qb = QueryPointsBuilder::new(&self.collection_name)
                    .query(Query::new_nearest(dense_query))
                    .using("dense")
                    .limit(result_limit)
                    .with_payload(true);
                if let Some(f) = filter {
                    qb = qb.filter(f);
                }
                qb
            }
            "sparse" => {
                if sparse_query.indices.is_empty() {
                    return Ok(Vec::new());
                }
                let mut qb = QueryPointsBuilder::new(&self.collection_name)
                    .query(Query::new_nearest(VectorInput::new_sparse(
                        sparse_query.indices,
                        sparse_query.values,
                    )))
                    .using("sparse")
                    .limit(result_limit)
                    .with_payload(true);
                if let Some(f) = filter {
                    qb = qb.filter(f);
                }
                qb
            }
            _ => {
                let mut dense_prefetch = PrefetchQueryBuilder::default()
                    .query(Query::new_nearest(dense_query))
                    .using("dense")
                    .limit(prefetch_limit);
                if let Some(ref f) = filter {
                    dense_prefetch = dense_prefetch.filter(f.clone());
                }

                let mut qb = QueryPointsBuilder::new(&self.collection_name)
                    .add_prefetch(dense_prefetch);

                // Only add sparse prefetch when the query contains at least one non-stopword token
                if !sparse_query.indices.is_empty() {
                    let mut sparse_prefetch = PrefetchQueryBuilder::default()
                        .query(Query::new_nearest(VectorInput::new_sparse(
                            sparse_query.indices,
                            sparse_query.values,
                        )))
                        .using("sparse")
                        .limit(prefetch_limit);
                    if let Some(ref f) = filter {
                        sparse_prefetch = sparse_prefetch.filter(f.clone());
                    }
                    qb = qb.add_prefetch(sparse_prefetch);
                }

                qb.query(Query::new_fusion(Fusion::Rrf))
                    .limit(result_limit)
                    .with_payload(true)
            }
        };

        let response = client
            .query(query_builder)
            .await
            .with_context(|| format!("Qdrant {} query failed", search_mode))?;

        let mut hits = Vec::with_capacity(response.result.len());
        for pt in response.result {
            if let Some(candidate) = payload_to_candidate(pt.id, pt.payload, "rrf", Some(pt.score)) {
                hits.push(candidate);
            }
        }
        Ok(hits)
    }

    /// Perform Qdrant native Hybrid Search (`dense` Cosine + `sparse` BM25/IDF) fused via RRF.
    /// Returns up to `top_k * 2` fused candidate chunks.
    pub async fn hybrid_search_rrf(
        &self,
        dense_query: Vec<f32>,
        sparse_query: SparseEmbedding,
        top_k: usize,
        doc_ids: &[String],
        override_cfg: Option<&QdrantOverride>,
    ) -> Result<Vec<CandidateChunk>> {
        self.search_with_mode(
            dense_query,
            sparse_query,
            top_k,
            doc_ids,
            "hybrid",
            override_cfg,
        )
        .await
    }

    /// Fetch neighboring `prev_chunk_id` and `next_chunk_id` chunks for the top RRF hits,
    /// deduplicating against chunks already retrieved.
    pub async fn fetch_adjacent_chunks(
        &self,
        rrf_hits: &[CandidateChunk],
        override_cfg: Option<&QdrantOverride>,
    ) -> Result<Vec<CandidateChunk>> {
        // Expand neighbors from top 3 highest-ranked RRF hits to preserve context
        // without flooding the cross-encoder reranker with low-rank neighbors.
        let neighbor_ids = collect_missing_neighbor_ids_limited(rrf_hits, 3);

        if neighbor_ids.is_empty() {
            return Ok(Vec::new());
        }

        let (client, _) = self.resolve_client(override_cfg)?;
        let point_ids: Vec<PointId> = neighbor_ids.into_iter().map(PointId::from).collect();

        let resp = match client
            .get_points(GetPointsBuilder::new(&self.collection_name, point_ids).with_payload(true))
            .await
        {
            Ok(r) => r,
            Err(err) => {
                warn!(error = %err, "Adjacent chunk lookup failed; continuing with RRF hits only");
                return Ok(Vec::new());
            }
        };

        let mut adjacent = Vec::with_capacity(resp.result.len());
        for pt in resp.result {
            if let Some(candidate) = payload_to_candidate(pt.id, pt.payload, "adjacent", None) {
                adjacent.push(candidate);
            }
        }
        Ok(adjacent)
    }

    pub async fn register_document(&self, doc: DocumentInfo) -> Result<()> {
        let mut guard = self.registry.write().await;
        guard.retain(|d| d.doc_id != doc.doc_id && d.filename != doc.filename);
        guard.push(doc);
        guard.sort_by(|a, b| b.ingested_at.cmp(&a.ingested_at));
        save_registry(&self.registry_path, &guard)?;
        Ok(())
    }

    pub async fn list_documents(&self) -> Vec<DocumentInfo> {
        self.registry.read().await.clone()
    }

    pub async fn delete_document(
        &self,
        doc_id: &str,
        override_cfg: Option<&QdrantOverride>,
    ) -> Result<bool> {
        let (client, _) = self.resolve_client(override_cfg)?;
        let filter = Filter::must([Condition::matches("doc_id", doc_id.to_string())]);
        let _ = client
            .delete_points(
                DeletePointsBuilder::new(&self.collection_name)
                    .points(filter)
                    .wait(true),
            )
            .await;

        let mut guard = self.registry.write().await;
        let before = guard.len();
        guard.retain(|d| d.doc_id != doc_id);
        let removed = guard.len() < before;
        if removed {
            save_registry(&self.registry_path, &guard)?;
        }
        Ok(removed)
    }
}

/// Collect unique `prev_chunk_id` and `next_chunk_id` identifiers referenced by `rrf_hits`
/// that are not already present in `rrf_hits`.
pub fn collect_missing_neighbor_ids(rrf_hits: &[CandidateChunk]) -> Vec<String> {
    collect_missing_neighbor_ids_limited(rrf_hits, rrf_hits.len())
}

/// Collect unique missing `prev_chunk_id` and `next_chunk_id` identifiers from the first
/// `max_seed_hits` RRF hits, ensuring disjointness against ALL `rrf_hits`.
pub fn collect_missing_neighbor_ids_limited(
    rrf_hits: &[CandidateChunk],
    max_seed_hits: usize,
) -> Vec<String> {
    let seen_ids: HashSet<String> = rrf_hits.iter().map(|c| c.chunk_id.clone()).collect();
    let mut neighbor_ids: Vec<String> = Vec::new();
    let mut queued: HashSet<String> = HashSet::new();

    for hit in rrf_hits.iter().take(max_seed_hits) {
        for maybe_id in [&hit.prev_chunk_id, &hit.next_chunk_id] {
            if let Some(nid) = maybe_id {
                if !nid.is_empty() && !seen_ids.contains(nid) && queued.insert(nid.clone()) {
                    neighbor_ids.push(nid.clone());
                }
            }
        }
    }
    neighbor_ids
}

fn build_qdrant_client(url: &str, api_key: Option<&str>) -> Result<Qdrant> {
    let mut cfg = Qdrant::from_url(url);
    if let Some(key) = api_key {
        if !key.trim().is_empty() {
            cfg = cfg.api_key(key.trim().to_string());
        }
    }
    cfg.skip_compatibility_check()
        .build()
        .with_context(|| format!("Failed to construct Qdrant client for {}", url))
}

fn build_doc_filter(doc_ids: &[String]) -> Option<Filter> {
    let cleaned: Vec<String> = doc_ids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    Some(Filter::must([Condition::matches("doc_id", cleaned)]))
}

fn payload_to_candidate(
    id: Option<PointId>,
    payload: HashMap<String, qdrant_client::qdrant::Value>,
    origin: &str,
    rrf_score: Option<f32>,
) -> Option<CandidateChunk> {
    let mut map = serde_json::Map::with_capacity(payload.len());
    for (k, v) in payload {
        map.insert(k, qdrant_value_to_json(v));
    }
    let meta = Value::Object(map);

    let chunk_id = meta
        .get("chunk_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            id.and_then(|pid| pid.point_id_options).map(|opt| match opt {
                qdrant_client::qdrant::point_id::PointIdOptions::Uuid(u) => u,
                qdrant_client::qdrant::point_id::PointIdOptions::Num(n) => n.to_string(),
            })
        })?;

    let text = meta.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if text.is_empty() {
        return None;
    }

    let doc_id = meta.get("doc_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let doc_name = meta.get("doc_name").and_then(|v| v.as_str()).unwrap_or("Document").to_string();
    let section_title = meta
        .get("section_title")
        .and_then(|v| v.as_str())
        .unwrap_or("General")
        .to_string();
    let page_number = meta.get("page_number").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    let chunk_index = meta.get("chunk_index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let prev_chunk_id = meta
        .get("prev_chunk_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let next_chunk_id = meta
        .get("next_chunk_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    // Keep metadata view clean by omitting duplicate full chunk text
    let mut clean_meta = meta.clone();
    if let Some(obj) = clean_meta.as_object_mut() {
        obj.remove("text");
    }

    Some(CandidateChunk {
        chunk_id,
        doc_id,
        doc_name,
        text,
        section_title,
        page_number,
        chunk_index,
        prev_chunk_id,
        next_chunk_id,
        origin: origin.to_string(),
        rrf_score,
        metadata: clean_meta,
    })
}

fn qdrant_value_to_json(val: qdrant_client::qdrant::Value) -> Value {
    match val.kind {
        None | Some(QdrantValueKind::NullValue(_)) => Value::Null,
        Some(QdrantValueKind::BoolValue(b)) => Value::Bool(b),
        Some(QdrantValueKind::IntegerValue(i)) => json!(i),
        Some(QdrantValueKind::DoubleValue(d)) => json!(d),
        Some(QdrantValueKind::StringValue(s)) => Value::String(s),
        Some(QdrantValueKind::ListValue(list)) => {
            Value::Array(list.values.into_iter().map(qdrant_value_to_json).collect())
        }
        Some(QdrantValueKind::StructValue(st)) => {
            let obj = st
                .fields
                .into_iter()
                .map(|(k, v)| (k, qdrant_value_to_json(v)))
                .collect();
            Value::Object(obj)
        }
    }
}

fn load_registry(path: &PathBuf) -> Vec<DocumentInfo> {
    if !path.exists() {
        return Vec::new();
    }
    std::fs::read_to_string(path)
        .ok()
        .and_then(|content| serde_json::from_str(&content).ok())
        .unwrap_or_default()
}

fn save_registry(path: &PathBuf, docs: &[DocumentInfo]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let data = serde_json::to_string_pretty(docs)?;
    let tmp_path = path.with_extension("json.tmp");
    std::fs::write(&tmp_path, data)
        .with_context(|| format!("Failed to write temp document registry to {}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "Failed to atomically move registry {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}
