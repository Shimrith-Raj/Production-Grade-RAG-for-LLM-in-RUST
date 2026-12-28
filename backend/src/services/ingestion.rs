use crate::models::{ByokConfig, DocumentInfo, IngestionJob, JobStatus, QdrantOverride};
use crate::services::document_parser::extract_pages_for_document;
use crate::services::embedding::EmbeddingService;
use crate::services::llm_provider::LlmProviderClient;
use crate::services::orchestrator::RetrievalCache;
use crate::services::pdf_parser::{build_parsed_document, extract_pages_from_path};
use crate::services::sparse::encode_document_sparse;
use crate::services::vector_store::VectorStoreService;
use anyhow::Result;
use chrono::Utc;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{info, warn};
use uuid::Uuid;

const EMBED_BATCH_SIZE: usize = 64;

#[derive(Clone)]
pub struct IngestionService {
    embeddings: EmbeddingService,
    vector_store: VectorStoreService,
    llm: LlmProviderClient,
    chunk_size: usize,
    chunk_overlap: usize,
    jobs: Arc<RwLock<HashMap<String, IngestionJob>>>,
    cache: RetrievalCache,
}

impl IngestionService {
    pub fn new(
        embeddings: EmbeddingService,
        vector_store: VectorStoreService,
        llm: LlmProviderClient,
        chunk_size: usize,
        chunk_overlap: usize,
        cache: RetrievalCache,
    ) -> Self {
        Self {
            embeddings,
            vector_store,
            llm,
            chunk_size,
            chunk_overlap,
            jobs: Arc::new(RwLock::new(HashMap::new())),
            cache,
        }
    }

    pub async fn get_job(&self, job_id: &str) -> Option<IngestionJob> {
        self.jobs.read().await.get(job_id).cloned()
    }

    pub async fn create_job(&self, doc_id: String, filename: String) -> IngestionJob {
        let now = Utc::now().to_rfc3339();
        let job = IngestionJob {
            job_id: Uuid::new_v4().to_string(),
            doc_id,
            filename,
            status: JobStatus::Pending,
            stage_label: "Queued for ingestion".to_string(),
            progress_pct: 2,
            pages_total: 0,
            pages_processed: 0,
            sections_detected: 0,
            chunks_created: 0,
            chunks_stored: 0,
            error: None,
            document: None,
            started_at: now.clone(),
            updated_at: now,
        };
        let mut jobs = self.jobs.write().await;
        if jobs.len() > 100 {
            let mut completed_keys: Vec<(String, String)> = jobs
                .iter()
                .filter(|(_, j)| j.status == JobStatus::Completed || j.status == JobStatus::Failed)
                .map(|(k, j)| (k.clone(), j.updated_at.clone()))
                .collect();
            completed_keys.sort_by(|a, b| b.1.cmp(&a.1));
            for (old_id, _) in completed_keys.into_iter().skip(50) {
                jobs.remove(&old_id);
            }
        }
        jobs.insert(job.job_id.clone(), job.clone());
        job
    }

    async fn update_job<F: FnOnce(&mut IngestionJob)>(&self, job_id: &str, f: F) {
        if let Some(job) = self.jobs.write().await.get_mut(job_id) {
            f(job);
            job.updated_at = Utc::now().to_rfc3339();
        }
    }

    /// Spawn background ingestion for an uploaded PDF buffer.
    pub fn spawn_bytes_ingestion(
        &self,
        job_id: String,
        doc_id: String,
        filename: String,
        bytes: Vec<u8>,
        enrich_with_llm: bool,
        byok: Option<ByokConfig>,
        qdrant_override: Option<QdrantOverride>,
    ) {
        let svc = self.clone();
        tokio::spawn(async move {
            let file_size = bytes.len() as u64;
            if let Err(err) = svc
                .run_pipeline_bytes(
                    &job_id,
                    &doc_id,
                    &filename,
                    bytes,
                    file_size,
                    enrich_with_llm,
                    byok.as_ref(),
                    qdrant_override.as_ref(),
                )
                .await
            {
                svc.update_job(&job_id, |j| {
                    j.status = JobStatus::Failed;
                    j.stage_label = "Ingestion failed".to_string();
                    j.error = Some(err.to_string());
                })
                .await;
            }
        });
    }

    async fn run_pipeline_bytes(
        &self,
        job_id: &str,
        doc_id: &str,
        filename: &str,
        bytes: Vec<u8>,
        file_size_bytes: u64,
        enrich_with_llm: bool,
        byok: Option<&ByokConfig>,
        qdrant_override: Option<&QdrantOverride>,
    ) -> Result<DocumentInfo> {
        self.update_job(job_id, |j| {
            j.status = JobStatus::Extracting;
            j.stage_label = "Extracting text & detecting pages".to_string();
            j.progress_pct = 8;
        })
        .await;

        let filename_for_extract = filename.to_string();
        let pages = tokio::task::spawn_blocking(move || {
            extract_pages_for_document(&filename_for_extract, &bytes)
        })
        .await??;

        let page_count = pages.len();
        self.update_job(job_id, |j| {
            j.status = JobStatus::Chunking;
            j.pages_total = page_count;
            j.pages_processed = page_count;
            j.stage_label = "Detecting sections & building linked chunks".to_string();
            j.progress_pct = 20;
        })
        .await;

        let doc_id_owned = doc_id.to_string();
        let filename_owned = filename.to_string();
        let chunk_size = self.chunk_size;
        let chunk_overlap = self.chunk_overlap;
        let mut parsed = tokio::task::spawn_blocking(move || {
            build_parsed_document(&doc_id_owned, &filename_owned, pages, chunk_size, chunk_overlap)
        })
        .await?;

        let section_count = parsed.sections.len();
        let total_chunks = parsed.chunks.len();

        self.update_job(job_id, |j| {
            j.sections_detected = section_count;
            j.chunks_created = total_chunks;
            j.progress_pct = 28;
        })
        .await;

        let mut enriched = false;
        if enrich_with_llm {
            if let Some(cfg) = byok {
                if cfg.api_key.as_deref().is_some_and(|k| !k.trim().is_empty()) {
                    enriched = true;
                    self.update_job(job_id, |j| {
                        j.status = JobStatus::Enriching;
                        j.stage_label = "Enriching chunk metadata with BYOK LLM".to_string();
                        j.progress_pct = 32;
                    })
                    .await;
                    // Cap enrichment to first 60 chunks to protect user API quota on huge PDFs
                    let cap = parsed.chunks.len().min(60);
                    for chunk in parsed.chunks.iter_mut().take(cap) {
                        match self.llm.enrich_chunk_metadata(cfg, &chunk.text).await {
                            Ok((summary, tags)) => {
                                chunk.llm_summary = if summary.is_empty() { None } else { Some(summary) };
                                chunk.llm_tags = tags;
                            }
                            Err(err) => {
                                warn!(chunk_id = %chunk.chunk_id, error = %err, "Skipping LLM enrichment for chunk");
                            }
                        }
                    }
                }
            }
        }

        self.vector_store.ensure_collection(qdrant_override).await?;

        let mut stored = 0usize;
        for (batch_idx, batch) in parsed.chunks.chunks(EMBED_BATCH_SIZE).enumerate() {
            self.update_job(job_id, |j| {
                j.status = JobStatus::Embedding;
                j.stage_label = format!(
                    "Embedding batch {} ({}/{} chunks)",
                    batch_idx + 1,
                    stored,
                    total_chunks
                );
                let pct = 35 + ((stored as f64 / total_chunks.max(1) as f64) * 55.0) as u8;
                j.progress_pct = pct.min(90);
            })
            .await;

            // Contextual retrieval prefix improves dense+sparse recall while storing clean text in payload.
            let texts: Vec<String> = batch
                .iter()
                .map(|c| format!("[{} | {}] {}", c.doc_name, c.section_title, c.text))
                .collect();
            let sparse_vecs: Vec<_> = texts.iter().map(|t| encode_document_sparse(t)).collect();
            let dense_vecs = self
                .embeddings
                .embed_batch(texts, Some(EMBED_BATCH_SIZE))
                .await?;

            self.update_job(job_id, |j| {
                j.status = JobStatus::Storing;
                j.stage_label = format!("Storing vectors in Qdrant ({}/{})", stored, total_chunks);
            })
            .await;

            self.vector_store
                .upsert_chunks(batch, &dense_vecs, &sparse_vecs, qdrant_override)
                .await?;

            stored += batch.len();
            self.update_job(job_id, |j| {
                j.chunks_stored = stored;
                let pct = 35 + ((stored as f64 / total_chunks.max(1) as f64) * 60.0) as u8;
                j.progress_pct = pct.min(96);
            })
            .await;
        }

        let doc_info = DocumentInfo {
            doc_id: doc_id.to_string(),
            filename: filename.to_string(),
            pages: parsed.pages,
            sections: section_count,
            chunks: total_chunks,
            file_size_bytes,
            ingested_at: Utc::now().to_rfc3339(),
            llm_enriched: enriched,
        };
        self.vector_store.register_document(doc_info.clone()).await?;
        self.cache.write().await.clear();

        self.update_job(job_id, |j| {
            j.status = JobStatus::Completed;
            j.stage_label = "Completed and indexed in Qdrant".to_string();
            j.progress_pct = 100;
            j.document = Some(doc_info.clone());
        })
        .await;

        Ok(doc_info)
    }

    /// Synchronous helper for CLI pre-ingestion (`src/bin/ingest_pdf.rs`).
    pub async fn ingest_file_cli(
        &self,
        path: &Path,
        display_name: &str,
        batch_size: usize,
    ) -> Result<DocumentInfo> {
        let t0 = std::time::Instant::now();
        let file_size_bytes = std::fs::metadata(path)?.len();
        let path_owned = path.to_path_buf();
        let display_for_extract = display_name.to_string();
        info!(file = %path.display(), size_bytes = file_size_bytes, "Stage 1/4: Extracting document pages");
        let pages = tokio::task::spawn_blocking(move || {
            let ext = path_owned
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_lowercase();
            if ext == "pdf" {
                extract_pages_from_path(&path_owned)
            } else {
                let bytes = std::fs::read(&path_owned)?;
                extract_pages_for_document(&display_for_extract, &bytes)
            }
        })
        .await??;
        let non_empty_pages = pages.iter().filter(|p| !p.text.trim().is_empty()).count();
        info!(
            pages = pages.len(),
            non_empty_pages,
            elapsed_s = format!("{:.2}", t0.elapsed().as_secs_f64()),
            "PDF extraction finished"
        );

        let t1 = std::time::Instant::now();
        let doc_id = Uuid::new_v5(
            &Uuid::NAMESPACE_URL,
            format!("vectorforge://doc/{}", display_name).as_bytes(),
        )
        .to_string();
        let doc_id_clone = doc_id.clone();
        let name_clone = display_name.to_string();
        let chunk_size = self.chunk_size;
        let chunk_overlap = self.chunk_overlap;
        let parsed = tokio::task::spawn_blocking(move || {
            build_parsed_document(&doc_id_clone, &name_clone, pages, chunk_size, chunk_overlap)
        })
        .await?;
        info!(
            sections = parsed.sections.len(),
            chunks = parsed.chunks.len(),
            elapsed_s = format!("{:.2}", t1.elapsed().as_secs_f64()),
            "Stage 2/4: Section detection, chunking & metadata finished"
        );

        self.vector_store.ensure_collection(None).await?;

        let total = parsed.chunks.len();
        let mut stored = 0usize;
        let t2 = std::time::Instant::now();
        let eff_batch = batch_size.max(16);

        info!(
            total_chunks = total,
            batch_size = eff_batch,
            "Stage 3-4/4: Generating dense (BGE) + sparse (BM25) vectors and upserting to Qdrant"
        );

        for (i, batch) in parsed.chunks.chunks(eff_batch).enumerate() {
            let texts: Vec<String> = batch
                .iter()
                .map(|c| format!("[{} | {}] {}", c.doc_name, c.section_title, c.text))
                .collect();
            let sparse_vecs: Vec<_> = texts.iter().map(|t| encode_document_sparse(t)).collect();
            let dense_vecs = self.embeddings.embed_batch(texts, Some(eff_batch)).await?;
            self.vector_store
                .upsert_chunks(batch, &dense_vecs, &sparse_vecs, None)
                .await?;
            stored += batch.len();

            if (i + 1) % 5 == 0 || stored == total {
                let elapsed = t2.elapsed().as_secs_f64();
                let rate = stored as f64 / elapsed.max(0.001);
                let eta = (total.saturating_sub(stored)) as f64 / rate.max(0.001);
                info!(
                    progress = format!("{}/{} ({:.1}%)", stored, total, (stored as f64 / total.max(1) as f64) * 100.0),
                    chunks_per_sec = format!("{:.1}", rate),
                    eta_s = format!("{:.0}s", eta),
                    "Indexing progress"
                );
            }
        }

        let doc_info = DocumentInfo {
            doc_id,
            filename: display_name.to_string(),
            pages: parsed.pages,
            sections: parsed.sections.len(),
            chunks: total,
            file_size_bytes,
            ingested_at: Utc::now().to_rfc3339(),
            llm_enriched: false,
        };
        self.vector_store.register_document(doc_info.clone()).await?;
        self.cache.write().await.clear();
        info!(
            total_elapsed_s = format!("{:.1}", t0.elapsed().as_secs_f64()),
            "Document fully indexed into Qdrant!"
        );
        Ok(doc_info)
    }
}
