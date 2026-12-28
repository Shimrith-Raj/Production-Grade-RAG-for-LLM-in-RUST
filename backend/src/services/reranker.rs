use anyhow::{Context, Result};
use fastembed::{RerankInitOptions, RerankerModel, TextRerank};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tracing::info;

pub const RERANK_MODEL_NAME: &str = "BAAI/bge-reranker-base";

#[derive(Debug, Clone)]
pub struct RerankedResult {
    pub index: usize,
    pub score: f32,
}

/// Thread-safe wrapper around Rust `fastembed::TextRerank` (`BAAI/bge-reranker-base`).
#[derive(Clone)]
pub struct RerankerService {
    cache_dir: PathBuf,
    model: Arc<Mutex<Option<TextRerank>>>,
}

impl RerankerService {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self {
            cache_dir,
            model: Arc::new(Mutex::new(None)),
        }
    }

    fn ensure_loaded<'a>(
        cache_dir: &PathBuf,
        slot: &'a mut Option<TextRerank>,
    ) -> Result<&'a mut TextRerank> {
        if slot.is_none() {
            std::fs::create_dir_all(cache_dir).ok();
            info!(model = RERANK_MODEL_NAME, cache = %cache_dir.display(), "Loading cross-encoder reranker via FastEmbed");
            let opts = RerankInitOptions::new(RerankerModel::BGERerankerBase)
                .with_cache_dir(cache_dir.clone())
                .with_show_download_progress(true);
            let engine = TextRerank::try_new(opts)
                .context("Failed to initialize FastEmbed TextRerank (BAAI/bge-reranker-base)")?;
            *slot = Some(engine);
            info!(model = RERANK_MODEL_NAME, "Cross-encoder reranker ready");
        }
        Ok(slot.as_mut().unwrap())
    }

    pub async fn warmup(&self) -> Result<()> {
        let cache_dir = self.cache_dir.clone();
        let model = self.model.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = model
                .lock()
                .map_err(|_| anyhow::anyhow!("Reranker mutex poisoned"))?;
            let _ = Self::ensure_loaded(&cache_dir, &mut guard)?;
            Ok::<_, anyhow::Error>(())
        })
        .await
        .context("Reranker warmup task panicked")?
    }

    /// Rerank candidate passages against the query using `BAAI/bge-reranker-base`.
    /// Returns results sorted descending by relevance score.
    pub async fn rerank(
        &self,
        query: String,
        documents: Vec<String>,
        top_k: Option<usize>,
    ) -> Result<Vec<RerankedResult>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let cache_dir = self.cache_dir.clone();
        let model = self.model.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = model
                .lock()
                .map_err(|_| anyhow::anyhow!("Reranker mutex poisoned"))?;
            let engine = Self::ensure_loaded(&cache_dir, &mut guard)?;
            let mut results = engine
                .rerank(query, documents, false, None)
                .context("FastEmbed cross-encoder reranking failed")?;
            results.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if let Some(k) = top_k {
                results.truncate(k);
            }
            Ok(results
                .into_iter()
                .map(|r| RerankedResult {
                    index: r.index,
                    score: r.score,
                })
                .collect())
        })
        .await
        .context("Reranker task panicked")?
    }
}
