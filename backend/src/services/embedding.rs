use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tracing::info;

pub const DENSE_MODEL_NAME: &str = "BAAI/bge-small-en-v1.5";
pub const DENSE_VECTOR_DIM: u64 = 384;

/// Thread-safe wrapper around Rust `fastembed::TextEmbedding` (`BAAI/bge-small-en-v1.5`).
/// Lazily initialized on first use so the server boots immediately.
#[derive(Clone)]
pub struct EmbeddingService {
    cache_dir: PathBuf,
    model: Arc<Mutex<Option<TextEmbedding>>>,
}

impl EmbeddingService {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self {
            cache_dir,
            model: Arc::new(Mutex::new(None)),
        }
    }

    fn ensure_loaded<'a>(
        cache_dir: &PathBuf,
        slot: &'a mut Option<TextEmbedding>,
    ) -> Result<&'a mut TextEmbedding> {
        if slot.is_none() {
            std::fs::create_dir_all(cache_dir).ok();
            info!(model = DENSE_MODEL_NAME, cache = %cache_dir.display(), "Loading dense embedding model via FastEmbed");
            let opts = TextInitOptions::new(EmbeddingModel::BGESmallENV15)
                .with_cache_dir(cache_dir.clone())
                .with_show_download_progress(true);
            let engine = TextEmbedding::try_new(opts)
                .context("Failed to initialize FastEmbed TextEmbedding (BAAI/bge-small-en-v1.5)")?;
            *slot = Some(engine);
            info!(model = DENSE_MODEL_NAME, "Dense embedding model ready");
        }
        Ok(slot.as_mut().unwrap())
    }

    pub async fn warmup(&self) -> Result<()> {
        let cache_dir = self.cache_dir.clone();
        let model = self.model.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = model
                .lock()
                .map_err(|_| anyhow::anyhow!("Embedding mutex poisoned"))?;
            let _ = Self::ensure_loaded(&cache_dir, &mut guard)?;
            Ok::<_, anyhow::Error>(())
        })
        .await
        .context("Embedding warmup task panicked")?
    }

    /// Generate 384-dim L2-normalized dense vectors for a batch of passages/queries.
    pub async fn embed_batch(&self, texts: Vec<String>, batch_size: Option<usize>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let cache_dir = self.cache_dir.clone();
        let model = self.model.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = model
                .lock()
                .map_err(|_| anyhow::anyhow!("Embedding mutex poisoned"))?;
            let engine = Self::ensure_loaded(&cache_dir, &mut guard)?;
            engine
                .embed(texts, batch_size.or(Some(64)))
                .context("FastEmbed dense embedding inference failed")
        })
        .await
        .context("Embedding task panicked")?
    }
}
