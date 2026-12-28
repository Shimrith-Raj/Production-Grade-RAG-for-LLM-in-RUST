use crate::config::AppConfig;
use crate::services::embedding::EmbeddingService;
use crate::services::ingestion::IngestionService;
use crate::services::llm_provider::LlmProviderClient;
use crate::services::orchestrator::{new_retrieval_cache, OrchestratorService};
use crate::services::reranker::RerankerService;
use crate::services::vector_store::VectorStoreService;
use anyhow::Result;

#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub embeddings: EmbeddingService,
    pub reranker: RerankerService,
    pub vector_store: VectorStoreService,
    pub ingestion: IngestionService,
    pub orchestrator: OrchestratorService,
}

impl AppState {
    pub fn new(config: AppConfig) -> Result<Self> {
        std::fs::create_dir_all(&config.data_dir).ok();
        std::fs::create_dir_all(&config.fastembed_cache_dir).ok();

        let embeddings = EmbeddingService::new(config.fastembed_cache_dir.clone());
        let reranker = RerankerService::new(config.fastembed_cache_dir.clone());
        let vector_store = VectorStoreService::new(
            config.qdrant_url.clone(),
            config.qdrant_api_key.clone(),
            config.qdrant_collection.clone(),
            config.registry_path(),
        )?;
        let llm = LlmProviderClient::new();
        let cache = new_retrieval_cache();
        let ingestion = IngestionService::new(
            embeddings.clone(),
            vector_store.clone(),
            llm.clone(),
            config.chunk_size,
            config.chunk_overlap,
            cache.clone(),
        );
        let orchestrator = OrchestratorService::new(
            embeddings.clone(),
            reranker.clone(),
            vector_store.clone(),
            llm,
            cache,
        );

        Ok(Self {
            config,
            embeddings,
            reranker,
            vector_store,
            ingestion,
            orchestrator,
        })
    }
}
