use std::env;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub data_dir: PathBuf,
    pub fastembed_cache_dir: PathBuf,
    pub qdrant_url: String,
    pub qdrant_api_key: Option<String>,
    pub qdrant_collection: String,
    pub default_top_k: usize,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub cors_origins: Vec<String>,
    pub allow_private_override_urls: bool,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let _ = dotenvy::dotenv();
        let _ = dotenvy::from_filename("../.env");

        let host = env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = env::var("PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(8000);

        let data_dir = env::var("DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                if PathBuf::from("../data").exists() {
                    PathBuf::from("../data")
                } else {
                    PathBuf::from("./data")
                }
            });

        let fastembed_cache_dir = env::var("FASTEMBED_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("./.fastembed_cache"));

        let qdrant_url =
            env::var("QDRANT_URL").unwrap_or_else(|_| "http://127.0.0.1:6334".to_string());

        let qdrant_api_key = env::var("QDRANT_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let qdrant_collection =
            env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "rag_documents".to_string());

        let default_top_k = env::var("DEFAULT_TOP_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(5);

        let chunk_size = env::var("CHUNK_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1200);

        let chunk_overlap = env::var("CHUNK_OVERLAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(150);

        let cors_origins = env::var("CORS_ORIGINS")
            .unwrap_or_else(|_| "http://localhost:3000,http://127.0.0.1:3000".to_string())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let allow_private_override_urls = env::var("ALLOW_PRIVATE_OVERRIDE_URLS")
            .ok()
            .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
            .unwrap_or(false);

        Self {
            host,
            port,
            data_dir,
            fastembed_cache_dir,
            qdrant_url,
            qdrant_api_key,
            qdrant_collection,
            default_top_k,
            chunk_size,
            chunk_overlap,
            cors_origins,
            allow_private_override_urls,
        }
    }

    pub fn registry_path(&self) -> PathBuf {
        self.data_dir.join("documents.json")
    }
}
