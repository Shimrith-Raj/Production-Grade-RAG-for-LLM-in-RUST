use clap::Parser;
use std::path::PathBuf;
use tracing::info;
use tracing_subscriber::EnvFilter;
use vectorforge_rag::config::AppConfig;
use vectorforge_rag::state::AppState;

#[derive(Parser, Debug)]
#[command(name = "ingest-pdf", about = "Pre-ingest a PDF into Qdrant using VectorForge RAG (pure Rust)")]
struct Args {
    /// Path to the PDF file to ingest
    #[arg(long)]
    file: PathBuf,

    /// Display name stored in Qdrant metadata
    #[arg(long)]
    name: Option<String>,

    /// Batch size for dense embedding & Qdrant upsert
    #[arg(long, default_value_t = 64)]
    batch_size: usize,

    /// Optional verification query to run right after ingestion
    #[arg(long)]
    verify_query: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,vectorforge_rag=info")),
        )
        .init();

    let args = Args::parse();
    if !args.file.exists() {
        anyhow::bail!("PDF file not found: {}", args.file.display());
    }

    let display_name = args.name.unwrap_or_else(|| {
        args.file
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "document.pdf".to_string())
    });

    let config = AppConfig::from_env();
    let state = AppState::new(config)?;

    let doc = state
        .ingestion
        .ingest_file_cli(&args.file, &display_name, args.batch_size)
        .await?;

    println!(
        "\n=== INGESTION COMPLETE ===\nDoc ID:   {}\nFilename: {}\nPages:    {}\nSections: {}\nChunks:   {}",
        doc.doc_id, doc.filename, doc.pages, doc.sections, doc.chunks
    );

    if let Some(q) = args.verify_query {
        info!(query = %q, "Running verification retrieval pipeline (RRF + Adjacent + BGE Reranker)");
        let (chunks, trace) = state.orchestrator.retrieve_only(&q, 5, &[], None).await?;
        println!(
            "\n=== VERIFICATION QUERY: '{}' ===\nRRF candidates: {} | Adjacent added: {} | Rerank input: {} | Total ms: {:.1}",
            q, trace.rrf_candidates_count, trace.adjacent_added_count, trace.total_reranked_input, trace.total_duration_ms
        );
        for c in chunks {
            let snippet: String = c.text.chars().take(160).collect();
            println!(
                "  [{}] ({}, p.{}, score={:.3} / {:.1}%, section='{}') {}...",
                c.citation_index, c.origin, c.page_number, c.rerank_score, c.normalized_score, c.section_title, snippet
            );
        }
    }

    Ok(())
}
