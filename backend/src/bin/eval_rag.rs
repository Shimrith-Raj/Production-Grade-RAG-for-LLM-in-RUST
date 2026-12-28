use clap::Parser;
use std::path::PathBuf;
use tracing::info;
use tracing_subscriber::EnvFilter;
use vectorforge_rag::config::AppConfig;
use vectorforge_rag::models::RetrievalOptions;
use vectorforge_rag::services::evaluation::{
    compute_mrr, compute_ndcg_at_k, compute_recall_at_k, is_chunk_relevant, summarize_results,
    EvalCase, EvalCaseResult, EvalReport,
};
use vectorforge_rag::state::AppState;

#[derive(Parser, Debug)]
#[command(
    name = "eval-rag",
    about = "Evaluate VectorForge RAG retrieval quality (Recall@K, Hit Rate, MRR, NDCG@K, P50/P95/P99)"
)]
struct Args {
    /// Path to JSON array of EvalCase items
    #[arg(long, default_value = "eval/sample_dataset.json")]
    dataset: PathBuf,

    /// Top-K chunks evaluated per query
    #[arg(long, default_value_t = 5)]
    top_k: usize,

    /// Search mode: hybrid | dense | sparse | compare
    #[arg(long, default_value = "compare")]
    mode: String,

    /// Optional output path to write full JSON evaluation report
    #[arg(long)]
    json_out: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let raw = std::fs::read_to_string(&args.dataset)?;
    let cases: Vec<EvalCase> = serde_json::from_str(&raw)?;
    if cases.is_empty() {
        anyhow::bail!("Dataset '{}' contains zero evaluation cases.", args.dataset.display());
    }

    let modes: Vec<&str> = match args.mode.trim().to_lowercase().as_str() {
        "hybrid" => vec!["hybrid"],
        "dense" => vec!["dense"],
        "sparse" => vec!["sparse"],
        "compare" => vec!["hybrid", "dense", "sparse"],
        other => anyhow::bail!("Unknown mode '{}'. Use hybrid | dense | sparse | compare.", other),
    };

    let config = AppConfig::from_env();
    let state = AppState::new(config)?;

    info!("Warming up ONNX embedding and reranker models...");
    let (e_res, r_res) = tokio::join!(state.embeddings.warmup(), state.reranker.warmup());
    e_res?;
    r_res?;

    let mut reports: Vec<EvalReport> = Vec::new();
    for mode in modes {
        info!(mode, cases = cases.len(), top_k = args.top_k, "Running evaluation mode");
        state.orchestrator.invalidate_cache().await;

        let options = RetrievalOptions {
            search_mode: mode.to_string(),
            enable_adjacent: true,
            enable_rerank: true,
            min_rerank_score: 0.0,
        };

        let mut results = Vec::with_capacity(cases.len());
        for case in &cases {
            let (chunks, trace) = state
                .orchestrator
                .retrieve_with_options(&case.query, args.top_k, &[], &options, None)
                .await?;
            let rels: Vec<bool> = chunks.iter().map(|c| is_chunk_relevant(c, case)).collect();
            let total_expected = case
                .expected_sections
                .len()
                .max(case.expected_pages.len())
                .max(1);
            let recall_at_k = compute_recall_at_k(&rels, total_expected, args.top_k);
            let hit = rels.iter().any(|&r| r);
            let mrr = compute_mrr(&rels);
            let ndcg_at_k = compute_ndcg_at_k(&rels, total_expected, args.top_k);

            results.push(EvalCaseResult {
                id: case.id.clone(),
                query: case.query.clone(),
                recall_at_k,
                hit,
                mrr,
                ndcg_at_k,
                latency_ms: trace.total_duration_ms,
                top_section: chunks.first().map(|c| c.section_title.clone()),
                top_page: chunks.first().map(|c| c.page_number),
            });
        }

        let summary = summarize_results(mode, &results);
        reports.push(EvalReport {
            summary,
            cases: results,
        });
    }

    println!(
        "\n| Mode | Recall@{} | Hit Rate | MRR | NDCG@{} | P50 ms | P95 ms |",
        args.top_k, args.top_k
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for r in &reports {
        let s = &r.summary;
        println!(
            "| {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.1} | {:.1} |",
            s.mode,
            s.avg_recall_at_k,
            s.avg_hit_rate,
            s.avg_mrr,
            s.avg_ndcg_at_k,
            s.latency_p50_ms,
            s.latency_p95_ms
        );
    }

    if let Some(out_path) = args.json_out {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&out_path, serde_json::to_string_pretty(&reports)?)?;
        info!(path = %out_path.display(), "Saved JSON evaluation report");
    }

    Ok(())
}
