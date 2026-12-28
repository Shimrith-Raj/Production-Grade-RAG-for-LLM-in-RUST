use crate::models::RetrievedChunk;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    pub query: String,
    #[serde(default)]
    pub expected_sections: Vec<String>,
    #[serde(default)]
    pub expected_pages: Vec<usize>,
    #[serde(default)]
    pub expected_keywords: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCaseResult {
    pub id: String,
    pub query: String,
    pub recall_at_k: f64,
    pub hit: bool,
    pub mrr: f64,
    pub ndcg_at_k: f64,
    pub latency_ms: f64,
    pub top_section: Option<String>,
    pub top_page: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    pub mode: String,
    pub total_cases: usize,
    pub avg_recall_at_k: f64,
    pub avg_hit_rate: f64,
    pub avg_mrr: f64,
    pub avg_ndcg_at_k: f64,
    pub latency_p50_ms: f64,
    pub latency_p95_ms: f64,
    pub latency_p99_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub summary: EvalSummary,
    pub cases: Vec<EvalCaseResult>,
}

/// Determine whether a retrieved chunk satisfies an evaluation case's ground-truth criteria.
/// Matches if the chunk hits any expected section substring, expected page number, or
/// contains all expected keywords (case-insensitive).
pub fn is_chunk_relevant(chunk: &RetrievedChunk, case: &EvalCase) -> bool {
    let section_lower = chunk.section_title.to_lowercase();
    let text_lower = chunk.text.to_lowercase();

    if case
        .expected_sections
        .iter()
        .any(|s| !s.trim().is_empty() && section_lower.contains(&s.trim().to_lowercase()))
    {
        return true;
    }
    if case.expected_pages.contains(&chunk.page_number) {
        return true;
    }
    if !case.expected_keywords.is_empty()
        && case
            .expected_keywords
            .iter()
            .all(|kw| text_lower.contains(&kw.trim().to_lowercase()))
    {
        return true;
    }
    false
}

/// Compute binary Recall@K capped by the number of expected targets (defaults to 1 if unspecified).
pub fn compute_recall_at_k(relevances: &[bool], total_expected: usize, k: usize) -> f64 {
    let denom = total_expected.max(1) as f64;
    let hits = relevances.iter().take(k).filter(|&&r| r).count() as f64;
    (hits / denom).min(1.0)
}

/// Compute Mean Reciprocal Rank (single-query RR: `1 / rank_of_first_relevant_chunk`).
pub fn compute_mrr(relevances: &[bool]) -> f64 {
    relevances
        .iter()
        .position(|&r| r)
        .map(|idx| 1.0 / (idx as f64 + 1.0))
        .unwrap_or(0.0)
}

/// Compute Normalized Discounted Cumulative Gain (binary relevance) at rank K.
pub fn compute_ndcg_at_k(relevances: &[bool], total_expected: usize, k: usize) -> f64 {
    let dcg: f64 = relevances
        .iter()
        .take(k)
        .enumerate()
        .filter(|(_, &r)| r)
        .map(|(idx, _)| 1.0 / (idx as f64 + 2.0).log2())
        .sum();

    let ideal_hits = total_expected.max(1).min(k);
    let idcg: f64 = (0..ideal_hits)
        .map(|idx| 1.0 / (idx as f64 + 2.0).log2())
        .sum();

    if idcg <= f64::EPSILON {
        0.0
    } else {
        (dcg / idcg).min(1.0)
    }
}

/// Compute nearest-rank percentile (`pct` in `0.0..=100.0`) from a slice of numbers.
pub fn compute_percentile(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let clamped = pct.clamp(0.0, 100.0);
    let rank = ((clamped / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

pub fn summarize_results(mode: &str, results: &[EvalCaseResult]) -> EvalSummary {
    let n = results.len();
    if n == 0 {
        return EvalSummary {
            mode: mode.to_string(),
            total_cases: 0,
            avg_recall_at_k: 0.0,
            avg_hit_rate: 0.0,
            avg_mrr: 0.0,
            avg_ndcg_at_k: 0.0,
            latency_p50_ms: 0.0,
            latency_p95_ms: 0.0,
            latency_p99_ms: 0.0,
        };
    }

    let nf = n as f64;
    let avg_recall_at_k = results.iter().map(|r| r.recall_at_k).sum::<f64>() / nf;
    let avg_hit_rate = results.iter().filter(|r| r.hit).count() as f64 / nf;
    let avg_mrr = results.iter().map(|r| r.mrr).sum::<f64>() / nf;
    let avg_ndcg_at_k = results.iter().map(|r| r.ndcg_at_k).sum::<f64>() / nf;
    let latencies: Vec<f64> = results.iter().map(|r| r.latency_ms).collect();

    EvalSummary {
        mode: mode.to_string(),
        total_cases: n,
        avg_recall_at_k,
        avg_hit_rate,
        avg_mrr,
        avg_ndcg_at_k,
        latency_p50_ms: compute_percentile(&latencies, 50.0),
        latency_p95_ms: compute_percentile(&latencies, 95.0),
        latency_p99_ms: compute_percentile(&latencies, 99.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mk_chunk(section: &str, page: usize, text: &str) -> RetrievedChunk {
        RetrievedChunk {
            citation_index: 1,
            chunk_id: "id".to_string(),
            doc_id: "d".to_string(),
            doc_name: "policy.pdf".to_string(),
            text: text.to_string(),
            section_title: section.to_string(),
            page_number: page,
            chunk_index: 0,
            origin: "rrf".to_string(),
            rrf_score: Some(0.5),
            rerank_score: 1.0,
            normalized_score: 73.1,
            metadata: json!({}),
        }
    }

    #[test]
    fn recall_mrr_ndcg_exact_values() {
        // Rank 2 is relevant out of 1 expected item
        let rel = vec![false, true, false, false, false];
        assert!((compute_recall_at_k(&rel, 1, 5) - 1.0).abs() < 1e-9);
        assert!((compute_mrr(&rel) - 0.5).abs() < 1e-9);
        let expected_ndcg = (1.0 / 3.0_f64.log2()) / (1.0 / 2.0_f64.log2());
        assert!((compute_ndcg_at_k(&rel, 1, 5) - expected_ndcg).abs() < 1e-9);

        // Two relevant out of two expected at ranks 1 and 3
        let rel2 = vec![true, false, true, false];
        assert!((compute_recall_at_k(&rel2, 2, 4) - 1.0).abs() < 1e-9);
        assert!((compute_mrr(&rel2) - 1.0).abs() < 1e-9);
        assert!((compute_recall_at_k(&rel2, 2, 2) - 0.5).abs() < 1e-9);

        // No relevant hits
        let none = vec![false, false, false];
        assert_eq!(compute_mrr(&none), 0.0);
        assert_eq!(compute_recall_at_k(&none, 2, 3), 0.0);
        assert_eq!(compute_ndcg_at_k(&none, 2, 3), 0.0);
    }

    #[test]
    fn percentiles_nearest_rank() {
        let vals = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0];
        assert_eq!(compute_percentile(&vals, 50.0), 50.0);
        assert_eq!(compute_percentile(&vals, 95.0), 100.0);
        assert_eq!(compute_percentile(&vals, 99.0), 100.0);
        assert_eq!(compute_percentile(&[], 50.0), 0.0);
    }

    #[test]
    fn chunk_relevance_checks_section_page_and_keywords() {
        let case = EvalCase {
            id: "c1".to_string(),
            query: "carryover".to_string(),
            expected_sections: vec!["512.321".to_string()],
            expected_pages: vec![388],
            expected_keywords: vec!["annual leave".to_string(), "carryover".to_string()],
        };
        assert!(is_chunk_relevant(&mk_chunk("512.321 Maximum Carryover", 1, "x"), &case));
        assert!(is_chunk_relevant(&mk_chunk("Other", 388, "x"), &case));
        assert!(is_chunk_relevant(&mk_chunk("Other", 1, "Annual leave carryover cap"), &case));
        assert!(!is_chunk_relevant(&mk_chunk("Other", 1, "Sick leave rules"), &case));
    }
}
