//! # Formal Mathematical Proof Suite for VectorForge RAG
//!
//! Every test in this module is structured as:
//! - **Theorem**: Explicit mathematical specification with domain and quantifier.
//! - **Axiom Verifier (Oracle)**: Pure predicate returning `Result<(), String>` so
//!   violations produce an exact counterexample witness.
//! - **Proof**: Universal quantification via `proptest` (hundreds of generated
//!   inputs across the domain) and/or closed-form analytical identities.
//! - **Meta-Proof (Soundness)**: Negative counterexample proving the axiom verifier
//!   itself rejects invalid states (so a passing test cannot be vacuous).

use proptest::prelude::*;
use serde_json::json;
use std::collections::HashSet;
use std::path::PathBuf;
use vectorforge_rag::models::ChunkRecord;
use vectorforge_rag::services::embedding::EmbeddingService;
use vectorforge_rag::services::orchestrator::{
    build_rerank_passage, compute_rrf_score, normalize_logit_score, prune_rerank_candidates,
    query_token_jaccard,
};
use vectorforge_rag::services::pdf_parser::{build_parsed_document, ParsedPage};
use vectorforge_rag::services::reranker::RerankerService;
use vectorforge_rag::services::sparse::{encode_document_sparse, SparseEmbedding};
use vectorforge_rag::services::vector_store::{collect_missing_neighbor_ids, CandidateChunk};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25_AVGDL: f32 = 180.0;
const HASH_SPACE_BOUND: u32 = 0x0100_0000; // 2^24

// ============================================================================
// THEOREM 1: BM25 Sparse Vector Algebraic Bounds, Closed-Form & Monotonicity
// ============================================================================

/// Axiom verifier for a BM25 sparse vector `s = (I, W)`:
/// 1. `|I| = |W|`
/// 2. `∀ j < |I| - 1: I[j] < I[j+1]` (strictly increasing, therefore duplicate-free)
/// 3. `∀ j: I[j] < 2^24` (bounded index space)
/// 4. `∀ j: w_j ∈ (0, k1 + 1)` and finite (strict BM25 saturation bounds)
fn verify_sparse_axioms(s: &SparseEmbedding) -> Result<(), String> {
    if s.indices.len() != s.values.len() {
        return Err(format!(
            "Length mismatch: |I|={} != |W|={}",
            s.indices.len(),
            s.values.len()
        ));
    }
    for j in 0..s.indices.len() {
        let idx = s.indices[j];
        let w = s.values[j];
        if idx >= HASH_SPACE_BOUND {
            return Err(format!(
                "Index out of range at j={}: {} >= 2^24",
                j, idx
            ));
        }
        if j + 1 < s.indices.len() && idx >= s.indices[j + 1] {
            return Err(format!(
                "Indices not strictly increasing at j={}: {} >= {}",
                j, idx, s.indices[j + 1]
            ));
        }
        if !w.is_finite() || w <= 0.0 || w >= BM25_K1 + 1.0 {
            return Err(format!(
                "Weight out of open interval (0, {:.2}) at j={}: {}",
                BM25_K1 + 1.0,
                j,
                w
            ));
        }
    }
    Ok(())
}

/// **Theorem 1a (Closed-Form Identity & Monotonicity):**
/// For a document consisting strictly of `t` repetitions of a single non-stopword token
/// (with `t ∈ {1, 2, 5, 10, 50, 200}`):
/// `|w(t) - (t·(k1 + 1)) / (t + k1·(1 - b + b·t/avgdl))| < 1e-5`,
/// `w(t)` is strictly increasing in `t`, and marginal gain decreases (sublinear saturation).
#[test]
fn theorem_1a_bm25_closed_form_and_saturation() {
    let counts = [1usize, 2, 5, 10, 50, 200];
    let mut prev_w = 0.0_f32;
    let mut prev_marginal = f32::INFINITY;
    let mut prev_t = 0usize;

    for t in counts {
        let doc = vec!["carryover"; t].join(" ");
        let vec = encode_document_sparse(&doc);
        verify_sparse_axioms(&vec).expect("Sparse axioms must hold for single-token doc");
        assert_eq!(vec.indices.len(), 1, "Single unique term must yield |I|=1");

        let w = vec.values[0];
        let tf = t as f32;
        let expected = (tf * (BM25_K1 + 1.0))
            / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (tf / BM25_AVGDL)));
        assert!(
            (w - expected).abs() < 1e-5,
            "Closed-form BM25 mismatch for t={}: got {}, expected {}",
            t,
            w,
            expected
        );

        assert!(
            w > prev_w,
            "Strict monotonicity violated: w({})={} <= w({})={}",
            t,
            w,
            prev_t,
            prev_w
        );
        if prev_t > 0 {
            let marginal = (w - prev_w) / ((t - prev_t) as f32);
            assert!(
                marginal < prev_marginal,
                "Sublinear saturation violated at t={}: marginal={} >= prev={}",
                t,
                marginal,
                prev_marginal
            );
            prev_marginal = marginal;
        }
        prev_w = w;
        prev_t = t;
    }
}

/// **Theorem 1c (Meta-Proof — Soundness of Sparse Oracle):**
/// The axiom verifier MUST reject unsorted indices, duplicate indices, out-of-range indices,
/// and weights violating `(0, k1 + 1)`.
#[test]
fn theorem_1c_meta_proof_sparse_oracle_rejects_violations() {
    let unsorted = SparseEmbedding {
        indices: vec![42, 10],
        values: vec![0.8, 0.9],
    };
    assert!(verify_sparse_axioms(&unsorted).is_err(), "Must reject unsorted indices");

    let duplicate = SparseEmbedding {
        indices: vec![10, 10],
        values: vec![0.8, 0.9],
    };
    assert!(verify_sparse_axioms(&duplicate).is_err(), "Must reject duplicate indices");

    let out_of_range = SparseEmbedding {
        indices: vec![HASH_SPACE_BOUND],
        values: vec![1.0],
    };
    assert!(verify_sparse_axioms(&out_of_range).is_err(), "Must reject index >= 2^24");

    let unbounded_weight = SparseEmbedding {
        indices: vec![1],
        values: vec![BM25_K1 + 1.0],
    };
    assert!(verify_sparse_axioms(&unbounded_weight).is_err(), "Must reject w >= k1 + 1");

    let negative_weight = SparseEmbedding {
        indices: vec![1],
        values: vec![-0.1],
    };
    assert!(verify_sparse_axioms(&negative_weight).is_err(), "Must reject w <= 0");
}

// ============================================================================
// THEOREM 2: Chunk Doubly-Linked Path-Graph Isomorphism
// ============================================================================

/// Axiom verifier proving a chunk sequence `C[0..N]` forms a valid deterministic
/// doubly-linked path graph `P_N`:
/// 1. Bijective indices: `∀ i: C[i].chunk_index = i ∧ C[i].total_chunks = N`
/// 2. Unique IDs: `|{C[i].chunk_id}| = N`
/// 3. Boundary axioms (for `N > 0`): `C[0].prev = None ∧ C[N-1].next = None`
/// 4. Bidirectional symmetry: `∀ i < N - 1: C[i].next = Some(C[i+1].id) ∧ C[i+1].prev = Some(C[i].id)`
fn verify_path_graph_axioms(chunks: &[ChunkRecord]) -> Result<(), String> {
    let n = chunks.len();
    let mut seen_ids = HashSet::with_capacity(n);

    for (i, c) in chunks.iter().enumerate() {
        if c.chunk_index != i {
            return Err(format!("Index bijection violated: C[{}].chunk_index={}", i, c.chunk_index));
        }
        if c.total_chunks != n {
            return Err(format!("total_chunks mismatch at {}: {} != {}", i, c.total_chunks, n));
        }
        if !seen_ids.insert(&c.chunk_id) {
            return Err(format!("Duplicate chunk_id at i={}: {}", i, c.chunk_id));
        }
    }

    if n == 0 {
        return Ok(());
    }
    if chunks[0].prev_chunk_id.is_some() {
        return Err("Boundary axiom violated: C[0].prev_chunk_id must be None".to_string());
    }
    if chunks[n - 1].next_chunk_id.is_some() {
        return Err("Boundary axiom violated: C[N-1].next_chunk_id must be None".to_string());
    }

    for i in 0..(n - 1) {
        let next_ref = chunks[i].next_chunk_id.as_deref();
        let prev_ref = chunks[i + 1].prev_chunk_id.as_deref();
        if next_ref != Some(chunks[i + 1].chunk_id.as_str()) {
            return Err(format!("Forward link broken at i={}: {:?}", i, next_ref));
        }
        if prev_ref != Some(chunks[i].chunk_id.as_str()) {
            return Err(format!("Backward link broken at i={}: {:?}", i + 1, prev_ref));
        }
    }
    Ok(())
}

/// **Theorem 2b (Meta-Proof — Soundness of Path-Graph Oracle):**
/// Corrupting any single `prev_chunk_id`, `next_chunk_id`, or `chunk_index` must fail verification.
#[test]
fn theorem_2b_meta_proof_path_graph_oracle_rejects_corruption() {
    let pages = vec![
        ParsedPage {
            page_number: 1,
            text: "512 Annual Leave\nEmployees earn annual leave each pay period based on creditable service years and applicable postal policy rules regarding carryover limits and scheduling approval.".to_string(),
        },
        ParsedPage {
            page_number: 2,
            text: "513 Sick Leave\nSick leave protects eligible employees from loss of pay when incapacitated by illness, injury, or medical appointments requiring authorized absence documentation.".to_string(),
        },
    ];
    let parsed = build_parsed_document("meta-doc", "meta.pdf", pages, 110, 20);
    assert!(parsed.chunks.len() >= 2, "Test fixture must yield at least 2 chunks");
    verify_path_graph_axioms(&parsed.chunks).expect("Valid graph must pass");

    let mut broken_prev = parsed.chunks.clone();
    broken_prev[1].prev_chunk_id = Some("corrupted-uuid".to_string());
    assert!(verify_path_graph_axioms(&broken_prev).is_err(), "Must reject corrupted prev link");

    let mut broken_boundary = parsed.chunks.clone();
    broken_boundary[0].prev_chunk_id = Some("phantom".to_string());
    assert!(verify_path_graph_axioms(&broken_boundary).is_err(), "Must reject non-null head prev");

    let mut broken_idx = parsed.chunks.clone();
    broken_idx[0].chunk_index = 99;
    assert!(verify_path_graph_axioms(&broken_idx).is_err(), "Must reject broken index bijection");
}

// ============================================================================
// THEOREM 3: RRF Rank-Dominance & Sigmoid Normalization Axioms
// ============================================================================

fn verify_rrf_order(higher_rank: usize, lower_rank: usize, k: f32) -> Result<(), String> {
    let s_hi = compute_rrf_score(&[higher_rank], k);
    let s_lo = compute_rrf_score(&[lower_rank], k);
    if !(s_hi > s_lo) {
        return Err(format!(
            "RRF rank-dominance violated: RRF({})={} <= RRF({})={}",
            higher_rank, s_hi, lower_rank, s_lo
        ));
    }
    Ok(())
}

/// **Theorem 3c (Meta-Proof — Soundness of RRF Order Oracle):**
/// Passing an inverted pair `(r_high = 10, r_low = 2)` MUST be rejected by `verify_rrf_order`.
#[test]
fn theorem_3c_meta_proof_rrf_oracle_rejects_inversion() {
    assert!(verify_rrf_order(1, 5, 60.0).is_ok(), "Valid order (1 < 5) must pass");
    assert!(verify_rrf_order(10, 2, 60.0).is_err(), "Inverted order (10 > 2) must fail");
    assert!(verify_rrf_order(3, 3, 60.0).is_err(), "Equal ranks must fail strict dominance");
}

// ============================================================================
// THEOREM 4: Adjacent Chunk Expansion Set-Theoretic Axioms
// ============================================================================

fn verify_neighbor_axioms(rrf_hits: &[CandidateChunk], adj_ids: &[String]) -> Result<(), String> {
    let hit_ids: HashSet<&str> = rrf_hits.iter().map(|c| c.chunk_id.as_str()).collect();
    let mut allowed: HashSet<&str> = HashSet::new();
    for h in rrf_hits {
        if let Some(p) = h.prev_chunk_id.as_deref() {
            if !p.is_empty() {
                allowed.insert(p);
            }
        }
        if let Some(n) = h.next_chunk_id.as_deref() {
            if !n.is_empty() {
                allowed.insert(n);
            }
        }
    }

    // Axiom 1: Cardinality Upper Bound `|N_adj| <= 2 * |H|`
    if adj_ids.len() > 2 * rrf_hits.len() {
        return Err(format!(
            "Cardinality exceeded: |N_adj|={} > 2*|H|={}",
            adj_ids.len(),
            2 * rrf_hits.len()
        ));
    }

    let mut seen_adj: HashSet<&str> = HashSet::new();
    for id in adj_ids {
        // Axiom 2: Disjointness `N_adj ∩ IDs(H) = ∅`
        if hit_ids.contains(id.as_str()) {
            return Err(format!("Disjointness violated: '{}' already in RRF hits", id));
        }
        // Axiom 3: Uniqueness (no duplicate fetches)
        if !seen_adj.insert(id.as_str()) {
            return Err(format!("Uniqueness violated: duplicate neighbor '{}'", id));
        }
        // Axiom 4: Soundness (every returned ID is a direct prev/next of some h ∈ H)
        if !allowed.contains(id.as_str()) {
            return Err(format!("Soundness violated: '{}' is not a neighbor of any RRF hit", id));
        }
    }
    Ok(())
}

fn make_hit(id: &str, prev: Option<&str>, next: Option<&str>) -> CandidateChunk {
    CandidateChunk {
        chunk_id: id.to_string(),
        doc_id: "d".to_string(),
        doc_name: "doc.pdf".to_string(),
        text: "text".to_string(),
        section_title: "sec".to_string(),
        page_number: 1,
        chunk_index: 0,
        prev_chunk_id: prev.map(|s| s.to_string()),
        next_chunk_id: next.map(|s| s.to_string()),
        origin: "rrf".to_string(),
        rrf_score: Some(0.03),
        metadata: json!({}),
    }
}

/// **Theorem 4b (Meta-Proof — Soundness of Neighbor Expansion Oracle):**
/// Injecting an already-retrieved ID, duplicate ID, or unrelated ID must fail verification.
#[test]
fn theorem_4b_meta_proof_neighbor_oracle_rejects_violations() {
    let hits = vec![make_hit("c1", Some("c0"), Some("c2"))];
    let valid = collect_missing_neighbor_ids(&hits);
    verify_neighbor_axioms(&hits, &valid).expect("Valid neighbor list must pass");

    assert!(
        verify_neighbor_axioms(&hits, &["c1".to_string()]).is_err(),
        "Must reject ID already present in RRF hits"
    );
    assert!(
        verify_neighbor_axioms(&hits, &["c0".to_string(), "c0".to_string()]).is_err(),
        "Must reject duplicate neighbor ID"
    );
    assert!(
        verify_neighbor_axioms(&hits, &["c99".to_string()]).is_err(),
        "Must reject unreferenced/hallucinated neighbor ID"
    );
}

// ============================================================================
// UNIVERSAL QUANTIFICATION PROOFS (proptest)
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// **Theorem 1b (Universal BM25 Sparse Vector Axioms & Determinism):**
    /// `∀ s ∈ String: verify_sparse_axioms(encode(s)) = Ok ∧ encode(s) = encode(s)`.
    #[test]
    fn theorem_1b_universal_sparse_axioms_and_determinism(input in ".{0,500}") {
        let a = encode_document_sparse(&input);
        let b = encode_document_sparse(&input);
        prop_assert_eq!(&a, &b, "Referential transparency violated");
        let check = verify_sparse_axioms(&a);
        prop_assert!(check.is_ok(), "Axiom violation: {:?}", check.err());
    }

    /// **Theorem 2a (Universal Path-Graph Isomorphism & Determinism):**
    /// `∀ pages, ∀ chunk_size ∈ [100, 400]: build_parsed_document` produces a
    /// deterministic valid doubly-linked path graph `P_N`.
    #[test]
    fn theorem_2a_universal_chunk_path_graph(
        paragraphs in prop::collection::vec("[A-Za-z0-9 ,.]{30,140}", 1..12),
        chunk_size in 100usize..400,
    ) {
        let overlap = (chunk_size / 6).min(60);
        let pages: Vec<ParsedPage> = paragraphs
            .iter()
            .enumerate()
            .map(|(i, body)| ParsedPage {
                page_number: i + 1,
                text: format!("{}.{} Section Title\n{}", i + 1, 1, body),
            })
            .collect();

        let p1 = build_parsed_document("proof-doc", "proof.pdf", pages.clone(), chunk_size, overlap);
        let p2 = build_parsed_document("proof-doc", "proof.pdf", pages, chunk_size, overlap);

        prop_assert_eq!(p1.chunks.len(), p2.chunks.len(), "Determinism violated: chunk count");
        for (a, b) in p1.chunks.iter().zip(p2.chunks.iter()) {
            prop_assert_eq!(&a.chunk_id, &b.chunk_id, "Determinism violated: chunk_id");
        }
        let check = verify_path_graph_axioms(&p1.chunks);
        prop_assert!(check.is_ok(), "Path-graph violation: {:?}", check.err());
    }

    /// **Theorem 3a (Universal Sigmoid Normalization Axioms):**
    /// `∀ x ∈ [-50, 50]`:
    /// - Boundedness: `0.0 ≤ normalize(x) ≤ 100.0`
    /// - Fixed Point: `normalize(0.0) = 50.0`
    /// - Reflection Symmetry: `|normalize(x) + normalize(-x) - 100.0| ≤ 0.2` (within rounding)
    /// - Monotonicity: `x1 < x2 ⇒ normalize(x1) ≤ normalize(x2)`
    #[test]
    fn theorem_3a_universal_sigmoid_axioms(x1 in -50.0_f32..50.0_f32, x2 in -50.0_f32..50.0_f32) {
        prop_assert!((normalize_logit_score(0.0) - 50.0).abs() < 1e-4);

        let n1 = normalize_logit_score(x1);
        let n1_neg = normalize_logit_score(-x1);
        let n2 = normalize_logit_score(x2);

        prop_assert!((0.0..=100.0).contains(&n1), "Out of [0,100]: {}", n1);
        prop_assert!((0.0..=100.0).contains(&n2), "Out of [0,100]: {}", n2);
        prop_assert!(
            (n1 + n1_neg - 100.0).abs() <= 0.21,
            "Symmetry violated: {} + {} != 100", n1, n1_neg
        );
        if x1 < x2 {
            prop_assert!(n1 <= n2, "Monotonicity violated: norm({})={} > norm({})={}", x1, n1, x2, n2);
        }
    }

    /// **Theorem 3b (Universal RRF Rank-Dominance & Multi-Signal Consensus):**
    /// `∀ 1 ≤ r1 < r2 ≤ 1000`:
    /// - `RRF([r1]) > RRF([r2])`
    /// - `RRF([r1, r1]) = 2 · RRF([r1]) > RRF([r1])`
    #[test]
    fn theorem_3b_universal_rrf_dominance_and_consensus(r_a in 1usize..1000, delta in 1usize..500) {
        let r_b = r_a + delta;
        let k = 60.0_f32;
        prop_assert!(verify_rrf_order(r_a, r_b, k).is_ok());

        let single = compute_rrf_score(&[r_a], k);
        let dual = compute_rrf_score(&[r_a, r_a], k);
        prop_assert!((dual - 2.0 * single).abs() < 1e-6, "Additivity violated");
        prop_assert!(dual > single, "Consensus boost violated");
    }

    /// **Theorem 4a (Universal Set-Theoretic Adjacent Expansion Axioms):**
    /// `∀ hit sets H`: returned neighbor IDs satisfy Disjointness, Uniqueness,
    /// Cardinality `≤ 2|H|`, and Soundness.
    #[test]
    fn theorem_4a_universal_neighbor_expansion_axioms(
        edges in prop::collection::vec((0usize..12, prop::option::of(0usize..12), prop::option::of(0usize..12)), 0..12)
    ) {
        let hits: Vec<CandidateChunk> = edges
            .into_iter()
            .map(|(id, p, n)| {
                let id_s = format!("c{}", id);
                let p_s = p.map(|x| format!("c{}", x));
                let n_s = n.map(|x| format!("c{}", x));
                make_hit(&id_s, p_s.as_deref(), n_s.as_deref())
            })
            .collect();
        let neighbors = collect_missing_neighbor_ids(&hits);
        let check = verify_neighbor_axioms(&hits, &neighbors);
        prop_assert!(check.is_ok(), "Neighbor axiom violation: {:?}", check.err());
    }
}

// ============================================================================
// THEOREM 5: Dense BGE Unit-Sphere & Cross-Encoder Reranker Ordering Proof
// ============================================================================

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot / (l2_norm(a) * l2_norm(b)).max(1e-12)
}

/// **Theorem 5 (Dense BGE Unit-Sphere & Cross-Encoder Semantic Ordering):**
/// Using the real production `BAAI/bge-small-en-v1.5` embedder and `BAAI/bge-reranker-base`:
/// 1. Every dense vector `v` satisfies `dim(v) = 384`, finiteness, and `|‖v‖₂ - 1.0| < 1e-3`.
/// 2. `cos(q, d_rel) > cos(q, d_irrel)` (geometric separation on unit hypersphere `S^{383}`).
/// 3. `rerank(q, d_rel) > rerank(q, d_irrel)` (cross-encoder relevance dominance).
#[tokio::test]
#[ignore = "Downloads/loads ONNX models (~500MB); run explicitly with --ignored after warmup"]
async fn theorem_5_bge_unit_sphere_and_reranker_ordering() {
    let cache = PathBuf::from("../.fastembed_cache");
    let embedder = EmbeddingService::new(cache.clone());
    let reranker = RerankerService::new(cache);

    let query = "What is the maximum annual leave carryover limit?".to_string();
    let d_rel = "Career employees may carry over a maximum of 440 hours of annual leave from one leave year to the next.".to_string();
    let d_irrel = "Recipe for sourdough bread: mix flour, warm water, salt, and active starter, then bake in a Dutch oven.".to_string();

    let vecs = embedder
        .embed_batch(vec![query.clone(), d_rel.clone(), d_irrel.clone()], Some(3))
        .await
        .expect("Embedding inference must succeed");

    assert_eq!(vecs.len(), 3);
    for (i, v) in vecs.iter().enumerate() {
        assert_eq!(v.len(), 384, "Vector {} must have dim=384", i);
        assert!(v.iter().all(|x| x.is_finite()), "Vector {} has non-finite value", i);
        let norm = l2_norm(v);
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "Unit hypersphere axiom violated for vector {}: norm={}",
            i,
            norm
        );
    }

    let sim_rel = cosine_sim(&vecs[0], &vecs[1]);
    let sim_irrel = cosine_sim(&vecs[0], &vecs[2]);
    assert!(
        sim_rel > sim_irrel,
        "Cosine ordering violated: sim_rel={} <= sim_irrel={}",
        sim_rel,
        sim_irrel
    );

    let ranked = reranker
        .rerank(query, vec![d_irrel, d_rel], Some(2))
        .await
        .expect("Reranker inference must succeed");
    assert_eq!(ranked.len(), 2);
    assert_eq!(
        ranked[0].index, 1,
        "Cross-encoder must rank relevant policy chunk (index 1) above irrelevant recipe (index 0)"
    );
    assert!(
        ranked[0].score > ranked[1].score,
        "Cross-encoder score ordering violated: {} <= {}",
        ranked[0].score,
        ranked[1].score
    );
}

// ============================================================================
// THEOREM 6: Reranker Pruning, UTF-8 Safe Trimming & Speculative Jaccard Proofs
// ============================================================================

fn verify_pruned_pool_axioms(
    rrf_hits: &[CandidateChunk],
    pruned: &[CandidateChunk],
    top_k: usize,
) -> Result<(), String> {
    let max_pool = (top_k.saturating_add(5)).clamp(6, 14);
    if pruned.len() > max_pool {
        return Err(format!(
            "Pool bound violated: |pruned|={} > max_pool={}",
            pruned.len(),
            max_pool
        ));
    }

    let mut seen: HashSet<&str> = HashSet::new();
    for c in pruned {
        if !seen.insert(c.chunk_id.as_str()) {
            return Err(format!("Uniqueness violated: duplicate chunk_id '{}'", c.chunk_id));
        }
    }

    // RRF prefix preservation: unique leading RRF IDs up to max_pool appear first in exact order
    let mut expected_rrf: Vec<&str> = Vec::new();
    let mut rrf_seen: HashSet<&str> = HashSet::new();
    for h in rrf_hits {
        if expected_rrf.len() >= max_pool {
            break;
        }
        if rrf_seen.insert(h.chunk_id.as_str()) {
            expected_rrf.push(h.chunk_id.as_str());
        }
    }
    for (idx, exp_id) in expected_rrf.iter().enumerate() {
        let got = pruned.get(idx).map(|c| c.chunk_id.as_str());
        if got != Some(*exp_id) {
            return Err(format!(
                "RRF order preservation violated at {}: expected {:?}, got {:?}",
                idx, exp_id, got
            ));
        }
    }
    Ok(())
}

fn verify_jaccard_axioms(a: &str, b: &str) -> Result<(), String> {
    let jab = query_token_jaccard(a, b);
    let jba = query_token_jaccard(b, a);
    let jaa = query_token_jaccard(a, a);
    if !(0.0..=1.0).contains(&jab) || !jab.is_finite() {
        return Err(format!("Range violated: J(a,b)={}", jab));
    }
    if (jab - jba).abs() > 1e-6 {
        return Err(format!("Symmetry violated: J(a,b)={} != J(b,a)={}", jab, jba));
    }
    if (jaa - 1.0).abs() > 1e-6 {
        return Err(format!("Reflexivity violated: J(a,a)={} != 1.0", jaa));
    }
    Ok(())
}

/// **Theorem 6d (Meta-Proof — Soundness of Pruned Pool Oracle):**
/// Exceeding `max_pool`, duplicating an ID, or breaking RRF prefix order must fail verification.
#[test]
fn theorem_6d_meta_proof_pruning_oracle_rejects_violations() {
    let rrf = vec![
        make_hit("r1", None, None),
        make_hit("r2", None, None),
    ];
    let adj = vec![make_hit("a1", None, None)];
    let ok_pool = prune_rerank_candidates(rrf.clone(), adj, 5);
    verify_pruned_pool_axioms(&rrf, &ok_pool, 5).expect("Valid pruned pool must pass");

    let dup_pool = vec![make_hit("r1", None, None), make_hit("r1", None, None)];
    assert!(verify_pruned_pool_axioms(&rrf, &dup_pool, 5).is_err(), "Must reject duplicate ID");

    let reversed_pool = vec![make_hit("r2", None, None), make_hit("r1", None, None)];
    assert!(verify_pruned_pool_axioms(&rrf, &reversed_pool, 5).is_err(), "Must reject broken RRF order");

    let oversized: Vec<CandidateChunk> = (0..15).map(|i| make_hit(&format!("x{}", i), None, None)).collect();
    assert!(verify_pruned_pool_axioms(&[], &oversized, 5).is_err(), "Must reject oversized pool");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// **Theorem 6a (UTF-8 Safe Cross-Encoder Passage Trimming):**
    /// `∀ title, ∀ text ∈ Unicode String, ∀ max_chars ∈ [16, 600]`:
    /// `build_rerank_passage` never panics on multi-byte boundaries, retains `title` when non-empty,
    /// and bounds total scalar length `≤ max_chars + title.chars().count() + 2`.
    #[test]
    fn theorem_6a_universal_utf8_passage_trimming(
        title in "[A-Za-z0-9 —]{0,40}",
        text in ".{0,900}",
        max_chars in 16usize..600,
    ) {
        let passage = build_rerank_passage(&title, &text, max_chars);
        let trimmed_title = title.trim();
        let expected_bound = if trimmed_title.is_empty() {
            max_chars
        } else {
            trimmed_title.chars().count() + 2 + max_chars
        };
        if !trimmed_title.is_empty() {
            prop_assert!(passage.starts_with(trimmed_title));
        }
        prop_assert!(
            passage.chars().count() <= expected_bound,
            "Bound violated: {} > {}",
            passage.chars().count(),
            expected_bound
        );
    }

    /// **Theorem 6b (Universal Reranker Candidate Pool Pruning Axioms):**
    /// `∀ rrf, ∀ adj, ∀ top_k ∈ [1, 20]`: pruned pool satisfies cardinality, uniqueness, and RRF prefix order.
    #[test]
    fn theorem_6b_universal_pruning_axioms(
        rrf_ids in prop::collection::vec(0usize..25, 0..16),
        adj_ids in prop::collection::vec(0usize..35, 0..24),
        top_k in 1usize..20,
    ) {
        let rrf_hits: Vec<CandidateChunk> = rrf_ids.into_iter().map(|i| make_hit(&format!("c{}", i), None, None)).collect();
        let adj_hits: Vec<CandidateChunk> = adj_ids.into_iter().map(|i| make_hit(&format!("c{}", i), None, None)).collect();
        let pruned = prune_rerank_candidates(rrf_hits.clone(), adj_hits, top_k);
        let check = verify_pruned_pool_axioms(&rrf_hits, &pruned, top_k);
        prop_assert!(check.is_ok(), "Pruning axiom violation: {:?}", check.err());
    }

    /// **Theorem 6c (Universal Speculative Jaccard Metric Axioms):**
    /// `∀ a, b ∈ String`: `0 ≤ J(a, b) ≤ 1`, `J(a, b) = J(b, a)`, and `J(a, a) = 1`.
    #[test]
    fn theorem_6c_universal_jaccard_axioms(
        a in "[A-Za-z0-9 ]{0,120}",
        b in "[A-Za-z0-9 ]{0,120}",
    ) {
        let check = verify_jaccard_axioms(&a, &b);
        prop_assert!(check.is_ok(), "Jaccard axiom violation: {:?}", check.err());
    }
}
