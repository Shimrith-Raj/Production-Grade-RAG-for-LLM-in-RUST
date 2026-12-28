use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Sparse vector representation compatible with Qdrant SparseVector.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseEmbedding {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25_AVGDL: f32 = 180.0;
const HASH_MASK: u32 = 0x00FF_FFFF; // 16.7M sparse dimensions, deterministic FNV-1a

fn stopwords() -> &'static HashSet<&'static str> {
    static STOP: OnceLock<HashSet<&'static str>> = OnceLock::new();
    STOP.get_or_init(|| {
        [
            "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can",
            "could", "did", "do", "does", "doing", "done", "each", "for", "from", "had", "has",
            "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
            "into", "is", "it", "its", "may", "me", "might", "more", "most", "must", "my", "no",
            "not", "of", "on", "only", "or", "other", "our", "out", "over", "own", "same", "shall",
            "she", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then",
            "there", "these", "they", "this", "those", "through", "to", "too", "under", "up", "us",
            "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
            "why", "will", "with", "would", "you", "your",
        ]
        .into_iter()
        .collect()
    })
}

/// Deterministic FNV-1a 32-bit hash masked into a clean sparse index space.
#[inline]
pub fn fnv1a_index(token: &str) -> u32 {
    let mut hash: u32 = 2_166_136_261;
    for byte in token.as_bytes() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(16_777_619);
    }
    hash & HASH_MASK
}

/// Lightweight suffix normalization for English policy/technical terms.
fn normalize_stem(token: &str) -> &str {
    if token.len() <= 4 {
        return token;
    }
    if let Some(s) = token.strip_suffix("ings") {
        if s.len() >= 3 {
            return s;
        }
    }
    if let Some(s) = token.strip_suffix("ing") {
        if s.len() >= 3 {
            return s;
        }
    }
    if let Some(s) = token.strip_suffix("ies") {
        if s.len() >= 3 {
            return s;
        }
    }
    if let Some(s) = token.strip_suffix("ed") {
        if s.len() >= 3 {
            return s;
        }
    }
    if let Some(s) = token.strip_suffix('s') {
        if s.len() >= 3 && !token.ends_with("ss") {
            return s;
        }
    }
    token
}

/// Tokenize text into normalized lowercase terms excluding stopwords and 1-char noise.
pub fn tokenize(text: &str) -> Vec<String> {
    let stop = stopwords();
    text.split(|c: char| !c.is_alphanumeric())
        .filter_map(|raw| {
            let lower = raw.to_lowercase();
            if lower.len() < 2 {
                return None;
            }
            if lower.chars().all(|c| c.is_ascii_digit()) && lower.len() < 3 {
                return None;
            }
            if stop.contains(lower.as_str()) {
                return None;
            }
            let stemmed = normalize_stem(&lower).to_string();
            if stemmed.len() < 2 || stop.contains(stemmed.as_str()) {
                return None;
            }
            Some(stemmed)
        })
        .collect()
}

/// Compute a pure-Rust BM25/TF-IDF sparse vector for a document chunk.
/// Qdrant applies corpus-wide IDF automatically when the sparse vector space
/// is configured with `Modifier::Idf`.
pub fn encode_document_sparse(text: &str) -> SparseEmbedding {
    let tokens = tokenize(text);
    if tokens.is_empty() {
        return SparseEmbedding {
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let doc_len = tokens.len() as f32;
    let mut tf_by_idx: HashMap<u32, f32> = HashMap::new();
    for tok in tokens {
        let idx = fnv1a_index(&tok);
        *tf_by_idx.entry(idx).or_insert(0.0) += 1.0;
    }

    let denom_base = BM25_K1 * (1.0 - BM25_B + BM25_B * (doc_len / BM25_AVGDL));
    let mut pairs: Vec<(u32, f32)> = tf_by_idx
        .into_iter()
        .map(|(idx, tf)| {
            let weight = (tf * (BM25_K1 + 1.0)) / (tf + denom_base);
            (idx, weight)
        })
        .collect();
    pairs.sort_unstable_by_key(|(idx, _)| *idx);

    let (indices, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
    SparseEmbedding { indices, values }
}

/// Compute a sparse query vector (unique normalized terms weighted by query TF).
/// When paired with Qdrant `Modifier::Idf`, dot product equals BM25 scoring.
pub fn encode_query_sparse(query: &str) -> SparseEmbedding {
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return SparseEmbedding {
            indices: Vec::new(),
            values: Vec::new(),
        };
    }

    let mut tf_by_idx: HashMap<u32, f32> = HashMap::new();
    for tok in tokens {
        let idx = fnv1a_index(&tok);
        *tf_by_idx.entry(idx).or_insert(0.0) += 1.0;
    }

    let mut pairs: Vec<(u32, f32)> = tf_by_idx
        .into_iter()
        .map(|(idx, tf)| (idx, 1.0 + tf.ln()))
        .collect();
    pairs.sort_unstable_by_key(|(idx, _)| *idx);

    let (indices, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
    SparseEmbedding { indices, values }
}

/// Extract top-N representative keywords from a text chunk using sublinear TF scoring.
pub fn extract_keywords(text: &str, max_keywords: usize) -> Vec<String> {
    let stop = stopwords();
    let mut counts: HashMap<String, usize> = HashMap::new();

    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '-') {
        let cleaned = raw.trim_matches('-').to_lowercase();
        if cleaned.len() < 3 || cleaned.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if stop.contains(cleaned.as_str()) {
            continue;
        }
        *counts.entry(cleaned).or_insert(0) += 1;
    }

    let mut items: Vec<(String, usize)> = counts.into_iter().collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items
        .into_iter()
        .take(max_keywords)
        .map(|(word, _)| word)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_vector_is_sorted_and_deterministic() {
        let a = encode_document_sparse("Annual leave carryover limit for career employees");
        let b = encode_document_sparse("Annual leave carryover limit for career employees");
        assert_eq!(a, b);
        assert!(!a.indices.is_empty());
        assert_eq!(a.indices.len(), a.values.len());
        let mut sorted = a.indices.clone();
        sorted.sort_unstable();
        assert_eq!(a.indices, sorted);
    }

    #[test]
    fn query_and_doc_share_matching_indices() {
        let doc = encode_document_sparse("The maximum annual leave carryover is 440 hours.");
        let query = encode_query_sparse("annual leave carryover");
        let doc_set: HashSet<u32> = doc.indices.into_iter().collect();
        let overlap = query.indices.iter().filter(|i| doc_set.contains(i)).count();
        assert!(overlap >= 2, "expected overlapping sparse indices");
    }

    #[test]
    fn keyword_extraction_filters_stopwords() {
        let kw = extract_keywords(
            "Grievance arbitration procedure grievance arbitration appeal timeline",
            4,
        );
        assert!(kw.contains(&"grievance".to_string()));
        assert!(kw.contains(&"arbitration".to_string()));
        assert!(!kw.contains(&"the".to_string()));
    }
}
