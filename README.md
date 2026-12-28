# VectorForge RAG — Pure Rust Production-Grade Hybrid RAG Chatbot

> Created by **Shimrith Raj** ([GitHub](https://github.com/Shimrith-Raj))

An open-source, portfolio-ready **Hybrid RAG Chatbot** implemented with a **100% Pure Rust backend** (`Axum` + `qdrant-client` + Rust `fastembed` + pure Rust BM25/TF-IDF + `pdf-extract`) and a **Next.js dark studio UI** featuring a live **RAG Pipeline Inspector**, **BYOK (Bring Your Own Key)** multi-provider LLM orchestration, drag-and-drop PDF ingestion, and a **formal mathematical proof test suite**.

![VectorForge RAG Architecture](docs/architecture.svg)

---

## Architecture Overview

Every box in the architecture diagram maps directly to a modular Rust service:

### 1. Ingestion Pipeline
- **Extraction (`pdf-extract`)**: Page-by-page text extraction with control-char and whitespace normalization.
- **Section Detection & Chunking (`src/services/pdf_parser.rs`)**: Heuristic policy/technical heading detection (`Chapter N`, `512.311 Title`, `A. Section`, uppercase headings), overlapping section-aware chunking with deterministic UUIDv5 IDs, and doubly-linked `prev_chunk_id` / `next_chunk_id` pointers.
- **Metadata Generation**: Structural + TF keyword JSON metadata per chunk by default (instant & free), with an optional **LLM-Enriched JSON Metadata** toggle in the Upload drawer.
- **Dual Vectorization**:
  - **Dense (`src/services/embedding.rs`)**: `BAAI/bge-small-en-v1.5` (384-dim, Cosine) via Rust `fastembed` (ONNX Runtime).
  - **Sparse (`src/services/sparse.rs`)**: Pure Rust BM25/TF-IDF sparse vectors with deterministic FNV-1a hashing paired with Qdrant server-side `Modifier::Idf`.
- **Storage (`src/services/vector_store.rs`)**: Named vectors (`dense` + `sparse`) and full JSON metadata stored in **Qdrant** (local standalone binary, Docker, or Qdrant Cloud).

### 2. Retrieval + Generation
- **Agentic Orchestrator & Tool Plugin (`src/services/orchestrator.rs`)**: BYOK LLM decides when to invoke `search_knowledge_base(query)` (with automatic fallback or `Always Retrieve` mode).
- **Hybrid Search + RRF**: Qdrant `Prefetch` across `dense` (Cosine) and `sparse` (BM25/IDF) fused via **Reciprocal Rank Fusion (`Fusion::Rrf`)** returning `Top (k × 2)` chunks.
- **Adjacent Chunk Expansion**: Fetches missing `prev_chunk_id` / `next_chunk_id` neighbors from Qdrant to preserve surrounding policy context.
- **Cross-Encoder Reranking (`src/services/reranker.rs`)**: `BAAI/bge-reranker-base` via Rust `fastembed` scores `(Top k × 2) + Adjacent Chunks` and returns the grounded `Top k` with sigmoid-normalized confidence bars.
- **Retrieval Sandbox Mode**: Test the entire Qdrant + RRF + Adjacent + BGE Reranker pipeline in the UI **with zero API key required**.

---

## BYOK Privacy Model

Your LLM API keys (OpenAI, Google Gemini, Anthropic, Groq, OpenRouter, or custom OpenAI-compatible endpoints) are:
- Stored **only** in your browser's `localStorage`.
- Forwarded per-request via `X-LLM-API-Key` / `X-LLM-Provider` / `X-LLM-Model` HTTP headers.
- **Never** logged, cached, or written to disk on the Rust backend.

---

## Mathematical Proof Test Suite

`backend/tests/mathematical_proofs.rs` verifies every core invariant as a formal **Theorem + Axiom Oracle + Proof + Meta-Proof (Soundness Verification)** using `proptest`:

| Theorem | Mathematical Property Proved | Meta-Proof (Soundness) |
| --- | --- | --- |
| **Theorem 1** | BM25 sparse weights strictly in `(0, k1+1)`, closed-form identity `< 1e-5`, strict monotonicity & sublinear saturation, strictly ascending indices `< 2^24`, determinism | Verifier rejects unsorted, duplicate, out-of-range, and unbounded vectors |
| **Theorem 2** | Chunk sequence forms a deterministic doubly-linked path graph `P_N` (bijective index, unique UUIDv5 IDs, null boundaries, symmetric `prev`/`next` edges) | Verifier rejects broken `prev_chunk_id`, non-null head `prev`, and index gaps |
| **Theorem 3** | Sigmoid normalization bounded in `[0, 100]`, fixed point `σ(0)=50`, reflection symmetry, monotonicity; RRF strict rank-dominance & consensus additivity | Verifier rejects inverted or equal-rank RRF dominance claims |
| **Theorem 4** | Adjacent neighbor expansion satisfies Disjointness (`N ∩ H = ∅`), Uniqueness, Cardinality (`|N| ≤ 2|H|`), and Soundness | Verifier rejects already-retrieved, duplicate, or hallucinated neighbor IDs |
| **Theorem 5** | Dense `BAAI/bge-small-en-v1.5` outputs lie on unit hypersphere `S^383` (`|‖v‖₂ - 1| < 1e-3`) with cosine & `BAAI/bge-reranker-base` semantic dominance | Integration proof against live ONNX models (`--ignored`) |
| **Theorem 6** | Reranker pool pruning (`≤ clamp(k+5, 6, 14)`, unique, RRF-ordered prefix), UTF-8 safe passage trimming bounds, and speculative Jaccard metric axioms (`[0, 1]`, symmetry, reflexivity) | Verifier rejects duplicate IDs, broken RRF order, and oversized pools |

---

## Performance & Benchmark (Before vs After)

Measured live on `RAG policy file.pdf` (1,064 pages / 4,661 Qdrant points) with `top_k = 5`:

| Scenario | Before (Baseline) | After (Optimized) | Speedup |
| --- | ---: | ---: | ---: |
| **First User Query (after boot)** | `15,273.7 ms` (`28` full chunks) | `2,095.0 ms` (`10` trimmed chunks, pre-warmed) | **7.3× faster** |
| **Warm Uncached Query** | `5,716.9 ms` (`BGE: 5,690.7 ms`) | **`562.0 ms`** (`BGE: 549.8 ms`) | **10.2× faster** |
| **Repeat Query (In-Memory Cache)** | `11,858.6 ms` | **`0.1 ms`** (`17 ms` HTTP wall) | **>100,000× faster** |

Optimizations applied without removing any architectural component:
1. **Background concurrent ONNX warmup** (`tokio::join!` at boot, `3.28s` total) eliminates first-query cold-load stalls.
2. **Targeted adjacent expansion + reranker pruning** (top 3 RRF seeds, capped at `clamp(k+5, 6, 14)`).
3. **UTF-8 safe $O(L^2)$ passage trimming** (`{section_title}: {first 480 chars}` scored by `BAAI/bge-reranker-base`; full chunks still sent to LLM & UI citations).
4. **Speculative parallel agentic orchestration** (`tokio::join!` runs tool-routing concurrently with retrieval, reusing hits when Jaccard overlap `≥ 0.45`).
5. **True end-to-end SSE token streaming** (`POST /api/chat/stream` emits `trace` immediately, then streams `delta` tokens live for OpenAI-compat, Gemini, and Anthropic).
6. **Bounded retrieval cache** (128 entries, invalidated on document upload or delete).

Run the proofs:
```bash
# Property-based algebraic & graph proofs + meta-proofs
cargo test --manifest-path backend/Cargo.toml

# Live ONNX unit-sphere & cross-encoder ordering proof
cargo test --manifest-path backend/Cargo.toml -- --ignored theorem_5
```

---

## Quickstart

### Option A: Docker Compose (Recommended for open-source users)
```bash
cp .env.example .env
docker compose up --build
```
- UI: `http://localhost:3000` *(local once running)*
- Rust API: `http://localhost:8000` *(local once running)*
- Qdrant Dashboard: `http://localhost:6333/dashboard` *(local once running)*

### Option B: Local Zero-Docker Run
1. Start a standalone `qdrant` binary using `backend/qdrant-config.yaml` (HTTP `6333`, gRPC `6334`).
2. Build & run the Rust backend:
   ```bash
   cargo build --release --manifest-path backend/Cargo.toml
   ./backend/target/release/ingest-pdf --file "RAG policy file.pdf" --name "RAG policy file.pdf"
   ./backend/target/release/vectorforge-rag
   ```
3. Run the Next.js UI:
   ```bash
   cd frontend && npm install && npm run dev
   ```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend, Qdrant connection, model names, and total indexed point count |
| `GET` | `/api/documents` | List indexed PDF documents with page/section/chunk metadata |
| `POST` | `/api/documents/upload` | Multipart PDF upload (`file`, optional `enrich_with_llm`), returns async `job_id` |
| `GET` | `/api/documents/jobs/{job_id}` | Poll live multi-stage ingestion progress |
| `DELETE` | `/api/documents/{doc_id}` | Remove document points from Qdrant and registry |
| `POST` | `/api/embed` | Generate dense (`bge-small-en-v1.5`) + sparse (BM25) vectors |
| `POST` | `/api/rerank` | Rerank passages using `BAAI/bge-reranker-base` |
| `POST` | `/api/retrieve` | Retrieval Sandbox (no API key required) returning Top-K + full `PipelineTrace` |
| `POST` | `/api/chat` | Agentic Tool-Calling Orchestrator + BYOK LLM returning cited answer + `PipelineTrace` |
| `POST` | `/api/chat/stream` | True SSE streaming (`trace` → live `delta` tokens → `done`) with speculative parallel retrieval |

---

## Author

Created by **Shimrith Raj** — [github.com/Shimrith-Raj](https://github.com/Shimrith-Raj)

---

## License

MIT — see [LICENSE](LICENSE).
