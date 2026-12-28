<div align="center">

# ⚡ VectorForge RAG

**A Production-Grade Hybrid RAG Chatbot Built in 100% Pure Rust**

*Created by **[Shimrith Raj](https://github.com/Shimrith-Raj)***

[![Rust](https://img.shields.io/badge/Backend-Pure%20Rust%20%28Axum%29-f97316?style=for-the-badge&logo=rust&logoColor=white)](backend/Cargo.toml)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20v1.21%20RRF-e11d48?style=for-the-badge&logo=qdrant&logoColor=white)](backend/src/services/vector_store.rs)
[![Next.js](https://img.shields.io/badge/UI-Next.js%2015%20Dark%20Studio-0ea5e9?style=for-the-badge&logo=next.js&logoColor=white)](frontend/)
[![ONNX](https://img.shields.io/badge/Models-fastembed--rs%20%28ONNX%29-10b981?style=for-the-badge)](backend/src/services/embedding.rs)
[![Proofs](https://img.shields.io/badge/Tests-6%20Formal%20Proof%20Families-8b5cf6?style=for-the-badge)](backend/tests/mathematical_proofs.rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-zinc?style=for-the-badge)](LICENSE)

[**Architecture**](#-system-architecture) · [**Diagrams**](#-interactive-system-diagrams) · [**Benchmarks**](#-performance--benchmark-before-vs-after) · [**Proofs**](#-formal-mathematical-proof-suite) · [**Quickstart**](#-quickstart) · [**API**](#-api-reference)

</div>

---

![VectorForge RAG Pure Rust Architecture](docs/architecture.svg)

> [!TIP]
> **Try it without spending API credits.** VectorForge RAG ships with a built-in **Retrieval Sandbox Mode** so you can test Dense + BM25 Hybrid RRF, Adjacent Chunk Expansion, and `BAAI/bge-reranker-base` cross-encoder scoring against the pre-included **1,064-page `RAG policy file.pdf`** with **zero LLM API key required**.

> [!IMPORTANT]
> **Strict BYOK Privacy.** Bring your own API key (OpenAI, Gemini, Anthropic, Groq, OpenRouter, or any OpenAI-compatible endpoint). Keys stay strictly inside your browser's `localStorage`, travel per-request via HTTP headers (`X-LLM-API-Key`), and are **never logged, cached, or written to disk** by the Rust backend.

---

## ✨ Why VectorForge RAG?

| Capability | Implementation |
| --- | --- |
| **100% Pure Rust Backend** | `Axum 0.8` + `qdrant-client 1.21` + `fastembed-rs 8.1` (ONNX) + `pdf-extract 0.12` + pure Rust BM25/TF-IDF — zero Python runtime required |
| **Hybrid Dense + Sparse Search** | `BAAI/bge-small-en-v1.5` (384-dim Cosine) fused with FNV-1a hashed BM25/TF-IDF + Qdrant server-side `Modifier::Idf` via **Reciprocal Rank Fusion (`Fusion::Rrf`)** |
| **Context-Preserving Retrieval** | Doubly-linked chunks (`prev_chunk_id ↔ next_chunk_id`) expand surrounding context from Qdrant before cross-encoder reranking |
| **10.2× Faster Warm Retrieval** | Boot-time concurrent ONNX warmup, top-3 seed pruning, UTF-8 safe `O(L²)` passage trimming, speculative `tokio::join!` routing, 128-entry cache, and true SSE streaming |
| **Live Pipeline Inspector UI** | Next.js 15 dark studio shows per-stage latency pills, `RRF (k×2) → +Adjacent → Top-K` funnel, confidence bars, origin badges, and expandable JSON metadata |
| **Mathematically Verified** | Property-based `proptest` proof suite (**Theorems 1–6**) plus **soundness meta-proofs** that prove each verifier rejects corrupted states |

---

## 🧩 Interactive System Diagrams

### 1. Document Ingestion & Doubly-Linked Path-Graph (`Pₙ`)

Every uploaded PDF is parsed into logical sections and emitted as a deterministic doubly-linked path graph using UUIDv5 IDs so adjacent neighbors can be fetched in `O(1)` during retrieval.

```mermaid
flowchart LR
    PDF["PDF Upload (Max 100 MB)"] --> EXT["pdf-extract (Rust)\n1,064 pages in 3.24s"]
    EXT --> SEC["Section Detection\nHeuristic Headings\n(3,789 sections)"]
    SEC --> CHK["Chunker (1200 / 150)\n4,661 linked chunks"]

    subgraph GRAPH["Doubly-Linked Path Graph Pₙ"]
        direction LR
        C0["C₀\nprev: None"] <--> C1["C₁\nUUIDv5"] <--> C2["C₂\nnext: None"]
    end
    CHK --> GRAPH

    GRAPH --> META["Metadata Engine\nTF Keywords + optional BYOK LLM"]
    GRAPH --> BM25["Pure Rust BM25/TF-IDF\nFNV-1a hash &lt; 2²⁴"]
    GRAPH --> BGE["fastembed-rs (ONNX)\nBAAI/bge-small-en-v1.5"]

    META --> QD[("Qdrant v1.21\nNamed Vectors + Payload")]
    BM25 --> QD
    BGE --> QD
```

### 2. Speculative Parallel Orchestrator & SSE Token Streaming

Instead of waiting for a sequential LLM tool-routing call *before* searching Qdrant, VectorForge runs tool routing and retrieval **concurrently with `tokio::join!`**, reuses the result when token Jaccard overlap `≥ 0.45`, sends the `trace` event immediately, and streams tokens live to the browser.

```mermaid
sequenceDiagram
    autonumber
    actor User as Browser (Next.js 15)
    participant API as Rust Axum (/api/chat/stream)
    participant LLM as BYOK LLM Provider
    participant QDR as Qdrant v1.21
    participant ONNX as fastembed-rs (Warm RAM)

    User->>API: POST /api/chat/stream (query + X-LLM-API-Key)
    par Speculative Parallel Execution (tokio::join!)
        API->>LLM: Tool-routing decision (search_knowledge_base?)
    and
        API->>ONNX: Dense Embed (BGE-Small, ~9.5 ms)
        API->>QDR: Hybrid RRF Prefetch (Cosine + BM25/IDF, ~2.1 ms)
        API->>QDR: Fetch Top-3 Seed Neighbors (~0.6 ms)
        API->>ONNX: Rerank 10 Trimmed Chunks (BGE-Reranker, ~550 ms)
    end
    Note over API: Jaccard(query, tool_query) >= 0.45 -> Reuse (0 ms extra!)
    API-->>User: event: trace (PipelineTrace + citations immediately)
    API->>LLM: Grounded prompt (stream: true)
    loop Live Token Deltas
        LLM-->>API: SSE delta token
        API-->>User: event: delta {"token": "..."}
    end
    API-->>User: event: done (final timings)
```

### 3. Hybrid RRF → Adjacent Expansion → Cross-Encoder Funnel

Visualizing how 4,661 stored chunks narrow down to the highest-precision `Top k` grounded citations without overloading the CPU cross-encoder.

```mermaid
flowchart TD
    Q["User Query"] --> D["Dense Vector (384-dim Cosine)"]
    Q --> S["Sparse Vector (BM25 / IDF)"]
    D --> P1["Prefetch Top k×4 (20)"]
    S --> P2["Prefetch Top k×4 (20)"]
    P1 --> RRF["Qdrant Fusion::Rrf\nTop k×2 (10 candidates)"]
    P2 --> RRF
    RRF --> SEEDS["Top 3 RRF Seeds"]
    SEEDS --> ADJ["Fetch Disjoint prev / next\n(~4–6 adjacent neighbors)"]
    RRF --> PRUNE["prune_rerank_candidates\ncap: clamp(k+5, 6, 14) = 10"]
    ADJ --> PRUNE
    PRUNE --> TRIM["build_rerank_passage\nsection_title + first 480 chars"]
    TRIM --> RERANK["BAAI/bge-reranker-base\nCross-Encoder Scoring"]
    RERANK --> OUT["Full Top k (5) Chunks\n+ Sigmoid Confidence % + JSON Metadata"]
```

### 4. Async PDF Ingestion Job State Machine

The UI polls `GET /api/documents/jobs/{job_id}` to animate live multi-stage ingestion progress.

```mermaid
stateDiagram-v2
    [*] --> Pending : POST /api/documents/upload
    Pending --> Extracting : Spawn Tokio Task
    Extracting --> Chunking : Pages Extracted
    Chunking --> Enriching : enrich_with_llm = true
    Chunking --> Embedding : Default (Free Metadata)
    Enriching --> Embedding : Capped at 60 chunks
    Embedding --> Storing : Batch Dense + Sparse Ready
    Storing --> Embedding : Next Batch (64 chunks)
    Storing --> Completed : Registry Updated + Cache Cleared
    Extracting --> Failed : Invalid PDF / IO Error
    Embedding --> Failed : ONNX Error
    Storing --> Failed : Qdrant Error
    Completed --> [*]
    Failed --> [*]
```

### 5. BYOK Security & Zero-Persistence Boundary

```mermaid
flowchart LR
    subgraph BROWSER["User Browser (Trusted Local Device)"]
        LS[("localStorage\nAPI Key + Model")]
    end
    subgraph RUST["Rust Axum Backend (Stateless Keys)"]
        HDR["HeaderMap Extractor\nX-LLM-API-Key"]
        MEM["In-Memory ByokConfig\n(Dropped after request)"]
    end
    subgraph DISK["Server Disk / Logs"]
        NO["Zero Key Persistence\nNo Disk Write · No Logging"]
    end
    subgraph EXT["Selected LLM Provider"]
        PROV["OpenAI · Gemini · Anthropic\nGroq · OpenRouter · Custom"]
    end

    LS -->|"Per-Request HTTPS Header"| HDR --> MEM -->|"Bearer / x-api-key"| PROV
    MEM -.->|"Never touches"| NO
```

---

## 🚀 Performance & Benchmark (Before vs After)

Measured live against **`RAG policy file.pdf`** (**1,064 pages / 3,789 sections / 4,661 Qdrant points**) with `top_k = 5`:

```mermaid
xychart-beta
    title "Retrieval Pipeline Latency (ms) — Lower Is Better"
    x-axis ["Q1 First Query", "Q2 Warm Uncached", "Q3 Repeat Query"]
    y-axis "Latency (ms)" 0 --> 16000
    bar [15273.7, 5716.9, 11858.6]
    bar [2095.0, 562.0, 0.1]
```

*Series 1: Before (Baseline) · Series 2: After (Optimized)*

| Scenario | Before (Baseline) | After (Optimized) | Speedup | Top-1 Quality (`Q1`) |
| --- | ---: | ---: | ---: | --- |
| **Q1 — First User Query** *(after boot)* | `15,273.7 ms` *(BGE: `14,756.6 ms`, `28` chunks)* | **`2,095.0 ms`** *(BGE: `2,079.1 ms`, `10` trimmed)* | **7.3× faster** | `512.321 Maximum Carryover Amounts` (p.388, **97.8%**) |
| **Q2 — Warm Uncached Query** | `5,716.9 ms` *(BGE: `5,690.7 ms`, `26` chunks)* | **`562.0 ms`** *(BGE: `549.8 ms`, `10` trimmed)* | **10.2× faster** | Exact policy section retrieved |
| **Q3 — Repeat Query** *(Cache Hit)* | `11,858.6 ms` *(BGE: `11,840.7 ms`, `28` chunks)* | **`0.1 ms`** *(`17 ms` HTTP wall)* | **>100,000× faster** | Instant deterministic replay |

**Per-Stage Breakdown (Warm Uncached Q2):**
- `Dense + Sparse Embed`: **`9.5 ms`**
- `Qdrant Hybrid RRF`: **`2.1 ms`**
- `Adjacent Expansion` (Top 3 RRF seeds): **`0.6 ms`**
- `BGE Reranker` (10 pruned × 480-char trimmed): **`549.8 ms`** *(down from `5,690.7 ms`)*
- Background startup warmup (`tokio::join!` at boot): **`3,280.0 ms`**

---

## 🧪 Formal Mathematical Proof Suite

<details>
<summary><b>Click to expand Theorems 1–6 & Soundness Meta-Proofs</b> (<code>backend/tests/mathematical_proofs.rs</code>)</summary>

Every test is written as a **Theorem + Pure Axiom Oracle + Proof (`proptest` universal quantification / closed-form identity) + Soundness Meta-Proof** proving the oracle rejects invalid states.

| Theorem | Mathematical Property Proved | Meta-Proof (Soundness) | Result |
| --- | --- | --- | :---: |
| **Theorem 1** | BM25 weights strictly in `(0, k1+1)`, closed-form identity `< 1e-5`, strict monotonicity & sublinear saturation, strictly ascending indices `< 2²⁴`, determinism | Rejects unsorted, duplicate, out-of-range, and unbounded vectors | ✅ Pass |
| **Theorem 2** | Chunk sequence forms a deterministic doubly-linked path graph `Pₙ` (bijective indices, unique UUIDv5 IDs, null boundaries, symmetric `prev`/`next` edges) | Rejects corrupted `prev_chunk_id`, non-null head `prev`, and index gaps | ✅ Pass |
| **Theorem 3** | Sigmoid normalization bounded in `[0, 100]`, fixed point `σ(0)=50`, symmetry, monotonicity; RRF strict rank-dominance & multi-signal additivity | Rejects inverted or equal-rank RRF dominance claims | ✅ Pass |
| **Theorem 4** | Adjacent neighbor expansion satisfies Disjointness (`N ∩ H = ∅`), Uniqueness, Cardinality (`|N| ≤ 2|H|`), and Soundness | Rejects already-retrieved, duplicate, or hallucinated neighbor IDs | ✅ Pass |
| **Theorem 5** | Dense `BAAI/bge-small-en-v1.5` outputs lie on unit hypersphere `S³⁸³` (`|‖v‖₂ - 1| < 1e-3`) with cosine & `BAAI/bge-reranker-base` ordering dominance | Live ONNX integration proof (`--ignored`) | ✅ Pass |
| **Theorem 6** | Reranker pool pruning (`≤ clamp(k+5, 6, 14)`, unique, RRF prefix preserved), UTF-8 safe passage trimming bounds, and Jaccard metric axioms (`[0, 1]`, symmetry, reflexivity) | Rejects duplicate IDs, broken RRF order, and oversized pools | ✅ Pass |

```bash
# Run unit tests + Theorems 1–4 & 6 (including all meta-proofs)
cargo test --manifest-path backend/Cargo.toml

# Run live ONNX Theorem 5 proof (after model download/warmup)
cargo test --manifest-path backend/Cargo.toml -- --ignored theorem_5
```

</details>

---

## 🛠️ Interactive Reference Guides

<details>
<summary><b>Supported BYOK LLM Providers & Default Models</b></summary>

| Provider | Header `X-LLM-Provider` | Default Model | Streaming SSE | Tool Calling |
| --- | --- | --- | :---: | :---: |
| **OpenAI** | `openai` | `gpt-4o-mini` | ✅ | ✅ |
| **Google Gemini** | `gemini` | `gemini-2.5-flash` | ✅ | ✅ |
| **Anthropic Claude** | `anthropic` | `claude-3-5-haiku-latest` | ✅ | ✅ |
| **Groq** | `groq` | `llama-3.3-70b-versatile` | ✅ | ✅ |
| **OpenRouter** | `openrouter` | `openai/gpt-4o-mini` | ✅ | ✅ |
| **Custom OpenAI-Compatible** *(e.g. Ollama / vLLM)* | `custom` | User-specified + `X-LLM-Base-Url` | ✅ | ✅ |

</details>

<details>
<summary><b>Repository & Crate Structure</b></summary>

```text
Production-Grade-RAG-for-LLM-in-RUST/
├── backend/
│   ├── Cargo.toml                    # Rust crate manifest (vectorforge-rag)
│   ├── Dockerfile
│   ├── qdrant-config.yaml            # Standalone Qdrant HTTP 6333 / gRPC 6334 config
│   ├── src/
│   │   ├── main.rs                   # Axum router, CORS, boot-time ONNX warmup
│   │   ├── bin/ingest_pdf.rs         # Release CLI pre-ingester
│   │   ├── config.rs & models.rs     # Env config & typed Serde schemas
│   │   ├── state.rs                  # Shared AppState & RetrievalCache
│   │   ├── routes/                   # health, documents, embed_rerank, chat (+ SSE stream)
│   │   └── services/
│   │       ├── pdf_parser.rs         # pdf-extract + section chunking + path graph Pₙ
│   │       ├── sparse.rs             # Pure Rust BM25/TF-IDF FNV-1a sparse encoder
│   │       ├── embedding.rs          # fastembed-rs BAAI/bge-small-en-v1.5 wrapper
│   │       ├── reranker.rs           # fastembed-rs BAAI/bge-reranker-base wrapper
│   │       ├── vector_store.rs       # qdrant-client hybrid RRF + neighbor lookup
│   │       ├── llm_provider.rs       # BYOK multi-provider client + SSE streaming parsers
│   │       ├── ingestion.rs          # Async job tracker + cache invalidation
│   │       └── orchestrator.rs       # Speculative parallel agentic RAG + cache
│   └── tests/
│       └── mathematical_proofs.rs    # Formal Theorems 1–6 + soundness meta-proofs
├── frontend/
│   ├── Dockerfile
│   ├── next.config.ts                # Same-origin /api/* proxy rewrites
│   └── src/
│       ├── app/                      # Next.js 15 App Router dark studio UI
│       ├── components/               # TopBar, DocumentSidebar, UploadDrawer,
│       │                             # ChatWorkspace, PipelineInspector, SettingsModal
│       └── lib/                      # Typed API client + ReadableStream SSE consumer
├── docs/
│   └── architecture.svg              # Custom dark-studio vector architecture diagram
├── RAG policy file.pdf               # Sample 1,064-page policy PDF (6.7 MB)
├── docker-compose.yml                # Qdrant + Rust backend + Next.js UI
├── .env.example
└── LICENSE                           # MIT (Copyright 2026 Shimrith Raj)
```

</details>

<details>
<summary><b>Live API Examples (<code>curl</code>)</b></summary>

```bash
# Retrieval Sandbox (no LLM API key required)
curl -X POST http://127.0.0.1:8000/api/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the maximum annual leave carryover limit?", "top_k": 5}'

# True SSE streaming chat (BYOK — key never stored on server)
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-LLM-Provider: openai" \
  -H "X-LLM-Model: gpt-4o-mini" \
  -H "X-LLM-API-Key: $OPENAI_API_KEY" \
  -d '{"query": "What is the maximum annual leave carryover limit?", "top_k": 5, "orchestrator_mode": "agentic"}'
```

</details>

---

## ⚡ Quickstart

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
2. Build, pre-ingest the sample PDF, and run the Rust backend:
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

## 📡 API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend, Qdrant connection, model names, and total indexed point count |
| `GET` | `/api/documents` | List indexed PDF documents with page/section/chunk metadata |
| `POST` | `/api/documents/upload` | Multipart PDF upload (`file`, optional `enrich_with_llm`), returns async `job_id` |
| `GET` | `/api/documents/jobs/{job_id}` | Poll live multi-stage ingestion progress |
| `DELETE` | `/api/documents/{doc_id}` | Remove document points from Qdrant, registry, and retrieval cache |
| `POST` | `/api/embed` | Generate dense (`bge-small-en-v1.5`) + sparse (BM25) vectors |
| `POST` | `/api/rerank` | Rerank passages using `BAAI/bge-reranker-base` |
| `POST` | `/api/retrieve` | Retrieval Sandbox (no API key required) returning Top-K + full `PipelineTrace` |
| `POST` | `/api/chat` | Agentic Tool-Calling Orchestrator + BYOK LLM returning cited answer + `PipelineTrace` |
| `POST` | `/api/chat/stream` | True SSE streaming (`trace` → live `delta` tokens → `done`) with speculative parallel retrieval |

---

## 👤 Author

Created by **Shimrith Raj** — [github.com/Shimrith-Raj](https://github.com/Shimrith-Raj)

If you find this project helpful, consider giving it a ⭐ on GitHub!

## 📄 License

MIT — see [LICENSE](LICENSE).
