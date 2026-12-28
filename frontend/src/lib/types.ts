export interface DocumentInfo {
  doc_id: string;
  filename: string;
  pages: number;
  sections: number;
  chunks: number;
  file_size_bytes: number;
  ingested_at: string;
  llm_enriched: boolean;
}

export type JobStatus =
  | "pending"
  | "extracting"
  | "chunking"
  | "enriching"
  | "embedding"
  | "storing"
  | "completed"
  | "failed";

export interface IngestionJob {
  job_id: string;
  doc_id: string;
  filename: string;
  status: JobStatus;
  stage_label: string;
  progress_pct: number;
  pages_total: number;
  pages_processed: number;
  sections_detected: number;
  chunks_created: number;
  chunks_stored: number;
  error: string | null;
  document: DocumentInfo | null;
  started_at: string;
  updated_at: string;
}

export interface RetrievedChunk {
  citation_index: number;
  chunk_id: string;
  doc_id: string;
  doc_name: string;
  text: string;
  section_title: string;
  page_number: number;
  chunk_index: number;
  origin: "rrf" | "adjacent" | string;
  rrf_score: number | null;
  rerank_score: number;
  normalized_score: number;
  metadata: Record<string, unknown>;
}

export interface RetrievedChunkSummary {
  chunk_id: string;
  doc_name: string;
  section_title: string;
  page_number: number;
  origin: string;
  rrf_score: number | null;
  preview: string;
}

export interface StageTiming {
  stage: string;
  duration_ms: number;
}

export type SearchMode = "hybrid" | "dense" | "sparse";

export interface PipelineTrace {
  query: string;
  tool_query: string | null;
  tool_invoked: boolean;
  orchestrator_mode: string;
  search_mode?: SearchMode | string;
  adjacent_enabled?: boolean;
  rerank_enabled?: boolean;
  min_rerank_score?: number;
  filtered_out_count?: number;
  abstained?: boolean;
  dense_model: string;
  sparse_model: string;
  rerank_model: string;
  top_k: number;
  rrf_candidates_count: number;
  adjacent_added_count: number;
  total_reranked_input: number;
  final_chunks_count: number;
  timings: StageTiming[];
  total_duration_ms: number;
  chunks: RetrievedChunk[];
  rrf_preview: RetrievedChunkSummary[];
}

export interface HealthResponse {
  status: string;
  backend: string;
  qdrant_connected: boolean;
  qdrant_mode: "local" | "cloud" | string;
  qdrant_url: string;
  collection: string;
  points_count: number;
  documents_count: number;
  dense_model: string;
  sparse_model: string;
  rerank_model: string;
}

export type LlmProvider =
  | "openai"
  | "gemini"
  | "anthropic"
  | "groq"
  | "openrouter"
  | "custom";

export interface AppSettings {
  provider: LlmProvider;
  apiKey: string;
  model: string;
  baseUrl: string;
  topK: number;
  orchestratorMode: "agentic" | "always_retrieve";
  searchMode: SearchMode;
  enableAdjacent: boolean;
  enableRerank: boolean;
  minRerankScore: number;
  qdrantUrl: string;
  qdrantApiKey: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  mode: "chat" | "sandbox";
  provider?: string;
  model?: string;
  trace?: PipelineTrace;
  error?: string;
  timestamp: string;
}

export const PROVIDER_DEFAULTS: Record<
  LlmProvider,
  { label: string; defaultModel: string; placeholderKey: string; needsBaseUrl?: boolean }
> = {
  openai: {
    label: "OpenAI",
    defaultModel: "gpt-4o-mini",
    placeholderKey: "sk-...",
  },
  gemini: {
    label: "Google Gemini",
    defaultModel: "gemini-2.5-flash",
    placeholderKey: "AIza...",
  },
  anthropic: {
    label: "Anthropic Claude",
    defaultModel: "claude-3-5-haiku-latest",
    placeholderKey: "sk-ant-...",
  },
  groq: {
    label: "Groq",
    defaultModel: "llama-3.3-70b-versatile",
    placeholderKey: "gsk_...",
  },
  openrouter: {
    label: "OpenRouter",
    defaultModel: "openai/gpt-4o-mini",
    placeholderKey: "sk-or-...",
  },
  custom: {
    label: "Custom OpenAI-Compatible",
    defaultModel: "gpt-4o-mini",
    placeholderKey: "sk-...",
    needsBaseUrl: true,
  },
};

export const DEFAULT_SETTINGS: AppSettings = {
  provider: "openai",
  apiKey: "",
  model: "gpt-4o-mini",
  baseUrl: "",
  topK: 5,
  orchestratorMode: "agentic",
  searchMode: "hybrid",
  enableAdjacent: true,
  enableRerank: true,
  minRerankScore: 0,
  qdrantUrl: "",
  qdrantApiKey: "",
};
