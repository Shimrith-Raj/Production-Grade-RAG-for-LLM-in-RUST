import {
  AppSettings,
  DocumentInfo,
  HealthResponse,
  IngestionJob,
  PipelineTrace,
  RetrievedChunk,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "";

function buildHeaders(settings?: AppSettings, includeJson = true): Record<string, string> {
  const h: Record<string, string> = {};
  if (includeJson) {
    h["Content-Type"] = "application/json";
  }
  if (settings) {
    if (settings.apiKey.trim()) {
      h["X-LLM-API-Key"] = settings.apiKey.trim();
      h["X-LLM-Provider"] = settings.provider;
      if (settings.model.trim()) {
        h["X-LLM-Model"] = settings.model.trim();
      }
      if (settings.baseUrl.trim()) {
        h["X-LLM-Base-Url"] = settings.baseUrl.trim();
      }
    }
    if (settings.qdrantUrl.trim()) {
      h["X-Qdrant-Url"] = settings.qdrantUrl.trim();
    }
    if (settings.qdrantApiKey.trim()) {
      h["X-Qdrant-Api-Key"] = settings.qdrantApiKey.trim();
    }
  }
  return h;
}

async function handleJson<T>(res: Response): Promise<T> {
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    const errObj = data as { error?: string } | null;
    throw new Error(errObj?.error || `Request failed (${res.status}): ${text.slice(0, 180)}`);
  }
  return data as T;
}

export async function fetchHealth(settings?: AppSettings): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`, {
    headers: buildHeaders(settings, false),
    cache: "no-store",
  });
  return handleJson<HealthResponse>(res);
}

export async function fetchDocuments(settings?: AppSettings): Promise<DocumentInfo[]> {
  const res = await fetch(`${API_BASE}/api/documents`, {
    headers: buildHeaders(settings, false),
    cache: "no-store",
  });
  return handleJson<DocumentInfo[]>(res);
}

export async function uploadPdf(
  file: File,
  enrichWithLlm: boolean,
  settings?: AppSettings
): Promise<IngestionJob> {
  const form = new FormData();
  form.append("file", file);
  form.append("enrich_with_llm", enrichWithLlm ? "true" : "false");

  const res = await fetch(`${API_BASE}/api/documents/upload`, {
    method: "POST",
    headers: buildHeaders(settings, false),
    body: form,
  });
  return handleJson<IngestionJob>(res);
}

export async function fetchJobStatus(jobId: string): Promise<IngestionJob> {
  const res = await fetch(`${API_BASE}/api/documents/jobs/${jobId}`, {
    cache: "no-store",
  });
  return handleJson<IngestionJob>(res);
}

export async function deleteDocument(docId: string, settings?: AppSettings): Promise<void> {
  const res = await fetch(`${API_BASE}/api/documents/${docId}`, {
    method: "DELETE",
    headers: buildHeaders(settings, false),
  });
  await handleJson(res);
}

export interface RetrieveApiResponse {
  query: string;
  chunks: RetrievedChunk[];
  trace: PipelineTrace;
}

export async function runRetrieve(
  query: string,
  docIds: string[],
  settings: AppSettings
): Promise<RetrieveApiResponse> {
  const res = await fetch(`${API_BASE}/api/retrieve`, {
    method: "POST",
    headers: buildHeaders(settings, true),
    body: JSON.stringify({
      query,
      top_k: settings.topK,
      doc_ids: docIds,
    }),
  });
  return handleJson<RetrieveApiResponse>(res);
}

export interface ChatApiResponse {
  answer: string;
  provider: string;
  model: string;
  citations: RetrievedChunk[];
  trace: PipelineTrace;
}

export async function runChat(
  query: string,
  history: { role: string; content: string }[],
  docIds: string[],
  settings: AppSettings
): Promise<ChatApiResponse> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: buildHeaders(settings, true),
    body: JSON.stringify({
      query,
      history,
      top_k: settings.topK,
      doc_ids: docIds,
      orchestrator_mode: settings.orchestratorMode,
    }),
  });
  return handleJson<ChatApiResponse>(res);
}
