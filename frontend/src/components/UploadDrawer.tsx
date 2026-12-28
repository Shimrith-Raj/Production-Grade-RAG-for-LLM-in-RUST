"use client";

import { useEffect, useRef, useState } from "react";
import { CheckCircle2, FileUp, Loader2, Sparkles, X, AlertCircle } from "lucide-react";
import { fetchJobStatus, uploadPdf } from "@/lib/api";
import { AppSettings, IngestionJob } from "@/lib/types";

interface UploadDrawerProps {
  open: boolean;
  settings: AppSettings;
  onClose: () => void;
  onIngested: () => void;
}

const STAGES: { key: string; label: string }[] = [
  { key: "extracting", label: "Extract Document" },
  { key: "chunking", label: "Section Chunking" },
  { key: "embedding", label: "Dense + BM25 Embed" },
  { key: "storing", label: "Qdrant Store" },
];

const ACCEPTED_EXTENSIONS = [".pdf", ".md", ".markdown", ".txt", ".docx"];

export function UploadDrawer({ open, settings, onClose, onIngested }: UploadDrawerProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [enrichWithLlm, setEnrichWithLlm] = useState(false);
  const [job, setJob] = useState<IngestionJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  useEffect(() => {
    if (!job || job.status === "completed" || job.status === "failed") return;
    const timer = setInterval(async () => {
      try {
        const updated = await fetchJobStatus(job.job_id);
        setJob(updated);
        if (updated.status === "completed") {
          onIngested();
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to poll job status");
      }
    }, 900);
    return () => clearInterval(timer);
  }, [job, onIngested]);

  if (!open) return null;

  const startUpload = async (file: File) => {
    const lower = file.name.toLowerCase();
    if (!ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
      setError("Please select a supported file (.pdf, .md, .markdown, .txt, or .docx).");
      return;
    }
    setError(null);
    setUploading(true);
    try {
      const created = await uploadPdf(file, enrichWithLlm, settings);
      setJob(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const hasKey = settings.apiKey.trim().length > 0;
  const activeStageIndex = job
    ? job.status === "completed"
      ? STAGES.length
      : STAGES.findIndex((s) => s.key === job.status)
    : -1;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/65 backdrop-blur-sm">
      <div className="w-full max-w-md bg-surface border-l border-zinc-800 h-full flex flex-col shadow-2xl">
        <div className="h-14 px-5 border-b border-zinc-800 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Document Ingestion Pipeline</h2>
            <p className="text-[11px] font-mono text-zinc-500">
              PDF · Markdown · TXT · DOCX → Sections → Linked Chunks → Qdrant
            </p>
          </div>
          <button
            onClick={() => {
              setJob(null);
              setError(null);
              onClose();
            }}
            className="text-zinc-400 hover:text-zinc-100 p-1"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-5 flex-1 overflow-y-auto">
          {/* Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void startUpload(f);
            }}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
              dragging
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-zinc-700 bg-obsidian/70 hover:border-zinc-500"
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".pdf,.md,.markdown,.txt,.docx,application/pdf,text/markdown,text/plain,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void startUpload(f);
                e.target.value = "";
              }}
            />
            {uploading ? (
              <Loader2 className="h-8 w-8 text-cyan-400 animate-spin mx-auto mb-3" />
            ) : (
              <FileUp className="h-8 w-8 text-cyan-400 mx-auto mb-3" />
            )}
            <p className="text-sm font-medium text-zinc-200">
              Drop a document here or click to browse
            </p>
            <p className="text-xs text-zinc-500 mt-1">
              PDF, Markdown, TXT, or DOCX · Max 100 MB · Processed locally in pure Rust
            </p>
          </div>

          {/* Optional LLM-Enriched Metadata */}
          <div className="rounded-lg border border-zinc-800 bg-obsidian/60 p-3.5 flex items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-200">
                <Sparkles className="h-3.5 w-3.5 text-violet-400" />
                LLM-Enriched JSON Metadata
              </div>
              <p className="text-[11px] text-zinc-500 leading-relaxed">
                Uses your BYOK key to add a 1-sentence summary and topic tags to chunks (capped at 60 chunks to save quota). Leave off for instant free structural + keyword metadata.
              </p>
              {enrichWithLlm && !hasKey && (
                <p className="text-[11px] text-amber-400">
                  Configure a BYOK API key in Settings first.
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => setEnrichWithLlm((v) => !v)}
              className={`shrink-0 h-5 w-9 rounded-full border transition-colors relative ${
                enrichWithLlm
                  ? "bg-violet-500 border-violet-400"
                  : "bg-zinc-800 border-zinc-700"
              }`}
            >
              <span
                className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform absolute top-0.5 ${
                  enrichWithLlm ? "translate-x-4" : "translate-x-0.5"
                }`}
              />
            </button>
          </div>

          {error && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 flex items-start gap-2 text-xs text-red-300">
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {/* Live Job Progress */}
          {job && (
            <div className="rounded-xl border border-zinc-800 bg-elevated p-4 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-zinc-100 truncate">
                    {job.filename}
                  </p>
                  <p className="text-[11px] font-mono text-cyan-300 mt-0.5">
                    {job.stage_label}
                  </p>
                </div>
                <span className="text-xs font-mono font-semibold text-zinc-200">
                  {job.progress_pct}%
                </span>
              </div>

              <div className="h-2 rounded-full bg-obsidian overflow-hidden border border-zinc-800">
                <div
                  className={`h-full transition-all duration-300 ${
                    job.status === "failed"
                      ? "bg-red-500"
                      : job.status === "completed"
                      ? "bg-emerald-400"
                      : "bg-gradient-to-r from-cyan-500 to-emerald-400"
                  }`}
                  style={{ width: `${job.progress_pct}%` }}
                />
              </div>

              <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                <div className="rounded bg-obsidian px-2.5 py-1.5 border border-zinc-800">
                  <span className="text-zinc-500">Pages</span>
                  <div className="text-zinc-200 font-semibold">{job.pages_total}</div>
                </div>
                <div className="rounded bg-obsidian px-2.5 py-1.5 border border-zinc-800">
                  <span className="text-zinc-500">Sections</span>
                  <div className="text-zinc-200 font-semibold">{job.sections_detected}</div>
                </div>
                <div className="rounded bg-obsidian px-2.5 py-1.5 border border-zinc-800">
                  <span className="text-zinc-500">Chunks</span>
                  <div className="text-zinc-200 font-semibold">{job.chunks_created}</div>
                </div>
                <div className="rounded bg-obsidian px-2.5 py-1.5 border border-zinc-800">
                  <span className="text-zinc-500">Stored</span>
                  <div className="text-emerald-400 font-semibold">{job.chunks_stored}</div>
                </div>
              </div>

              <div className="space-y-1.5">
                {STAGES.map((stage, idx) => {
                  const done = job.status === "completed" || idx < activeStageIndex;
                  const active = idx === activeStageIndex && job.status !== "failed";
                  return (
                    <div key={stage.key} className="flex items-center gap-2 text-xs">
                      {done ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                      ) : active ? (
                        <Loader2 className="h-3.5 w-3.5 text-cyan-400 animate-spin" />
                      ) : (
                        <span className="h-3.5 w-3.5 rounded-full border border-zinc-700 inline-block" />
                      )}
                      <span
                        className={
                          done
                            ? "text-zinc-300"
                            : active
                            ? "text-cyan-300 font-medium"
                            : "text-zinc-600"
                        }
                      >
                        {stage.label}
                      </span>
                    </div>
                  );
                })}
              </div>

              {job.error && (
                <p className="text-xs text-red-400 bg-red-500/10 border border-red-500/20 rounded p-2">
                  {job.error}
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
