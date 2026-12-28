"use client";

import { CheckSquare, FileText, Loader2, Square, Trash2, UploadCloud } from "lucide-react";
import { DocumentInfo } from "@/lib/types";

interface DocumentSidebarProps {
  documents: DocumentInfo[];
  selectedDocIds: string[];
  loading: boolean;
  onToggleDoc: (docId: string) => void;
  onDeleteDoc: (docId: string) => void;
  onOpenUpload: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentSidebar({
  documents,
  selectedDocIds,
  loading,
  onToggleDoc,
  onDeleteDoc,
  onOpenUpload,
}: DocumentSidebarProps) {
  return (
    <aside className="w-64 xl:w-72 shrink-0 border-r border-zinc-800 bg-surface flex flex-col min-h-0">
      <div className="p-3.5 border-b border-zinc-800 flex items-center justify-between">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Knowledge Base
          </h2>
          <p className="text-[11px] font-mono text-zinc-500 mt-0.5">
            {documents.length} PDF{documents.length === 1 ? "" : "s"} indexed
          </p>
        </div>
        <button
          onClick={onOpenUpload}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/25 transition-colors"
        >
          <UploadCloud className="h-3.5 w-3.5" />
          Upload
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-2">
        {loading && documents.length === 0 ? (
          <div className="flex items-center justify-center py-10 text-zinc-500 text-xs gap-2">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading Qdrant docs...
          </div>
        ) : documents.length === 0 ? (
          <div className="rounded-lg border border-dashed border-zinc-800 p-4 text-center">
            <FileText className="h-6 w-6 text-zinc-600 mx-auto mb-2" />
            <p className="text-xs text-zinc-400">No PDFs indexed yet.</p>
            <p className="text-[11px] text-zinc-600 mt-1">
              Click Upload to turn any PDF into hybrid Qdrant vectors.
            </p>
          </div>
        ) : (
          documents.map((doc) => {
            const isSelected =
              selectedDocIds.length === 0 || selectedDocIds.includes(doc.doc_id);
            return (
              <div
                key={doc.doc_id}
                className={`group rounded-lg border p-2.5 transition-colors ${
                  isSelected
                    ? "bg-elevated/90 border-zinc-700"
                    : "bg-obsidian/60 border-zinc-800/80 opacity-65 hover:opacity-100"
                }`}
              >
                <div className="flex items-start gap-2">
                  <button
                    onClick={() => onToggleDoc(doc.doc_id)}
                    className="mt-0.5 text-zinc-400 hover:text-cyan-400 shrink-0"
                    title="Filter retrieval to this document"
                  >
                    {isSelected ? (
                      <CheckSquare className="h-4 w-4 text-cyan-400" />
                    ) : (
                      <Square className="h-4 w-4" />
                    )}
                  </button>
                  <div className="min-w-0 flex-1">
                    <p
                      className="text-xs font-medium text-zinc-100 truncate"
                      title={doc.filename}
                    >
                      {doc.filename}
                    </p>
                    <div className="mt-1.5 flex flex-wrap gap-1 font-mono text-[10px] text-zinc-400">
                      <span className="px-1.5 py-0.5 rounded bg-obsidian border border-zinc-800">
                        {doc.pages.toLocaleString()}p
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-obsidian border border-zinc-800 text-emerald-400">
                        {doc.chunks.toLocaleString()} chunks
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-obsidian border border-zinc-800">
                        {formatBytes(doc.file_size_bytes)}
                      </span>
                    </div>
                    {doc.llm_enriched && (
                      <span className="inline-block mt-1.5 px-1.5 py-0.5 rounded text-[9px] font-mono uppercase tracking-wider bg-violet-500/15 text-violet-300 border border-violet-500/25">
                        LLM Enriched
                      </span>
                    )}
                  </div>
                  <button
                    onClick={() => onDeleteDoc(doc.doc_id)}
                    className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-red-400 transition-opacity p-0.5 shrink-0"
                    title="Delete document from Qdrant"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      <div className="p-3 border-t border-zinc-800 bg-obsidian/50 text-[10px] font-mono text-zinc-500 space-y-1">
        <div className="flex justify-between">
          <span>Dense Vector</span>
          <span className="text-cyan-400">bge-small-en-v1.5</span>
        </div>
        <div className="flex justify-between">
          <span>Sparse Vector</span>
          <span className="text-emerald-400">Rust BM25 + IDF</span>
        </div>
        <div className="flex justify-between">
          <span>Reranker</span>
          <span className="text-violet-400">bge-reranker-base</span>
        </div>
      </div>
    </aside>
  );
}
