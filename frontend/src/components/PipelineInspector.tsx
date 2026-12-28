"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  GitMerge,
  Layers,
  Sparkles,
  Timer,
} from "lucide-react";
import { AppSettings, PipelineTrace, SearchMode } from "@/lib/types";

interface PipelineInspectorProps {
  trace: PipelineTrace | null;
  selectedCitation: number | null;
  settings: AppSettings;
  onUpdateSettings: (next: AppSettings) => void;
}

const SEARCH_MODES: { value: SearchMode; label: string }[] = [
  { value: "hybrid", label: "Hybrid" },
  { value: "dense", label: "Dense" },
  { value: "sparse", label: "Sparse" },
];

export function PipelineInspector({
  trace,
  selectedCitation,
  settings,
  onUpdateSettings,
}: PipelineInspectorProps) {
  const [expandedJsonIds, setExpandedJsonIds] = useState<Record<string, boolean>>({});
  const [activeTab, setActiveTab] = useState<"reranked" | "rrf">("reranked");

  useEffect(() => {
    if (selectedCitation !== null && trace) {
      setActiveTab("reranked");
      const el = document.getElementById(`inspector-citation-${selectedCitation}`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [selectedCitation, trace]);

  const toggleJson = (id: string) => {
    setExpandedJsonIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <aside className="hidden lg:flex w-80 xl:w-96 shrink-0 border-l border-zinc-800 bg-surface flex-col min-h-0">
      <div className="p-3.5 border-b border-zinc-800 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-cyan-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
              RAG Pipeline Inspector
            </h2>
          </div>
          {trace && (
            <span className="inline-flex items-center gap-1 text-[10px] font-mono text-emerald-400">
              <Timer className="h-3 w-3" />
              {trace.total_duration_ms.toFixed(1)} ms
            </span>
          )}
        </div>

        {/* Live A/B Pipeline Controls */}
        <div className="rounded-lg border border-zinc-800 bg-obsidian/90 p-2.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">
              Live Pipeline Controls
            </span>
            <span className="text-[10px] font-mono text-cyan-400 uppercase">
              {settings.searchMode}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-0.5 rounded-md border border-zinc-800 bg-surface p-0.5 text-[10px] font-mono">
            {SEARCH_MODES.map((m) => (
              <button
                key={m.value}
                type="button"
                onClick={() => onUpdateSettings({ ...settings, searchMode: m.value })}
                className={`py-1 rounded transition-colors ${
                  settings.searchMode === m.value
                    ? "bg-elevated text-cyan-300 border border-cyan-500/40"
                    : "text-zinc-500 hover:text-zinc-300"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-[10px] font-mono">
            <button
              type="button"
              onClick={() =>
                onUpdateSettings({ ...settings, enableAdjacent: !settings.enableAdjacent })
              }
              className={`px-2 py-1 rounded-md border flex items-center justify-between transition-colors ${
                settings.enableAdjacent
                  ? "bg-amber-500/15 border-amber-500/40 text-amber-300"
                  : "bg-surface border-zinc-800 text-zinc-500"
              }`}
            >
              <span>Adjacent</span>
              <span>{settings.enableAdjacent ? "ON" : "OFF"}</span>
            </button>
            <button
              type="button"
              onClick={() =>
                onUpdateSettings({ ...settings, enableRerank: !settings.enableRerank })
              }
              className={`px-2 py-1 rounded-md border flex items-center justify-between transition-colors ${
                settings.enableRerank
                  ? "bg-violet-500/15 border-violet-500/40 text-violet-300"
                  : "bg-surface border-zinc-800 text-zinc-500"
              }`}
            >
              <span>Rerank</span>
              <span>{settings.enableRerank ? "ON" : "OFF"}</span>
            </button>
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between text-[10px] font-mono">
              <span className="text-zinc-500">Min Confidence</span>
              <span className="text-emerald-400">{settings.minRerankScore}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={90}
              step={5}
              value={settings.minRerankScore}
              onChange={(e) =>
                onUpdateSettings({ ...settings, minRerankScore: Number(e.target.value) })
              }
              className="w-full accent-cyan-500"
            />
          </div>
        </div>
      </div>

      {!trace ? (
        <div className="flex-1 flex flex-col items-center justify-center p-6 text-center text-zinc-500">
          <Layers className="h-8 w-8 mb-3 text-zinc-700" />
          <p className="text-xs font-medium text-zinc-400">No pipeline trace selected</p>
          <p className="text-[11px] text-zinc-600 mt-1 max-w-[230px]">
            Ask a question or click any assistant response to inspect Hybrid RRF hits, adjacent chunk expansion, and BGE reranker scores.
          </p>
        </div>
      ) : (
        <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
          {/* Funnel Summary */}
          <div className="grid grid-cols-3 gap-1.5 text-center font-mono">
            <div className="rounded-lg border border-zinc-800 bg-obsidian p-2">
              <div className="text-lg font-semibold text-cyan-400">
                {trace.rrf_candidates_count}
              </div>
              <div className="text-[9px] uppercase tracking-wider text-zinc-500">
                RRF (k×2)
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-obsidian p-2">
              <div className="text-lg font-semibold text-amber-400">
                +{trace.adjacent_added_count}
              </div>
              <div className="text-[9px] uppercase tracking-wider text-zinc-500">
                Adjacent
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-obsidian p-2">
              <div className="text-lg font-semibold text-emerald-400">
                {trace.final_chunks_count}
              </div>
              <div className="text-[9px] uppercase tracking-wider text-zinc-500">
                Top-K Final
              </div>
            </div>
          </div>

          {/* Confidence Gate Badge */}
          {(trace.abstained || (trace.filtered_out_count ?? 0) > 0) && (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] font-mono text-amber-300">
              {trace.abstained
                ? `Abstained: 0 chunks met min confidence (${(trace.min_rerank_score ?? 0).toFixed(0)}%)`
                : `Confidence gate dropped ${trace.filtered_out_count} chunk(s) below ${(trace.min_rerank_score ?? 0).toFixed(0)}%`}
            </div>
          )}

          {/* Stage Latency Pills */}
          <div className="space-y-1.5">
            <p className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">
              Stage Timings
            </p>
            <div className="flex flex-wrap gap-1.5">
              {trace.timings.map((t) => (
                <span
                  key={t.stage}
                  className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-[10px] font-mono bg-obsidian border border-zinc-800 text-zinc-300"
                >
                  <span className="text-zinc-500">{t.stage}:</span>
                  <span className="text-cyan-300">{t.duration_ms.toFixed(1)}ms</span>
                </span>
              ))}
            </div>
          </div>

          {/* Tab Switcher: Reranked Top-K vs Raw RRF Preview */}
          <div className="flex rounded-lg border border-zinc-800 bg-obsidian p-0.5 text-[11px] font-medium">
            <button
              onClick={() => setActiveTab("reranked")}
              className={`flex-1 py-1.5 rounded-md flex items-center justify-center gap-1.5 transition-colors ${
                activeTab === "reranked"
                  ? "bg-elevated text-zinc-100 border border-zinc-700"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              <Sparkles className="h-3 w-3 text-violet-400" />
              Reranked ({trace.chunks.length})
            </button>
            <button
              onClick={() => setActiveTab("rrf")}
              className={`flex-1 py-1.5 rounded-md flex items-center justify-center gap-1.5 transition-colors ${
                activeTab === "rrf"
                  ? "bg-elevated text-zinc-100 border border-zinc-700"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              <GitMerge className="h-3 w-3 text-cyan-400" />
              RRF Pool ({trace.rrf_preview.length})
            </button>
          </div>

          {/* Tab Body */}
          {activeTab === "reranked" ? (
            <div className="space-y-2.5">
              {trace.chunks.map((chunk) => {
                const isSelected = selectedCitation === chunk.citation_index;
                const isExpanded = !!expandedJsonIds[chunk.chunk_id];
                return (
                  <div
                    id={`inspector-citation-${chunk.citation_index}`}
                    key={chunk.chunk_id}
                    className={`rounded-xl border p-3 space-y-2 transition-colors ${
                      isSelected
                        ? "bg-elevated border-cyan-400/70 shadow-[0_0_16px_rgba(34,211,238,0.12)]"
                        : "bg-obsidian/90 border-zinc-800"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 border border-cyan-500/30 text-cyan-300 text-[10px] font-mono font-semibold">
                          [{chunk.citation_index}]
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-mono uppercase border ${
                            chunk.origin === "adjacent"
                              ? "bg-amber-500/15 border-amber-500/30 text-amber-300"
                              : "bg-emerald-500/15 border-emerald-500/30 text-emerald-300"
                          }`}
                        >
                          {chunk.origin}
                        </span>
                        <span className="text-[10px] font-mono text-zinc-500">
                          p.{chunk.page_number}
                        </span>
                      </div>
                      <span className="text-[10px] font-mono text-violet-300 shrink-0">
                        {chunk.normalized_score.toFixed(1)}%
                      </span>
                    </div>

                    {/* Normalized Reranker Score Bar */}
                    <div className="h-1.5 w-full rounded-full bg-zinc-900 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-violet-500 to-cyan-400"
                        style={{ width: `${Math.max(4, Math.min(100, chunk.normalized_score))}%` }}
                      />
                    </div>

                    <p
                      className="text-[11px] font-medium text-zinc-300 truncate"
                      title={chunk.section_title}
                    >
                      {chunk.section_title}
                    </p>
                    <p className="text-[11px] text-zinc-400 leading-relaxed whitespace-pre-wrap max-h-36 overflow-y-auto pr-1">
                      {chunk.text}
                    </p>

                    <button
                      onClick={() => toggleJson(chunk.chunk_id)}
                      className="flex items-center gap-1 text-[10px] font-mono text-zinc-500 hover:text-cyan-300 pt-1"
                    >
                      {isExpanded ? (
                        <ChevronDown className="h-3 w-3" />
                      ) : (
                        <ChevronRight className="h-3 w-3" />
                      )}
                      JSON Metadata (logit: {chunk.rerank_score.toFixed(3)})
                    </button>

                    {isExpanded && (
                      <pre className="rounded-lg bg-zinc-950 border border-zinc-800 p-2 text-[10px] font-mono text-emerald-300 overflow-x-auto max-h-48">
                        {JSON.stringify(chunk.metadata, null, 2)}
                      </pre>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-2">
              {trace.rrf_preview.map((item, idx) => (
                <div
                  key={item.chunk_id}
                  className="rounded-lg border border-zinc-800 bg-obsidian/90 p-2.5 space-y-1"
                >
                  <div className="flex items-center justify-between text-[10px] font-mono">
                    <span className="text-cyan-400">RRF #{idx + 1} · p.{item.page_number}</span>
                    <span className="text-zinc-500">
                      score: {item.rrf_score !== null ? item.rrf_score.toFixed(4) : "—"}
                    </span>
                  </div>
                  <p className="text-[11px] font-medium text-zinc-300 truncate">
                    {item.section_title}
                  </p>
                  <p className="text-[11px] text-zinc-500 line-clamp-3">{item.preview}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
