"use client";

import { Database, KeyRound, Settings2, Sparkles } from "lucide-react";
import { AppSettings, HealthResponse, PROVIDER_DEFAULTS } from "@/lib/types";

interface TopBarProps {
  health: HealthResponse | null;
  settings: AppSettings;
  onOpenSettings: () => void;
}

export function TopBar({ health, settings, onOpenSettings }: TopBarProps) {
  const hasKey = settings.apiKey.trim().length > 0;
  const providerLabel = PROVIDER_DEFAULTS[settings.provider].label;

  return (
    <header className="h-14 shrink-0 border-b border-zinc-800 bg-surface/95 backdrop-blur px-4 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3 min-w-0">
        <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-cyan-500/20 via-emerald-500/20 to-violet-500/20 border border-cyan-500/30 flex items-center justify-center shrink-0">
          <Sparkles className="h-4 w-4 text-cyan-400" />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold tracking-tight text-zinc-100 truncate">
              VectorForge RAG
            </h1>
            <span className="hidden md:inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider bg-orange-500/10 text-orange-300 border border-orange-500/20">
              Pure Rust
            </span>
          </div>
          <p className="hidden sm:block text-[11px] font-mono text-zinc-500 truncate">
            Axum · Qdrant Hybrid RRF · BGE-Small + BM25 · Adjacent Expansion · BGE Reranker
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        {/* Qdrant Status Pill */}
        <div
          className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-full text-xs font-mono border border-zinc-800 bg-obsidian"
          title={health?.qdrant_url || "Qdrant connection status"}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              health?.qdrant_connected
                ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]"
                : "bg-red-500"
            }`}
          />
          <Database className="h-3.5 w-3.5 text-zinc-400" />
          <span className="text-zinc-300">
            {health?.qdrant_connected
              ? `Qdrant ${health.qdrant_mode === "cloud" ? "Cloud" : "Local"} · ${health.points_count.toLocaleString()} pts`
              : "Qdrant Offline"}
          </span>
        </div>

        {/* BYOK Settings Button */}
        <button
          onClick={onOpenSettings}
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
            hasKey
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/15"
              : "border-zinc-700 bg-elevated text-zinc-200 hover:border-cyan-500/40 hover:text-cyan-300"
          }`}
        >
          {hasKey ? (
            <>
              <KeyRound className="h-3.5 w-3.5" />
              <span className="hidden md:inline font-mono">
                {providerLabel} · {settings.model}
              </span>
              <span className="md:hidden">API Ready</span>
            </>
          ) : (
            <>
              <Settings2 className="h-3.5 w-3.5" />
              <span>Configure BYOK Key</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
