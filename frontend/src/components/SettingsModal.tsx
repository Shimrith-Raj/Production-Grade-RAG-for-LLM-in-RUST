"use client";

import { useEffect, useState } from "react";
import { Database, Eye, EyeOff, KeyRound, ShieldCheck, X } from "lucide-react";
import { AppSettings, LlmProvider, PROVIDER_DEFAULTS } from "@/lib/types";

interface SettingsModalProps {
  open: boolean;
  settings: AppSettings;
  onSave: (next: AppSettings) => void;
  onClose: () => void;
}

export function SettingsModal({ open, settings, onSave, onClose }: SettingsModalProps) {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    if (open) {
      setDraft(settings);
    }
  }, [open, settings]);

  if (!open) return null;

  const providerMeta = PROVIDER_DEFAULTS[draft.provider];

  const handleProviderChange = (provider: LlmProvider) => {
    setDraft((prev) => ({
      ...prev,
      provider,
      model: PROVIDER_DEFAULTS[provider].defaultModel,
    }));
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className="w-full max-w-lg rounded-2xl border border-zinc-800 bg-surface shadow-2xl overflow-hidden">
        <div className="h-14 px-5 border-b border-zinc-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-zinc-100">
              BYOK & Pipeline Settings
            </h2>
          </div>
          <button onClick={onClose} className="text-zinc-400 hover:text-zinc-100 p-1">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-5 max-h-[75vh] overflow-y-auto">
          {/* Privacy Callout */}
          <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/10 p-3 flex items-start gap-2.5 text-xs text-emerald-200">
            <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
            <p className="leading-relaxed">
              Your API key is stored only in your browser&apos;s <code className="font-mono text-emerald-300">localStorage</code> and sent per-request via HTTP headers. The Rust backend never logs or writes keys to disk.
            </p>
          </div>

          {/* LLM Provider */}
          <div className="grid sm:grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-300">LLM Provider</label>
              <select
                value={draft.provider}
                onChange={(e) => handleProviderChange(e.target.value as LlmProvider)}
                className="w-full rounded-lg bg-obsidian border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
              >
                {(Object.keys(PROVIDER_DEFAULTS) as LlmProvider[]).map((p) => (
                  <option key={p} value={p}>
                    {PROVIDER_DEFAULTS[p].label}
                  </option>
                ))}
              </select>
            </div>
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-300">Model</label>
              <input
                type="text"
                value={draft.model}
                onChange={(e) => setDraft({ ...draft, model: e.target.value })}
                className="w-full rounded-lg bg-obsidian border border-zinc-700 px-3 py-2 text-xs font-mono text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
                placeholder={providerMeta.defaultModel}
              />
            </div>
          </div>

          {/* API Key */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-zinc-300">API Key</label>
            <div className="relative">
              <input
                type={showKey ? "text" : "password"}
                value={draft.apiKey}
                onChange={(e) => setDraft({ ...draft, apiKey: e.target.value })}
                placeholder={providerMeta.placeholderKey}
                className="w-full rounded-lg bg-obsidian border border-zinc-700 pl-3 pr-10 py-2 text-xs font-mono text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowKey((v) => !v)}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-300"
              >
                {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {providerMeta.needsBaseUrl && (
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-300">
                Custom Base URL (OpenAI-Compatible)
              </label>
              <input
                type="text"
                value={draft.baseUrl}
                onChange={(e) => setDraft({ ...draft, baseUrl: e.target.value })}
                placeholder="http://localhost:11434/v1"
                className="w-full rounded-lg bg-obsidian border border-zinc-700 px-3 py-2 text-xs font-mono text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>
          )}

          {/* Retrieval Parameters */}
          <div className="grid sm:grid-cols-2 gap-4 pt-2 border-t border-zinc-800">
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <label className="font-medium text-zinc-300">Top-K Final Chunks</label>
                <span className="font-mono text-cyan-400">{draft.topK}</span>
              </div>
              <input
                type="range"
                min={3}
                max={10}
                value={draft.topK}
                onChange={(e) => setDraft({ ...draft, topK: Number(e.target.value) })}
                className="w-full accent-cyan-500"
              />
              <p className="text-[10px] font-mono text-zinc-500">
                RRF fetches Top {draft.topK * 2} → expands neighbors → reranks to Top {draft.topK}
              </p>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-zinc-300">Orchestrator Mode</label>
              <select
                value={draft.orchestratorMode}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    orchestratorMode: e.target.value as "agentic" | "always_retrieve",
                  })
                }
                className="w-full rounded-lg bg-obsidian border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
              >
                <option value="agentic">Agentic Tool Calling</option>
                <option value="always_retrieve">Always Retrieve</option>
              </select>
            </div>
          </div>

          {/* Optional Qdrant Cloud Override */}
          <div className="space-y-2.5 pt-2 border-t border-zinc-800">
            <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-300">
              <Database className="h-3.5 w-3.5 text-cyan-400" />
              Optional Qdrant Cloud Override
            </div>
            <p className="text-[11px] text-zinc-500">
              Leave blank to use the local Qdrant daemon (`127.0.0.1:6334`).
            </p>
            <input
              type="text"
              value={draft.qdrantUrl}
              onChange={(e) => setDraft({ ...draft, qdrantUrl: e.target.value })}
              placeholder="https://your-cluster.cloud.qdrant.io:6334"
              className="w-full rounded-lg bg-obsidian border border-zinc-700 px-3 py-2 text-xs font-mono text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
            />
            <input
              type="password"
              value={draft.qdrantApiKey}
              onChange={(e) => setDraft({ ...draft, qdrantApiKey: e.target.value })}
              placeholder="Qdrant Cloud API Key (optional)"
              className="w-full rounded-lg bg-obsidian border border-zinc-700 px-3 py-2 text-xs font-mono text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
            />
          </div>
        </div>

        <div className="px-5 py-3.5 border-t border-zinc-800 flex justify-end gap-2 bg-obsidian/50">
          <button
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-lg text-xs font-medium text-zinc-400 hover:text-zinc-200 border border-zinc-800"
          >
            Cancel
          </button>
          <button
            onClick={() => {
              onSave(draft);
              onClose();
            }}
            className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-obsidian transition-colors"
          >
            Save Settings
          </button>
        </div>
      </div>
    </div>
  );
}
