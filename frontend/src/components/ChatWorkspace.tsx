"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bot,
  Cpu,
  FlaskConical,
  Loader2,
  Send,
  Sparkles,
  User,
  Wrench,
  AlertTriangle,
} from "lucide-react";
import { ChatMessage } from "@/lib/types";

interface ChatWorkspaceProps {
  messages: ChatMessage[];
  loading: boolean;
  mode: "chat" | "sandbox";
  hasApiKey: boolean;
  activeMessageId: string | null;
  onModeChange: (mode: "chat" | "sandbox") => void;
  onSend: (query: string) => void;
  onSelectMessage: (messageId: string) => void;
  onCitationClick: (messageId: string, citationIndex: number) => void;
  onOpenSettings: () => void;
}

const STARTER_PROMPTS = [
  "What is the maximum annual leave carryover limit for career employees?",
  "How does the grievance and arbitration procedure work?",
  "What documentation is required for sick leave exceeding 3 consecutive days?",
  "Explain employee rights regarding equal employment opportunity (EEO).",
];

function renderWithCitations(
  text: string,
  messageId: string,
  onCitationClick: (messageId: string, index: number) => void
) {
  // Replace [1], [2] etc. inside ReactMarkdown? Keep markdown intact and add quick citation pills beneath!
  return text;
}

export function ChatWorkspace({
  messages,
  loading,
  mode,
  hasApiKey,
  activeMessageId,
  onModeChange,
  onSend,
  onSelectMessage,
  onCitationClick,
  onOpenSettings,
}: ChatWorkspaceProps) {
  const [input, setInput] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const submit = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    setInput("");
    onSend(trimmed);
  };

  return (
    <main className="flex-1 flex flex-col min-w-0 min-h-0 bg-obsidian">
      {/* Mode Switcher Bar */}
      <div className="h-11 shrink-0 border-b border-zinc-800/80 px-4 flex items-center justify-between gap-2 bg-surface/40">
        <div className="inline-flex rounded-lg border border-zinc-800 bg-obsidian p-0.5">
          <button
            onClick={() => onModeChange("sandbox")}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors ${
              mode === "sandbox"
                ? "bg-elevated text-cyan-300 border border-zinc-700"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            <FlaskConical className="h-3 w-3" />
            Retrieval Sandbox (No Key)
          </button>
          <button
            onClick={() => onModeChange("chat")}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors ${
              mode === "chat"
                ? "bg-elevated text-emerald-300 border border-zinc-700"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            <Bot className="h-3 w-3" />
            Chat Mode (BYOK LLM)
          </button>
        </div>

        {mode === "chat" && !hasApiKey && (
          <button
            onClick={onOpenSettings}
            className="text-[11px] font-mono text-amber-400 hover:text-amber-300 flex items-center gap-1"
          >
            <AlertTriangle className="h-3 w-3" />
            Add API Key
          </button>
        )}
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-6">
        {messages.length === 0 ? (
          <div className="max-w-2xl mx-auto pt-8 sm:pt-14 text-center space-y-6">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-cyan-500/25 bg-cyan-500/10 text-cyan-300 text-xs font-mono">
              <Sparkles className="h-3.5 w-3.5" />
              RAG policy file.pdf Pre-Indexed in Qdrant
            </div>
            <div className="space-y-2">
              <h2 className="text-2xl font-semibold tracking-tight text-zinc-100">
                Inspect every hop of Hybrid RAG
              </h2>
              <p className="text-sm text-zinc-400 leading-relaxed max-w-xl mx-auto">
                Query the 1,064-page Employee & Labor Relations Manual right now in{" "}
                <span className="text-cyan-300 font-medium">Retrieval Sandbox</span> mode, or bring your own LLM API key for grounded answers via the agentic Tool Plugin.
              </p>
            </div>

            <div className="grid sm:grid-cols-2 gap-2.5 text-left pt-2">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  onClick={() => submit(prompt)}
                  className="rounded-xl border border-zinc-800 bg-surface hover:bg-elevated hover:border-cyan-500/40 p-3.5 text-xs text-zinc-300 transition-colors leading-relaxed"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="max-w-3xl mx-auto space-y-5">
            {messages.map((msg) => {
              const isUser = msg.role === "user";
              const isActive = msg.id === activeMessageId;
              return (
                <div
                  key={msg.id}
                  onClick={() => !isUser && msg.trace && onSelectMessage(msg.id)}
                  className={`flex gap-3 ${isUser ? "justify-end" : "justify-start"}`}
                >
                  {!isUser && (
                    <div
                      className={`h-7 w-7 rounded-lg shrink-0 flex items-center justify-center border mt-0.5 ${
                        msg.mode === "sandbox"
                          ? "bg-cyan-500/10 border-cyan-500/30 text-cyan-300"
                          : "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                      }`}
                    >
                      {msg.mode === "sandbox" ? (
                        <FlaskConical className="h-3.5 w-3.5" />
                      ) : (
                        <Bot className="h-3.5 w-3.5" />
                      )}
                    </div>
                  )}

                  <div
                    className={`rounded-xl border px-4 py-3 max-w-[88%] transition-colors ${
                      isUser
                        ? "bg-elevated border-zinc-700 text-zinc-100 text-sm"
                        : isActive
                        ? "bg-surface border-cyan-500/40 shadow-[0_0_20px_rgba(34,211,238,0.06)] cursor-pointer"
                        : "bg-surface border-zinc-800 hover:border-zinc-700 cursor-pointer"
                    }`}
                  >
                    {!isUser && msg.trace && (
                      <div className="flex flex-wrap items-center gap-1.5 mb-2.5 pb-2 border-b border-zinc-800/80">
                        {msg.trace.tool_invoked && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono bg-violet-500/15 text-violet-300 border border-violet-500/25">
                            <Wrench className="h-2.5 w-2.5" />
                            search_knowledge_base(&quot;{(msg.trace.tool_query || msg.trace.query).slice(0, 38)}
                            {(msg.trace.tool_query || msg.trace.query).length > 38 ? "..." : ""}&quot;)
                          </span>
                        )}
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono bg-obsidian text-zinc-400 border border-zinc-800">
                          <Cpu className="h-2.5 w-2.5 text-cyan-400" />
                          {msg.trace.rrf_candidates_count} RRF → +{msg.trace.adjacent_added_count} Adj → {msg.trace.final_chunks_count} Top-K
                        </span>
                        <span className="text-[10px] font-mono text-zinc-500 ml-auto">
                          {msg.trace.total_duration_ms.toFixed(0)} ms
                        </span>
                      </div>
                    )}

                    {msg.error ? (
                      <div className="text-xs text-red-300 bg-red-500/10 border border-red-500/25 rounded-lg p-2.5">
                        {msg.error}
                      </div>
                    ) : isUser ? (
                      <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
                    ) : (
                      <div className="rag-prose">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {renderWithCitations(msg.content, msg.id, onCitationClick)}
                        </ReactMarkdown>
                      </div>
                    )}

                    {/* Inline Clickable Citation Badges */}
                    {!isUser && msg.trace && msg.trace.chunks.length > 0 && (
                      <div className="mt-3 pt-2.5 border-t border-zinc-800/80 flex flex-wrap gap-1.5 items-center">
                        <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-500 mr-1">
                          Sources:
                        </span>
                        {msg.trace.chunks.map((c) => (
                          <button
                            key={c.chunk_id}
                            onClick={(e) => {
                              e.stopPropagation();
                              onCitationClick(msg.id, c.citation_index);
                            }}
                            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono bg-obsidian hover:bg-cyan-500/15 border border-zinc-800 hover:border-cyan-500/40 text-cyan-300 transition-colors"
                            title={`${c.section_title} (p.${c.page_number})`}
                          >
                            <span>[{c.citation_index}]</span>
                            <span className="text-zinc-400">p.{c.page_number}</span>
                            {c.origin === "adjacent" && (
                              <span className="text-amber-400">adj</span>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {isUser && (
                    <div className="h-7 w-7 rounded-lg shrink-0 flex items-center justify-center border border-zinc-700 bg-elevated text-zinc-300 mt-0.5">
                      <User className="h-3.5 w-3.5" />
                    </div>
                  )}
                </div>
              );
            })}

            {loading && (
              <div className="flex gap-3 items-start">
                <div className="h-7 w-7 rounded-lg shrink-0 flex items-center justify-center border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                </div>
                <div className="rounded-xl border border-zinc-800 bg-surface px-4 py-3 text-xs font-mono text-zinc-400">
                  Running Dense+BM25 → Qdrant RRF → Adjacent Chunks → BGE Reranker
                  {mode === "chat" ? " → LLM" : ""}...
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Composer */}
      <div className="p-4 border-t border-zinc-800 bg-surface/60">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit(input);
          }}
          className="max-w-3xl mx-auto relative"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              mode === "sandbox"
                ? "Test hybrid RRF + BGE reranking against your indexed PDFs (no API key needed)..."
                : "Ask a question — the Orchestrator invokes search_knowledge_base..."
            }
            className="w-full rounded-xl bg-obsidian border border-zinc-700 focus:border-cyan-500/60 focus:outline-none pl-4 pr-12 py-3 text-sm text-zinc-100 placeholder:text-zinc-500 transition-colors"
            disabled={loading}
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="absolute right-2 top-1/2 -translate-y-1/2 h-8 w-8 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:bg-zinc-800 disabled:text-zinc-600 text-obsidian flex items-center justify-center transition-colors"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </form>
      </div>
    </main>
  );
}
