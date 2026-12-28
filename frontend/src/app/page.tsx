"use client";

import { useCallback, useEffect, useState } from "react";
import { TopBar } from "@/components/TopBar";
import { DocumentSidebar } from "@/components/DocumentSidebar";
import { UploadDrawer } from "@/components/UploadDrawer";
import { ChatWorkspace } from "@/components/ChatWorkspace";
import { PipelineInspector } from "@/components/PipelineInspector";
import { SettingsModal } from "@/components/SettingsModal";
import {
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  runChatStream,
  runRetrieve,
} from "@/lib/api";
import {
  AppSettings,
  ChatMessage,
  DEFAULT_SETTINGS,
  DocumentInfo,
  HealthResponse,
} from "@/lib/types";

const STORAGE_KEY = "vectorforge_rag_settings_v1";

export default function HomePage() {
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);

  const [mode, setMode] = useState<"chat" | "sandbox">("sandbox");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);
  const [activeMessageId, setActiveMessageId] = useState<string | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<number | null>(null);

  const [uploadOpen, setUploadOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  // Load saved BYOK settings from localStorage
  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<AppSettings>;
        const merged = { ...DEFAULT_SETTINGS, ...parsed };
        setSettings(merged);
        if (merged.apiKey.trim()) {
          setMode("chat");
        }
      }
    } catch {
      // ignore corrupted storage
    }
  }, []);

  const refreshStatus = useCallback(async (cfg: AppSettings) => {
    setDocsLoading(true);
    try {
      const [h, docs] = await Promise.all([fetchHealth(cfg), fetchDocuments(cfg)]);
      setHealth(h);
      setDocuments(docs);
    } catch {
      setHealth(null);
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshStatus({
      ...DEFAULT_SETTINGS,
      qdrantUrl: settings.qdrantUrl,
      qdrantApiKey: settings.qdrantApiKey,
    });
  }, [settings.qdrantUrl, settings.qdrantApiKey, refreshStatus]);

  const handleSaveSettings = (next: AppSettings) => {
    setSettings(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
    if (next.apiKey.trim() && mode === "sandbox") {
      setMode("chat");
    }
  };

  const handleToggleDoc = (docId: string) => {
    setSelectedDocIds((prev) => {
      if (prev.length === 0) {
        // Switching from "all" to excluding this doc
        return documents.filter((d) => d.doc_id !== docId).map((d) => d.doc_id);
      }
      if (prev.includes(docId)) {
        return prev.filter((id) => id !== docId);
      }
      const next = [...prev, docId];
      return next.length === documents.length ? [] : next;
    });
  };

  const handleDeleteDoc = async (docId: string) => {
    try {
      await deleteDocument(docId, settings);
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      await refreshStatus(settings);
    } catch (err) {
      console.error("Failed to delete document:", err);
    }
  };

  const handleSend = async (query: string) => {
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: query,
      mode,
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setSending(true);
    setSelectedCitation(null);

    try {
      if (mode === "sandbox") {
        const res = await runRetrieve(query, selectedDocIds, settings);
        const summary =
          res.chunks.length === 0
            ? "No matching chunks were found in Qdrant for this query."
            : res.chunks
                .map(
                  (c) =>
                    `**[${c.citation_index}] ${c.section_title}** *(p.${c.page_number} · ${c.origin} · rerank ${c.normalized_score.toFixed(1)}%)*\n\n${c.text.slice(0, 420)}${c.text.length > 420 ? "..." : ""}`
                )
                .join("\n\n---\n\n");

        const assistantMsg: ChatMessage = {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: summary,
          mode: "sandbox",
          trace: res.trace,
          timestamp: new Date().toISOString(),
        };
        setMessages((prev) => [...prev, assistantMsg]);
        setActiveMessageId(assistantMsg.id);
      } else {
        if (!settings.apiKey.trim()) {
          setSettingsOpen(true);
          setSending(false);
          return;
        }
        const history = messages
          .filter((m) => !m.error)
          .slice(-6)
          .map((m) => ({ role: m.role, content: m.content }));

        const assistantId = `a-${Date.now()}`;
        const placeholderMsg: ChatMessage = {
          id: assistantId,
          role: "assistant",
          content: "",
          mode: "chat",
          timestamp: new Date().toISOString(),
        };
        setMessages((prev) => [...prev, placeholderMsg]);
        setActiveMessageId(assistantId);

        let streamError: string | null = null;
        await runChatStream(query, history, selectedDocIds, settings, {
          onTrace: ({ provider, model, trace }) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, provider, model, trace } : m
              )
            );
          },
          onDelta: (token) => {
            setSending(false);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + token } : m
              )
            );
          },
          onDone: ({ trace }) => {
            if (trace) {
              setMessages((prev) =>
                prev.map((m) => (m.id === assistantId ? { ...m, trace } : m))
              );
            }
          },
          onError: (msg) => {
            streamError = msg;
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, error: msg } : m))
            );
          },
        });
        if (streamError) {
          setSending(false);
        }
      }
    } catch (err) {
      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: "",
        mode,
        error: err instanceof Error ? err.message : "Request failed",
        timestamp: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setActiveMessageId(assistantMsg.id);
    } finally {
      setSending(false);
    }
  };

  const activeTrace =
    messages.find((m) => m.id === activeMessageId)?.trace ||
    [...messages].reverse().find((m) => m.trace)?.trace ||
    null;

  return (
    <div className="h-screen w-screen flex flex-col bg-obsidian text-zinc-100 overflow-hidden">
      <TopBar
        health={health}
        settings={settings}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <DocumentSidebar
          documents={documents}
          selectedDocIds={selectedDocIds}
          loading={docsLoading}
          onToggleDoc={handleToggleDoc}
          onDeleteDoc={handleDeleteDoc}
          onOpenUpload={() => setUploadOpen(true)}
        />

        <ChatWorkspace
          messages={messages}
          loading={sending}
          mode={mode}
          hasApiKey={settings.apiKey.trim().length > 0}
          activeMessageId={activeMessageId}
          onModeChange={setMode}
          onSend={handleSend}
          onSelectMessage={(id) => {
            setActiveMessageId(id);
            setSelectedCitation(null);
          }}
          onCitationClick={(messageId, index) => {
            setActiveMessageId(messageId);
            setSelectedCitation(index);
          }}
          onOpenSettings={() => setSettingsOpen(true)}
        />

        <PipelineInspector
          trace={activeTrace}
          selectedCitation={selectedCitation}
          settings={settings}
          onUpdateSettings={handleSaveSettings}
        />
      </div>

      <UploadDrawer
        open={uploadOpen}
        settings={settings}
        onClose={() => setUploadOpen(false)}
        onIngested={() => void refreshStatus(settings)}
      />

      <SettingsModal
        open={settingsOpen}
        settings={settings}
        onSave={handleSaveSettings}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}
