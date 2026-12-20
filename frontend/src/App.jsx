import { useEffect, useMemo, useState } from "react";
import {
  checkBackendHealth,
  ingestPdfDocument,
  sendChatMessage,
} from "./api.js";
import AppNav from "./components/AppNav.jsx";
import InboxView from "./components/InboxView.jsx";
import KnowledgeBaseView from "./components/KnowledgeBaseView.jsx";
import SettingsView from "./components/SettingsView.jsx";

const THREADS_KEY = "mira_support_threads_v1";
const DOCS_KEY = "mira_support_docs_v1";

function loadJson(key) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function nowTime() {
  return new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function App() {
  const [activeView, setActiveView] = useState("inbox");
  const [navOpen, setNavOpen] = useState(false);

  const [conversations, setConversations] = useState(() => loadJson(THREADS_KEY));
  const [activeId, setActiveId] = useState(() => loadJson(THREADS_KEY)[0]?.id || null);

  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [chatError, setChatError] = useState("");
  const [topK, setTopK] = useState(3);

  const [ingestedDocs, setIngestedDocs] = useState(() => loadJson(DOCS_KEY));
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);
  const [uploadError, setUploadError] = useState("");

  const [health, setHealth] = useState({
    status: "checking",
    model: "",
    ollamaUrl: "",
  });

  useEffect(() => {
    try {
      localStorage.setItem(THREADS_KEY, JSON.stringify(conversations));
    } catch {
      // Ignore storage quota errors.
    }
  }, [conversations]);

  useEffect(() => {
    try {
      localStorage.setItem(DOCS_KEY, JSON.stringify(ingestedDocs));
    } catch {
      // Ignore storage quota errors.
    }
  }, [ingestedDocs]);

  useEffect(() => {
    let active = true;
    checkBackendHealth()
      .then((data) => {
        if (active) {
          setHealth({
            status: data.status === "ok" ? "online" : "offline",
            model: data.ollama_model || "llama3.2:3b",
            ollamaUrl: data.ollama_base_url || "http://localhost:11434",
          });
        }
      })
      .catch(() => {
        if (active) {
          setHealth({ status: "offline", model: "", ollamaUrl: "" });
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeId) || null,
    [conversations, activeId]
  );

  function handleNewConversation() {
    setActiveId(null);
    setChatError("");
    setInput("");
    setActiveView("inbox");
  }

  function handleDeleteConversation(id) {
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeId === id) {
      setActiveId(null);
    }
  }

  async function handleSendMessage(rawQuestion) {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isLoading) return;

    setChatError("");
    setInput("");

    const userMsg = {
      id: `u-${Date.now()}`,
      role: "user",
      content: trimmed,
      timestamp: nowTime(),
    };

    let targetId = activeId;
    if (!targetId) {
      targetId = `thread-${Date.now()}`;
      const newThread = {
        id: targetId,
        title: trimmed.length > 46 ? `${trimmed.slice(0, 46)}...` : trimmed,
        messages: [userMsg],
      };
      setConversations((prev) => [newThread, ...prev]);
      setActiveId(targetId);
    } else {
      setConversations((prev) =>
        prev.map((c) =>
          c.id === targetId ? { ...c, messages: [...c.messages, userMsg] } : c
        )
      );
    }

    setIsLoading(true);
    try {
      const data = await sendChatMessage(trimmed, topK);
      const aiMsg = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: data.answer,
        sources: data.retrieved_sources || [],
        chunksUsed: data.number_of_chunks_used ?? 0,
        timestamp: nowTime(),
      };

      setConversations((prev) =>
        prev.map((c) =>
          c.id === targetId ? { ...c, messages: [...c.messages, aiMsg] } : c
        )
      );
    } catch (err) {
      const msg =
        err instanceof Error && err.message
          ? err.message
          : "Unable to reach the FastAPI backend at http://127.0.0.1:8000.";
      setChatError(msg);
    } finally {
      setIsLoading(false);
    }
  }

  async function handleUploadPdf(file) {
    setIsUploading(true);
    setUploadError("");
    setUploadStatus(null);

    try {
      const result = await ingestPdfDocument(file);
      const entry = {
        ...result,
        ingestedAt: nowTime(),
      };
      setUploadStatus(entry);
      setIngestedDocs((prev) => {
        const filtered = prev.filter((d) => d.filename !== entry.filename);
        return [entry, ...filtered];
      });
      return true;
    } catch (err) {
      const msg =
        err instanceof Error && err.message
          ? err.message
          : "PDF ingestion failed. Verify the backend is running.";
      setUploadError(msg);
      return false;
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <div className="mira-shell">
      {navOpen && (
        <div
          className="nav-backdrop"
          onClick={() => setNavOpen(false)}
          aria-hidden="true"
        />
      )}

      <AppNav
        activeView={activeView}
        onSelectView={setActiveView}
        threadCount={conversations.length}
        docCount={ingestedDocs.length}
        health={health}
        isOpen={navOpen}
        onClose={() => setNavOpen(false)}
      />

      <main className="mira-main">
        {activeView === "inbox" && (
          <InboxView
            conversations={conversations}
            activeConversation={activeConversation}
            onSelectConversation={setActiveId}
            onNewConversation={handleNewConversation}
            onDeleteConversation={handleDeleteConversation}
            input={input}
            onInputChange={setInput}
            onSendMessage={handleSendMessage}
            isLoading={isLoading}
            error={chatError}
            onDismissError={() => setChatError("")}
            topK={topK}
            health={health}
            ingestedDocs={ingestedDocs}
            onOpenKnowledgeBase={() => setActiveView("knowledge")}
            onToggleNav={() => setNavOpen((prev) => !prev)}
          />
        )}

        {activeView === "knowledge" && (
          <KnowledgeBaseView
            ingestedDocs={ingestedDocs}
            onUploadPdf={handleUploadPdf}
            isUploading={isUploading}
            uploadStatus={uploadStatus}
            uploadError={uploadError}
            onToggleNav={() => setNavOpen((prev) => !prev)}
          />
        )}

        {activeView === "settings" && (
          <SettingsView
            topK={topK}
            onTopKChange={setTopK}
            health={health}
            onClearConversations={() => {
              setConversations([]);
              setActiveId(null);
            }}
            onClearDocs={() => {
              setIngestedDocs([]);
              setUploadStatus(null);
            }}
            onToggleNav={() => setNavOpen((prev) => !prev)}
          />
        )}
      </main>
    </div>
  );
}
