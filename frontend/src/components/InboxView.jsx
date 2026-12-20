import { useEffect, useMemo, useRef, useState } from "react";
import {
  CloseIcon,
  FileTextIcon,
  MenuIcon,
  PanelRightIcon,
  PlusIcon,
  SearchIcon,
  TrashIcon,
} from "./Icons.jsx";

const SAMPLE_INQUIRIES = [
  "Can I return my product after 5 days?",
  "What condition must returned products be in?",
  "How many business days does a refund take?",
  "Do you offer free international shipping?",
];

export default function InboxView({
  conversations,
  activeConversation,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  input,
  onInputChange,
  onSendMessage,
  isLoading,
  error,
  onDismissError,
  topK,
  health,
  ingestedDocs,
  onOpenKnowledgeBase,
  onToggleNav,
}) {
  const [searchQuery, setSearchQuery] = useState("");
  const [contextOpen, setContextOpen] = useState(true);
  const [selectedContext, setSelectedContext] = useState(null);
  const endRef = useRef(null);

  const messages = activeConversation?.messages || [];

  useEffect(() => {
    setSelectedContext(null);
  }, [activeConversation?.id]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, isLoading]);

  const filteredConversations = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return conversations;
    return conversations.filter(
      (c) =>
        c.title.toLowerCase().includes(q) ||
        c.messages.some((m) => m.content.toLowerCase().includes(q))
    );
  }, [conversations, searchQuery]);

  const activeContext = useMemo(() => {
    if (selectedContext) return selectedContext;
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === "assistant") {
        return {
          sources: messages[i].sources || [],
          chunksUsed: messages[i].chunksUsed ?? 0,
        };
      }
    }
    return null;
  }, [selectedContext, messages]);

  function handleSubmit(event) {
    event.preventDefault();
    onSendMessage(input);
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      onSendMessage(input);
    }
  }

  return (
    <div className="inbox-layout">
      {/* Thread List Pane */}
      <section className="thread-pane" aria-label="Conversation Inbox">
        <div className="pane-header">
          <div className="pane-header__left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={onToggleNav}
              aria-label="Open navigation"
            >
              <MenuIcon />
            </button>
            <h2 className="pane-title">Inbox</h2>
          </div>
          <button
            type="button"
            className="btn-compact"
            onClick={onNewConversation}
          >
            <PlusIcon className="icon icon--xs" />
            <span>New</span>
          </button>
        </div>

        <div className="thread-search">
          <SearchIcon className="icon icon--xs thread-search__icon" />
          <input
            type="text"
            className="thread-search__input"
            placeholder="Filter conversations..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>

        <div className="thread-list">
          {filteredConversations.length === 0 ? (
            <div className="thread-empty">
              <p>
                {conversations.length === 0
                  ? "No active conversations yet."
                  : "No conversations match your filter."}
              </p>
              {conversations.length === 0 && (
                <span>Send a customer inquiry to start a thread.</span>
              )}
            </div>
          ) : (
            filteredConversations.map((conv) => {
              const lastMsg = conv.messages[conv.messages.length - 1];
              const isActive = conv.id === activeConversation?.id;
              return (
                <div
                  key={conv.id}
                  className={`thread-row ${isActive ? "thread-row--active" : ""}`}
                >
                  <button
                    type="button"
                    className="thread-row__main"
                    onClick={() => onSelectConversation(conv.id)}
                  >
                    <div className="thread-row__top">
                      <span className="thread-row__title">{conv.title}</span>
                      {lastMsg?.timestamp && (
                        <span className="thread-row__time">{lastMsg.timestamp}</span>
                      )}
                    </div>
                    <p className="thread-row__preview">
                      {lastMsg?.content || "Empty conversation"}
                    </p>
                  </button>
                  <button
                    type="button"
                    className="thread-row__delete"
                    onClick={() => onDeleteConversation(conv.id)}
                    aria-label={`Delete ${conv.title}`}
                  >
                    <TrashIcon className="icon icon--xs" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </section>

      {/* Active Conversation Workspace */}
      <section className="conversation-pane" aria-label="Active Thread">
        <header className="pane-header pane-header--thread">
          <div className="pane-header__left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={onToggleNav}
              aria-label="Open navigation"
            >
              <MenuIcon />
            </button>
            <h1 className="thread-title">
              {activeConversation?.title || "New customer inquiry"}
            </h1>
            <span className="status-tag">Open</span>
          </div>
          <div className="pane-header__right">
            <span className="meta-pill">top_k={topK}</span>
            <button
              type="button"
              className={`btn-toggle ${contextOpen ? "btn-toggle--active" : ""}`}
              onClick={() => setContextOpen((prev) => !prev)}
              aria-label="Toggle context panel"
            >
              <PanelRightIcon className="icon icon--xs" />
              <span className="desktop-only">Context</span>
            </button>
          </div>
        </header>

        <div className="thread-scroll">
          {messages.length === 0 ? (
            <div className="thread-starter">
              <div className="thread-starter__block">
                <h2 className="thread-starter__heading">Start a support inquiry</h2>
                <p className="thread-starter__copy">
                  Ask a customer question below to retrieve policy chunks from ChromaDB
                  and generate a grounded response via{" "}
                  <code>{health.model || "llama3.2:3b"}</code>.
                </p>
              </div>

              <div className="quick-queries">
                <div className="quick-queries__label">Sample policy inquiries</div>
                <div className="quick-queries__list">
                  {SAMPLE_INQUIRIES.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="quick-query-row"
                      onClick={() => onSendMessage(q)}
                      disabled={isLoading}
                    >
                      <span>{q}</span>
                      <span className="quick-query-row__hint">Run</span>
                    </button>
                  ))}
                </div>
              </div>

              {ingestedDocs.length === 0 && (
                <div className="kb-notice">
                  <span>Need to add or update support PDFs?</span>
                  <button
                    type="button"
                    className="text-link"
                    onClick={onOpenKnowledgeBase}
                  >
                    Open Knowledge Base
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="thread-messages">
              {messages.map((msg) => (
                <div key={msg.id} className={`entry entry--${msg.role}`}>
                  <div className="entry__meta">
                    <div className="entry__author">
                      <span className="entry__name">
                        {msg.role === "user" ? "Customer" : "Mira Support"}
                      </span>
                      {msg.role === "assistant" && (
                        <span className="ai-badge">Knowledge Base</span>
                      )}
                    </div>
                    {msg.timestamp && (
                      <span className="entry__time">{msg.timestamp}</span>
                    )}
                  </div>
                  <div className="entry__content">
                    <p>{msg.content}</p>
                  </div>
                  {msg.role === "assistant" && (
                    <div className="entry__footer">
                      <span className="entry__chunks">
                        {msg.chunksUsed} chunk{msg.chunksUsed === 1 ? "" : "s"} retrieved
                      </span>
                      {msg.sources?.length > 0 && (
                        <button
                          type="button"
                          className="text-link"
                          onClick={() => {
                            setSelectedContext({
                              sources: msg.sources,
                              chunksUsed: msg.chunksUsed ?? 0,
                            });
                            setContextOpen(true);
                          }}
                        >
                          View sources ({msg.sources.length})
                        </button>
                      )}
                    </div>
                  )}
                </div>
              ))}

              {isLoading && (
                <div className="entry entry--assistant" aria-live="polite">
                  <div className="entry__meta">
                    <div className="entry__author">
                      <span className="entry__name">Mira Support</span>
                      <span className="ai-badge">Knowledge Base</span>
                    </div>
                  </div>
                  <div className="entry__loading">
                    <span className="spinner" aria-hidden="true" />
                    <span>Retrieving context and drafting reply...</span>
                  </div>
                </div>
              )}
              <div ref={endRef} />
            </div>
          )}
        </div>

        {error && (
          <div className="inline-error" role="alert">
            <span>{error}</span>
            <button
              type="button"
              className="icon-btn"
              onClick={onDismissError}
              aria-label="Dismiss error"
            >
              <CloseIcon className="icon icon--xs" />
            </button>
          </div>
        )}

        {/* Docked Workspace Composer */}
        <form className="docked-composer" onSubmit={handleSubmit}>
          <textarea
            className="docked-composer__input"
            rows={2}
            placeholder="Write a customer question or policy query..."
            value={input}
            onChange={(e) => onInputChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
          />
          <div className="docked-composer__toolbar">
            <span className="composer-hint">
              Enter to send · Shift+Enter for new line
            </span>
            <button
              type="submit"
              className="btn-primary"
              disabled={!input.trim() || isLoading}
            >
              {isLoading ? "Sending..." : "Send"}
            </button>
          </div>
        </form>
      </section>

      {/* Right Context Inspector */}
      {contextOpen && (
        <aside className="inspector-pane" aria-label="RAG Context Inspector">
          <div className="pane-header">
            <h2 className="pane-title">Context</h2>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setContextOpen(false)}
              aria-label="Close context panel"
            >
              <CloseIcon className="icon icon--xs" />
            </button>
          </div>

          <div className="inspector-body">
            <div className="inspector-section">
              <div className="inspector-label">Retrieval Summary</div>
              <div className="kv-list">
                <div className="kv-row">
                  <span>Status</span>
                  <span className={`state-pill state-pill--${health.status}`}>
                    {health.status === "online" ? "Connected" : health.status}
                  </span>
                </div>
                <div className="kv-row">
                  <span>Chunks used</span>
                  <span className="kv-val">{activeContext?.chunksUsed ?? 0}</span>
                </div>
                <div className="kv-row">
                  <span>Session docs</span>
                  <span className="kv-val">{ingestedDocs.length}</span>
                </div>
              </div>
            </div>

            <div className="inspector-section">
              <div className="inspector-label">Retrieved Sources</div>
              {!activeContext ? (
                <p className="inspector-empty">
                  Sources retrieved for each AI response will appear here.
                </p>
              ) : activeContext.sources.length === 0 ? (
                <p className="inspector-empty">
                  No matching chunks were retrieved for this query.
                </p>
              ) : (
                <ul className="rag-sources">
                  {activeContext.sources.map((src, idx) => (
                    <li
                      key={`${src.doc_id || src.source}-${idx}`}
                      className="rag-source-item"
                    >
                      <div className="rag-source-item__head">
                        <span className="rag-source-item__name">
                          <FileTextIcon className="icon icon--xs" />
                          <span>{src.source || "Unknown file"}</span>
                        </span>
                        <span className="rag-source-item__idx">
                          #{src.chunk_index ?? idx}
                        </span>
                      </div>
                      {src.text || src.snippet ? (
                        <p className="rag-source-item__snippet">
                          {src.text || src.snippet}
                        </p>
                      ) : (
                        <div className="rag-source-item__meta">
                          doc_id: <code>{src.doc_id || src.source || "N/A"}</code>
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="inspector-section">
              <div className="inspector-label-row">
                <span className="inspector-label">Knowledge Base</span>
                <button
                  type="button"
                  className="text-link"
                  onClick={onOpenKnowledgeBase}
                >
                  Manage
                </button>
              </div>
              {ingestedDocs.length === 0 ? (
                <p className="inspector-empty">
                  No PDFs uploaded in this session.
                </p>
              ) : (
                <ul className="mini-doc-list">
                  {ingestedDocs.map((doc) => (
                    <li key={doc.filename} className="mini-doc-item">
                      <span>{doc.filename}</span>
                      <span className="mini-doc-item__count">
                        {doc.total_chunks}ch
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </aside>
      )}
    </div>
  );
}
