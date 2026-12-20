import { MenuIcon } from "./Icons.jsx";

export default function SettingsView({
  topK,
  onTopKChange,
  health,
  onClearConversations,
  onClearDocs,
  onToggleNav,
}) {
  return (
    <div className="page-view">
      <header className="pane-header">
        <div className="pane-header__left">
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={onToggleNav}
            aria-label="Open navigation"
          >
            <MenuIcon />
          </button>
          <h1 className="pane-title">Settings</h1>
        </div>
      </header>

      <div className="page-content page-content--narrow">
        <section className="section-block">
          <div className="section-block__head">
            <h2>Retrieval Configuration</h2>
            <p>
              Control how many matching document chunks are retrieved from ChromaDB
              for each customer question.
            </p>
          </div>
          <div className="settings-list">
            <div className="settings-row">
              <div>
                <div className="settings-row__title">Retrieved chunks (top_k)</div>
                <div className="settings-row__desc">
                  Valid range: 1 to 10 chunks per query.
                </div>
              </div>
              <input
                type="number"
                className="num-input"
                min={1}
                max={10}
                value={topK}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  if (!Number.isNaN(val) && val >= 1 && val <= 10) {
                    onTopKChange(val);
                  }
                }}
              />
            </div>
          </div>
        </section>

        <section className="section-block">
          <div className="section-block__head">
            <h2>Local Inference &amp; Backend</h2>
            <p>Live status reported by the FastAPI backend at 127.0.0.1:8000.</p>
          </div>
          <div className="settings-list">
            <div className="settings-row">
              <span className="settings-row__title">API Health</span>
              <span className={`state-pill state-pill--${health.status}`}>
                {health.status}
              </span>
            </div>
            <div className="settings-row">
              <span className="settings-row__title">Ollama Model</span>
              <code>{health.model || "llama3.2:3b"}</code>
            </div>
            <div className="settings-row">
              <span className="settings-row__title">Ollama Endpoint</span>
              <code>{health.ollamaUrl || "http://localhost:11434"}</code>
            </div>
          </div>
        </section>

        <section className="section-block">
          <div className="section-block__head">
            <h2>Browser Workspace Data</h2>
            <p>Manage conversation threads and upload logs stored in this browser.</p>
          </div>
          <div className="settings-actions">
            <button
              type="button"
              className="btn-secondary"
              onClick={onClearConversations}
            >
              Clear conversation history
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={onClearDocs}
            >
              Clear session document log
            </button>
          </div>
        </section>
      </div>
    </div>
  );
}
