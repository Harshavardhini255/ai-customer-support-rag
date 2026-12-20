import { BookIcon, CloseIcon, InboxIcon, SettingsIcon } from "./Icons.jsx";

export default function AppNav({
  activeView,
  onSelectView,
  threadCount,
  docCount,
  health,
  isOpen,
  onClose,
}) {
  const navItems = [
    { id: "inbox", label: "Inbox", icon: InboxIcon, count: threadCount },
    { id: "knowledge", label: "Knowledge Base", icon: BookIcon, count: docCount },
    { id: "settings", label: "Settings", icon: SettingsIcon, count: null },
  ];

  return (
    <nav
      className={`app-nav ${isOpen ? "app-nav--open" : ""}`}
      aria-label="Primary Navigation"
    >
      <div className="app-nav__top">
        <div className="mira-brand">
          <div className="mira-brand__mark" aria-hidden="true">M</div>
          <div className="mira-brand__meta">
            <span className="mira-brand__name">Mira Support</span>
            <span className="mira-brand__workspace">Customer Service</span>
          </div>
        </div>
        <button
          type="button"
          className="icon-btn mobile-only"
          onClick={onClose}
          aria-label="Close navigation"
        >
          <CloseIcon />
        </button>
      </div>

      <div className="app-nav__links">
        <div className="nav-group-label">Workspace</div>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-link ${isActive ? "nav-link--active" : ""}`}
              onClick={() => {
                onSelectView(item.id);
                onClose();
              }}
            >
              <span className="nav-link__left">
                <Icon className="icon icon--sm" />
                <span>{item.label}</span>
              </span>
              {item.count !== null && item.count > 0 && (
                <span className="nav-link__count">{item.count}</span>
              )}
            </button>
          );
        })}
      </div>

      <div className="app-nav__footer">
        <div className="status-row">
          <span className={`status-dot status-dot--${health.status}`} />
          <span className="status-row__text">
            {health.status === "online"
              ? `Ollama • ${health.model || "llama3.2:3b"}`
              : health.status === "checking"
              ? "Connecting to API..."
              : "Backend Offline"}
          </span>
        </div>
        <div className="operator-row">
          <div className="operator-row__avatar" aria-hidden="true">SO</div>
          <div className="operator-row__info">
            <span className="operator-row__name">Support Operator</span>
            <span className="operator-row__role">Local Environment</span>
          </div>
        </div>
      </div>
    </nav>
  );
}
