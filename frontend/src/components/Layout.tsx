import { useEffect, useState, type MouseEvent, type ReactNode } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";

interface LayoutProps {
  children: ReactNode;
}

const navigation = [
  { label: "Home", path: "/", icon: "⌂" },
  { label: "Telemetry", path: "/telemetry", icon: "⌁" },
  { label: "Anomalies", path: "/anomalies", icon: "⚠" },
  { label: "Event History", path: "/events", icon: "◷" },
  { label: "Data Explorer", path: "/data-explorer", icon: "◎" },
];

/* Cards that get the cursor-following glow */
const SPOTLIGHT_SELECTOR =
  ".panel, .stat-card, .feature-card, .dataset-card, .data-info, .mission-banner, .upload-panel, .glow-card";

function SpaceBackground() {
  return (
    <div className="space-bg" aria-hidden="true">
      <span className="orb orb-violet" />
      <span className="orb orb-cyan" />
      <span className="orb orb-amber" />
      <div className="stars stars-far" />
      <div className="stars stars-mid" />
      <div className="stars stars-near" />
      <span className="shooting-star s1" />
      <span className="shooting-star s2" />
    </div>
  );
}

export default function Layout({ children }: LayoutProps) {
  const [collapsed, setCollapsed] = useState(false);
  const { pathname } = useLocation();
  const isDashboard = pathname === "/dashboard";

  /* Reveal cards as they scroll into view */
  useEffect(() => {
    const items = document.querySelectorAll<HTMLElement>(".reveal");

    if (!("IntersectionObserver" in window)) {
      items.forEach((el) => el.classList.add("in"));
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );

    items.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [pathname]);

  /* Move the glow on a card to follow the cursor */
  const handleMouseMove = (event: MouseEvent<HTMLDivElement>) => {
    const card = (event.target as HTMLElement).closest<HTMLElement>(
      SPOTLIGHT_SELECTOR
    );
    if (!card) return;
    const rect = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${event.clientX - rect.left}px`);
    card.style.setProperty("--my", `${event.clientY - rect.top}px`);
  };

  /* Dashboard page: full-width, no sidebar */
  if (isDashboard) {
    return (
      <div className="app-shell no-sidebar" onMouseMove={handleMouseMove}>
        <SpaceBackground />
        <main className="main-area">{children}</main>
      </div>
    );
  }

  return (
    <div className="app-shell" onMouseMove={handleMouseMove}>
      <SpaceBackground />

      <aside className={`sidebar ${collapsed ? "collapsed" : ""}`}>
        <NavLink to="/" className="brand" title="SpaceGuard AI">
          <span className="brand-mark">✦</span>
          <span className="brand-text">
            <strong className="brand-name">SPACEGUARD</strong>
            <small className="brand-subtitle">AI Telemetry System</small>
          </span>
        </NavLink>

        <div className="sidebar-label">Workspace</div>

        <nav className="side-navigation">
          {navigation.map((item) => (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              title={item.label}
              className={({ isActive }) =>
                `nav-link ${isActive ? "active" : ""}`
              }
            >
              <span className="nav-icon">{item.icon}</span>
              <span className="nav-label">{item.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <span className="status-dot" />
          <span className="footer-text">Monitoring system</span>
          <strong className="footer-text">ONLINE</strong>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="sidebar-toggle"
              onClick={() => setCollapsed((value) => !value)}
              aria-label={collapsed ? "Open sidebar" : "Close sidebar"}
              aria-expanded={!collapsed}
            >
              {collapsed ? "☰" : "✕"}
            </button>
            <div className="topbar-status">
              <span className="status-dot" />
              System operational
            </div>
          </div>

          <div className="topbar-right">
            <span className="topbar-version">SpaceGuard AI v1.0</span>
            <Link to="/dashboard" className="primary-button small">
              Dashboard
            </Link>
          </div>
        </header>

        <div className="page-content">{children}</div>
      </main>
    </div>
  );
}