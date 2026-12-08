import { Link } from "react-router-dom";

const tools = [
  {
    icon: "⌁",
    title: "Telemetry Analysis",
    text: "Upload a spacecraft telemetry channel and run anomaly detection on it.",
    to: "/telemetry",
    cta: "Open telemetry",
  },
  {
    icon: "⚠",
    title: "Anomaly Detection",
    text: "Review the points the detector flagged and see how strongly each one stands out.",
    to: "/anomalies",
    cta: "Open anomalies",
  },
  {
    icon: "◷",
    title: "Event History",
    text: "Browse grouped anomaly events with their duration and the signals behind them.",
    to: "/events",
    cta: "Open event history",
  },
  {
    icon: "◎",
    title: "Data Explorer",
    text: "Learn about the NASA SMAP and MSL datasets the detector is built around.",
    to: "/data-explorer",
    cta: "Open data explorer",
  },
];

const gallery = [
  { cls: "img-earth", title: "Earth from orbit", text: "Where the signals come from." },
  { cls: "img-nebula", title: "Deep space", text: "Where the unexpected hides." },
  { cls: "img-moon", title: "Lunar surface", text: "Every mission starts with data." },
];

export default function Home() {
  return (
    <div className="home-page">
      <section className="hero reveal">
        <div className="hero-image img-earth" />

        <div className="hero-content">
          <div className="eyebrow">
            <span className="status-dot" />
            NASA telemetry intelligence
          </div>

          <h1>
            Watch the <span>unseen.</span>
          </h1>

          <p className="hero-description">
            SpaceGuard AI monitors spacecraft telemetry, flags unusual
            behaviour and groups it into events you can investigate.
          </p>

          <div className="hero-actions">
            <Link to="/dashboard" className="primary-button">
              Dashboard <span>↗</span>
            </Link>

            <Link to="/telemetry" className="secondary-button">
              Analyse telemetry
            </Link>
          </div>

          <div className="hero-caption">
            Observe, detect, understand.
          </div>
        </div>
      </section>

      <section className="home-intro reveal">
        <div>
          <span className="section-kicker">Your workspace</span>
          <h2>Pick a tool from the sidebar or start here.</h2>
        </div>

        <p>
          Everything in the workspace works on multivariate spacecraft
          telemetry. The Dashboard explains how the system is built and
          shows the latest mission report.
        </p>
      </section>

      <section className="feature-grid four">
        {tools.map((tool) => (
          <article className="feature-card reveal" key={tool.title}>
            <span className="panel-icon">{tool.icon}</span>
            <h3>{tool.title}</h3>
            <p>{tool.text}</p>
            <Link to={tool.to} className="card-link">
              {tool.cta} ↗
            </Link>
          </article>
        ))}
      </section>

      <section className="photo-grid">
        {gallery.map((photo) => (
          <figure className={`photo-card reveal ${photo.cls}`} key={photo.title}>
            <figcaption>
              <strong>{photo.title}</strong>
              <span>{photo.text}</span>
            </figcaption>
          </figure>
        ))}
      </section>

      <section className="cta-band reveal glow-card">
        <div>
          <h2>Want the full picture?</h2>
          <p>
            See what SpaceGuard AI does, how it works and what it is built
            with.
          </p>
        </div>
        <Link to="/dashboard" className="primary-button">
          Dashboard <span>↗</span>
        </Link>
      </section>

      <footer className="home-footer">
        <span>SpaceGuard AI</span>
        <span>Built for the unexpected.</span>
      </footer>
    </div>
  );
}