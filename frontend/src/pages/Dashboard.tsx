import { Link } from "react-router-dom";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface DetectionReport {
  channel: string;
  status: string;
  summary: {
    total_points: number;
    detected_points: number;
    event_count: number;
    threshold: number;
    percentile: number;
  };
  events: {
    start: number;
    end: number;
    duration: number;
    anomaly_points: number;
    dominant_feature?: number | null;
    dominant_signal?: string | null;
    max_score?: number | null;
  }[];
    chart_data?: {
    sample_indices: number[];
    telemetry: number[][];
    anomaly_scores: (number | null)[];
    anomaly_flags: boolean[];
    feature_count: number;
  };
  created_at: string;
}

interface DashboardProps {
  report: DetectionReport | null;
}

/* ---------------------------------------------------------
   EDIT YOUR DETAILS HERE (used in the footer)
   --------------------------------------------------------- */
const PROFILE = {
  name: "Roshini D",
  role: "AI Engineer",
  email: "roshini.offcl8307@gmail.com",
  github: "https://github.com/roshinioffcl",
  linkedin: "https://linkedin.com/in/roshinioffcl",
  portfolio: "https://roshini-portfolio-public.vercel.app/",
};

const features = [
  {
    icon: "⌁",
    title: "Telemetry analysis",
    text: "Upload a spacecraft telemetry channel and inspect how it behaves over time.",
  },
  {
    icon: "⚠",
    title: "Anomaly detection",
    text: "Points that score above a percentile threshold are flagged as unusual.",
  },
  {
    icon: "◷",
    title: "Event grouping",
    text: "Neighbouring flagged points are merged into events with a start, an end and a duration.",
  },
  {
    icon: "◈",
    title: "Signal attribution",
    text: "Each event names the signal that contributed most, so you know where to look first.",
  },
  {
    icon: "◎",
    title: "NASA datasets",
    text: "Built around the SMAP and MSL spacecraft telemetry datasets.",
  },
  {
    icon: "✦",
    title: "Mission report",
    text: "Each run produces a report with the channel, threshold, percentile and event count.",
  },
];

const steps = [
  {
    title: "Upload telemetry",
    text: "Choose a channel and add its telemetry files on the Telemetry page.",
  },
  {
    title: "Score every point",
    text: "The detector gives each time step an anomaly score.",
  },
  {
    title: "Apply the threshold",
    text: "Scores above the chosen percentile are flagged as anomaly points.",
  },
  {
    title: "Review events",
    text: "Flagged points are grouped into events you can sort and inspect.",
  },
];

const stack = [
  { name: "React", text: "Component-based user interface" },
  { name: "TypeScript", text: "Typed props and detection report data" },
  { name: "React Router", text: "Pages for Home, Dashboard, Telemetry, Anomalies, Events and Data Explorer" },
  { name: "Custom CSS", text: "Design system, starfield background and animations" },
  { name: "NASA SMAP and MSL", text: "Spacecraft telemetry used for anomaly detection" },
  { name: "Detection API", text: "Returns the analysis report shown in the app" },
];

const functions = [
  { name: "Percentile threshold", text: "Sets the score above which a point counts as an anomaly." },
  { name: "Detection rate", text: "Flagged points divided by total points, shown as a percentage." },
  { name: "Event grouping", text: "Turns runs of flagged points into events with a duration." },
  { name: "Dominant signal", text: "Finds the feature that contributed most to an event." },
  { name: "Maximum score", text: "Records the strongest anomaly score inside each event." },
  { name: "Report state", text: "Keeps the latest report available on every page." },
];

export default function Dashboard({ report }: DashboardProps) {
  const summary = report?.summary;
    const scoreChartData = report?.chart_data
    ? report.chart_data.sample_indices.map((sampleIndex, index) => ({
        sampleIndex,
        score: report.chart_data?.anomaly_scores[index] ?? null,
        isAnomaly: report.chart_data?.anomaly_flags[index] ?? false,
      }))
    : [];

  const detectionRate =
    summary && summary.total_points > 0
      ? ((summary.detected_points / summary.total_points) * 100).toFixed(2)
      : "0.00";

  return (
    <div className="dashboard-page">
      {/* ---------- Top navigation ---------- */}
      <header className="dash-nav">
        <Link to="/" className="brand">
          <span className="brand-mark">✦</span>
          <span className="brand-text">
            <strong className="brand-name">SPACEGUARD</strong>
            <small className="brand-subtitle">AI Telemetry System</small>
          </span>
        </Link>

        <nav className="dash-links">
          <a href="#mission">Mission</a>
          <a href="#features">Features</a>
          <a href="#how-it-works">How it works</a>
          <a href="#built-with">Built with</a>
          <a href="#contact">Contact</a>
        </nav>

        <Link to="/" className="secondary-button small">
          ⌂ Home
        </Link>
      </header>

      <div className="dash-content">
        {/* ---------- Hero ---------- */}
        <section className="hero hero-lg reveal">
          <div className="hero-image img-nebula" />

          <div className="hero-content">
            <div className="eyebrow">
              <span className="status-dot" />
              Mission control
            </div>

            <h1>
              Spacecraft data, <span>made readable.</span>
            </h1>

            <p className="hero-description">
              SpaceGuard AI finds unusual behaviour in NASA spacecraft
              telemetry and turns it into events you can investigate.
            </p>

            <div className="hero-actions">
              <Link to="/telemetry" className="primary-button">
                Analyse telemetry <span>↗</span>
              </Link>
              <Link to="/" className="secondary-button">
                ⌂ Home
              </Link>
            </div>
          </div>
        </section>

        {/* ---------- Mission report ---------- */}
        <section id="mission" className="dash-section">
          <div className="section-head reveal">
            <span className="section-kicker">Latest analysis</span>
            <h2>Mission report</h2>
            <p>
              {report
                ? `Latest analysis completed for channel ${report.channel}.`
                : "Upload a telemetry channel to see live results here."}
            </p>
          </div>

          <div className="stats-grid">
            <article className="stat-card reveal">
              <span className="stat-label">Telemetry points</span>
              <div className="stat-value">
                {summary?.total_points.toLocaleString() ?? "—"}
              </div>
              <div className="stat-description">Points analysed</div>
            </article>

            <article className="stat-card reveal">
              <span className="stat-label">Anomaly points</span>
              <div className="stat-value">
                {summary?.detected_points.toLocaleString() ?? "—"}
              </div>
              <div className="stat-description">Flagged by the detector</div>
            </article>

            <article className="stat-card reveal">
              <span className="stat-label">Detected events</span>
              <div className="stat-value">{summary?.event_count ?? "—"}</div>
              <div className="stat-description">Grouped anomaly events</div>
            </article>

            <article className="stat-card reveal">
              <span className="stat-label">Detection rate</span>
              <div className="stat-value">
                {summary ? `${detectionRate}%` : "—"}
              </div>
              <div className="stat-description">Flagged points / total points</div>
            </article>
          </div>

          <div className="dashboard-columns">
            <article className="panel reveal">
              <div className="panel-heading">
                <div>
                  <span className="section-kicker">Report details</span>
                  <h2>Latest run</h2>
                </div>
                <span className="panel-icon">◈</span>
              </div>

              {report ? (
                <div className="report-details">
                  <div className="report-detail-row">
                    <span className="report-detail-label">Channel</span>
                    <span className="report-detail-value">{report.channel}</span>
                  </div>
                  <div className="report-detail-row">
                    <span className="report-detail-label">Status</span>
                    <span className="report-detail-value">{report.status}</span>
                  </div>
                  <div className="report-detail-row">
                    <span className="report-detail-label">Threshold</span>
                    <span className="report-detail-value">
                      {report.summary.threshold.toFixed(4)}
                    </span>
                  </div>
                  <div className="report-detail-row">
                    <span className="report-detail-label">Percentile</span>
                    <span className="report-detail-value">
                      {report.summary.percentile}
                    </span>
                  </div>
                  <div className="report-detail-row">
                    <span className="report-detail-label">Generated</span>
                    <span className="report-detail-value">
                      {new Date(report.created_at).toLocaleString()}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="empty-state">
                  <div>
                    <p>No analysis has been run in this session yet.</p>
                    <Link to="/telemetry" className="card-link">
                      Upload telemetry ↗
                    </Link>
                  </div>
                </div>
              )}
            </article>

            <article className="panel quick-actions reveal">
              <div className="panel-heading">
                <div>
                  <span className="section-kicker">Quick access</span>
                  <h2>Mission tools</h2>
                </div>
              </div>

              <Link to="/telemetry" className="action-link">
                <span className="action-icon">⌁</span>
                <div>
                  <strong>Analyse telemetry</strong>
                  <small>Upload and run detection</small>
                </div>
                <span>↗</span>
              </Link>

              <Link to="/anomalies" className="action-link">
                <span className="action-icon">⚠</span>
                <div>
                  <strong>Inspect anomalies</strong>
                  <small>Review detected patterns</small>
                </div>
                <span>↗</span>
              </Link>

              <Link to="/data-explorer" className="action-link">
                <span className="action-icon">◎</span>
                <div>
                  <strong>Explore dataset</strong>
                  <small>Learn about NASA SMAP and MSL</small>
                </div>
                <span>↗</span>
              </Link>
            </article>
          </div>
                  {/* ---------- Anomaly score chart ---------- */}
          <article className="panel dashboard-chart-panel reveal">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">Detection visualization</span>
                <h2>Anomaly score timeline</h2>
                <p>
                  Statistical deviation scores across the analysed telemetry.
                </p>
              </div>
              <span className="panel-icon">⌁</span>
            </div>

            {report && scoreChartData.length > 0 ? (
              <>
                <div className="dashboard-chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={scoreChartData}
                      margin={{ top: 12, right: 20, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid
                        stroke="#34413f"
                        strokeDasharray="3 3"
                        vertical={false}
                      />

                      <XAxis
                        dataKey="sampleIndex"
                        stroke="#929F9A"
                        tick={{ fill: "#929F9A", fontSize: 11 }}
                        tickLine={false}
                        axisLine={false}
                        minTickGap={35}
                      />

                      <YAxis
                        stroke="#929F9A"
                        tick={{ fill: "#929F9A", fontSize: 11 }}
                        tickLine={false}
                        axisLine={false}
                        width={45}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "#1C2526",
                          border: "1px solid #34413f",
                          borderRadius: "8px",
                          color: "#E3E9E5",
                        }}
                        labelStyle={{ color: "#929F9A" }}
                        formatter={(value) => [
                          value == null ? "Unavailable" : Number(value).toFixed(4),
                          "Anomaly score",
                        ]}
                        labelFormatter={(label) => `Sample: ${label}`}
                      />

                      <ReferenceLine
                        y={summary?.threshold}
                        stroke="#F0B86E"
                        strokeDasharray="6 4"
                        label={{
                          value: "Alert threshold",
                          fill: "#F0B86E",
                          fontSize: 11,
                          position: "insideTopRight",
                        }}
                      />

                      <Line
                        type="monotone"
                        dataKey="score"
                        name="Anomaly score"
                        stroke="#91A9E8"
                        strokeWidth={1.8}
                        dot={false}
                        connectNulls={false}
                        activeDot={{ r: 4 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="chart-legend">
                  <span>
                    <i className="legend-score" />
                    Anomaly score
                  </span>
                  <span>
                    <i className="legend-threshold" />
                    Alert threshold
                  </span>
                </div>

                <p className="dashboard-chart-note">
                  Showing sampled telemetry points. Summary metrics and event
                  counts are calculated from the complete dataset.
                </p>
              </>
            ) : (
              <div className="empty-state">
                <p>
                  No chart data available yet. Run a telemetry analysis to
                  visualize anomaly scores.
                </p>
                <Link to="/telemetry" className="card-link">
                  Analyse telemetry ↗
                </Link>
              </div>
            )}
          </article>
        </section>

        {/* ---------- Features ---------- */}
        <section id="features" className="dash-section">
          <div className="section-head reveal">
            <span className="section-kicker">Features</span>
            <h2>What SpaceGuard AI does</h2>
            <p>Six capabilities that take you from raw telemetry to a clear report.</p>
          </div>

          <div className="feature-grid">
            {features.map((feature) => (
              <article className="feature-card reveal" key={feature.title}>
                <span className="panel-icon">{feature.icon}</span>
                <h3>{feature.title}</h3>
                <p>{feature.text}</p>
              </article>
            ))}
          </div>
        </section>

        {/* ---------- The application ---------- */}
        <section className="dash-section">
          <div className="split reveal">
            <div className="split-image img-galaxy" />
            <div className="split-text">
              <span className="section-kicker">The application</span>
              <h2>One workspace, four tools</h2>
              <p>
                The workspace has a collapsible sidebar with Telemetry,
                Anomalies, Event History and Data Explorer. Upload data
                first, then move between the pages to review what the
                detector found. Your latest report stays available on every
                page until you close the tab.
              </p>
              <div className="chip-row">
                <span className="chip">Telemetry</span>
                <span className="chip">Anomalies</span>
                <span className="chip">Event History</span>
                <span className="chip">Data Explorer</span>
              </div>
              <Link to="/" className="secondary-button">
                ⌂ Open the workspace
              </Link>
            </div>
          </div>
        </section>

        {/* ---------- How it works ---------- */}
        <section id="how-it-works" className="dash-section">
          <div className="section-head reveal">
            <span className="section-kicker">How it works</span>
            <h2>From upload to insight in four steps</h2>
          </div>

          <div className="steps-grid">
            {steps.map((step, index) => (
              <article className="step-card glow-card reveal" key={step.title}>
                <span className="step-number">{index + 1}</span>
                <h3>{step.title}</h3>
                <p>{step.text}</p>
              </article>
            ))}
          </div>
        </section>

        {/* ---------- Built with ---------- */}
        <section id="built-with" className="dash-section">
          <div className="section-head reveal">
            <span className="section-kicker">Built with</span>
            <h2>Technology and functions used</h2>
            <p>The tools behind the interface and the logic behind the results.</p>
          </div>

          <h3 className="sub-heading reveal">Technology</h3>
          <div className="tech-grid">
            {stack.map((item) => (
              <article className="tech-card glow-card reveal" key={item.name}>
                <strong>{item.name}</strong>
                <span>{item.text}</span>
              </article>
            ))}
          </div>

          <h3 className="sub-heading reveal">Functions</h3>
          <div className="tech-grid">
            {functions.map((item) => (
              <article className="tech-card glow-card reveal" key={item.name}>
                <strong className="mono-name">{item.name}</strong>
                <span>{item.text}</span>
              </article>
            ))}
          </div>
        </section>

        <p className="dashboard-disclaimer reveal">
          Detection results are algorithmic flags for further investigation,
          not confirmation of spacecraft faults.
        </p>

        {/* ---------- Footer ---------- */}
        <footer id="contact" className="site-footer reveal">
          <div className="footer-grid">
            <div className="footer-about">
              <div className="brand">
                <span className="brand-mark">✦</span>
                <span className="brand-text">
                  <strong className="brand-name">SPACEGUARD</strong>
                  <small className="brand-subtitle">AI Telemetry System</small>
                </span>
              </div>
              <p>
                Anomaly detection for NASA spacecraft telemetry. Built for the
                unexpected.
              </p>
            </div>

            <div>
              <h4>Explore</h4>
              <Link to="/">Home</Link>
              <Link to="/telemetry">Telemetry</Link>
              <Link to="/anomalies">Anomalies</Link>
              <Link to="/events">Event History</Link>
              <Link to="/data-explorer">Data Explorer</Link>
            </div>

            <div>
              <h4>Built with</h4>
              <span>React</span>
              <span>TypeScript</span>
              <span>React Router</span>
              <span>NASA SMAP and MSL</span>
            </div>

            <div>
              <h4>Contact</h4>
              <span className="footer-name">{PROFILE.name}</span>
              <span>{PROFILE.role}</span>
              <a href={`mailto:${PROFILE.email}`}>{PROFILE.email}</a>
              <a href={PROFILE.github} target="_blank" rel="noreferrer">GitHub</a>
              <a href={PROFILE.linkedin} target="_blank" rel="noreferrer">LinkedIn</a>
              <a href={PROFILE.portfolio} target="_blank" rel="noreferrer">Portfolio</a>
            </div>
          </div>

          <div className="footer-bottom">
            <span>© {new Date().getFullYear()} SpaceGuard AI. All rights reserved.</span>
            <span>Made by Roshini D</span>
          </div>
        </footer>
      </div>
    </div>
  );
}