
import { useMemo, useState } from "react";
import type { DetectionReport } from "./Telemetry";

interface AnomaliesProps {
  report: DetectionReport | null;
}

type ScoreFilter = "all" | "high" | "moderate" | "lower";

export default function Anomalies({ report }: AnomaliesProps) {
  const events = report?.events ?? [];
  const threshold = report?.summary.threshold ?? 0;

  const [search, setSearch] = useState("");
  const [scoreFilter, setScoreFilter] = useState<ScoreFilter>("all");

  // Score bands are relative to the detector's alert threshold.
  const getScoreLevel = (score?: number | null) => {
    if (score == null || threshold <= 0) return "unknown";
    if (score >= threshold * 1.5) return "high";
    if (score >= threshold * 1.2) return "moderate";
    return "lower";
  };

  const filteredEvents = useMemo(() => {
    return events
      .map((event, index) => ({ ...event, eventNumber: index + 1 }))
      .filter((event) => {
        const eventId = `EVT-${String(event.eventNumber).padStart(3, "0")}`;

        const searchText = [
          eventId,
          event.dominant_feature != null
            ? `Feature ${event.dominant_feature}`
            : "",
          event.dominant_signal ?? "",
          String(event.start),
          String(event.end),
        ]
          .join(" ")
          .toLowerCase();

        const matchesSearch = searchText.includes(search.toLowerCase());

        const level = getScoreLevel(event.max_score);

        const matchesFilter =
          scoreFilter === "all" ||
          (scoreFilter === "high" && level === "high") ||
          (scoreFilter === "moderate" && level === "moderate") ||
          (scoreFilter === "lower" && level === "lower");

        return matchesSearch && matchesFilter;
      })
      .sort((a, b) => (b.max_score ?? -Infinity) - (a.max_score ?? -Infinity));
  }, [events, search, scoreFilter, threshold]);

  const highestScoreEvent = events.reduce<(typeof events)[number] | null>(
    (highest, event) =>
      event.max_score != null &&
      (highest?.max_score == null || event.max_score > highest.max_score)
        ? event
        : highest,
    null
  );

  const averageDuration =
    events.length > 0
      ? (
          events.reduce((total, event) => total + event.duration, 0) /
          events.length
        ).toFixed(1)
      : "0";

  const highScoreCount = events.filter(
    (event) => getScoreLevel(event.max_score) === "high"
  ).length;

  const formatScore = (score?: number | null) =>
    score != null ? score.toFixed(3) : "—";

  return (
    <div className="anomalies-page">
      <div className="page-heading">
        <div>
          <span className="section-kicker">WORKSPACE / ANOMALIES</span>
          <h1>Anomaly Intelligence</h1>
          <p>
            Investigate unusual patterns identified in spacecraft telemetry.
          </p>
        </div>

        <span className="page-status">
          <span className="status-dot" />
          DETECTOR RESULTS
        </span>
      </div>

      {report ? (
        <>
          <section className="mission-banner">
            <div>
              <span className="section-kicker">ANALYSIS CHANNEL</span>
              <h2>{report.channel}</h2>
              <p>
                {report.summary.detected_points.toLocaleString()} flagged
                telemetry points across {report.summary.event_count} detected
                events.
              </p>
            </div>
            <div className="mission-symbol">⚠</div>
          </section>

          {/* Event statistics */}
          <section className="stats-grid">
            <article className="stat-card">
              <span className="stat-label">TOTAL EVENTS</span>
              <strong>{events.length}</strong>
            </article>

            <article className="stat-card">
              <span className="stat-label">FLAGGED POINTS</span>
              <strong>
                {report.summary.detected_points.toLocaleString()}
              </strong>
            </article>

            <article className="stat-card">
              <span className="stat-label">HIGH-SCORING EVENTS</span>
              <strong>{highScoreCount}</strong>
            </article>

            <article className="stat-card">
              <span className="stat-label">AVERAGE EVENT DURATION</span>
              <strong>{averageDuration}</strong>
            </article>
          </section>

          {/* Highest-scoring event */}
          {highestScoreEvent && (
            <section className="panel highest-event-panel">
              <div className="panel-heading">
                <div>
                  <span className="section-kicker">TOP SCORING EVENT</span>
                  <h2>Strongest statistical deviation</h2>
                </div>
                <span className="panel-icon">↗</span>
              </div>

              <div className="highest-event-details">
                <div>
                  <span className="report-detail-label">MAXIMUM SCORE</span>
                  <strong className="highest-score">
                    {formatScore(highestScoreEvent.max_score)}
                  </strong>
                </div>

                <div>
                  <span className="report-detail-label">START INDEX</span>
                  <strong>{highestScoreEvent.start.toLocaleString()}</strong>
                </div>

                <div>
                  <span className="report-detail-label">END INDEX</span>
                  <strong>{highestScoreEvent.end.toLocaleString()}</strong>
                </div>

                <div>
                  <span className="report-detail-label">DOMINANT FEATURE</span>
                  <strong>
                    {highestScoreEvent.dominant_feature != null
                      ? `Feature ${highestScoreEvent.dominant_feature}`
                      : "—"}
                  </strong>
                </div>
              </div>
            </section>
          )}

          {/* Event investigation table */}
          <section className="panel anomaly-events-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">DETECTION OUTPUT</span>
                <h2>Detected anomaly events</h2>
                <p>
                  Search, filter and compare events using their statistical
                  scores.
                </p>
              </div>
              <span className="panel-icon">⚠</span>
            </div>

            <div className="anomaly-controls">
              <input
                type="search"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search event, feature or signal..."
                aria-label="Search anomaly events"
              />

              <select
                value={scoreFilter}
                onChange={(event) =>
                  setScoreFilter(event.target.value as ScoreFilter)
                }
                aria-label="Filter events by score"
              >
                <option value="all">All score levels</option>
                <option value="high">High scoring</option>
                <option value="moderate">Moderate scoring</option>
                <option value="lower">Lower scoring</option>
              </select>
            </div>

            <div className="anomaly-results-count">
              Showing {filteredEvents.length} of {events.length} events
            </div>

            {filteredEvents.length > 0 ? (
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>EVENT</th>
                      <th>SCORE LEVEL</th>
                      <th>START</th>
                      <th>END</th>
                      <th>DURATION</th>
                      <th>POINTS</th>
                      <th>DOMINANT SIGNAL</th>
                      <th>MEAN SCORE</th>
                      <th>MAX SCORE</th>
                    </tr>
                  </thead>

                  <tbody>
                    {filteredEvents.map((event) => {
                      const level = getScoreLevel(event.max_score);

                      return (
                        <tr
                          key={`${event.start}-${event.end}-${event.eventNumber}`}
                        >
                          <td>
                            <span className="event-id">
                              EVT-
                              {String(event.eventNumber).padStart(3, "0")}
                            </span>
                          </td>

                          <td>
                            <span className={`score-badge score-${level}`}>
                              {level === "unknown"
                                ? "Unavailable"
                                : level}
                            </span>
                          </td>

                          <td>{event.start.toLocaleString()}</td>
                          <td>{event.end.toLocaleString()}</td>
                          <td>{event.duration}</td>
                          <td>{event.anomaly_points}</td>

                          <td>
                            {event.dominant_signal ??
                              (event.dominant_feature != null
                                ? `Feature ${event.dominant_feature}`
                                : "—")}
                          </td>

                          <td>{formatScore(event.mean_score)}</td>
                          <td>{formatScore(event.max_score)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty-state">
                No events match your search or selected filter.
              </div>
            )}
          </section>

          <p className="dashboard-disclaimer">
            Score levels are relative to the configured detection threshold.
            They are useful for prioritizing investigation, not measures of
            spacecraft fault severity. An anomaly is an unusual statistical
            pattern, not necessarily a spacecraft fault.
          </p>
        </>
      ) : (
        <section className="panel empty-state">
          <span>⚠</span>
          <h2>No anomaly report available</h2>
          <p>Run a telemetry analysis first to populate this page.</p>
        </section>
      )}
    </div>
  );
}
